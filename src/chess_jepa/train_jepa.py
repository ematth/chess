"""Phase 2: Self-supervised Dual-Side Convergent JEPA pretraining loop and checkpoint I/O."""

from __future__ import annotations

import contextlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from chess_jepa.config import ModelConfig, PretrainConfig
from chess_jepa.data import FastBatchLoader, TransitionDataset
from chess_jepa.losses import compute_jepa_pretrain_loss
from chess_jepa.metrics import evaluate_convergence_and_health
from chess_jepa.models import ChessJEPABase, build_jepa_model, parameter_breakdown


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_cuda_performance(device: torch.device) -> None:
    """Enable TF32 and cuDNN autotuning on CUDA GPUs for higher throughput."""
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def resolve_amp_dtype(amp_dtype: str, device: torch.device) -> torch.dtype | None:
    """Resolve requested AMP dtype string into a torch.dtype (or None for pure fp32)."""
    if device.type != "cuda" or amp_dtype == "fp32":
        return None
    if amp_dtype == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if amp_dtype == "bf16":
        return torch.bfloat16
    if amp_dtype == "fp16":
        return torch.float16
    raise ValueError(f"Unknown amp_dtype: {amp_dtype!r}")


def make_autocast_context(device: torch.device, amp_torch_dtype: torch.dtype | None):
    if amp_torch_dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_torch_dtype)


def unwrap_model(module: torch.nn.Module) -> torch.nn.Module:
    """Unwrap torch.compile's OptimizedModule if present so checkpoints stay portable."""
    return getattr(module, "_orig_mod", module)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_for_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.05,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def _configs_compatible(a: ModelConfig, b: ModelConfig) -> bool:
    return (
        a.mode == b.mode
        and a.d_model == b.d_model
        and a.n_layers == b.n_layers
        and a.n_heads == b.n_heads
        and a.predictor_dim == b.predictor_dim
        and a.predictor_layers == b.predictor_layers
        and a.use_2d_rel_bias == b.use_2d_rel_bias
        and a.use_ema_target == b.use_ema_target
        and a.canonical_flip_for_single == b.canonical_flip_for_single
    )


def save_jepa_checkpoint(
    path: str | Path,
    model: ChessJEPABase,
    model_cfg: ModelConfig,
    train_cfg: PretrainConfig,
    epoch: int,
    metrics: dict[str, float],
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    global_step: int | None = None,
    best_score: float | None = None,
    history: list[dict] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)
    payload: dict = {
        "type": "jepa_pretrain",
        "epoch": epoch,
        "model_cfg": model_cfg.to_dict(),
        "train_cfg": train_cfg.to_dict(),
        "state_dict": raw_model.state_dict(),
        "metrics": metrics,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state_dict"] = scaler.state_dict()
    if global_step is not None:
        payload["global_step"] = int(global_step)
    if best_score is not None:
        payload["best_score"] = float(best_score)
    if history is not None:
        payload["history"] = history

    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def load_jepa_checkpoint(
    path: str | Path, device: torch.device | str = "auto"
) -> tuple[ChessJEPABase, ModelConfig, dict]:
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    model = build_jepa_model(model_cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    return model, model_cfg, ckpt


@torch.no_grad()
def _evaluate_val_jepa_loss(
    model: ChessJEPABase,
    val_loader: FastBatchLoader,
    train_cfg: PretrainConfig,
    device: torch.device,
    amp_torch_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Compute full validation JEPA objective (dynamics + align + mask + anti-collapse) in eval mode."""
    was_training = model.training
    model.eval()
    ctx = make_autocast_context(device, amp_torch_dtype)

    sums: dict[str, float] = {}
    n_seen = 0
    for batch in val_loader:
        bsz = int(batch["s_squares"].shape[0])
        with ctx:
            _, step_metrics = compute_jepa_pretrain_loss(model, batch, train_cfg)
        for k, v in step_metrics.items():
            sums[k] = sums.get(k, 0.0) + v * bsz
        n_seen += bsz
        if n_seen >= train_cfg.val_max_samples:
            break

    if was_training:
        model.train()

    denom = max(n_seen, 1)
    return {f"val_{k}": v / denom for k, v in sums.items()}


def train_jepa(
    train_ds: TransitionDataset,
    val_ds: TransitionDataset,
    model_cfg: ModelConfig,
    train_cfg: PretrainConfig,
    verbose: bool = True,
) -> dict:
    """Run Phase 2 JEPA pretraining with GPU AMP, vectorized batching, and resumable checkpoints."""
    seed_everything(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    configure_cuda_performance(device)
    amp_torch_dtype = resolve_amp_dtype(train_cfg.amp_dtype, device)
    use_scaler = amp_torch_dtype == torch.float16

    base_model = build_jepa_model(model_cfg).to(device)
    params = parameter_breakdown(base_model)

    train_loader = FastBatchLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= train_cfg.batch_size,
        seed=train_cfg.seed,
        device=device,
        pin_memory=train_cfg.pin_memory,
    )
    val_loader = FastBatchLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        drop_last=False,
        seed=train_cfg.seed,
        device=device,
        pin_memory=train_cfg.pin_memory,
    )

    optimizer = torch.optim.AdamW(
        [p for p in base_model.parameters() if p.requires_grad],
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    accum_steps = max(1, int(train_cfg.grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum_steps))
    total_steps = max(1, steps_per_epoch * train_cfg.epochs)

    save_dir = Path(train_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / "latest.pt"
    best_path = save_dir / "best.pt"
    history_path = save_dir / "history.json"

    history: list[dict] = []
    best_score = float("inf")
    global_step = 0
    start_epoch = 1

    if train_cfg.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        saved_cfg = ModelConfig.from_dict(ckpt["model_cfg"])
        if not _configs_compatible(saved_cfg, model_cfg):
            raise ValueError(
                f"Cannot resume from {latest_path}: checkpoint config {saved_cfg.to_dict()} "
                f"does not match requested config {model_cfg.to_dict()}. "
                "Use a fresh save_dir or set resume=False."
            )
        base_model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * steps_per_epoch))
        best_score = float(ckpt.get("best_score", float("inf")))
        history = list(ckpt.get("history", []))
        if verbose:
            print(f"[JEPA Pretrain] Resumed from {latest_path} at epoch {start_epoch}/{train_cfg.epochs}")

    if start_epoch > train_cfg.epochs:
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
            base_model.load_state_dict(best_ckpt["state_dict"])
        if verbose:
            print(f"[JEPA Pretrain] Already completed {train_cfg.epochs} epochs in {save_dir}.")
        return {
            "model": base_model,
            "params": params,
            "history": history,
            "best_ckpt": str(best_path if best_path.exists() else latest_path),
            "latest_ckpt": str(latest_path),
        }

    model: ChessJEPABase = (
        torch.compile(base_model) if (train_cfg.compile_model and device.type == "cuda") else base_model
    )

    if verbose:
        amp_label = str(amp_torch_dtype).replace("torch.", "") if amp_torch_dtype is not None else "fp32"
        print(
            f"[JEPA Pretrain] mode={model_cfg.mode} d={model_cfg.d_model} L={model_cfg.n_layers} "
            f"device={device} amp={amp_label} bs={train_cfg.batch_size}x{accum_steps} "
            f"n_train={len(train_ds)} params={params}"
        )

    eval_every = max(1, int(train_cfg.eval_every))
    ctx = make_autocast_context(device, amp_torch_dtype)

    for epoch in range(start_epoch, train_cfg.epochs + 1):
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        train_loader.set_epoch(epoch - 1)
        accum: dict[str, float] = {}
        n_batches = 0
        n_samples = 0
        num_loader_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            is_step_boundary = ((batch_idx + 1) % accum_steps == 0) or (batch_idx + 1 == num_loader_batches)
            if batch_idx % accum_steps == 0:
                lr = _lr_for_step(
                    global_step,
                    total_steps,
                    train_cfg.warmup_steps,
                    train_cfg.lr,
                    min_lr_ratio=train_cfg.min_lr_ratio,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

            with ctx:
                loss, step_metrics = compute_jepa_pretrain_loss(model, batch, train_cfg)
                scaled_loss = loss / float(accum_steps)

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if is_step_boundary:
                if train_cfg.grad_clip > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), train_cfg.grad_clip)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                base_model.update_ema()
                global_step += 1

            for k, v in step_metrics.items():
                accum[k] = accum.get(k, 0.0) + v
            n_batches += 1
            n_samples += int(batch["s_squares"].shape[0])

        train_avg = {k: v / max(n_batches, 1) for k, v in accum.items()}
        should_eval = (epoch == 1) or (epoch == train_cfg.epochs) or (epoch % eval_every == 0)

        if should_eval:
            val_loss_dict = _evaluate_val_jepa_loss(base_model, val_loader, train_cfg, device, amp_torch_dtype)
            val_diag = evaluate_convergence_and_health(
                base_model,
                val_loader,
                device=device,
                max_samples=train_cfg.val_max_samples,
                amp_dtype=amp_torch_dtype,
            )
        else:
            val_loss_dict = {}
            val_diag = {}

        elapsed = max(time.perf_counter() - t0, 1e-6)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            if device.type == "cuda"
            else 0.0
        )

        record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            **train_avg,
            **val_loss_dict,
            **val_diag,
            "epoch_time_sec": round(elapsed, 3),
            "samples_per_sec": round(n_samples / elapsed, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }
        history.append(record)

        if verbose:
            if should_eval:
                print(
                    f"Epoch {epoch:02d}/{train_cfg.epochs:02d} ({elapsed:.1f}s, {n_samples / elapsed:.0f} pos/s) | "
                    f"loss={train_avg['loss_total']:.4f} val={val_loss_dict['val_loss_total']:.4f} "
                    f"(dyn={train_avg['loss_dyn']:.4f}, align={train_avg['loss_align']:.4f}, "
                    f"reg={train_avg['loss_reg']:.4f}) | "
                    f"CKA={val_diag['cls_cka_wb']:.4f} cos={val_diag['cls_cos_wb']:.4f} "
                    f"rank(W/B)={val_diag['eff_rank_w']:.1f}/{val_diag['eff_rank_b']:.1f} "
                    f"dyn_cos={val_diag['val_dyn_cls_cos']:.4f}"
                )
            else:
                print(
                    f"Epoch {epoch:02d}/{train_cfg.epochs:02d} ({elapsed:.1f}s, {n_samples / elapsed:.0f} pos/s) | "
                    f"loss={train_avg['loss_total']:.4f}"
                )

        if should_eval and val_loss_dict["val_loss_total"] < best_score:
            best_score = val_loss_dict["val_loss_total"]
            save_jepa_checkpoint(best_path, base_model, model_cfg, train_cfg, epoch, record)

        save_jepa_checkpoint(
            latest_path,
            base_model,
            model_cfg,
            train_cfg,
            epoch,
            record,
            optimizer=optimizer,
            scaler=scaler,
            global_step=global_step,
            best_score=best_score,
            history=history,
        )
        _write_json_atomic(
            history_path,
            {
                "model_cfg": model_cfg.to_dict(),
                "train_cfg": train_cfg.to_dict(),
                "params": params,
                "history": history,
            },
        )

    # Return best checkpoint weights loaded onto base_model for immediate downstream fine-tuning
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        base_model.load_state_dict(best_ckpt["state_dict"])

    return {
        "model": base_model,
        "params": params,
        "history": history,
        "best_ckpt": str(best_path if best_path.exists() else latest_path),
        "latest_ckpt": str(latest_path),
    }
