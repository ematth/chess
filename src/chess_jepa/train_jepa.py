"""Phase 2: Self-supervised Dual-Side Convergent JEPA pretraining loop and checkpoint I/O."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from chess_jepa.config import ModelConfig, PretrainConfig
from chess_jepa.data import TransitionDataset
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_for_step(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.05) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def save_jepa_checkpoint(
    path: str | Path,
    model: ChessJEPABase,
    model_cfg: ModelConfig,
    train_cfg: PretrainConfig,
    epoch: int,
    metrics: dict[str, float],
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "jepa_pretrain",
            "epoch": epoch,
            "model_cfg": model_cfg.to_dict(),
            "train_cfg": train_cfg.to_dict(),
            "state_dict": model.state_dict(),
            "metrics": metrics,
        },
        out,
    )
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


def train_jepa(
    train_ds: TransitionDataset,
    val_ds: TransitionDataset,
    model_cfg: ModelConfig,
    train_cfg: PretrainConfig,
    verbose: bool = True,
) -> dict:
    """Run Phase 2 JEPA pretraining and return summary metrics + checkpoint paths."""
    seed_everything(train_cfg.seed)
    device = resolve_device(train_cfg.device)

    model = build_jepa_model(model_cfg).to(device)
    params = parameter_breakdown(model)

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= train_cfg.batch_size,
    )
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    total_steps = max(1, len(train_loader) * train_cfg.epochs)
    save_dir = Path(train_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_score = float("inf")
    global_step = 0

    if verbose:
        print(
            f"[JEPA Pretrain] mode={model_cfg.mode} d={model_cfg.d_model} L={model_cfg.n_layers} "
            f"device={device} params={params}"
        )

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        accum: dict[str, float] = {}
        n_batches = 0

        for batch in train_loader:
            lr = _lr_for_step(global_step, total_steps, train_cfg.warmup_steps, train_cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, step_metrics = compute_jepa_pretrain_loss(model, batch_dev, train_cfg)
            loss.backward()
            if train_cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            model.update_ema()

            for k, v in step_metrics.items():
                accum[k] = accum.get(k, 0.0) + v
            n_batches += 1
            global_step += 1

        train_avg = {k: v / max(n_batches, 1) for k, v in accum.items()}
        val_diag = evaluate_convergence_and_health(model, val_loader, device=device)

        record = {"epoch": epoch, **train_avg, **val_diag}
        history.append(record)

        if verbose:
            print(
                f"Epoch {epoch:02d}/{train_cfg.epochs:02d} | "
                f"loss={train_avg['loss_total']:.4f} "
                f"(dyn={train_avg['loss_dyn']:.4f}, align={train_avg['loss_align']:.4f}, "
                f"mask={train_avg['loss_mask']:.4f}, reg={train_avg['loss_reg']:.4f}) | "
                f"CKA={val_diag['cls_cka_wb']:.4f} cos={val_diag['cls_cos_wb']:.4f} "
                f"sq_cos={val_diag['sq_cos_wb']:.4f} "
                f"rank(W/B)={val_diag['eff_rank_w']:.1f}/{val_diag['eff_rank_b']:.1f} "
                f"dyn_cos={val_diag['val_dyn_cls_cos']:.4f}"
            )

        save_jepa_checkpoint(save_dir / "latest.pt", model, model_cfg, train_cfg, epoch, record)
        if val_diag["val_dyn_cls_mse"] < best_score:
            best_score = val_diag["val_dyn_cls_mse"]
            save_jepa_checkpoint(save_dir / "best.pt", model, model_cfg, train_cfg, epoch, record)

    with open(save_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({"model_cfg": model_cfg.to_dict(), "params": params, "history": history}, f, indent=2)

    return {
        "model": model,
        "params": params,
        "history": history,
        "best_ckpt": str(save_dir / "best.pt"),
        "latest_ckpt": str(save_dir / "latest.pt"),
    }
