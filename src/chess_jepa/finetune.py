"""Phase 3: Policy + WDL value fine-tuning, supervised baseline, and Dual->Single distillation."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

from chess_jepa.config import FinetuneConfig, ModelConfig
from chess_jepa.data import FastBatchLoader, TransitionDataset
from chess_jepa.encoding import flip_encoded_torch, get_policy_flip_perm_torch
from chess_jepa.metrics import evaluate_convergence_and_health
from chess_jepa.models import (
    ChessJEPABase,
    ChessPlayer,
    SingleChessJEPA,
    build_jepa_model,
    count_parameters,
    player_parameter_breakdown,
)
from chess_jepa.train_jepa import (
    _configs_compatible,
    _lr_for_step,
    _write_json_atomic,
    configure_cuda_performance,
    make_autocast_context,
    resolve_amp_dtype,
    resolve_device,
    seed_everything,
    unwrap_model,
)


def _prepare_batch_for_player(
    batch: dict[str, torch.Tensor],
    model_cfg: ModelConfig,
    device: torch.device,
    training: bool = False,
    color_flip_augment: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare tensors for ChessPlayer; applies canonical flip (single) or color-flip augmentation (dual)."""
    s_sq = batch["s_squares"].to(device, non_blocking=True)
    s_gf = batch["s_global"].to(device, non_blocking=True)
    s_ep = batch["s_ep"].to(device, non_blocking=True)
    turn = batch["turn"].to(device, non_blocking=True)
    policy_idx = batch["policy_idx"].to(device, non_blocking=True)
    wdl = batch["wdl_target"].to(device, non_blocking=True)

    if model_cfg.mode == "single" and model_cfg.canonical_flip_for_single:
        b_mask = turn == 0
        if b_mask.any():
            s_sq = s_sq.clone()
            s_gf = s_gf.clone()
            s_ep = s_ep.clone()
            policy_idx = policy_idx.clone()
            wdl = wdl.clone()
            turn = torch.ones_like(turn)

            s_sq[b_mask], s_gf[b_mask], s_ep[b_mask] = flip_encoded_torch(
                s_sq[b_mask], s_gf[b_mask], s_ep[b_mask]
            )
            perm = get_policy_flip_perm_torch(device)
            policy_idx[b_mask] = perm[policy_idx[b_mask]]
            # Swap [BlackWin, Draw, WhiteWin] -> [WhiteWin, Draw, BlackWin]
            wdl[b_mask] = wdl[b_mask][:, [2, 1, 0]]
    elif training and color_flip_augment:
        flip_mask = torch.rand(s_sq.shape[0], device=device) < 0.5
        if flip_mask.any():
            s_sq = s_sq.clone()
            s_gf = s_gf.clone()
            s_ep = s_ep.clone()
            policy_idx = policy_idx.clone()
            wdl = wdl.clone()
            turn = turn.clone()

            s_sq[flip_mask], s_gf[flip_mask], s_ep[flip_mask] = flip_encoded_torch(
                s_sq[flip_mask], s_gf[flip_mask], s_ep[flip_mask]
            )
            perm = get_policy_flip_perm_torch(device)
            policy_idx[flip_mask] = perm[policy_idx[flip_mask]]
            wdl[flip_mask] = wdl[flip_mask][:, [2, 1, 0]]
            turn[flip_mask] = 1 - turn[flip_mask]

    return s_sq, s_gf, s_ep, turn, policy_idx, wdl


def save_player_checkpoint(
    path: str | Path,
    player: ChessPlayer,
    model_cfg: ModelConfig,
    ft_cfg: FinetuneConfig,
    epoch: int,
    metrics: dict[str, float],
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    global_step: int | None = None,
    best_val: float | None = None,
    history: list[dict] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_player = unwrap_model(player)
    payload: dict = {
        "type": "chess_player",
        "epoch": epoch,
        "model_cfg": model_cfg.to_dict(),
        "finetune_cfg": ft_cfg.to_dict(),
        "state_dict": raw_player.state_dict(),
        "metrics": metrics,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state_dict"] = scaler.state_dict()
    if global_step is not None:
        payload["global_step"] = int(global_step)
    if best_val is not None:
        payload["best_val"] = float(best_val)
    if history is not None:
        payload["history"] = history

    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def load_player_checkpoint(
    path: str | Path, device: torch.device | str = "auto"
) -> tuple[ChessPlayer, ModelConfig, dict]:
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    jepa = build_jepa_model(model_cfg)
    player = ChessPlayer(jepa).to(dev)
    player.load_state_dict(ckpt["state_dict"])
    return player, model_cfg, ckpt


@torch.no_grad()
def evaluate_player(
    player: ChessPlayer,
    loader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    was_training = player.training
    player.eval()
    ctx = make_autocast_context(device, amp_dtype)

    policy_ce_sum = 0.0
    value_ce_sum = 0.0
    score_mae_sum = 0.0
    top1_correct = 0
    top5_correct = 0
    n_total = 0

    for batch in loader:
        s_sq, s_gf, s_ep, turn, policy_idx, wdl = _prepare_batch_for_player(
            batch, player.jepa.cfg, device, training=False, color_flip_augment=False
        )
        bsz = int(s_sq.shape[0])
        with ctx:
            p_logits, v_logits, _ = player(s_sq, s_gf, s_ep, turn)

        p_f = p_logits.float()
        v_f = v_logits.float()
        p_loss = F.cross_entropy(p_f, policy_idx, reduction="sum")
        v_loss = -(wdl * F.log_softmax(v_f, dim=-1)).sum()

        probs_v = F.softmax(v_f, dim=-1)
        pred_score = probs_v[:, 2] - probs_v[:, 0]
        true_score = wdl[:, 2] - wdl[:, 0]

        top5 = p_f.topk(5, dim=-1).indices
        top1_correct += int((top5[:, 0] == policy_idx).sum().item())
        top5_correct += int((top5 == policy_idx.unsqueeze(-1)).any(dim=-1).sum().item())

        policy_ce_sum += float(p_loss.item())
        value_ce_sum += float(v_loss.item())
        score_mae_sum += float((pred_score - true_score).abs().sum().item())
        n_total += bsz

    if was_training:
        player.train()

    n = max(n_total, 1)
    return {
        "val_policy_ce": policy_ce_sum / n,
        "val_value_ce": value_ce_sum / n,
        "val_total_loss": (policy_ce_sum + value_ce_sum) / n,
        "val_top1_acc": top1_correct / n,
        "val_top5_acc": top5_correct / n,
        "val_score_mae": score_mae_sum / n,
    }


def finetune_player(
    jepa_model: ChessJEPABase,
    train_ds: TransitionDataset,
    val_ds: TransitionDataset,
    cfg: FinetuneConfig,
    verbose: bool = True,
) -> dict:
    """Fine-tune a JEPA backbone (or randomly initialized model) into a playable ChessPlayer."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    configure_cuda_performance(device)
    amp_torch_dtype = resolve_amp_dtype(cfg.amp_dtype, device)
    use_scaler = amp_torch_dtype == torch.float16

    base_player = ChessPlayer(jepa_model).to(device)
    model_cfg = base_player.jepa.cfg
    param_info = player_parameter_breakdown(base_player)

    if cfg.freeze_backbone:
        for p in base_player.jepa.parameters():
            p.requires_grad = False
        param_groups = [
            {
                "params": list(base_player.policy_head.parameters()) + list(base_player.value_head.parameters()),
                "lr": cfg.lr,
                "lr_scale": 1.0,
            }
        ]
    else:
        for p in base_player.jepa.parameters():
            p.requires_grad = True
        for name, p in base_player.jepa.named_parameters():
            if "target_encoder" in name:
                p.requires_grad = False
        backbone_params = [p for p in base_player.jepa.parameters() if p.requires_grad]
        head_params = list(base_player.policy_head.parameters()) + list(base_player.value_head.parameters())
        param_groups = [
            {"params": backbone_params, "lr": cfg.lr * cfg.backbone_lr_scale, "lr_scale": cfg.backbone_lr_scale},
            {"params": head_params, "lr": cfg.lr, "lr_scale": 1.0},
        ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_loader = FastBatchLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        seed=cfg.seed,
        device=device,
        pin_memory=cfg.pin_memory,
    )
    val_loader = FastBatchLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        seed=cfg.seed,
        device=device,
        pin_memory=cfg.pin_memory,
    )

    accum_steps = max(1, int(cfg.grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum_steps))
    total_steps = max(1, steps_per_epoch * cfg.epochs)

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / "latest_player.pt"
    best_path = save_dir / "best_player.pt"
    history_path = save_dir / "finetune_history.json"

    history: list[dict] = []
    best_val = float("inf")
    global_step = 0
    start_epoch = 1

    if cfg.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        saved_cfg = ModelConfig.from_dict(ckpt["model_cfg"])
        if not _configs_compatible(saved_cfg, model_cfg):
            raise ValueError(
                f"Cannot resume player from {latest_path}: checkpoint config {saved_cfg.to_dict()} "
                f"does not match requested config {model_cfg.to_dict()}."
            )
        base_player.load_state_dict(ckpt["state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * steps_per_epoch))
        best_val = float(ckpt.get("best_val", float("inf")))
        history = list(ckpt.get("history", []))
        if verbose:
            print(f"[Fine-tune] Resumed from {latest_path} at epoch {start_epoch}/{cfg.epochs}")

    if start_epoch > cfg.epochs:
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
            base_player.load_state_dict(best_ckpt["state_dict"])
        if verbose:
            print(f"[Fine-tune] Already completed {cfg.epochs} epochs in {save_dir}.")
        return {
            "player": base_player,
            "params": param_info,
            "history": history,
            "best_ckpt": str(best_path if best_path.exists() else latest_path),
            "latest_ckpt": str(latest_path),
        }

    player: ChessPlayer = (
        torch.compile(base_player) if (cfg.compile_model and device.type == "cuda") else base_player
    )

    if verbose:
        amp_label = str(amp_torch_dtype).replace("torch.", "") if amp_torch_dtype is not None else "fp32"
        print(
            f"[Fine-tune] mode={model_cfg.mode} freeze={cfg.freeze_backbone} amp={amp_label} "
            f"bs={cfg.batch_size}x{accum_steps} n_train={len(train_ds)} "
            f"total_params={param_info['params_total']} active_per_move={param_info['params_active_per_move']} "
            f"trainable={count_parameters(base_player, trainable_only=True)}"
        )

    eval_every = max(1, int(cfg.eval_every))
    ctx = make_autocast_context(device, amp_torch_dtype)

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        player.train()
        if cfg.freeze_backbone:
            base_player.jepa.eval()

        train_loader.set_epoch(epoch - 1)
        tr_p_sum, tr_v_sum, tr_a_sum, n_batches, n_samples = 0.0, 0.0, 0.0, 0, 0
        num_loader_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            is_step_boundary = ((batch_idx + 1) % accum_steps == 0) or (batch_idx + 1 == num_loader_batches)
            if batch_idx % accum_steps == 0:
                base_lr = _lr_for_step(
                    global_step,
                    total_steps,
                    cfg.warmup_steps,
                    cfg.lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = base_lr * float(pg.get("lr_scale", 1.0))

            s_sq, s_gf, s_ep, turn, policy_idx, wdl = _prepare_batch_for_player(
                batch,
                model_cfg,
                device,
                training=True,
                color_flip_augment=cfg.color_flip_augment,
            )

            with ctx:
                p_logits, v_logits, _ = player(s_sq, s_gf, s_ep, turn)
                p_loss = F.cross_entropy(p_logits.float(), policy_idx)
                v_loss = -(wdl * F.log_softmax(v_logits.float(), dim=-1)).sum(dim=-1).mean()
                loss = cfg.policy_weight * p_loss + cfg.value_weight * v_loss

                # Optional small alignment retention term so E_W and E_B stay unified during end-to-end tuning
                align_val = 0.0
                if (
                    not cfg.freeze_backbone
                    and cfg.retain_align_weight > 0.0
                    and model_cfg.mode in ("dual", "shared_adapter")
                ):
                    zw = base_player.jepa.encode(s_sq, s_gf, s_ep, side="white")
                    zb = base_player.jepa.encode(s_sq, s_gf, s_ep, side="black")
                    align_loss = F.mse_loss(zw.cls.float(), zb.cls.float()) + 0.5 * F.mse_loss(
                        zw.squares.float(), zb.squares.float()
                    )
                    loss = loss + cfg.retain_align_weight * align_loss
                    align_val = float(align_loss.item())

                scaled_loss = loss / float(accum_steps)

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if is_step_boundary:
                if cfg.grad_clip > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(base_player.parameters(), cfg.grad_clip)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            tr_p_sum += float(p_loss.item())
            tr_v_sum += float(v_loss.item())
            tr_a_sum += align_val
            n_batches += 1
            n_samples += int(s_sq.shape[0])

        should_eval = (epoch == 1) or (epoch == cfg.epochs) or (epoch % eval_every == 0)
        if should_eval:
            val_metrics = evaluate_player(base_player, val_loader, device, amp_dtype=amp_torch_dtype)
            if model_cfg.mode in ("dual", "shared_adapter"):
                conv = evaluate_convergence_and_health(
                    base_player.jepa,
                    val_loader,
                    device,
                    max_samples=min(512, cfg.val_max_samples),
                    amp_dtype=amp_torch_dtype,
                )
                cka_wb, cos_wb = conv["cls_cka_wb"], conv["cls_cos_wb"]
            else:
                cka_wb, cos_wb = 1.0, 1.0
        else:
            val_metrics = {}
            cka_wb, cos_wb = None, None

        elapsed = max(time.perf_counter() - t0, 1e-6)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            if device.type == "cuda"
            else 0.0
        )

        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[-1]["lr"]),
            "train_policy_ce": tr_p_sum / max(n_batches, 1),
            "train_value_ce": tr_v_sum / max(n_batches, 1),
            "train_align": tr_a_sum / max(n_batches, 1),
            **val_metrics,
            "cls_cka_wb": cka_wb,
            "cls_cos_wb": cos_wb,
            "epoch_time_sec": round(elapsed, 3),
            "samples_per_sec": round(n_samples / elapsed, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }
        history.append(rec)

        if verbose:
            if should_eval:
                print(
                    f"Epoch {epoch:02d}/{cfg.epochs:02d} ({elapsed:.1f}s, {n_samples / elapsed:.0f} pos/s) | "
                    f"tr_p={rec['train_policy_ce']:.3f} tr_v={rec['train_value_ce']:.3f} | "
                    f"val_p={rec['val_policy_ce']:.3f} val_v={rec['val_value_ce']:.3f} "
                    f"top1={rec['val_top1_acc']:.3f} top5={rec['val_top5_acc']:.3f} "
                    f"v_mae={rec['val_score_mae']:.3f} CKA={cka_wb:.4f}"
                )
            else:
                print(
                    f"Epoch {epoch:02d}/{cfg.epochs:02d} ({elapsed:.1f}s, {n_samples / elapsed:.0f} pos/s) | "
                    f"tr_p={rec['train_policy_ce']:.3f} tr_v={rec['train_value_ce']:.3f}"
                )

        if should_eval and val_metrics["val_total_loss"] < best_val:
            best_val = val_metrics["val_total_loss"]
            save_player_checkpoint(best_path, base_player, model_cfg, cfg, epoch, rec)

        save_player_checkpoint(
            latest_path,
            base_player,
            model_cfg,
            cfg,
            epoch,
            rec,
            optimizer=optimizer,
            scaler=scaler,
            global_step=global_step,
            best_val=best_val,
            history=history,
        )
        _write_json_atomic(
            history_path,
            {
                "model_cfg": model_cfg.to_dict(),
                "finetune_cfg": cfg.to_dict(),
                "params": param_info["params_total"],
                "param_breakdown": param_info,
                "history": history,
            },
        )

    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        base_player.load_state_dict(best_ckpt["state_dict"])

    return {
        "player": base_player,
        "params": param_info,
        "history": history,
        "best_ckpt": str(best_path if best_path.exists() else latest_path),
        "latest_ckpt": str(latest_path),
    }


def distill_dual_to_single(
    teacher: ChessPlayer,
    train_ds: TransitionDataset,
    val_ds: TransitionDataset,
    epochs: int = 8,
    batch_size: int = 128,
    lr: float = 5e-4,
    temperature: float = 1.5,
    save_dir: str | Path = "runs/distilled_single",
    device: str = "auto",
    seed: int = 42,
    amp_dtype: str = "auto",
    verbose: bool = True,
) -> dict:
    """Distill a DualChessJEPA player into a single canonical encoder (~50% encoder params)."""
    seed_everything(seed)
    dev = resolve_device(device)
    configure_cuda_performance(dev)
    amp_torch_dtype = resolve_amp_dtype(amp_dtype, dev)
    use_scaler = amp_torch_dtype == torch.float16
    ctx = make_autocast_context(dev, amp_torch_dtype)

    teacher = teacher.to(dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Student uses identical dimensions in single-encoder objective-coordinate mode
    student_cfg = ModelConfig(
        mode="single",
        preset="custom",
        d_model=teacher.jepa.cfg.d_model,
        n_layers=teacher.jepa.cfg.n_layers,
        n_heads=teacher.jepa.cfg.n_heads,
        mlp_ratio=teacher.jepa.cfg.mlp_ratio,
        dropout=teacher.jepa.cfg.dropout,
        predictor_layers=teacher.jepa.cfg.predictor_layers,
        predictor_dim=teacher.jepa.cfg.predictor_dim,
        use_2d_rel_bias=teacher.jepa.cfg.use_2d_rel_bias,
        canonical_flip_for_single=False,  # Matches dual teacher's objective coordinate space!
    )
    student_jepa = SingleChessJEPA(student_cfg)
    student = ChessPlayer(student_jepa).to(dev)
    # Warm-start heads from teacher (representation spaces match!)
    student.policy_head.load_state_dict(teacher.policy_head.state_dict())
    student.value_head.load_state_dict(teacher.value_head.state_dict())

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    train_loader = FastBatchLoader(train_ds, batch_size=batch_size, shuffle=True, seed=seed, device=dev)
    val_loader = FastBatchLoader(val_ds, batch_size=batch_size, shuffle=False, seed=seed, device=dev)

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ft_meta = FinetuneConfig(epochs=epochs, batch_size=batch_size, lr=lr, distill_single=True, save_dir=str(out_dir))

    best_loss = float("inf")
    history: list[dict] = []

    if verbose:
        print(
            f"[Distill Dual->Single] teacher_params={count_parameters(teacher)} -> "
            f"student_params={count_parameters(student)}"
        )

    for epoch in range(1, epochs + 1):
        student.train()
        train_loader.set_epoch(epoch - 1)
        loss_sum, n_b = 0.0, 0
        for batch in train_loader:
            s_sq = batch["s_squares"]
            s_gf = batch["s_global"]
            s_ep = batch["s_ep"]
            turn = batch["turn"]
            policy_idx = batch["policy_idx"]
            wdl = batch["wdl_target"]

            with torch.no_grad(), ctx:
                t_zw = teacher.jepa.encode(s_sq, s_gf, s_ep, side="white")
                t_zb = teacher.jepa.encode(s_sq, s_gf, s_ep, side="black")
                t_p, t_v, _ = teacher(s_sq, s_gf, s_ep, turn)

            with ctx:
                s_p, s_v, s_enc = student(s_sq, s_gf, s_ep, turn)

                # Match average converged latent of E_W and E_B + KL on policy/value + ground-truth loss
                avg_cls = 0.5 * (t_zw.cls.float() + t_zb.cls.float())
                avg_sq = 0.5 * (t_zw.squares.float() + t_zb.squares.float())
                latent_loss = F.mse_loss(s_enc.cls.float(), avg_cls) + 0.5 * F.mse_loss(
                    s_enc.squares.float(), avg_sq
                )

                p_kl = F.kl_div(
                    F.log_softmax(s_p.float() / temperature, dim=-1),
                    F.softmax(t_p.float() / temperature, dim=-1),
                    reduction="batchmean",
                ) * (temperature**2)
                v_kl = F.kl_div(
                    F.log_softmax(s_v.float() / temperature, dim=-1),
                    F.softmax(t_v.float() / temperature, dim=-1),
                    reduction="batchmean",
                ) * (temperature**2)
                gt_loss = 0.5 * (
                    F.cross_entropy(s_p.float(), policy_idx)
                    - (wdl * F.log_softmax(s_v.float(), dim=-1)).sum(dim=-1).mean()
                )
                loss = latent_loss + p_kl + v_kl + gt_loss

            opt.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()

            loss_sum += float(loss.item())
            n_b += 1

        val_m = evaluate_player(student, val_loader, dev, amp_dtype=amp_torch_dtype)
        rec = {"epoch": epoch, "distill_loss": loss_sum / max(n_b, 1), **val_m}
        history.append(rec)
        if verbose:
            print(
                f"Distill {epoch:02d}/{epochs:02d} | loss={rec['distill_loss']:.3f} | "
                f"val_top1={rec['val_top1_acc']:.3f} val_top5={rec['val_top5_acc']:.3f} "
                f"val_v_mae={rec['val_score_mae']:.3f}"
            )
        save_player_checkpoint(out_dir / "latest_player.pt", student, student_cfg, ft_meta, epoch, rec)
        if val_m["val_total_loss"] < best_loss:
            best_loss = val_m["val_total_loss"]
            save_player_checkpoint(out_dir / "best_player.pt", student, student_cfg, ft_meta, epoch, rec)

    return {
        "student": student,
        "student_params": count_parameters(student),
        "teacher_params": count_parameters(teacher),
        "history": history,
        "best_ckpt": str(out_dir / "best_player.pt"),
    }
