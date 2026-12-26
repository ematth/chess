"""Phase 3: Policy + WDL value fine-tuning, supervised baseline, and Dual->Single distillation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from chess_jepa.config import FinetuneConfig, ModelConfig
from chess_jepa.data import TransitionDataset
from chess_jepa.encoding import POLICY_FLIP_PERM, flip_encoded_torch
from chess_jepa.metrics import evaluate_convergence_and_health
from chess_jepa.models import (
    ChessJEPABase,
    ChessPlayer,
    SingleChessJEPA,
    build_jepa_model,
    count_parameters,
)
from chess_jepa.train_jepa import resolve_device, seed_everything


def _prepare_batch_for_player(
    batch: dict[str, torch.Tensor],
    model_cfg: ModelConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare tensors for ChessPlayer; applies canonical board/policy/WDL flip for single-mode."""
    s_sq = batch["s_squares"].to(device)
    s_gf = batch["s_global"].to(device)
    s_ep = batch["s_ep"].to(device)
    turn = batch["turn"].to(device)
    policy_idx = batch["policy_idx"].to(device)
    wdl = batch["wdl_target"].to(device)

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
            perm = torch.as_tensor(POLICY_FLIP_PERM, dtype=torch.long, device=device)
            policy_idx[b_mask] = perm[policy_idx[b_mask]]
            # Swap [BlackWin, Draw, WhiteWin] -> [WhiteWin, Draw, BlackWin]
            wdl[b_mask] = wdl[b_mask][:, [2, 1, 0]]

    return s_sq, s_gf, s_ep, turn, policy_idx, wdl


def save_player_checkpoint(
    path: str | Path,
    player: ChessPlayer,
    model_cfg: ModelConfig,
    ft_cfg: FinetuneConfig,
    epoch: int,
    metrics: dict[str, float],
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "chess_player",
            "epoch": epoch,
            "model_cfg": model_cfg.to_dict(),
            "finetune_cfg": ft_cfg.to_dict(),
            "state_dict": player.state_dict(),
            "metrics": metrics,
        },
        out,
    )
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
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    was_training = player.training
    player.eval()

    policy_ce_sum = 0.0
    value_ce_sum = 0.0
    score_mae_sum = 0.0
    top1_correct = 0
    top5_correct = 0
    n_total = 0

    for batch in loader:
        s_sq, s_gf, s_ep, turn, policy_idx, wdl = _prepare_batch_for_player(batch, player.jepa.cfg, device)
        bsz = s_sq.shape[0]
        p_logits, v_logits, _ = player(s_sq, s_gf, s_ep, turn)

        p_loss = F.cross_entropy(p_logits, policy_idx, reduction="sum")
        v_loss = -(wdl * F.log_softmax(v_logits, dim=-1)).sum()

        probs_v = F.softmax(v_logits, dim=-1)
        pred_score = probs_v[:, 2] - probs_v[:, 0]
        true_score = wdl[:, 2] - wdl[:, 0]

        top5 = p_logits.topk(5, dim=-1).indices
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

    player = ChessPlayer(jepa_model).to(device)

    if cfg.freeze_backbone:
        for p in player.jepa.parameters():
            p.requires_grad = False
        param_groups = [
            {
                "params": list(player.policy_head.parameters()) + list(player.value_head.parameters()),
                "lr": cfg.lr,
            }
        ]
    else:
        for p in player.jepa.parameters():
            p.requires_grad = True
        # Keep EMA target copies frozen if present
        for name, p in player.jepa.named_parameters():
            if "target_encoder" in name:
                p.requires_grad = False
        backbone_params = [p for p in player.jepa.parameters() if p.requires_grad]
        head_params = list(player.policy_head.parameters()) + list(player.value_head.parameters())
        param_groups = [
            {"params": backbone_params, "lr": cfg.lr * cfg.backbone_lr_scale},
            {"params": head_params, "lr": cfg.lr},
        ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, len(train_loader) * cfg.epochs), eta_min=cfg.lr * 0.05
    )

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_val = float("inf")

    if verbose:
        print(
            f"[Fine-tune] mode={player.jepa.cfg.mode} freeze={cfg.freeze_backbone} "
            f"total_params={count_parameters(player)} trainable={count_parameters(player, trainable_only=True)}"
        )

    for epoch in range(1, cfg.epochs + 1):
        player.train()
        if cfg.freeze_backbone:
            player.jepa.eval()

        tr_p_sum, tr_v_sum, tr_a_sum, n_batches = 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            s_sq, s_gf, s_ep, turn, policy_idx, wdl = _prepare_batch_for_player(batch, player.jepa.cfg, device)
            optimizer.zero_grad(set_to_none=True)

            p_logits, v_logits, _ = player(s_sq, s_gf, s_ep, turn)
            p_loss = F.cross_entropy(p_logits, policy_idx)
            v_loss = -(wdl * F.log_softmax(v_logits, dim=-1)).sum(dim=-1).mean()
            loss = cfg.policy_weight * p_loss + cfg.value_weight * v_loss

            # Optional small alignment retention term so E_W and E_B stay unified during end-to-end tuning
            align_val = 0.0
            if (
                not cfg.freeze_backbone
                and cfg.retain_align_weight > 0.0
                and player.jepa.cfg.mode in ("dual", "shared_adapter")
            ):
                zw = player.jepa.encode(s_sq, s_gf, s_ep, side="white")
                zb = player.jepa.encode(s_sq, s_gf, s_ep, side="black")
                align_loss = F.mse_loss(zw.cls, zb.cls) + 0.5 * F.mse_loss(zw.squares, zb.squares)
                loss = loss + cfg.retain_align_weight * align_loss
                align_val = float(align_loss.item())

            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(player.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            tr_p_sum += float(p_loss.item())
            tr_v_sum += float(v_loss.item())
            tr_a_sum += align_val
            n_batches += 1

        val_metrics = evaluate_player(player, val_loader, device)
        conv = evaluate_convergence_and_health(player.jepa, val_loader, device, max_samples=512)

        rec = {
            "epoch": epoch,
            "train_policy_ce": tr_p_sum / max(n_batches, 1),
            "train_value_ce": tr_v_sum / max(n_batches, 1),
            "train_align": tr_a_sum / max(n_batches, 1),
            **val_metrics,
            "cls_cka_wb": conv["cls_cka_wb"],
            "cls_cos_wb": conv["cls_cos_wb"],
        }
        history.append(rec)

        if verbose:
            print(
                f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"tr_p={rec['train_policy_ce']:.3f} tr_v={rec['train_value_ce']:.3f} | "
                f"val_top1={rec['val_top1_acc']:.3f} val_top5={rec['val_top5_acc']:.3f} "
                f"val_v_mae={rec['val_score_mae']:.3f} CKA={rec['cls_cka_wb']:.4f}"
            )

        save_player_checkpoint(save_dir / "latest_player.pt", player, player.jepa.cfg, cfg, epoch, rec)
        if val_metrics["val_total_loss"] < best_val:
            best_val = val_metrics["val_total_loss"]
            save_player_checkpoint(save_dir / "best_player.pt", player, player.jepa.cfg, cfg, epoch, rec)

    with open(save_dir / "finetune_history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_cfg": player.jepa.cfg.to_dict(),
                "params": count_parameters(player),
                "history": history,
            },
            f,
            indent=2,
        )

    return {
        "player": player,
        "history": history,
        "best_ckpt": str(save_dir / "best_player.pt"),
        "latest_ckpt": str(save_dir / "latest_player.pt"),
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
    verbose: bool = True,
) -> dict:
    """Distill a DualChessJEPA player into a single canonical encoder (~50% encoder params)."""
    seed_everything(seed)
    dev = resolve_device(device)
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
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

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
        loss_sum, n_b = 0.0, 0
        for batch in train_loader:
            s_sq = batch["s_squares"].to(dev)
            s_gf = batch["s_global"].to(dev)
            s_ep = batch["s_ep"].to(dev)
            turn = batch["turn"].to(dev)
            policy_idx = batch["policy_idx"].to(dev)
            wdl = batch["wdl_target"].to(dev)

            with torch.no_grad():
                t_zw = teacher.jepa.encode(s_sq, s_gf, s_ep, side="white")
                t_zb = teacher.jepa.encode(s_sq, s_gf, s_ep, side="black")
                t_p, t_v, _ = teacher(s_sq, s_gf, s_ep, turn)

            s_p, s_v, s_enc = student(s_sq, s_gf, s_ep, turn)

            # Match average converged latent of E_W and E_B + KL on policy/value + ground-truth loss
            avg_cls = 0.5 * (t_zw.cls + t_zb.cls)
            avg_sq = 0.5 * (t_zw.squares + t_zb.squares)
            latent_loss = F.mse_loss(s_enc.cls, avg_cls) + 0.5 * F.mse_loss(s_enc.squares, avg_sq)

            p_kl = F.kl_div(
                F.log_softmax(s_p / temperature, dim=-1),
                F.softmax(t_p / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature**2)
            v_kl = F.kl_div(
                F.log_softmax(s_v / temperature, dim=-1),
                F.softmax(t_v / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature**2)
            gt_loss = 0.5 * (
                F.cross_entropy(s_p, policy_idx)
                - (wdl * F.log_softmax(s_v, dim=-1)).sum(dim=-1).mean()
            )

            loss = latent_loss + p_kl + v_kl + gt_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

            loss_sum += float(loss.item())
            n_b += 1

        val_m = evaluate_player(student, val_loader, dev)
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
