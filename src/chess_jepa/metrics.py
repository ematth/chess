"""Representation health and dual-side convergence diagnostics (CKA, cosine sim, effective rank)."""

from __future__ import annotations

import contextlib
import math
from typing import Iterable

import torch
import torch.nn.functional as F

from chess_jepa.encoding import flip_encoded_torch, flip_move_factored_torch
from chess_jepa.models import ChessJEPABase


def effective_rank(z: torch.Tensor, eps: float = 1e-12) -> float:
    """Spectral-entropy effective rank of centered representation matrix Z [N, D]."""
    z = z.detach().float()
    if z.shape[0] < 2:
        return 1.0
    z_c = z - z.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(z_c)
    s_sum = float(sv.sum().item())
    if s_sum <= eps:
        return 1.0
    p = (sv / s_sum).clamp(min=eps)
    entropy = -float((p * torch.log(p)).sum().item())
    return float(math.exp(entropy))


def latent_std_stats(z: torch.Tensor) -> tuple[float, float]:
    """Return (mean_std, min_std) across feature dimensions of Z [N, D]."""
    z = z.detach().float()
    if z.shape[0] < 2:
        return 0.0, 0.0
    std = z.std(dim=0, unbiased=False)
    return float(std.mean().item()), float(std.min().item())


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    """Linear Centered Kernel Alignment between X [N, D] and Y [N, D] in [0, 1]."""
    x = x.detach().float()
    y = y.detach().float()
    if x.shape[0] < 2:
        return 1.0
    x_c = x - x.mean(dim=0, keepdim=True)
    y_c = y - y.mean(dim=0, keepdim=True)

    cross = y_c.T @ x_c
    xx = x_c.T @ x_c
    yy = y_c.T @ y_c

    num = float(cross.pow(2).sum().item())
    denom = math.sqrt(float(xx.pow(2).sum().item()) * float(yy.pow(2).sum().item()) + eps)
    return float(num / denom)


def mean_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean row-wise cosine similarity between matched embeddings X and Y."""
    x = x.detach().float()
    y = y.detach().float()
    return float(F.cosine_similarity(x, y, dim=-1).mean().item())


@torch.no_grad()
def evaluate_convergence_and_health(
    model: ChessJEPABase,
    loader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    max_samples: int = 2048,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Compute convergence (CKA, cosine sim, L2 gap) and health (effective rank, std) on val data."""
    was_training = model.training
    model.eval()

    cls_w_list: list[torch.Tensor] = []
    cls_b_list: list[torch.Tensor] = []
    sq_cos_sum = 0.0
    dyn_mse_sum = 0.0
    dyn_cos_sum = 0.0
    n_seen = 0

    ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )

    for batch in loader:
        s_sq = batch["s_squares"].to(device, non_blocking=True)
        s_gf = batch["s_global"].to(device, non_blocking=True)
        s_ep = batch["s_ep"].to(device, non_blocking=True)
        n_sq = batch["next_squares"].to(device, non_blocking=True)
        n_gf = batch["next_global"].to(device, non_blocking=True)
        n_ep = batch["next_ep"].to(device, non_blocking=True)
        m_from = batch["move_from"].to(device, non_blocking=True)
        m_to = batch["move_to"].to(device, non_blocking=True)
        m_promo = batch["move_promo"].to(device, non_blocking=True)
        turn = batch["turn"].to(device, non_blocking=True)

        bsz = s_sq.shape[0]
        with ctx:
            z_w = model.encode(s_sq, s_gf, s_ep, side="white")
            z_b = model.encode(s_sq, s_gf, s_ep, side="black")

        cls_w_list.append(z_w.cls.float().cpu())
        cls_b_list.append(z_b.cls.float().cpu())

        sq_cos = F.cosine_similarity(z_w.squares.float(), z_b.squares.float(), dim=-1).mean().item()
        sq_cos_sum += sq_cos * bsz

        # Transition prediction accuracy (cross-side for dual/adapter, canonical/self for single)
        if model.cfg.mode == "single" and model.cfg.canonical_flip_for_single:
            b_mask = turn == 0
            s_sq_d, s_gf_d, s_ep_d = s_sq.clone(), s_gf.clone(), s_ep.clone()
            n_sq_d, n_gf_d, n_ep_d = n_sq.clone(), n_gf.clone(), n_ep.clone()
            m_f_d, m_t_d, m_p_d = m_from.clone(), m_to.clone(), m_promo.clone()
            if b_mask.any():
                s_sq_d[b_mask], s_gf_d[b_mask], s_ep_d[b_mask] = flip_encoded_torch(
                    s_sq_d[b_mask], s_gf_d[b_mask], s_ep_d[b_mask]
                )
                n_sq_d[b_mask], n_gf_d[b_mask], n_ep_d[b_mask] = flip_encoded_torch(
                    n_sq_d[b_mask], n_gf_d[b_mask], n_ep_d[b_mask]
                )
                m_f_d[b_mask], m_t_d[b_mask], m_p_d[b_mask] = flip_move_factored_torch(
                    m_f_d[b_mask], m_t_d[b_mask], m_p_d[b_mask]
                )
            with ctx:
                z_src = model.encode(s_sq_d, s_gf_d, s_ep_d, side="white")
                tgt = model.encode(n_sq_d, n_gf_d, n_ep_d, side="white")
                pred = model.predict(z_src, side="white", move_from=m_f_d, move_to=m_t_d, move_promo=m_p_d)
            dyn_mse_sum += float(F.mse_loss(pred.cls.float(), tgt.cls.float()).item()) * bsz
            dyn_cos_sum += float(F.cosine_similarity(pred.cls.float(), tgt.cls.float(), dim=-1).mean().item()) * bsz
        else:
            w_mask = turn == 1
            b_mask = ~w_mask
            batch_dyn_mse = 0.0
            batch_dyn_cos = 0.0
            parts = 0
            if w_mask.any():
                with ctx:
                    tgt = model.encode(n_sq[w_mask], n_gf[w_mask], n_ep[w_mask], side="black")
                    pred = model.predict(
                        z_w.index(w_mask),
                        side="white",
                        move_from=m_from[w_mask],
                        move_to=m_to[w_mask],
                        move_promo=m_promo[w_mask],
                    )
                batch_dyn_mse += float(F.mse_loss(pred.cls.float(), tgt.cls.float()).item())
                batch_dyn_cos += float(F.cosine_similarity(pred.cls.float(), tgt.cls.float(), dim=-1).mean().item())
                parts += 1
            if b_mask.any():
                with ctx:
                    tgt = model.encode(n_sq[b_mask], n_gf[b_mask], n_ep[b_mask], side="white")
                    pred = model.predict(
                        z_b.index(b_mask),
                        side="black",
                        move_from=m_from[b_mask],
                        move_to=m_to[b_mask],
                        move_promo=m_promo[b_mask],
                    )
                batch_dyn_mse += float(F.mse_loss(pred.cls.float(), tgt.cls.float()).item())
                batch_dyn_cos += float(F.cosine_similarity(pred.cls.float(), tgt.cls.float(), dim=-1).mean().item())
                parts += 1

            if parts > 0:
                dyn_mse_sum += (batch_dyn_mse / parts) * bsz
                dyn_cos_sum += (batch_dyn_cos / parts) * bsz

        n_seen += bsz
        if n_seen >= max_samples:
            break

    if was_training:
        model.train()

    cls_w = torch.cat(cls_w_list, dim=0)
    cls_b = torch.cat(cls_b_list, dim=0)

    std_w_mean, std_w_min = latent_std_stats(cls_w)
    std_b_mean, std_b_min = latent_std_stats(cls_b)

    return {
        "cls_cka_wb": linear_cka(cls_w, cls_b),
        "cls_cos_wb": mean_cosine_similarity(cls_w, cls_b),
        "cls_l2_wb": float((cls_w - cls_b).pow(2).mean().sqrt().item()),
        "sq_cos_wb": sq_cos_sum / max(n_seen, 1),
        "eff_rank_w": effective_rank(cls_w),
        "eff_rank_b": effective_rank(cls_b),
        "std_w_mean": std_w_mean,
        "std_w_min": std_w_min,
        "std_b_mean": std_b_mean,
        "std_b_min": std_b_min,
        "val_dyn_cls_mse": dyn_mse_sum / max(n_seen, 1),
        "val_dyn_cls_cos": dyn_cos_sum / max(n_seen, 1),
    }
