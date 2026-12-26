"""Self-supervised JEPA losses: cross-side dynamics, alignment, masked-square, VICReg, and SIGReg."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from chess_jepa.config import PretrainConfig
from chess_jepa.encoding import (
    MASK_TOKEN,
    flip_encoded_torch,
    flip_move_factored_torch,
)
from chess_jepa.models import ChessJEPABase, EncoderOutput


def vicreg_regularization(
    z: torch.Tensor,
    var_weight: float = 5.0,
    cov_weight: float = 1.0,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VICReg variance + covariance anti-collapse regularization on [N, D] representations."""
    z = z.float()
    n, d = z.shape
    if n < 2:
        zero = z.new_tensor(0.0)
        return zero, zero, zero

    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(gamma - std).mean()

    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / float(n - 1)
    # Zero out diagonal entries
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(d)

    total = var_weight * var_loss + cov_weight * cov_loss
    return total, var_loss, cov_loss


def sigreg_regularization(
    z: torch.Tensor,
    num_slices: int = 64,
    num_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """LeJEPA SIGReg: sliced Epps-Pulley test pushing latent distribution toward N(0, I)."""
    z = z.float()
    n, d = z.shape
    if n < 2:
        return z.new_tensor(0.0)

    # Sample random unit directions U in R^{D x M}
    u = torch.randn((d, num_slices), device=z.device, dtype=z.dtype)
    u = F.normalize(u, dim=0)

    # 1D projections: [N, M]
    proj = z @ u

    # Quadrature grid over [0, t_max] (symmetric CF uses even cosine & odd sine)
    t = torch.linspace(0.0, t_max, num_knots, device=z.device, dtype=z.dtype)  # [K]
    # Trapezoidal integration weights
    dt = t_max / float(num_knots - 1)
    quad_w = torch.full((num_knots,), dt, device=z.device, dtype=z.dtype)
    quad_w[0] *= 0.5
    quad_w[-1] *= 0.5

    # Gaussian test weight exp(-t^2 / 2) and standard normal CF exp(-t^2 / 2)
    phi_target = torch.exp(-0.5 * t.pow(2))  # [K]
    test_weight = phi_target * quad_w  # [K]

    # angles: [N, M, K]
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    emp_cos = torch.cos(angles).mean(dim=0)  # [M, K]
    emp_sin = torch.sin(angles).mean(dim=0)  # [M, K]

    err_sq = (emp_cos - phi_target.unsqueeze(0)).pow(2) + emp_sin.pow(2)  # [M, K]
    # Multiply by 2 for symmetric [-t_max, t_max] integral, scale by N (or keep batch-invariant mean)
    ep_stat = 2.0 * (err_sq * test_weight.unsqueeze(0)).sum(dim=-1).mean()
    return ep_stat


def compute_anti_collapse_loss(
    enc: EncoderOutput,
    cfg: PretrainConfig,
    num_sample_squares: int = 8,
) -> dict[str, torch.Tensor]:
    """Apply VICReg and/or SIGReg to both [CLS] and sampled spatial square tokens."""
    bsz, n_sq, d = enc.squares.shape
    # Sample a subset of square tokens per position for fast spatial rank preservation
    k = min(num_sample_squares, n_sq)
    sq_idx = torch.randint(0, n_sq, (bsz, k), device=enc.squares.device)
    sampled_sq = enc.squares.gather(1, sq_idx.unsqueeze(-1).expand(-1, -1, d)).reshape(-1, d)

    total = enc.cls.new_tensor(0.0)
    var_val = enc.cls.new_tensor(0.0)
    cov_val = enc.cls.new_tensor(0.0)
    sig_val = enc.cls.new_tensor(0.0)

    if cfg.reg_type in ("vicreg", "both"):
        v_cls, var_c, cov_c = vicreg_regularization(
            enc.cls,
            var_weight=cfg.vicreg_var_weight,
            cov_weight=cfg.vicreg_cov_weight,
            gamma=cfg.vicreg_gamma,
        )
        v_sq, var_s, cov_s = vicreg_regularization(
            sampled_sq,
            var_weight=cfg.vicreg_var_weight,
            cov_weight=cfg.vicreg_cov_weight,
            gamma=cfg.vicreg_gamma,
        )
        total = total + 0.5 * (v_cls + v_sq)
        var_val = 0.5 * (var_c + var_s)
        cov_val = 0.5 * (cov_c + cov_s)

    if cfg.reg_type in ("sigreg", "both"):
        s_cls = sigreg_regularization(enc.cls, num_slices=cfg.sigreg_num_slices)
        s_sq = sigreg_regularization(sampled_sq, num_slices=cfg.sigreg_num_slices)
        sig_val = 0.5 * (s_cls + s_sq)
        total = total + cfg.sigreg_weight * sig_val

    return {
        "reg_total": total,
        "reg_var": var_val,
        "reg_cov": cov_val,
        "reg_sig": sig_val,
    }


def _latent_mse(
    pred: EncoderOutput,
    target: EncoderOutput,
    token_weight: float,
) -> torch.Tensor:
    cls_loss = F.mse_loss(pred.cls.float(), target.cls.float())
    sq_loss = F.mse_loss(pred.squares.float(), target.squares.float())
    return cls_loss + token_weight * sq_loss


def _apply_random_square_mask(
    squares: torch.Tensor, mask_ratio: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask a fixed fraction of the 64 squares per board with MASK_TOKEN."""
    bsz, n_sq = squares.shape
    num_mask = max(1, int(round(n_sq * mask_ratio)))
    noise = torch.rand((bsz, n_sq), device=squares.device)
    order = noise.argsort(dim=1)
    mask = torch.zeros((bsz, n_sq), dtype=torch.bool, device=squares.device)
    mask.scatter_(1, order[:, :num_mask], True)
    masked_sq = squares.masked_fill(mask, MASK_TOKEN)
    return masked_sq, mask


def compute_jepa_pretrain_loss(
    model: ChessJEPABase,
    batch: dict[str, torch.Tensor],
    cfg: PretrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute full Phase-2 JEPA pretraining objective across Dual, Shared+Adapter, and Single modes."""
    s_sq = batch["s_squares"]
    s_gf = batch["s_global"]
    s_ep = batch["s_ep"]
    n_sq = batch["next_squares"]
    n_gf = batch["next_global"]
    n_ep = batch["next_ep"]
    m_from = batch["move_from"]
    m_to = batch["move_to"]
    m_promo = batch["move_promo"]
    turn = batch["turn"]

    bsz = s_sq.shape[0]
    device = s_sq.device

    # Optional exact chess color-flip augmentation (doubles transitions & balances White/Black moves)
    if cfg.color_flip_augment and model.training:
        flip_mask = torch.rand(bsz, device=device) < 0.5
        if flip_mask.any():
            fs_sq, fs_gf, fs_ep = flip_encoded_torch(s_sq[flip_mask], s_gf[flip_mask], s_ep[flip_mask])
            fn_sq, fn_gf, fn_ep = flip_encoded_torch(n_sq[flip_mask], n_gf[flip_mask], n_ep[flip_mask])
            fm_from, fm_to, fm_promo = flip_move_factored_torch(
                m_from[flip_mask], m_to[flip_mask], m_promo[flip_mask]
            )
            s_sq = s_sq.clone()
            s_gf = s_gf.clone()
            s_ep = s_ep.clone()
            n_sq = n_sq.clone()
            n_gf = n_gf.clone()
            n_ep = n_ep.clone()
            m_from = m_from.clone()
            m_to = m_to.clone()
            m_promo = m_promo.clone()
            turn = turn.clone()

            s_sq[flip_mask], s_gf[flip_mask], s_ep[flip_mask] = fs_sq, fs_gf, fs_ep
            n_sq[flip_mask], n_gf[flip_mask], n_ep[flip_mask] = fn_sq, fn_gf, fn_ep
            m_from[flip_mask], m_to[flip_mask], m_promo[flip_mask] = fm_from, fm_to, fm_promo
            turn[flip_mask] = 1 - turn[flip_mask]

    # Single-encoder canonical baseline mode
    if model.cfg.mode == "single":
        if model.cfg.canonical_flip_for_single:
            b_mask = turn == 0
            if b_mask.any():
                s_sq, s_gf, s_ep = s_sq.clone(), s_gf.clone(), s_ep.clone()
                n_sq, n_gf, n_ep = n_sq.clone(), n_gf.clone(), n_ep.clone()
                m_from, m_to, m_promo = m_from.clone(), m_to.clone(), m_promo.clone()
                s_sq[b_mask], s_gf[b_mask], s_ep[b_mask] = flip_encoded_torch(
                    s_sq[b_mask], s_gf[b_mask], s_ep[b_mask]
                )
                n_sq[b_mask], n_gf[b_mask], n_ep[b_mask] = flip_encoded_torch(
                    n_sq[b_mask], n_gf[b_mask], n_ep[b_mask]
                )
                m_from[b_mask], m_to[b_mask], m_promo[b_mask] = flip_move_factored_torch(
                    m_from[b_mask], m_to[b_mask], m_promo[b_mask]
                )

        z = model.encode(s_sq, s_gf, s_ep, side="white")
        with torch.no_grad():
            z_next_tgt = model.encode(n_sq, n_gf, n_ep, side="white", use_target=True).detach()

        pred_next = model.predict(z, side="white", move_from=m_from, move_to=m_to, move_promo=m_promo)
        loss_dyn = _latent_mse(pred_next, z_next_tgt, cfg.token_loss_weight)

        loss_mask = s_gf.new_tensor(0.0, dtype=torch.float32)
        if cfg.loss_mask_weight > 0.0:
            masked_sq, mask = _apply_random_square_mask(s_sq, cfg.mask_ratio)
            z_masked = model.encode(masked_sq, s_gf, s_ep, side="white")
            pred_masked = model.predict(z_masked, side="white")
            loss_mask = F.mse_loss(pred_masked.squares[mask].float(), z.squares.detach()[mask].float())

        reg = compute_anti_collapse_loss(z, cfg)
        total = (
            cfg.loss_dyn_weight * loss_dyn
            + cfg.loss_mask_weight * loss_mask
            + reg["reg_total"]
        )
        metrics = {
            "loss_total": float(total.item()),
            "loss_dyn": float(loss_dyn.item()),
            "loss_align": 0.0,
            "loss_mask": float(loss_mask.item()),
            "loss_reg": float(reg["reg_total"].item()),
            "reg_var": float(reg["reg_var"].item()),
            "reg_cov": float(reg["reg_cov"].item()),
            "reg_sig": float(reg["reg_sig"].item()),
        }
        return total, metrics

    # Dual-Side Convergent JEPA ("dual" and "shared_adapter"):
    # Encode all boards with BOTH White's encoder and Black's encoder once.
    z_w = model.encode(s_sq, s_gf, s_ep, side="white")
    z_b = model.encode(s_sq, s_gf, s_ep, side="black")

    w_mask = turn == 1
    b_mask = ~w_mask

    # 1. Cross-side action-conditioned transition JEPA:
    # White predicts Black's latent of s_{t+1}; Black predicts White's latent of s_{t+1}.
    dyn_terms: list[torch.Tensor] = []
    if w_mask.any():
        with torch.no_grad():
            tgt_b_next = model.encode(
                n_sq[w_mask], n_gf[w_mask], n_ep[w_mask], side="black", use_target=True
            ).detach()
        pred_b_next = model.predict(
            z_w.index(w_mask),
            side="white",
            move_from=m_from[w_mask],
            move_to=m_to[w_mask],
            move_promo=m_promo[w_mask],
        )
        dyn_terms.append(_latent_mse(pred_b_next, tgt_b_next, cfg.token_loss_weight))

    if b_mask.any():
        with torch.no_grad():
            tgt_w_next = model.encode(
                n_sq[b_mask], n_gf[b_mask], n_ep[b_mask], side="white", use_target=True
            ).detach()
        pred_w_next = model.predict(
            z_b.index(b_mask),
            side="black",
            move_from=m_from[b_mask],
            move_to=m_to[b_mask],
            move_promo=m_promo[b_mask],
        )
        dyn_terms.append(_latent_mse(pred_w_next, tgt_w_next, cfg.token_loss_weight))

    loss_dyn = sum(dyn_terms) / float(len(dyn_terms)) if dyn_terms else s_gf.new_tensor(0.0)

    # 2. Same-board representation convergence between E_W(s) and E_B(s)
    if cfg.loss_align_weight > 0.0:
        if cfg.align_use_stop_grad:
            loss_align = 0.5 * (
                _latent_mse(z_w, z_b.detach(), cfg.token_loss_weight)
                + _latent_mse(z_b, z_w.detach(), cfg.token_loss_weight)
            )
        else:
            loss_align = _latent_mse(z_w, z_b, cfg.token_loss_weight)
    else:
        loss_align = s_gf.new_tensor(0.0)

    # 3. Cross-side masked-square JEPA:
    # White encodes masked(s) -> predicts Black's unmasked square embeddings (and vice versa).
    mask_terms: list[torch.Tensor] = []
    if cfg.loss_mask_weight > 0.0:
        masked_sq, sq_mask = _apply_random_square_mask(s_sq, cfg.mask_ratio)
        if w_mask.any():
            z_wm = model.encode(masked_sq[w_mask], s_gf[w_mask], s_ep[w_mask], side="white")
            p_wm = model.predict(z_wm, side="white")
            m_w = sq_mask[w_mask]
            mask_terms.append(F.mse_loss(p_wm.squares[m_w].float(), z_b.squares.detach()[w_mask][m_w].float()))
        if b_mask.any():
            z_bm = model.encode(masked_sq[b_mask], s_gf[b_mask], s_ep[b_mask], side="black")
            p_bm = model.predict(z_bm, side="black")
            m_b = sq_mask[b_mask]
            mask_terms.append(F.mse_loss(p_bm.squares[m_b].float(), z_w.squares.detach()[b_mask][m_b].float()))

    loss_mask = sum(mask_terms) / float(len(mask_terms)) if mask_terms else s_gf.new_tensor(0.0)

    # 4. Anti-collapse regularization on both encoders
    reg_w = compute_anti_collapse_loss(z_w, cfg)
    reg_b = compute_anti_collapse_loss(z_b, cfg)
    loss_reg = 0.5 * (reg_w["reg_total"] + reg_b["reg_total"])

    total = (
        cfg.loss_dyn_weight * loss_dyn
        + cfg.loss_align_weight * loss_align
        + cfg.loss_mask_weight * loss_mask
        + loss_reg
    )

    metrics = {
        "loss_total": float(total.item()),
        "loss_dyn": float(loss_dyn.item()),
        "loss_align": float(loss_align.item()),
        "loss_mask": float(loss_mask.item()),
        "loss_reg": float(loss_reg.item()),
        "reg_var": float(0.5 * (reg_w["reg_var"].item() + reg_b["reg_var"].item())),
        "reg_cov": float(0.5 * (reg_w["reg_cov"].item() + reg_b["reg_cov"].item())),
        "reg_sig": float(0.5 * (reg_w["reg_sig"].item() + reg_b["reg_sig"].item())),
    }
    return total, metrics
