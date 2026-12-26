"""Frozen linear probes (same-side and cross-side W->B transfer) for JEPA representations."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_jepa.data import FastBatchLoader, TransitionDataset
from chess_jepa.models import ChessJEPABase
from chess_jepa.train_jepa import make_autocast_context, resolve_amp_dtype, resolve_device


@torch.no_grad()
def _extract_features(
    model: ChessJEPABase,
    dataset: TransitionDataset,
    device: torch.device,
    batch_size: int = 256,
    max_samples: int = 4096,
) -> dict[str, torch.Tensor]:
    model.eval()
    loader = FastBatchLoader(dataset, batch_size=batch_size, shuffle=False, device=device)
    amp_dtype = resolve_amp_dtype("auto", device)
    ctx = make_autocast_context(device, amp_dtype)

    cls_w, cls_b = [], []
    sq_w, sq_b = [], []
    squares_lbl, material, in_check, wdl = [], [], [], []
    n_seen = 0

    for batch in loader:
        s_sq = batch["s_squares"]
        s_gf = batch["s_global"]
        s_ep = batch["s_ep"]

        with ctx:
            zw = model.encode(s_sq, s_gf, s_ep, side="white")
            zb = model.encode(s_sq, s_gf, s_ep, side="black")

        cls_w.append(zw.cls.float().cpu())
        cls_b.append(zb.cls.float().cpu())
        sq_w.append(zw.squares.float().cpu())
        sq_b.append(zb.squares.float().cpu())

        squares_lbl.append(s_sq.cpu())
        material.append(batch["material"].cpu())
        in_check.append(batch["in_check"].cpu())
        wdl.append(batch["wdl_target"].cpu())

        n_seen += int(s_sq.shape[0])
        if n_seen >= max_samples:
            break

    return {
        "cls_w": torch.cat(cls_w, dim=0)[:max_samples],
        "cls_b": torch.cat(cls_b, dim=0)[:max_samples],
        "sq_w": torch.cat(sq_w, dim=0)[:max_samples],
        "sq_b": torch.cat(sq_b, dim=0)[:max_samples],
        "squares_lbl": torch.cat(squares_lbl, dim=0)[:max_samples],
        "material": torch.cat(material, dim=0)[:max_samples],
        "in_check": torch.cat(in_check, dim=0)[:max_samples],
        "wdl": torch.cat(wdl, dim=0)[:max_samples],
    }


def _fit_ridge(x_tr: torch.Tensor, y_tr: torch.Tensor, lam: float = 1e-2) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ridge regression returning (weight [D], bias scalar)."""
    x_mean = x_tr.mean(dim=0, keepdim=True)
    y_mean = y_tr.mean()
    xc = x_tr - x_mean
    yc = y_tr - y_mean
    d = x_tr.shape[1]
    a = xc.T @ xc + lam * torch.eye(d, dtype=x_tr.dtype)
    b = xc.T @ yc
    w = torch.linalg.solve(a, b)
    bias = y_mean - (x_mean.squeeze(0) @ w)
    return w, bias


def _eval_regression(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    pred = x @ w + b
    mae = float((pred - y).abs().mean().item())
    ss_res = float((y - pred).pow(2).sum().item())
    ss_tot = float((y - y.mean()).pow(2).sum().item()) + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    return mae, r2


def _fit_linear_classifier(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    num_classes: int,
    soft_targets: bool = False,
    steps: int = 250,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
) -> nn.Linear:
    d = x_tr.shape[1]
    head = nn.Linear(d, num_classes)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = head(x_tr)
        if soft_targets:
            loss = -(y_tr * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        elif num_classes == 1:
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), y_tr)
        else:
            loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

    head.eval()
    return head


def run_linear_probes(
    model: ChessJEPABase,
    train_ds: TransitionDataset,
    val_ds: TransitionDataset,
    device: str | torch.device = "auto",
    max_train: int = 4096,
    max_val: int = 1024,
) -> dict[str, float]:
    """Train frozen linear probes on White embeddings and test both W->W and cross-side W->B transfer."""
    dev = resolve_device(device) if isinstance(device, str) else device
    tr = _extract_features(model, train_ds, dev, max_samples=max_train)
    va = _extract_features(model, val_ds, dev, max_samples=max_val)

    results: dict[str, float] = {}

    # 1. Material balance probe (CLS -> scalar pawns)
    w_mat, b_mat = _fit_ridge(tr["cls_w"], tr["material"], lam=1.0)
    mat_mae_ww, mat_r2_ww = _eval_regression(va["cls_w"], va["material"], w_mat, b_mat)
    mat_mae_wb, mat_r2_wb = _eval_regression(va["cls_b"], va["material"], w_mat, b_mat)
    results["material_mae_ww"] = mat_mae_ww
    results["material_r2_ww"] = mat_r2_ww
    results["material_mae_wb"] = mat_mae_wb
    results["material_r2_wb"] = mat_r2_wb

    # 2. Check detection probe (CLS -> binary)
    chk_head = _fit_linear_classifier(tr["cls_w"], tr["in_check"], num_classes=1, steps=200)
    with torch.no_grad():
        pred_ww = (torch.sigmoid(chk_head(va["cls_w"]).squeeze(-1)) >= 0.5).float()
        pred_wb = (torch.sigmoid(chk_head(va["cls_b"]).squeeze(-1)) >= 0.5).float()
        results["check_acc_ww"] = float((pred_ww == va["in_check"]).float().mean().item())
        results["check_acc_wb"] = float((pred_wb == va["in_check"]).float().mean().item())

    # 3. Piece-on-square reconstruction probe (square token -> 13 classes: empty + 12 pieces)
    n_sq_tr = min(tr["sq_w"].shape[0], 512)
    sq_x_tr = tr["sq_w"][:n_sq_tr].reshape(-1, tr["sq_w"].shape[-1])
    sq_y_tr = tr["squares_lbl"][:n_sq_tr].reshape(-1)
    piece_head = _fit_linear_classifier(sq_x_tr, sq_y_tr, num_classes=13, steps=200)
    with torch.no_grad():
        n_sq_va = min(va["sq_w"].shape[0], 256)
        sq_y_va = va["squares_lbl"][:n_sq_va].reshape(-1)
        p_ww = piece_head(va["sq_w"][:n_sq_va].reshape(-1, va["sq_w"].shape[-1])).argmax(dim=-1)
        p_wb = piece_head(va["sq_b"][:n_sq_va].reshape(-1, va["sq_b"].shape[-1])).argmax(dim=-1)
        results["piece_acc_ww"] = float((p_ww == sq_y_va).float().mean().item())
        results["piece_acc_wb"] = float((p_wb == sq_y_va).float().mean().item())

    # 4. WDL positional value probe (CLS -> 3 soft classes)
    wdl_head = _fit_linear_classifier(tr["cls_w"], tr["wdl"], num_classes=3, soft_targets=True, steps=200)
    with torch.no_grad():
        logits_ww = wdl_head(va["cls_w"])
        logits_wb = wdl_head(va["cls_b"])
        ce_ww = -(va["wdl"] * F.log_softmax(logits_ww, dim=-1)).sum(dim=-1).mean()
        ce_wb = -(va["wdl"] * F.log_softmax(logits_wb, dim=-1)).sum(dim=-1).mean()
        score_true = va["wdl"][:, 2] - va["wdl"][:, 0]
        score_ww = F.softmax(logits_ww, dim=-1)[:, 2] - F.softmax(logits_ww, dim=-1)[:, 0]
        score_wb = F.softmax(logits_wb, dim=-1)[:, 2] - F.softmax(logits_wb, dim=-1)[:, 0]
        results["wdl_ce_ww"] = float(ce_ww.item())
        results["wdl_ce_wb"] = float(ce_wb.item())
        results["wdl_score_mae_ww"] = float((score_ww - score_true).abs().mean().item())
        results["wdl_score_mae_wb"] = float((score_wb - score_true).abs().mean().item())

    return results
