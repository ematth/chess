"""Unit tests for Dual, Shared+Adapter, and Single JEPA models, losses, and metrics."""

import pytest
import torch

from chess_jepa.config import ModelConfig, PretrainConfig
from chess_jepa.encoding import GLOBAL_FEAT_DIM, NUM_POLICY_ACTIONS
from chess_jepa.losses import compute_jepa_pretrain_loss, sigreg_regularization, vicreg_regularization
from chess_jepa.metrics import effective_rank, linear_cka
from chess_jepa.models import ChessPlayer, build_jepa_model, count_parameters, parameter_breakdown


def _dummy_batch(bsz: int = 16) -> dict[str, torch.Tensor]:
    s_ep = torch.full((bsz,), 64, dtype=torch.long)
    s_ep[0] = 20  # Exercise en passant marker on White-to-move and Black-to-move boards
    s_ep[1] = 44
    return {
        "s_squares": torch.randint(0, 13, (bsz, 64)),
        "s_global": torch.rand((bsz, GLOBAL_FEAT_DIM)),
        "s_ep": s_ep,
        "next_squares": torch.randint(0, 13, (bsz, 64)),
        "next_global": torch.rand((bsz, GLOBAL_FEAT_DIM)),
        "next_ep": torch.full((bsz,), 64, dtype=torch.long),
        "move_from": torch.randint(0, 64, (bsz,)),
        "move_to": torch.randint(0, 64, (bsz,)),
        "move_promo": torch.randint(0, 5, (bsz,)),
        "policy_idx": torch.randint(0, NUM_POLICY_ACTIONS, (bsz,)),
        "turn": torch.tensor([i % 2 for i in range(bsz)], dtype=torch.long),
        "wdl_target": torch.softmax(torch.randn((bsz, 3)), dim=-1),
    }


@pytest.mark.parametrize("mode", ["dual", "shared_adapter", "single"])
@pytest.mark.parametrize("reg_type", ["vicreg", "sigreg", "both"])
def test_jepa_forward_and_backward(mode, reg_type):
    m_cfg = ModelConfig(mode=mode, preset="micro", use_ema_target=(mode == "dual"))
    p_cfg = PretrainConfig(reg_type=reg_type, loss_mask_weight=0.5)
    model = build_jepa_model(m_cfg)
    batch = _dummy_batch(16)

    loss, metrics = compute_jepa_pretrain_loss(model, batch, p_cfg)
    assert torch.isfinite(loss)
    assert metrics["loss_total"] > 0.0
    loss.backward()

    # Every trainable parameter should receive gradients (except EMA target copies)
    grads_present = sum(1 for n, p in model.named_parameters() if p.requires_grad and p.grad is not None)
    trainable = sum(1 for n, p in model.named_parameters() if p.requires_grad)
    assert grads_present == trainable

    model.update_ema()


def test_parameter_efficiency_ordering():
    dual = build_jepa_model(ModelConfig(mode="dual", preset="tiny"))
    adapter = build_jepa_model(ModelConfig(mode="shared_adapter", preset="tiny"))
    single = build_jepa_model(ModelConfig(mode="single", preset="tiny"))

    p_dual = parameter_breakdown(dual)
    p_adapter = parameter_breakdown(adapter)
    p_single = parameter_breakdown(single)

    # Shared+Adapter keeps inference encoder params close to Single (much smaller than Dual)
    assert p_single["inference_encoders"] < p_adapter["inference_encoders"] < p_dual["inference_encoders"]
    assert p_adapter["side_adapters_only"] < 0.1 * p_adapter["inference_encoders"]

    # Compact bilinear policy + WDL heads should add minimal parameter overhead
    player = ChessPlayer(single)
    head_params = count_parameters(player) - count_parameters(single)
    assert head_params < 100_000


def test_anti_collapse_penalizes_collapsed_embeddings():
    torch.manual_seed(0)
    collapsed = torch.ones((64, 32)) + 1e-4 * torch.randn((64, 32))
    isotropic = torch.randn((64, 32))

    v_col, _, _ = vicreg_regularization(collapsed)
    v_iso, _, _ = vicreg_regularization(isotropic)
    assert v_col.item() > v_iso.item() * 2.0

    s_col = sigreg_regularization(collapsed, num_slices=32)
    s_iso = sigreg_regularization(isotropic, num_slices=32)
    assert s_col.item() > s_iso.item() * 2.0


def test_metrics_cka_and_effective_rank():
    torch.manual_seed(0)
    x = torch.randn((128, 32))
    # Orthogonal transform should preserve CKA ~ 1.0
    q, _ = torch.linalg.qr(torch.randn((32, 32)))
    y = x @ q
    assert linear_cka(x, y) > 0.999

    # Effective rank: isotropic near 32, rank-1 near 1
    assert effective_rank(x) > 20.0
    rank1 = torch.randn((128, 1)) @ torch.randn((1, 32))
    assert effective_rank(rank1) < 1.05
