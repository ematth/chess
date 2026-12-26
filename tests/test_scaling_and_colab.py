"""Tests for Colab GPU scaling pipeline: presets, FastBatchLoader, Lichess eval parser, resume, and scaling laws."""

import chess
import numpy as np
import pytest
import torch

from chess_jepa.config import FinetuneConfig, ModelConfig, PRESET_SPECS, PretrainConfig
from chess_jepa.data import (
    FastBatchLoader,
    TransitionDataset,
    build_dataset_from_lichess_eval_rows,
    generate_heuristic_dataset,
    verify_dataset_perspective,
)
from chess_jepa.finetune import finetune_player
from chess_jepa.models import (
    ChessPlayer,
    build_jepa_model,
    estimate_flops_per_sample,
    player_parameter_breakdown,
)
from chess_jepa.scaling import (
    ScalingRunSpec,
    extrapolate_large_models,
    fit_power_law_1d,
    load_scaling_results,
    recommend_batch_plan,
    run_scaling_sweep,
)
from chess_jepa.train_jepa import train_jepa


def test_all_presets_monotonic_params_and_flops():
    prev_active = 0
    prev_flops = 0.0
    for preset in ("micro", "tiny", "small", "medium", "large", "xlarge"):
        assert preset in PRESET_SPECS
        cfg_d = ModelConfig(mode="dual", preset=preset)
        cfg_s = ModelConfig(mode="single", preset=preset)
        flops_d = estimate_flops_per_sample(cfg_d)
        assert flops_d["inference_fwd_flops"] > prev_flops
        prev_flops = flops_d["inference_fwd_flops"]

        # Only instantiate up through medium in unit tests to keep CI fast & lightweight
        if preset in ("micro", "tiny", "small", "medium"):
            p_d = player_parameter_breakdown(ChessPlayer(build_jepa_model(cfg_d)))
            p_s = player_parameter_breakdown(ChessPlayer(build_jepa_model(cfg_s)))
            assert p_d["params_active_per_move"] > prev_active
            assert p_d["params_active_per_move"] == p_s["params_active_per_move"]
            assert p_d["params_total"] > p_s["params_total"]
            prev_active = p_d["params_active_per_move"]


def test_fast_batch_loader_matches_dataset_and_determinism():
    ds = generate_heuristic_dataset(num_games=4, max_plies=24, seed=9)
    loader = FastBatchLoader(ds, batch_size=16, shuffle=False, drop_last=False)
    batches = list(loader)
    assert sum(int(b["s_squares"].shape[0]) for b in batches) == len(ds)
    assert batches[0]["s_squares"].dtype == torch.long
    assert batches[0]["s_global"].dtype == torch.float32
    assert torch.equal(batches[0]["s_squares"][0], ds[0]["s_squares"])

    shuf1 = FastBatchLoader(ds, batch_size=16, shuffle=True, seed=123)
    shuf2 = FastBatchLoader(ds, batch_size=16, shuffle=True, seed=123)
    shuf1.set_epoch(3)
    shuf2.set_epoch(3)
    assert torch.equal(next(iter(shuf1))["s_squares"], next(iter(shuf2))["s_squares"])


def test_lichess_eval_parser_dedup_mate_and_perspective_check():
    rows = [
        # Standard 4-field FEN (White to move, positive cp)
        {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "line": "e2e4 e7e5", "cp": 25, "mate": None, "depth": 20},
        # Duplicate of first position (should be deduplicated)
        {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "line": "d2d4 d7d5", "cp": 20, "mate": None, "depth": 22},
        # Too shallow (should be filtered out)
        {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -", "line": "e7e5", "cp": 15, "mate": None, "depth": 8},
        # Valid Black-to-move position with mate for White (mate > 0 -> +2000 cp)
        {"fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "line": "d1d8", "cp": None, "mate": 1, "depth": 25},
        # Valid Black-to-move position with negative cp (Black winning)
        {"fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "line": "f1b5 a7a6", "cp": 35, "mate": None, "depth": 18},
        # Illegal move should be skipped cleanly
        {"fen": chess.STARTING_FEN, "line": "e2e5", "cp": 0, "mate": None, "depth": 20},
    ]
    ds = build_dataset_from_lichess_eval_rows(
        rows,
        max_positions=10,
        min_depth=12,
        deduplicate_fen=True,
        workers=1,
        show_progress=False,
        verify_perspective=False,
    )
    assert len(ds) == 3
    # Verify mate=+1 produced high White-win WDL probability
    mate_wdl = ds.arrays["wdl_target"][1]
    assert mate_wdl[2] > 0.95

    # Perspective check should catch inverted Black-to-move labels
    ds_h = generate_heuristic_dataset(num_games=20, max_plies=50, seed=5)
    stats_ok = verify_dataset_perspective(ds_h, min_samples_per_side=30)
    assert stats_ok["corr_eval_material_white_turn"] > 0.3
    assert stats_ok["corr_eval_material_black_turn"] > 0.3

    bad_arrays = {k: v.copy() for k, v in ds_h.arrays.items()}
    b_mask = bad_arrays["turn"] == 0
    bad_arrays["wdl_target"][b_mask] = bad_arrays["wdl_target"][b_mask][:, [2, 1, 0]]
    with pytest.raises(ValueError, match="Perspective sanity check failed"):
        verify_dataset_perspective(TransitionDataset(bad_arrays), min_samples_per_side=30)


def test_resumable_pretrain_and_finetune_with_grad_accum(tmp_path):
    ds = generate_heuristic_dataset(num_games=8, max_plies=30, seed=21)
    train_ds, val_ds = ds.train_val_split(val_fraction=0.2, seed=21)

    m_cfg = ModelConfig(mode="dual", preset="micro")
    jepa_dir = tmp_path / "jepa"

    # Run 1 epoch with grad_accum_steps=2
    pt1 = train_jepa(
        train_ds,
        val_ds,
        m_cfg,
        PretrainConfig(
            epochs=1,
            batch_size=16,
            grad_accum_steps=2,
            save_dir=str(jepa_dir),
            device="cpu",
            seed=21,
        ),
        verbose=False,
    )
    assert len(pt1["history"]) == 1
    assert "val_loss_total" in pt1["history"][0]

    # Resume to epoch 2
    pt2 = train_jepa(
        train_ds,
        val_ds,
        m_cfg,
        PretrainConfig(
            epochs=2,
            batch_size=16,
            grad_accum_steps=2,
            resume=True,
            save_dir=str(jepa_dir),
            device="cpu",
            seed=21,
        ),
        verbose=False,
    )
    assert len(pt2["history"]) == 2
    assert pt2["history"][-1]["epoch"] == 2

    # Calling again at epoch 2 skips immediately
    pt_skip = train_jepa(
        train_ds,
        val_ds,
        m_cfg,
        PretrainConfig(epochs=2, batch_size=16, resume=True, save_dir=str(jepa_dir), device="cpu", seed=21),
        verbose=False,
    )
    assert len(pt_skip["history"]) == 2

    # Incompatible model config on resume should fail fast
    with pytest.raises(ValueError, match="Cannot resume"):
        train_jepa(
            train_ds,
            val_ds,
            ModelConfig(mode="dual", preset="tiny"),
            PretrainConfig(epochs=3, batch_size=16, resume=True, save_dir=str(jepa_dir), device="cpu", seed=21),
            verbose=False,
        )

    # Fine-tune 1 epoch, resume to 2
    player_dir = tmp_path / "player"
    ft1 = finetune_player(
        pt2["model"],
        train_ds,
        val_ds,
        FinetuneConfig(
            epochs=1,
            batch_size=16,
            grad_accum_steps=2,
            color_flip_augment=True,
            save_dir=str(player_dir),
            device="cpu",
            seed=21,
        ),
        verbose=False,
    )
    assert len(ft1["history"]) == 1

    ft2 = finetune_player(
        pt2["model"],
        train_ds,
        val_ds,
        FinetuneConfig(
            epochs=2,
            batch_size=16,
            grad_accum_steps=2,
            color_flip_augment=True,
            resume=True,
            save_dir=str(player_dir),
            device="cpu",
            seed=21,
        ),
        verbose=False,
    )
    assert len(ft2["history"]) == 2


def test_scaling_sweep_idempotent_and_power_law_fitter(tmp_path):
    # Synthetic power-law recovery check
    xs = np.array([1e5, 5e5, 2e6, 1e7, 5e7])
    ys = 1.8 + 40.0 * np.power(xs, -0.25)
    fit = fit_power_law_1d(xs, ys, metric="loss", x_key="params", variant="dual", allow_floor=True)
    assert fit.r2_log > 0.99
    pred_100m = float(fit.predict(1e8))
    true_100m = 1.8 + 40.0 * (1e8 ** -0.25)
    assert abs(pred_100m - true_100m) < 0.25

    # GPU batch plan keeps effective batch size >= target
    mbs, acc = recommend_batch_plan("large", vram_gb=24.0, effective_batch_size=512, is_dual=True)
    assert mbs * acc >= 512

    # End-to-end mini scaling sweep (no Stockfish required in test)
    ds = generate_heuristic_dataset(num_games=12, max_plies=30, seed=31)
    train_pool, val_ds = ds.train_val_split(val_fraction=0.2, seed=31)
    n_half = len(train_pool) // 2
    n_full = len(train_pool)

    specs = [
        ScalingRunSpec(
            name="dual_micro_full",
            variant="dual",
            preset="micro",
            train_positions=n_full,
            pretrain_epochs=1,
            finetune_epochs=1,
            effective_batch_size=32,
            eval_acpl_positions=0,
            seed=31,
        ),
        ScalingRunSpec(
            name="dual_tiny_full",
            variant="dual",
            preset="tiny",
            train_positions=n_full,
            pretrain_epochs=1,
            finetune_epochs=1,
            effective_batch_size=32,
            eval_acpl_positions=0,
            seed=31,
        ),
        ScalingRunSpec(
            name="dual_micro_half",
            variant="dual",
            preset="micro",
            train_positions=n_half,
            pretrain_epochs=1,
            finetune_epochs=1,
            effective_batch_size=32,
            eval_acpl_positions=0,
            seed=31,
        ),
        ScalingRunSpec(
            name="scratch_micro_full",
            variant="scratch_single",
            preset="micro",
            train_positions=n_full,
            pretrain_epochs=0,
            finetune_epochs=1,
            effective_batch_size=32,
            eval_acpl_positions=0,
            seed=31,
        ),
    ]

    out_dir = tmp_path / "sweep"
    results = run_scaling_sweep(
        specs,
        train_pool,
        val_ds,
        output_dir=out_dir,
        stockfish_path="__nonexistent_sf__",
        device="cpu",
        verbose=False,
    )
    assert len(results) == 4
    assert (out_dir / "scaling_results.json").exists()
    assert (out_dir / "scaling_results.csv").exists()

    # Re-running skips all 4 completed specs
    results2 = run_scaling_sweep(
        specs,
        train_pool,
        val_ds,
        output_dir=out_dir,
        stockfish_path="__nonexistent_sf__",
        device="cpu",
        verbose=False,
    )
    assert len(results2) == 4
    assert len(load_scaling_results(out_dir)) == 4

    report = extrapolate_large_models(results2)
    assert "dual" in report["variants"]
    assert "param_best_val_total_loss" in report["variants"]["dual"]["fits_1d"]
    assert "data_best_val_total_loss" in report["variants"]["dual"]["fits_1d"]
    assert len(report["variants"]["dual"]["projections"]) == 5
