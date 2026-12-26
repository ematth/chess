"""Integration tests for dataset I/O, JEPA pretraining, probes, fine-tuning, and distillation."""

import json

import chess

from chess_jepa.config import FinetuneConfig, ModelConfig, PretrainConfig
from chess_jepa.data import (
    TransitionDataset,
    build_dataset_from_jsonl,
    build_dataset_from_pgn,
    generate_heuristic_dataset,
)
from chess_jepa.finetune import distill_dual_to_single, finetune_player, load_player_checkpoint
from chess_jepa.probes import run_linear_probes
from chess_jepa.train_jepa import load_jepa_checkpoint, train_jepa


def test_data_loaders_and_npz_roundtrip(tmp_path):
    ds = generate_heuristic_dataset(num_games=4, max_plies=30, seed=7)
    assert len(ds) > 20
    npz_path = ds.save_npz(tmp_path / "games.npz")
    loaded = TransitionDataset.load_npz(npz_path)
    assert len(loaded) == len(ds)

    # PGN loader
    pgn_file = tmp_path / "sample.pgn"
    pgn_file.write_text(
        '[Event "Test"]\n[White "A"]\n[Black "B"]\n[Result "1-0"]\n\n1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0\n',
        encoding="utf-8",
    )
    pgn_ds = build_dataset_from_pgn([pgn_file])
    assert len(pgn_ds) == 7

    # JSONL loader
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        json.dumps({"fen": chess.STARTING_FEN, "move": "e2e4", "cp": 30}) + "\n",
        encoding="utf-8",
    )
    j_ds = build_dataset_from_jsonl(jsonl_file)
    assert len(j_ds) == 1


def test_end_to_end_dual_pretrain_probe_finetune_distill(tmp_path):
    ds = generate_heuristic_dataset(num_games=10, max_plies=40, seed=11)
    train_ds, val_ds = ds.train_val_split(val_fraction=0.2, seed=11)

    m_cfg = ModelConfig(mode="dual", preset="micro")
    p_cfg = PretrainConfig(
        epochs=2,
        batch_size=32,
        reg_type="both",
        save_dir=str(tmp_path / "jepa"),
        device="cpu",
        seed=11,
    )
    pt = train_jepa(train_ds, val_ds, m_cfg, p_cfg, verbose=False)
    assert len(pt["history"]) == 2
    assert pt["history"][-1]["eff_rank_w"] > 2.0

    # Reload JEPA checkpoint and run linear probes
    reloaded, _, _ = load_jepa_checkpoint(pt["best_ckpt"], device="cpu")
    probes = run_linear_probes(reloaded, train_ds, val_ds, device="cpu", max_train=256, max_val=128)
    assert "material_r2_ww" in probes and "piece_acc_wb" in probes

    # Fine-tune into ChessPlayer
    ft_cfg = FinetuneConfig(
        epochs=2,
        batch_size=32,
        save_dir=str(tmp_path / "player"),
        device="cpu",
        seed=11,
    )
    ft = finetune_player(reloaded, train_ds, val_ds, ft_cfg, verbose=False)
    player_loaded, _, _ = load_player_checkpoint(ft["best_ckpt"], device="cpu")

    # Distill Dual -> Single
    dist = distill_dual_to_single(
        player_loaded,
        train_ds,
        val_ds,
        epochs=2,
        batch_size=32,
        save_dir=str(tmp_path / "distilled"),
        device="cpu",
        seed=11,
        verbose=False,
    )
    assert dist["student_params"] < dist["teacher_params"]
