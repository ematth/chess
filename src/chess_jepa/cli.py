"""Unified CLI for data generation, JEPA pretraining, linear probes, fine-tuning, ablations, and play."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess

from chess_jepa.config import EngineConfig, FinetuneConfig, ModelConfig, PRESET_SPECS, PretrainConfig
from chess_jepa.data import (
    TransitionDataset,
    build_dataset_from_hf_lichess,
    build_dataset_from_jsonl,
    build_dataset_from_pgn,
    generate_heuristic_dataset,
    generate_stockfish_dataset,
)
from chess_jepa.engine import ChessJEPAEngine, run_uci_loop
from chess_jepa.eval_match import (
    benchmark_vs_heuristic,
    benchmark_vs_random,
    benchmark_vs_stockfish,
    evaluate_acpl_with_stockfish,
)
from chess_jepa.finetune import distill_dual_to_single, finetune_player, load_player_checkpoint
from chess_jepa.models import build_jepa_model, count_parameters
from chess_jepa.probes import run_linear_probes
from chess_jepa.scaling import (
    ScalingRunSpec,
    build_default_colab_sweep,
    detect_gpu_profile,
    extrapolate_large_models,
    load_scaling_results,
    plot_scaling_curves,
    run_scaling_sweep,
)
from chess_jepa.train_jepa import load_jepa_checkpoint, train_jepa


def _cmd_generate_data(args: argparse.Namespace) -> None:
    if args.hf_lichess:
        ds = build_dataset_from_hf_lichess(
            max_positions=args.max_positions or 1_000_000,
            dataset_name=args.hf_dataset,
            min_depth=args.min_depth,
            shuffle_buffer=args.shuffle_buffer,
            workers=args.workers,
            seed=args.seed,
        )
    elif args.pgn:
        ds = build_dataset_from_pgn(
            args.pgn,
            max_games=args.max_games,
            max_positions=args.max_positions,
            min_elo=args.min_elo,
        )
    elif args.jsonl:
        ds = build_dataset_from_jsonl(args.jsonl, max_positions=args.max_positions)
    elif args.stockfish:
        ds = generate_stockfish_dataset(
            num_games=args.num_games,
            max_plies=args.max_plies,
            stockfish_path=args.stockfish_path,
            analysis_depth=args.stockfish_depth,
            play_depth=args.stockfish_play_depth,
            workers=args.workers,
            seed=args.seed,
            max_positions=args.max_positions,
        )
    else:
        ds = generate_heuristic_dataset(
            num_games=args.num_games,
            max_plies=args.max_plies,
            temperature=args.temperature,
            epsilon=args.epsilon,
            seed=args.seed,
            max_positions=args.max_positions,
        )
    out = ds.save_npz(args.output)
    print(f"Saved {len(ds):,} transitions to {out}")


def _cmd_pretrain(args: argparse.Namespace) -> None:
    ds = TransitionDataset.load_npz(args.data)
    train_ds, val_ds = ds.train_val_split(val_fraction=args.val_frac, seed=args.seed)

    model_cfg = ModelConfig(
        mode=args.mode,
        preset=args.preset,
        use_ema_target=args.ema,
    )
    train_cfg = PretrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        reg_type=args.reg,
        loss_dyn_weight=args.dyn_weight,
        loss_align_weight=args.align_weight,
        loss_mask_weight=args.mask_weight,
        amp_dtype=args.amp,
        compile_model=args.compile,
        resume=not args.no_resume,
        save_dir=args.save_dir,
        seed=args.seed,
        device=args.device,
    )
    res = train_jepa(train_ds, val_ds, model_cfg, train_cfg)
    print(f"Pretraining complete. Best checkpoint: {res['best_ckpt']}")


def _cmd_probe(args: argparse.Namespace) -> None:
    ds = TransitionDataset.load_npz(args.data)
    train_ds, val_ds = ds.train_val_split(val_fraction=args.val_frac, seed=args.seed)
    model, _, _ = load_jepa_checkpoint(args.ckpt, device=args.device)
    metrics = run_linear_probes(model, train_ds, val_ds, device=args.device)
    print(json.dumps(metrics, indent=2))


def _cmd_finetune(args: argparse.Namespace) -> None:
    ds = TransitionDataset.load_npz(args.data)
    train_ds, val_ds = ds.train_val_split(val_fraction=args.val_frac, seed=args.seed)

    if args.from_scratch:
        model_cfg = ModelConfig(mode=args.mode, preset=args.preset)
        jepa = build_jepa_model(model_cfg)
    else:
        jepa, _, _ = load_jepa_checkpoint(args.jepa_ckpt, device=args.device)

    ft_cfg = FinetuneConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        backbone_lr_scale=args.backbone_lr_scale,
        freeze_backbone=args.freeze_backbone,
        retain_align_weight=args.retain_align,
        amp_dtype=args.amp,
        compile_model=args.compile,
        resume=not args.no_resume,
        save_dir=args.save_dir,
        seed=args.seed,
        device=args.device,
    )
    res = finetune_player(jepa, train_ds, val_ds, ft_cfg)
    print(f"Fine-tuning complete. Best player: {res['best_ckpt']}")


def _cmd_distill(args: argparse.Namespace) -> None:
    ds = TransitionDataset.load_npz(args.data)
    train_ds, val_ds = ds.train_val_split(val_fraction=args.val_frac, seed=args.seed)
    teacher, _, _ = load_player_checkpoint(args.teacher_ckpt, device=args.device)
    res = distill_dual_to_single(
        teacher,
        train_ds,
        val_ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        device=args.device,
        seed=args.seed,
    )
    print(
        f"Distilled {res['teacher_params']} -> {res['student_params']} params. "
        f"Saved to {res['best_ckpt']}"
    )


def _cmd_ablate(args: argparse.Namespace) -> None:
    """Compare Dual JEPA vs Shared+Adapter JEPA vs Single JEPA vs From-Scratch Supervised."""
    if args.data and Path(args.data).exists():
        ds = TransitionDataset.load_npz(args.data)
    else:
        print(f"Generating {args.num_games} heuristic games for ablation...")
        ds = generate_heuristic_dataset(num_games=args.num_games, seed=args.seed)

    train_ds, val_ds = ds.train_val_split(val_fraction=0.15, seed=args.seed)
    out_root = Path(args.save_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for mode in ("dual", "shared_adapter", "single"):
        print(f"\n=== Pretraining + Probing + Fine-Tuning: {mode} ===")
        m_cfg = ModelConfig(mode=mode, preset=args.preset)
        p_cfg = PretrainConfig(
            epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            reg_type=args.reg,
            save_dir=str(out_root / f"jepa_{mode}"),
            seed=args.seed,
            device=args.device,
        )
        pt = train_jepa(train_ds, val_ds, m_cfg, p_cfg, verbose=True)
        probes = run_linear_probes(pt["model"], train_ds, val_ds, device=args.device)

        ft_cfg = FinetuneConfig(
            epochs=args.finetune_epochs,
            batch_size=args.batch_size,
            save_dir=str(out_root / f"player_{mode}"),
            seed=args.seed,
            device=args.device,
        )
        ft = finetune_player(pt["model"], train_ds, val_ds, ft_cfg, verbose=True)
        last_pt = pt["history"][-1]
        last_ft = ft["history"][-1]
        summary[f"jepa_{mode}"] = {
            "params_player": count_parameters(ft["player"]),
            "cka_wb": round(last_pt["cls_cka_wb"], 4),
            "cos_wb": round(last_pt["cls_cos_wb"], 4),
            "eff_rank_w": round(last_pt["eff_rank_w"], 1),
            "probe_mat_r2_ww": round(probes["material_r2_ww"], 3),
            "probe_mat_r2_wb": round(probes["material_r2_wb"], 3),
            "probe_piece_acc_wb": round(probes["piece_acc_wb"], 3),
            "val_top1": round(last_ft["val_top1_acc"], 4),
            "val_top5": round(last_ft["val_top5_acc"], 4),
            "val_v_mae": round(last_ft["val_score_mae"], 4),
        }

    # Supervised from-scratch baseline (same single-encoder architecture)
    print("\n=== Supervised From-Scratch Baseline (single) ===")
    s_cfg = ModelConfig(mode="single", preset=args.preset)
    scratch_jepa = build_jepa_model(s_cfg)
    ft_scratch = finetune_player(
        scratch_jepa,
        train_ds,
        val_ds,
        FinetuneConfig(
            epochs=args.finetune_epochs,
            batch_size=args.batch_size,
            backbone_lr_scale=1.0,
            save_dir=str(out_root / "player_scratch"),
            seed=args.seed,
            device=args.device,
        ),
        verbose=True,
    )
    last_sc = ft_scratch["history"][-1]
    summary["scratch_single"] = {
        "params_player": count_parameters(ft_scratch["player"]),
        "cka_wb": None,
        "cos_wb": None,
        "eff_rank_w": None,
        "probe_mat_r2_ww": None,
        "probe_mat_r2_wb": None,
        "probe_piece_acc_wb": None,
        "val_top1": round(last_sc["val_top1_acc"], 4),
        "val_top5": round(last_sc["val_top5_acc"], 4),
        "val_v_mae": round(last_sc["val_score_mae"], 4),
    }

    with open(out_root / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Ablation Summary ===")
    print(json.dumps(summary, indent=2))


def _cmd_eval_match(args: argparse.Namespace) -> None:
    player, _, _ = load_player_checkpoint(args.ckpt, device=args.device)
    eng = ChessJEPAEngine(
        player,
        EngineConfig(
            num_simulations=args.sims,
            use_latent_lookahead=args.latent_lookahead,
            device=args.device,
        ),
    )
    if args.opponent == "random":
        res = benchmark_vs_random(eng, num_games=args.games, seed=args.seed)
    elif args.opponent == "heuristic":
        res = benchmark_vs_heuristic(eng, num_games=args.games, seed=args.seed)
    else:
        res = benchmark_vs_stockfish(
            eng,
            stockfish_path=args.stockfish_path,
            skill_level=args.stockfish_skill,
            uci_elo=args.stockfish_elo,
            movetime=args.stockfish_movetime,
            sf_nodes=args.stockfish_nodes,
            num_games=args.games,
            seed=args.seed,
        )
    print(json.dumps(res, indent=2))


def _cmd_acpl(args: argparse.Namespace) -> None:
    import numpy as np

    player, _, _ = load_player_checkpoint(args.ckpt, device=args.device)
    eng = ChessJEPAEngine(
        player,
        EngineConfig(
            num_simulations=args.sims,
            use_latent_lookahead=args.latent_lookahead,
            device=args.device,
        ),
    )
    # Generate a reproducible set of non-terminal test positions from Stockfish/mixed play
    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish_path)
    boards: list[chess.Board] = []
    rng = np.random.default_rng(args.seed)
    try:
        sf.configure({"Threads": 1, "Skill Level": 5})
        limit = chess.engine.Limit(depth=4)
        while len(boards) < args.positions:
            b = chess.Board()
            target_ply = int(rng.integers(6, 50))
            for ply in range(target_ply):
                if b.is_game_over():
                    break
                if ply < 4 or rng.random() < 0.25:
                    legal = list(b.legal_moves)
                    mv = legal[int(rng.integers(len(legal)))]
                else:
                    mv = sf.play(b, limit).move
                    if mv is None:
                        break
                b.push(mv)
            if not b.is_game_over():
                boards.append(b)
    finally:
        sf.quit()

    res = evaluate_acpl_with_stockfish(
        eng,
        boards,
        stockfish_path=args.stockfish_path,
        depth=args.depth,
    )
    print(json.dumps(res, indent=2))


def _cmd_play(args: argparse.Namespace) -> None:
    player, _, _ = load_player_checkpoint(args.ckpt, device=args.device)
    eng = ChessJEPAEngine(
        player,
        EngineConfig(
            num_simulations=args.sims,
            use_latent_lookahead=args.latent_lookahead,
            device=args.device,
        ),
    )
    board = chess.Board()
    human_white = args.color.lower() == "white"
    print(board)
    while not board.is_game_over():
        if (board.turn == chess.WHITE) == human_white:
            raw = input("\nYour move (UCI e.g. e2e4, or 'quit'): ").strip()
            if raw == "quit":
                return
            try:
                mv = chess.Move.from_uci(raw)
                if mv not in board.legal_moves:
                    print("Illegal move, try again.")
                    continue
            except ValueError:
                print("Invalid UCI move, try again.")
                continue
            board.push(mv)
        else:
            mv, info = eng.search(board)
            print(f"\nEngine plays {mv.uci()} (eval={info['value']:+.2f}, visits={info['visits']})")
            board.push(mv)
        print(board)
    print(f"\nGame over: {board.result()} ({board.outcome()})")


def _cmd_uci(args: argparse.Namespace) -> None:
    player, _, _ = load_player_checkpoint(args.ckpt, device=args.device)
    eng = ChessJEPAEngine(
        player,
        EngineConfig(
            num_simulations=args.sims,
            use_latent_lookahead=args.latent_lookahead,
            device=args.device,
        ),
    )
    run_uci_loop(eng)


def _cmd_scale_sweep(args: argparse.Namespace) -> None:
    ds = TransitionDataset.load_npz(args.data)
    if args.val_data:
        train_pool = ds
        val_ds = TransitionDataset.load_npz(args.val_data)
    else:
        train_pool, val_ds = ds.train_val_split(val_fraction=args.val_frac, seed=args.seed)

    gpu_prof = detect_gpu_profile(args.device)
    if args.presets or args.data_sizes:
        presets = args.presets or ["micro", "tiny", "small"]
        data_sizes = args.data_sizes or [len(train_pool)]
        variants = args.variants or ["dual", "scratch_single"]
        specs: list[ScalingRunSpec] = []
        for preset in presets:
            for n_pos in data_sizes:
                n_eff = min(int(n_pos), len(train_pool))
                tag = f"{n_eff // 1000}k" if n_eff >= 1000 else str(n_eff)
                for variant in variants:
                    specs.append(
                        ScalingRunSpec(
                            name=f"{variant}_{preset}_d{tag}",
                            variant=variant,
                            preset=preset,
                            train_positions=n_eff,
                            pretrain_epochs=args.pretrain_epochs if not variant.startswith("scratch_") else 0,
                            finetune_epochs=args.finetune_epochs,
                            effective_batch_size=args.effective_batch_size,
                            amp_dtype=args.amp,
                            compile_model=args.compile,
                            eval_acpl_positions=args.acpl_positions,
                            eval_acpl_depth=args.acpl_depth,
                            eval_mcts_sims=args.sims,
                            eval_match_games=args.match_games,
                            seed=args.seed,
                        )
                    )
    else:
        specs = build_default_colab_sweep(
            max_train_positions=len(train_pool),
            gpu_vram_gb=gpu_prof.vram_gb,
            eval_acpl_positions=args.acpl_positions,
            eval_match_games=args.match_games,
            seed=args.seed,
        )

    results = run_scaling_sweep(
        specs=specs,
        train_pool=train_pool,
        val_ds=val_ds,
        output_dir=args.save_dir,
        stockfish_path=args.stockfish_path,
        device=args.device,
        force_rerun=args.force_rerun,
        verbose=True,
    )
    report = extrapolate_large_models(results)
    out_dir = Path(args.save_dir)
    with open(out_dir / "scaling_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    try:
        plots = plot_scaling_curves(results, report, out_dir)
        print(f"Saved scaling plots: {plots}")
    except ImportError:
        print("Install matplotlib to generate scaling PNG charts (pip install -e '.[colab]').")
    print(f"Scaling sweep complete ({len(results)} runs). Summary: {out_dir / 'scaling_results.csv'}")


def _cmd_scale_analyze(args: argparse.Namespace) -> None:
    results = load_scaling_results(args.save_dir)
    if not results:
        raise FileNotFoundError(f"No scaling_results.json found in {args.save_dir}")
    report = extrapolate_large_models(results)
    out_dir = Path(args.save_dir)
    with open(out_dir / "scaling_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if not args.no_plots:
        plots = plot_scaling_curves(results, report, out_dir)
        print(f"Saved plots: {plots}")
    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chess-jepa", description="Dual-Side Convergent Chess JEPA CLI")
    sub = p.add_subparsers(dest="command", required=True)

    preset_choices = list(PRESET_SPECS.keys())

    # generate-data
    g = sub.add_parser("generate-data", help="Build .npz transition dataset from HF Lichess, PGN, JSONL, Stockfish, or heuristic")
    g.add_argument("--output", required=True, help="Output .npz path")
    g.add_argument("--hf-lichess", action="store_true", help="Stream Stockfish evals from HuggingFace Lichess/chess-position-evaluations")
    g.add_argument("--hf-dataset", default="Lichess/chess-position-evaluations")
    g.add_argument("--min-depth", type=int, default=12, help="Min Stockfish depth for --hf-lichess")
    g.add_argument("--shuffle-buffer", type=int, default=50_000, help="Streaming shuffle buffer for --hf-lichess")
    g.add_argument("--pgn", nargs="*", help="One or more PGN files")
    g.add_argument("--jsonl", help="JSONL file with {fen, move, cp/wdl}")
    g.add_argument("--stockfish", action="store_true", help="Generate Stockfish-labeled games in parallel")
    g.add_argument("--stockfish-path", default="stockfish")
    g.add_argument("--stockfish-depth", type=int, default=8)
    g.add_argument("--stockfish-play-depth", type=int, default=4)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--num-games", type=int, default=200)
    g.add_argument("--max-games", type=int, default=None)
    g.add_argument("--max-positions", type=int, default=None)
    g.add_argument("--max-plies", type=int, default=100)
    g.add_argument("--min-elo", type=int, default=0)
    g.add_argument("--temperature", type=float, default=45.0)
    g.add_argument("--epsilon", type=float, default=0.12)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=_cmd_generate_data)

    # pretrain
    pt = sub.add_parser("pretrain", help="Phase 2: JEPA pretraining")
    pt.add_argument("--data", required=True)
    pt.add_argument("--mode", choices=["dual", "shared_adapter", "single"], default="dual")
    pt.add_argument("--preset", choices=preset_choices, default="tiny")
    pt.add_argument("--reg", choices=["vicreg", "sigreg", "both"], default="vicreg")
    pt.add_argument("--ema", action="store_true")
    pt.add_argument("--epochs", type=int, default=10)
    pt.add_argument("--batch-size", type=int, default=128)
    pt.add_argument("--grad-accum", type=int, default=1)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--dyn-weight", type=float, default=1.0)
    pt.add_argument("--align-weight", type=float, default=1.5)
    pt.add_argument("--mask-weight", type=float, default=0.5)
    pt.add_argument("--amp", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    pt.add_argument("--compile", action="store_true")
    pt.add_argument("--no-resume", action="store_true")
    pt.add_argument("--val-frac", type=float, default=0.1)
    pt.add_argument("--save-dir", default="runs/jepa")
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--device", default="auto")
    pt.set_defaults(func=_cmd_pretrain)

    # probe
    pr = sub.add_parser("probe", help="Run frozen linear probes (W->W and W->B transfer)")
    pr.add_argument("--data", required=True)
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--val-frac", type=float, default=0.2)
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--device", default="auto")
    pr.set_defaults(func=_cmd_probe)

    # finetune
    ft = sub.add_parser("finetune", help="Phase 3: Fine-tune JEPA (or train from scratch) into ChessPlayer")
    ft.add_argument("--data", required=True)
    ft.add_argument("--jepa-ckpt", default=None)
    ft.add_argument("--from-scratch", action="store_true")
    ft.add_argument("--mode", choices=["dual", "shared_adapter", "single"], default="dual")
    ft.add_argument("--preset", choices=preset_choices, default="tiny")
    ft.add_argument("--epochs", type=int, default=10)
    ft.add_argument("--batch-size", type=int, default=128)
    ft.add_argument("--grad-accum", type=int, default=1)
    ft.add_argument("--lr", type=float, default=3e-4)
    ft.add_argument("--backbone-lr-scale", type=float, default=0.5)
    ft.add_argument("--freeze-backbone", action="store_true")
    ft.add_argument("--retain-align", type=float, default=0.05)
    ft.add_argument("--amp", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ft.add_argument("--compile", action="store_true")
    ft.add_argument("--no-resume", action="store_true")
    ft.add_argument("--val-frac", type=float, default=0.1)
    ft.add_argument("--save-dir", default="runs/player")
    ft.add_argument("--seed", type=int, default=42)
    ft.add_argument("--device", default="auto")
    ft.set_defaults(func=_cmd_finetune)

    # distill
    ds_p = sub.add_parser("distill", help="Distill Dual player into a single canonical encoder (~50% encoder params)")
    ds_p.add_argument("--data", required=True)
    ds_p.add_argument("--teacher-ckpt", required=True)
    ds_p.add_argument("--epochs", type=int, default=8)
    ds_p.add_argument("--batch-size", type=int, default=128)
    ds_p.add_argument("--lr", type=float, default=5e-4)
    ds_p.add_argument("--val-frac", type=float, default=0.1)
    ds_p.add_argument("--save-dir", default="runs/distilled")
    ds_p.add_argument("--seed", type=int, default=42)
    ds_p.add_argument("--device", default="auto")
    ds_p.set_defaults(func=_cmd_distill)

    # ablate
    ab = sub.add_parser("ablate", help="Run Dual vs Shared+Adapter vs Single vs From-Scratch ablation")
    ab.add_argument("--data", default=None)
    ab.add_argument("--num-games", type=int, default=150)
    ab.add_argument("--preset", choices=preset_choices, default="micro")
    ab.add_argument("--reg", choices=["vicreg", "sigreg", "both"], default="vicreg")
    ab.add_argument("--pretrain-epochs", type=int, default=6)
    ab.add_argument("--finetune-epochs", type=int, default=6)
    ab.add_argument("--batch-size", type=int, default=128)
    ab.add_argument("--save-dir", default="runs/ablation")
    ab.add_argument("--seed", type=int, default=42)
    ab.add_argument("--device", default="auto")
    ab.set_defaults(func=_cmd_ablate)

    # scale-sweep
    sw = sub.add_parser("scale-sweep", help="Run resumable small-to-large parameter & data scaling sweep")
    sw.add_argument("--data", required=True, help="Training dataset .npz path")
    sw.add_argument("--val-data", default=None, help="Optional fixed held-out validation .npz path")
    sw.add_argument("--val-frac", type=float, default=0.05)
    sw.add_argument("--presets", nargs="*", choices=preset_choices, default=None)
    sw.add_argument("--data-sizes", nargs="*", type=int, default=None)
    sw.add_argument("--variants", nargs="*", choices=["dual", "shared_adapter", "single", "scratch_single", "scratch_dual"], default=None)
    sw.add_argument("--pretrain-epochs", type=int, default=10)
    sw.add_argument("--finetune-epochs", type=int, default=12)
    sw.add_argument("--effective-batch-size", type=int, default=512)
    sw.add_argument("--amp", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    sw.add_argument("--compile", action="store_true")
    sw.add_argument("--acpl-positions", type=int, default=100)
    sw.add_argument("--acpl-depth", type=int, default=10)
    sw.add_argument("--sims", type=int, default=32)
    sw.add_argument("--match-games", type=int, default=0)
    sw.add_argument("--stockfish-path", default="stockfish")
    sw.add_argument("--force-rerun", action="store_true")
    sw.add_argument("--save-dir", default="runs/scaling_sweep")
    sw.add_argument("--seed", type=int, default=42)
    sw.add_argument("--device", default="auto")
    sw.set_defaults(func=_cmd_scale_sweep)

    # scale-analyze
    sa = sub.add_parser("scale-analyze", help="Fit power laws and extrapolate scaling_results.json to large models")
    sa.add_argument("--save-dir", default="runs/scaling_sweep")
    sa.add_argument("--no-plots", action="store_true")
    sa.set_defaults(func=_cmd_scale_analyze)

    # match
    mt = sub.add_parser("match", help="Evaluate ChessPlayer via matches against random, heuristic, or Stockfish")
    mt.add_argument("--ckpt", required=True)
    mt.add_argument("--opponent", choices=["random", "heuristic", "stockfish"], default="random")
    mt.add_argument("--games", type=int, default=10)
    mt.add_argument("--sims", type=int, default=32)
    mt.add_argument("--latent-lookahead", action="store_true")
    mt.add_argument("--stockfish-path", default="stockfish")
    mt.add_argument("--stockfish-skill", type=int, default=0)
    mt.add_argument("--stockfish-elo", type=int, default=None, help="Optional UCI_LimitStrength Elo (overrides skill)")
    mt.add_argument("--stockfish-movetime", type=float, default=0.05)
    mt.add_argument("--stockfish-nodes", type=int, default=None)
    mt.add_argument("--seed", type=int, default=42)
    mt.add_argument("--device", default="auto")
    mt.set_defaults(func=_cmd_eval_match)

    # acpl
    ac = sub.add_parser("acpl", help="Measure Stockfish Average Centipawn Loss (ACPL) on test positions")
    ac.add_argument("--ckpt", required=True)
    ac.add_argument("--positions", type=int, default=60)
    ac.add_argument("--sims", type=int, default=32)
    ac.add_argument("--depth", type=int, default=10)
    ac.add_argument("--latent-lookahead", action="store_true")
    ac.add_argument("--stockfish-path", default="stockfish")
    ac.add_argument("--seed", type=int, default=123)
    ac.add_argument("--device", default="auto")
    ac.set_defaults(func=_cmd_acpl)

    # play
    pl = sub.add_parser("play", help="Play interactively against a trained ChessPlayer")
    pl.add_argument("--ckpt", required=True)
    pl.add_argument("--color", choices=["white", "black"], default="white")
    pl.add_argument("--sims", type=int, default=64)
    pl.add_argument("--latent-lookahead", action="store_true")
    pl.add_argument("--device", default="auto")
    pl.set_defaults(func=_cmd_play)

    # uci
    uc = sub.add_parser("uci", help="Run as a UCI chess engine on stdin/stdout")
    uc.add_argument("--ckpt", required=True)
    uc.add_argument("--sims", type=int, default=64)
    uc.add_argument("--latent-lookahead", action="store_true")
    uc.add_argument("--device", default="auto")
    uc.set_defaults(func=_cmd_uci)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
