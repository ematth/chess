"""Scaling sweep orchestrator, GPU auto-profiling, Stockfish benchmark suite, and power-law extrapolator."""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import chess
import chess.engine
import numpy as np
import torch

from chess_jepa.config import (
    EngineConfig,
    FinetuneConfig,
    ModelConfig,
    ModelPreset,
    PretrainConfig,
    RegType,
)
from chess_jepa.data import TransitionDataset
from chess_jepa.engine import ChessJEPAEngine
from chess_jepa.eval_match import (
    benchmark_vs_heuristic,
    benchmark_vs_stockfish,
    evaluate_acpl_with_stockfish,
)
from chess_jepa.finetune import finetune_player, load_player_checkpoint
from chess_jepa.models import (
    build_jepa_model,
    estimate_flops_per_sample,
    player_parameter_breakdown,
)
from chess_jepa.probes import run_linear_probes
from chess_jepa.train_jepa import _write_json_atomic, resolve_amp_dtype, resolve_device, train_jepa

VariantName = Literal["dual", "shared_adapter", "single", "scratch_single", "scratch_dual"]

# Default scale-aware base learning rates (standard inverse-width Transformer schedule)
DEFAULT_LR_BY_PRESET: dict[str, float] = {
    "micro": 5e-4,
    "tiny": 4e-4,
    "small": 3e-4,
    "medium": 2.5e-4,
    "large": 2e-4,
    "xlarge": 1.5e-4,
}


@dataclass
class GPUProfile:
    """Detected hardware profile used to auto-tune micro-batch size, AMP dtype, and workers."""

    device: str
    gpu_name: str
    vram_gb: float
    bf16_supported: bool
    recommended_amp: Literal["bf16", "fp16", "fp32"]
    cpu_count: int


def detect_gpu_profile(device: str = "auto") -> GPUProfile:
    dev = resolve_device(device)
    cpus = os.cpu_count() or 2
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = float(props.total_memory) / (1024.0**3)
        bf16 = bool(torch.cuda.is_bf16_supported())
        return GPUProfile(
            device="cuda",
            gpu_name=props.name,
            vram_gb=round(vram_gb, 2),
            bf16_supported=bf16,
            recommended_amp="bf16" if bf16 else "fp16",
            cpu_count=cpus,
        )
    return GPUProfile(
        device=dev.type,
        gpu_name=f"{dev.type.upper()} (no CUDA)",
        vram_gb=0.0,
        bf16_supported=False,
        recommended_amp="fp32",
        cpu_count=cpus,
    )


def recommend_batch_plan(
    preset: str,
    vram_gb: float,
    effective_batch_size: int = 512,
    is_dual: bool = True,
) -> tuple[int, int]:
    """Choose (micro_batch_size, grad_accum_steps) keeping effective batch size constant without OOM."""
    if vram_gb <= 0.0:
        # CPU / MPS
        micro = min(effective_batch_size, 128 if preset in ("micro", "tiny") else 64)
    elif vram_gb >= 70.0:
        # A100 80GB / H100
        caps = {"micro": 1024, "tiny": 1024, "small": 1024, "medium": 512, "large": 512, "xlarge": 256}
        micro = caps.get(preset, 256)
    elif vram_gb >= 36.0:
        # A100 40GB
        caps = {"micro": 1024, "tiny": 1024, "small": 512, "medium": 512, "large": 256, "xlarge": 128}
        micro = caps.get(preset, 256)
    elif vram_gb >= 20.0:
        # L4 24GB
        caps = {"micro": 1024, "tiny": 512, "small": 512, "medium": 256, "large": 128, "xlarge": 64}
        micro = caps.get(preset, 128)
    else:
        # T4 16GB
        caps = {"micro": 512, "tiny": 512, "small": 256, "medium": 128, "large": 64, "xlarge": 32}
        micro = caps.get(preset, 64)

    if not is_dual and vram_gb > 0.0:
        micro = min(effective_batch_size, micro * 2)

    micro = max(16, min(micro, effective_batch_size))
    accum = max(1, math.ceil(effective_batch_size / micro))
    return micro, accum


@dataclass
class ScalingRunSpec:
    """Configuration for a single (variant, preset, train_positions) point in a scaling sweep."""

    name: str
    variant: VariantName
    preset: ModelPreset
    train_positions: int
    pretrain_epochs: int = 10
    finetune_epochs: int = 12
    reg_type: RegType = "vicreg"
    lr: float | None = None
    effective_batch_size: int = 512
    backbone_lr_scale: float = 0.5
    retain_align_weight: float = 0.05
    color_flip_augment: bool = True
    dropout: float = 0.0
    amp_dtype: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    compile_model: bool = False
    eval_acpl_positions: int = 100
    eval_acpl_depth: int = 10
    eval_mcts_sims: int = 32
    eval_latent_lookahead: bool = True
    eval_match_games: int = 0
    eval_stockfish_skill: int | None = 0
    eval_stockfish_elo: int | None = None
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_default_colab_sweep(
    max_train_positions: int = 1_000_000,
    gpu_vram_gb: float = 24.0,
    include_data_sweep: bool = True,
    eval_acpl_positions: int = 100,
    eval_match_games: int = 10,
    seed: int = 42,
) -> list[ScalingRunSpec]:
    """Create a balanced parameter + data scaling sweep comparing Dual JEPA vs Supervised Scratch.

    Adapts top model size to Colab Pro GPU tier (L4 24GB -> up to large, A100 40/80GB -> up to large/xlarge).
    """
    specs: list[ScalingRunSpec] = []

    # Phase A: Parameter scaling at fixed max_train_positions
    if gpu_vram_gb >= 36.0:
        param_presets: list[tuple[ModelPreset, int, int]] = [
            ("micro", 10, 12),
            ("tiny", 10, 12),
            ("small", 10, 12),
            ("medium", 10, 12),
            ("large", 8, 10),
        ]
        data_anchor_preset: ModelPreset = "medium"
    else:
        # L4 24GB or T4 16GB
        param_presets = [
            ("micro", 10, 12),
            ("tiny", 10, 12),
            ("small", 10, 12),
            ("medium", 10, 12),
            ("large", 6, 8),
        ]
        data_anchor_preset = "small"

    n_full = int(max_train_positions)
    tag_full = f"{n_full // 1000}k" if n_full < 1_000_000 else f"{n_full / 1_000_000:.1f}m".replace(".0m", "m")

    for preset, pt_ep, ft_ep in param_presets:
        for variant in ("dual", "scratch_single"):
            specs.append(
                ScalingRunSpec(
                    name=f"{variant}_{preset}_d{tag_full}",
                    variant=variant,
                    preset=preset,
                    train_positions=n_full,
                    pretrain_epochs=pt_ep if variant == "dual" else 0,
                    finetune_epochs=ft_ep,
                    eval_acpl_positions=eval_acpl_positions,
                    eval_match_games=eval_match_games,
                    seed=seed,
                )
            )

    # Phase B: Data scaling at fixed anchor preset (isolates beta in L(N, D) = E + A*N^-alpha + B*D^-beta)
    if include_data_sweep:
        candidate_sizes = [10_000, 50_000, 200_000, 500_000, 1_000_000]
        data_sizes = [d for d in candidate_sizes if d < n_full]
        for n_pos in data_sizes:
            tag = f"{n_pos // 1000}k"
            # Give smaller datasets slightly more epochs so optimization converges cleanly
            scale_ep = 16 if n_pos <= 50_000 else 12
            for variant in ("dual", "scratch_single"):
                specs.append(
                    ScalingRunSpec(
                        name=f"{variant}_{data_anchor_preset}_d{tag}",
                        variant=variant,
                        preset=data_anchor_preset,
                        train_positions=n_pos,
                        pretrain_epochs=scale_ep if variant == "dual" else 0,
                        finetune_epochs=scale_ep,
                        eval_acpl_positions=eval_acpl_positions,
                        eval_match_games=eval_match_games if n_pos >= 50_000 else 0,
                        seed=seed,
                    )
                )

    return specs


def build_or_load_eval_fens(
    cache_path: str | Path,
    num_positions: int = 100,
    stockfish_path: str = "stockfish",
    seed: int = 123,
) -> list[str]:
    """Create (or load cached) reproducible non-terminal FEN suite for Stockfish ACPL evaluation."""
    path = Path(cache_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if len(data) >= num_positions:
            return list(data[:num_positions])

    rng = np.random.default_rng(seed)
    fens: list[str] = []
    seen: set[str] = set()

    sf_bin = shutil.which(stockfish_path) or (stockfish_path if Path(stockfish_path).exists() else None)
    sf = chess.engine.SimpleEngine.popen_uci(sf_bin) if sf_bin is not None else None
    try:
        if sf is not None:
            sf.configure({"Threads": 1, "Skill Level": 6})
            limit = chess.engine.Limit(depth=4)

        while len(fens) < num_positions:
            b = chess.Board()
            target_ply = int(rng.integers(8, 56))
            for ply in range(target_ply):
                if b.is_game_over():
                    break
                if sf is None or ply < 4 or rng.random() < 0.25:
                    legal = list(b.legal_moves)
                    mv = legal[int(rng.integers(len(legal)))]
                else:
                    mv = sf.play(b, limit).move
                    if mv is None:
                        break
                b.push(mv)
            if not b.is_game_over():
                fen = b.fen()
                key = " ".join(fen.split()[:4])
                if key not in seen:
                    seen.add(key)
                    fens.append(fen)
    finally:
        if sf is not None:
            sf.quit()

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fens, f, indent=2)
    return fens


def _variant_to_mode_and_pretrain(variant: VariantName) -> tuple[Literal["dual", "shared_adapter", "single"], bool]:
    if variant == "dual":
        return "dual", True
    if variant == "shared_adapter":
        return "shared_adapter", True
    if variant == "single":
        return "single", True
    if variant == "scratch_single":
        return "single", False
    if variant == "scratch_dual":
        return "dual", False
    raise ValueError(f"Unknown scaling variant: {variant!r}")


def _save_master_tables(output_dir: Path, results: list[dict[str, Any]]) -> None:
    _write_json_atomic(output_dir / "scaling_results.json", {"runs": results})
    if not results:
        return
    # Union of all keys in stable insertion order
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in results:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    csv_path = output_dir / "scaling_results.csv"
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    tmp_path.replace(csv_path)


def load_scaling_results(output_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(output_dir) / "scaling_results.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return list(payload.get("runs", []))


def run_scaling_point(
    spec: ScalingRunSpec,
    train_pool: TransitionDataset,
    val_ds: TransitionDataset,
    output_dir: str | Path,
    eval_fens: list[str] | None = None,
    stockfish_path: str = "stockfish",
    device: str = "auto",
    force_rerun: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute (or resume / skip if done) one scaling point: Pretrain -> Probe -> Finetune -> Eval."""
    out_root = Path(output_dir)
    run_dir = out_root / spec.name
    summary_path = run_dir / "summary.json"

    if summary_path.exists() and not force_rerun:
        with open(summary_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if verbose:
            print(
                f"[Scaling] Skipping completed run '{spec.name}' "
                f"(val_loss={cached.get('best_val_total_loss', float('nan')):.4f}, "
                f"top1={cached.get('best_val_top1', float('nan')):.4f}, "
                f"acpl1={cached.get('acpl_sims1', 'n/a')})"
            )
        return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    gpu_prof = detect_gpu_profile(device)
    dev = resolve_device(device)
    mode, do_pretrain = _variant_to_mode_and_pretrain(spec.variant)
    is_dual = mode in ("dual", "shared_adapter")

    n_train = min(int(spec.train_positions), len(train_pool))
    train_ds = train_pool.subset(np.arange(n_train))

    micro_bs, accum_steps = recommend_batch_plan(
        preset=spec.preset,
        vram_gb=gpu_prof.vram_gb,
        effective_batch_size=spec.effective_batch_size,
        is_dual=is_dual,
    )
    lr = spec.lr if spec.lr is not None else DEFAULT_LR_BY_PRESET.get(spec.preset, 3e-4)

    model_cfg = ModelConfig(mode=mode, preset=spec.preset, dropout=spec.dropout)
    flops_info = estimate_flops_per_sample(model_cfg)

    if verbose:
        print(
            f"\n================ Scaling Run: {spec.name} ================\n"
            f"variant={spec.variant} (mode={mode}, pretrain={do_pretrain}) preset={spec.preset} "
            f"(d={model_cfg.d_model}, L={model_cfg.n_layers}, H={model_cfg.n_heads}) "
            f"n_train={n_train:,} bs={micro_bs}x{accum_steps} lr={lr} gpu={gpu_prof.gpu_name}"
        )

    pretrain_time = 0.0
    pretrain_peak_vram = 0.0
    jepa_metrics: dict[str, Any] = {}
    probe_metrics: dict[str, Any] = {}
    jepa_ckpt_path: str | None = None

    if do_pretrain and spec.pretrain_epochs > 0:
        pt_t0 = time.perf_counter()
        pt_cfg = PretrainConfig(
            batch_size=micro_bs,
            grad_accum_steps=accum_steps,
            epochs=spec.pretrain_epochs,
            lr=lr,
            warmup_steps=min(200, max(20, (n_train // max(1, micro_bs * accum_steps)) // 2)),
            reg_type=spec.reg_type,
            amp_dtype=spec.amp_dtype,
            compile_model=spec.compile_model,
            resume=not force_rerun,
            save_dir=str(run_dir / "jepa"),
            seed=spec.seed,
            device=device,
        )
        pt_res = train_jepa(train_ds, val_ds, model_cfg, pt_cfg, verbose=verbose)
        pretrain_time = time.perf_counter() - pt_t0
        jepa_model = pt_res["model"]
        jepa_ckpt_path = pt_res["best_ckpt"]
        if pt_res["history"]:
            last_pt = pt_res["history"][-1]
            best_pt = min(
                (h for h in pt_res["history"] if "val_loss_total" in h),
                key=lambda h: h["val_loss_total"],
                default=last_pt,
            )
            pretrain_peak_vram = max(float(h.get("peak_vram_mb", 0.0)) for h in pt_res["history"])
            jepa_metrics = {
                "jepa_val_loss": float(best_pt.get("val_loss_total", float("nan"))),
                "cls_cka_wb": float(best_pt.get("cls_cka_wb", float("nan"))),
                "cls_cos_wb": float(best_pt.get("cls_cos_wb", float("nan"))),
                "sq_cos_wb": float(best_pt.get("sq_cos_wb", float("nan"))),
                "eff_rank_w": float(best_pt.get("eff_rank_w", float("nan"))),
                "eff_rank_b": float(best_pt.get("eff_rank_b", float("nan"))),
                "val_dyn_cls_cos": float(best_pt.get("val_dyn_cls_cos", float("nan"))),
            }

        probes = run_linear_probes(
            jepa_model,
            train_ds,
            val_ds,
            device=dev,
            max_train=min(4096, len(train_ds)),
            max_val=min(1024, len(val_ds)),
        )
        probe_metrics = {
            "probe_mat_r2_ww": float(probes["material_r2_ww"]),
            "probe_mat_r2_wb": float(probes["material_r2_wb"]),
            "probe_piece_acc_wb": float(probes["piece_acc_wb"]),
            "probe_wdl_mae_wb": float(probes["wdl_score_mae_wb"]),
        }
    else:
        jepa_model = build_jepa_model(model_cfg)

    ft_t0 = time.perf_counter()
    ft_cfg = FinetuneConfig(
        batch_size=micro_bs,
        grad_accum_steps=accum_steps,
        epochs=spec.finetune_epochs,
        lr=lr,
        backbone_lr_scale=spec.backbone_lr_scale if do_pretrain else 1.0,
        warmup_steps=min(200, max(20, (n_train // max(1, micro_bs * accum_steps)) // 2)),
        retain_align_weight=spec.retain_align_weight if (do_pretrain and is_dual) else 0.0,
        color_flip_augment=spec.color_flip_augment,
        amp_dtype=spec.amp_dtype,
        compile_model=spec.compile_model,
        resume=not force_rerun,
        save_dir=str(run_dir / "player"),
        seed=spec.seed,
        device=device,
    )
    ft_res = finetune_player(jepa_model, train_ds, val_ds, ft_cfg, verbose=verbose)
    finetune_time = time.perf_counter() - ft_t0
    player = ft_res["player"]
    param_info = ft_res.get("params") or player_parameter_breakdown(player)

    eval_records = [h for h in ft_res["history"] if "val_total_loss" in h]
    best_ft = min(eval_records, key=lambda h: h["val_total_loss"]) if eval_records else {}
    ft_peak_vram = max((float(h.get("peak_vram_mb", 0.0)) for h in ft_res["history"]), default=0.0)
    mean_ft_sps = float(np.mean([h.get("samples_per_sec", 0.0) for h in ft_res["history"]])) if ft_res["history"] else 0.0

    # Estimate compute (FLOPs)
    pt_flops = float(n_train * max(0, spec.pretrain_epochs) * flops_info["pretrain_sample_flops"]) if do_pretrain else 0.0
    ft_per_sample = (
        flops_info["finetune_sample_flops_with_align"]
        if (ft_cfg.retain_align_weight > 0.0 and is_dual)
        else flops_info["finetune_sample_flops"]
    )
    ft_flops = float(n_train * spec.finetune_epochs * ft_per_sample)

    # Stockfish ACPL & Match benchmarks (when stockfish binary is installed)
    sf_bin = shutil.which(stockfish_path) or (stockfish_path if Path(stockfish_path).exists() else None)
    eval_metrics: dict[str, Any] = {}

    if sf_bin is not None and spec.eval_acpl_positions > 0:
        fens = eval_fens or build_or_load_eval_fens(
            out_root / "eval_fens.json",
            num_positions=spec.eval_acpl_positions,
            stockfish_path=sf_bin,
            seed=123,
        )
        boards = [chess.Board(f) for f in fens[: spec.eval_acpl_positions]]

        # Reload best player cleanly
        best_player, _, _ = load_player_checkpoint(ft_res["best_ckpt"], device=dev)

        eng1 = ChessJEPAEngine(best_player, EngineConfig(num_simulations=1, device=str(dev)))
        acpl1 = evaluate_acpl_with_stockfish(eng1, boards, stockfish_path=sf_bin, depth=spec.eval_acpl_depth)
        eval_metrics.update(
            {
                "acpl_sims1": round(acpl1["acpl"], 2),
                "median_cpl_sims1": round(acpl1["median_cpl"], 2),
                "best_move_acc_sims1": round(acpl1["best_move_acc"], 4),
                "good_move_rate_sims1": round(acpl1["good_move_rate_le50cp"], 4),
                "blunder_rate_sims1": round(acpl1["blunder_rate_ge200cp"], 4),
            }
        )

        if spec.eval_mcts_sims > 1:
            eng_m = ChessJEPAEngine(
                best_player, EngineConfig(num_simulations=spec.eval_mcts_sims, device=str(dev))
            )
            acpl_m = evaluate_acpl_with_stockfish(eng_m, boards, stockfish_path=sf_bin, depth=spec.eval_acpl_depth)
            eval_metrics.update(
                {
                    f"acpl_sims{spec.eval_mcts_sims}": round(acpl_m["acpl"], 2),
                    f"best_move_acc_sims{spec.eval_mcts_sims}": round(acpl_m["best_move_acc"], 4),
                    f"blunder_rate_sims{spec.eval_mcts_sims}": round(acpl_m["blunder_rate_ge200cp"], 4),
                }
            )

            if do_pretrain and spec.eval_latent_lookahead:
                eng_lat = ChessJEPAEngine(
                    best_player,
                    EngineConfig(
                        num_simulations=spec.eval_mcts_sims,
                        use_latent_lookahead=True,
                        device=str(dev),
                    ),
                )
                acpl_lat = evaluate_acpl_with_stockfish(
                    eng_lat, boards, stockfish_path=sf_bin, depth=spec.eval_acpl_depth
                )
                eval_metrics[f"acpl_latent_sims{spec.eval_mcts_sims}"] = round(acpl_lat["acpl"], 2)

        if spec.eval_match_games > 0:
            eng_match = ChessJEPAEngine(
                best_player, EngineConfig(num_simulations=max(1, spec.eval_mcts_sims), device=str(dev))
            )
            heur = benchmark_vs_heuristic(eng_match, num_games=spec.eval_match_games, seed=spec.seed)
            eval_metrics["vs_heuristic_score"] = round(heur["score"], 4)
            eval_metrics["vs_heuristic_elo_diff"] = round(heur["elo_diff"], 1)

            if spec.eval_stockfish_skill is not None or spec.eval_stockfish_elo is not None:
                sf_res = benchmark_vs_stockfish(
                    eng_match,
                    stockfish_path=sf_bin,
                    skill_level=spec.eval_stockfish_skill or 0,
                    uci_elo=spec.eval_stockfish_elo,
                    num_games=spec.eval_match_games,
                    seed=spec.seed,
                )
                eval_metrics["vs_stockfish_score"] = round(sf_res["score"], 4)
                eval_metrics["vs_stockfish_elo_diff"] = round(sf_res["elo_diff"], 1)
                eval_metrics["vs_stockfish_wins"] = sf_res["wins"]
                eval_metrics["vs_stockfish_draws"] = sf_res["draws"]
                eval_metrics["vs_stockfish_losses"] = sf_res["losses"]

        del best_player

    amp_used = resolve_amp_dtype(spec.amp_dtype, dev)
    summary: dict[str, Any] = {
        "name": spec.name,
        "variant": spec.variant,
        "mode": mode,
        "pretrained": do_pretrain,
        "preset": spec.preset,
        "d_model": model_cfg.d_model,
        "n_layers": model_cfg.n_layers,
        "n_heads": model_cfg.n_heads,
        **param_info,
        "train_positions": n_train,
        "val_positions": len(val_ds),
        "pretrain_epochs": spec.pretrain_epochs if do_pretrain else 0,
        "finetune_epochs": spec.finetune_epochs,
        "effective_batch_size": micro_bs * accum_steps,
        "micro_batch_size": micro_bs,
        "grad_accum_steps": accum_steps,
        "lr": lr,
        "amp_dtype": str(amp_used).replace("torch.", "") if amp_used is not None else "fp32",
        "gpu_name": gpu_prof.gpu_name,
        "inference_fwd_flops": flops_info["inference_fwd_flops"],
        "pretrain_flops": pt_flops,
        "finetune_flops": ft_flops,
        "total_flops": pt_flops + ft_flops,
        "pretrain_time_sec": round(pretrain_time, 2),
        "finetune_time_sec": round(finetune_time, 2),
        "total_time_sec": round(pretrain_time + finetune_time, 2),
        "finetune_samples_per_sec": round(mean_ft_sps, 1),
        "peak_vram_mb": round(max(pretrain_peak_vram, ft_peak_vram), 1),
        **jepa_metrics,
        **probe_metrics,
        "best_val_epoch": int(best_ft.get("epoch", 0)),
        "best_val_policy_ce": round(float(best_ft.get("val_policy_ce", float("nan"))), 5),
        "best_val_value_ce": round(float(best_ft.get("val_value_ce", float("nan"))), 5),
        "best_val_total_loss": round(float(best_ft.get("val_total_loss", float("nan"))), 5),
        "best_val_top1": round(float(best_ft.get("val_top1_acc", float("nan"))), 5),
        "best_val_top5": round(float(best_ft.get("val_top5_acc", float("nan"))), 5),
        "best_val_score_mae": round(float(best_ft.get("val_score_mae", float("nan"))), 5),
        **eval_metrics,
        "jepa_ckpt": jepa_ckpt_path,
        "player_ckpt": ft_res["best_ckpt"],
    }

    _write_json_atomic(summary_path, summary)

    # Free GPU memory cleanly between sweep runs
    del player, jepa_model, ft_res
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return summary


def run_scaling_sweep(
    specs: list[ScalingRunSpec],
    train_pool: TransitionDataset,
    val_ds: TransitionDataset,
    output_dir: str | Path,
    stockfish_path: str = "stockfish",
    device: str = "auto",
    force_rerun: bool = False,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run a sequence of scaling points, persisting master JSON + CSV after each run."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    max_acpl_pos = max((s.eval_acpl_positions for s in specs), default=0)
    sf_bin = shutil.which(stockfish_path) or (stockfish_path if Path(stockfish_path).exists() else None)
    eval_fens = (
        build_or_load_eval_fens(
            out_root / "eval_fens.json",
            num_positions=max_acpl_pos,
            stockfish_path=sf_bin,
            seed=123,
        )
        if (sf_bin is not None and max_acpl_pos > 0)
        else None
    )

    # Preserve any previously saved runs in this output_dir and update by name
    existing = {r["name"]: r for r in load_scaling_results(out_root)}

    for idx, spec in enumerate(specs, start=1):
        if verbose:
            print(f"\n[Sweep {idx}/{len(specs)}] {spec.name}")
        summary = run_scaling_point(
            spec=spec,
            train_pool=train_pool,
            val_ds=val_ds,
            output_dir=out_root,
            eval_fens=eval_fens,
            stockfish_path=stockfish_path,
            device=device,
            force_rerun=force_rerun,
            verbose=verbose,
        )
        existing[spec.name] = summary
        _save_master_tables(out_root, list(existing.values()))

    return list(existing.values())


# ---------------------------------------------------------------------------
# Power-Law Fitting, Large-Model Extrapolation, and Visualization
# ---------------------------------------------------------------------------


@dataclass
class PowerLawFit:
    """Fitted 1D power law y(x) = e_floor + a * x^(-alpha) with goodness-of-fit diagnostics."""

    metric: str
    x_key: str
    variant: str
    e_floor: float
    a: float
    alpha: float
    r2_log: float
    rmse: float
    n_points: int
    model_form: Literal["shifted_power_law", "log_linear"]

    def predict(self, x: float | np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return self.e_floor + self.a * np.power(arr, -self.alpha)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_power_law_1d(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    metric: str = "loss",
    x_key: str = "params",
    variant: str = "dual",
    allow_floor: bool = True,
) -> PowerLawFit:
    """Fit y(x) = E + A * x^(-alpha). Uses 2-param log-linear for <4 points and shifted power law for >=4."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xv) & np.isfinite(yv) & (xv > 0) & (yv > 0)
    xv, yv = xv[mask], yv[mask]
    if len(xv) < 2:
        raise ValueError(f"Need at least 2 valid positive points to fit power law for {variant}/{metric}, got {len(xv)}")

    # 2-parameter log-linear baseline: log(y) = log(A) - alpha * log(x)
    lx = np.log(xv)
    ly = np.log(yv)
    slope, intercept = np.polyfit(lx, ly, 1)
    if -slope < 1e-4:
        alpha_ll = 1e-4
        intercept = float(np.mean(ly) + alpha_ll * np.mean(lx))
    else:
        alpha_ll = float(-slope)
    a_ll = float(math.exp(intercept))
    pred_ll = a_ll * np.power(xv, -alpha_ll)
    rmse_ll = float(np.sqrt(np.mean((yv - pred_ll) ** 2)))
    ss_res_ll = float(np.sum((ly - np.log(np.maximum(pred_ll, 1e-12))) ** 2))
    ss_tot_ll = float(np.sum((ly - np.mean(ly)) ** 2)) + 1e-12
    r2_ll = float(1.0 - ss_res_ll / ss_tot_ll)

    best_fit = PowerLawFit(
        metric=metric,
        x_key=x_key,
        variant=variant,
        e_floor=0.0,
        a=a_ll,
        alpha=alpha_ll,
        r2_log=r2_ll,
        rmse=rmse_ll,
        n_points=len(xv),
        model_form="log_linear",
    )

    if not allow_floor or len(xv) < 4:
        return best_fit

    # 3-parameter shifted power law: y = E + A * x^(-alpha), 0 <= E <= 0.98 * min(y).
    # For any candidate E, log(y - E) = log(A) - alpha * log(x) has an exact closed-form OLS solution,
    # so coarse-to-fine 1D search over E finds the global optimum with zero external dependencies.
    y_min = float(np.min(yv))

    def _fit_given_e(e_cand: float) -> tuple[float, float, float, float]:
        shifted = np.maximum(yv - e_cand, 1e-12)
        ls = np.log(shifted)
        sl, ic = np.polyfit(lx, ls, 1)
        if -sl < 1e-4:
            alpha_c = 1e-4
            ic = float(np.mean(ls) + alpha_c * np.mean(lx))
        else:
            alpha_c = float(-sl)
        a_c = float(math.exp(ic))
        pred_c = e_cand + a_c * np.power(xv, -alpha_c)
        rmse_c = float(np.sqrt(np.mean((yv - pred_c) ** 2)))
        return rmse_c, e_cand, a_c, alpha_c

    lo, hi = 0.0, 0.98 * y_min
    best_tuple = (rmse_ll, 0.0, a_ll, alpha_ll)
    for _ in range(4):
        grid = np.linspace(lo, hi, 81)
        for e_val in grid:
            cand = _fit_given_e(float(e_val))
            if cand[0] < best_tuple[0]:
                best_tuple = cand
        span = (hi - lo) / 20.0
        lo = max(0.0, best_tuple[1] - span)
        hi = min(0.98 * y_min, best_tuple[1] + span)

    rmse_sp, e_opt, a_opt, alpha_opt = best_tuple
    if rmse_sp < rmse_ll * 0.95 and e_opt > 1e-6:
        pred_sp = e_opt + a_opt * np.power(xv, -alpha_opt)
        ss_res_sp = float(np.sum((ly - np.log(np.maximum(pred_sp, 1e-12))) ** 2))
        r2_sp = float(1.0 - ss_res_sp / ss_tot_ll)
        return PowerLawFit(
            metric=metric,
            x_key=x_key,
            variant=variant,
            e_floor=e_opt,
            a=a_opt,
            alpha=alpha_opt,
            r2_log=r2_sp,
            rmse=rmse_sp,
            n_points=len(xv),
            model_form="shifted_power_law",
        )

    return best_fit


@dataclass
class ChinchillaFit:
    """Joint parametric scaling surface L(N, D) = E + A * N^(-alpha) + B * D^(-beta)."""

    variant: str
    metric: str
    e_floor: float
    a: float
    alpha: float
    b: float
    beta: float
    rmse: float
    n_points: int
    optimal_n_exp: float  # N* proportional to C^(beta / (alpha + beta))
    optimal_d_exp: float  # D* proportional to C^(alpha / (alpha + beta))

    def predict(self, n_params: float | np.ndarray, d_positions: float | np.ndarray) -> np.ndarray:
        n_arr = np.asarray(n_params, dtype=np.float64)
        d_arr = np.asarray(d_positions, dtype=np.float64)
        return self.e_floor + self.a * np.power(n_arr, -self.alpha) + self.b * np.power(d_arr, -self.beta)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_chinchilla_surface(
    runs: list[dict[str, Any]],
    variant: str,
    metric: str = "best_val_total_loss",
    param_key: str = "params_active_per_move",
) -> ChinchillaFit | None:
    """Fit L(N, D) = E + A*N^(-alpha) + B*D^(-beta) across a (params, data) grid for one variant."""
    sub = [
        r
        for r in runs
        if r.get("variant") == variant
        and r.get(metric) is not None
        and math.isfinite(float(r[metric]))
        and float(r[metric]) > 0
    ]
    if len(sub) < 5:
        return None
    n_vals = np.array([float(r[param_key]) for r in sub], dtype=np.float64)
    d_vals = np.array([float(r["train_positions"]) for r in sub], dtype=np.float64)
    y_vals = np.array([float(r[metric]) for r in sub], dtype=np.float64)

    if len(np.unique(n_vals)) < 2 or len(np.unique(d_vals)) < 2:
        return None

    n_scale = float(np.exp(np.mean(np.log(n_vals))))
    d_scale = float(np.exp(np.mean(np.log(d_vals))))
    y_min = float(np.min(y_vals))
    spread = max(0.1, float(np.mean(y_vals) - 0.5 * y_min))

    try:
        from scipy.optimize import least_squares

        def _residuals(theta: np.ndarray) -> np.ndarray:
            e_v, log_a_s, log_alpha, log_b_s, log_beta = theta
            pred = (
                e_v
                + math.exp(log_a_s) * np.power(n_vals / n_scale, -math.exp(log_alpha))
                + math.exp(log_b_s) * np.power(d_vals / d_scale, -math.exp(log_beta))
            )
            return (pred - y_vals) / np.maximum(y_vals, 1e-6)

        p0 = np.array([0.5 * y_min, math.log(0.5 * spread), math.log(0.15), math.log(0.5 * spread), math.log(0.15)])
        lower = np.array([0.0, -15.0, math.log(0.01), -15.0, math.log(0.01)])
        upper = np.array([0.95 * y_min, 15.0, math.log(1.5), 15.0, math.log(1.5)])

        res = least_squares(_residuals, p0, bounds=(lower, upper), max_nfev=4000)
        if not res.success:
            return None
        e_opt = float(res.x[0])
        alpha_opt = float(math.exp(res.x[2]))
        beta_opt = float(math.exp(res.x[4]))
        a_opt = float(math.exp(res.x[1]) * (n_scale**alpha_opt))
        b_opt = float(math.exp(res.x[3]) * (d_scale**beta_opt))
    except ImportError:
        # Pure PyTorch fallback when scipy is not installed
        n_t = torch.tensor(n_vals / n_scale, dtype=torch.float64)
        d_t = torch.tensor(d_vals / d_scale, dtype=torch.float64)
        y_t = torch.tensor(y_vals, dtype=torch.float64)

        raw_e = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        log_a_s = torch.tensor(math.log(0.5 * spread), dtype=torch.float64, requires_grad=True)
        log_alpha = torch.tensor(math.log(0.15), dtype=torch.float64, requires_grad=True)
        log_b_s = torch.tensor(math.log(0.5 * spread), dtype=torch.float64, requires_grad=True)
        log_beta = torch.tensor(math.log(0.15), dtype=torch.float64, requires_grad=True)

        opt = torch.optim.Adam([raw_e, log_a_s, log_alpha, log_b_s, log_beta], lr=0.05)
        for _ in range(1500):
            opt.zero_grad()
            e_v = 0.95 * y_min * torch.sigmoid(raw_e)
            al = torch.clamp(torch.exp(log_alpha), 0.01, 1.5)
            be = torch.clamp(torch.exp(log_beta), 0.01, 1.5)
            pred_t = e_v + torch.exp(log_a_s) * torch.pow(n_t, -al) + torch.exp(log_b_s) * torch.pow(d_t, -be)
            loss = ((pred_t - y_t) / torch.clamp(y_t, min=1e-6)).pow(2).mean()
            loss.backward()
            opt.step()

        e_opt = float((0.95 * y_min * torch.sigmoid(raw_e)).item())
        alpha_opt = float(torch.clamp(torch.exp(log_alpha), 0.01, 1.5).item())
        beta_opt = float(torch.clamp(torch.exp(log_beta), 0.01, 1.5).item())
        a_opt = float(math.exp(float(log_a_s.item())) * (n_scale**alpha_opt))
        b_opt = float(math.exp(float(log_b_s.item())) * (d_scale**beta_opt))

    pred = e_opt + a_opt * np.power(n_vals, -alpha_opt) + b_opt * np.power(d_vals, -beta_opt)
    rmse = float(np.sqrt(np.mean((y_vals - pred) ** 2)))
    denom = alpha_opt + beta_opt
    return ChinchillaFit(
        variant=variant,
        metric=metric,
        e_floor=e_opt,
        a=a_opt,
        alpha=alpha_opt,
        b=b_opt,
        beta=beta_opt,
        rmse=rmse,
        n_points=len(sub),
        optimal_n_exp=float(beta_opt / denom),
        optimal_d_exp=float(alpha_opt / denom),
    )


def extrapolate_large_models(
    runs: list[dict[str, Any]],
    target_active_params: list[int] | None = None,
    target_positions_ratio: float = 0.2,
    a100_tflops_effective: float = 120.0,
) -> dict[str, Any]:
    """Fit scaling laws across completed runs and extrapolate performance + GPU hours to large models."""
    targets = target_active_params or [10_000_000, 50_000_000, 100_000_000, 300_000_000, 1_000_000_000]
    variants = sorted({r["variant"] for r in runs})

    report: dict[str, Any] = {
        "variants": {},
        "target_active_params": targets,
    }

    for variant in variants:
        v_runs = [r for r in runs if r.get("variant") == variant]
        if not v_runs:
            continue

        # Identify the max-data slice for clean 1D parameter scaling
        max_d = max(int(r["train_positions"]) for r in v_runs)
        param_slice = sorted(
            [r for r in v_runs if int(r["train_positions"]) == max_d],
            key=lambda r: float(r["params_active_per_move"]),
        )

        # Identify the most-populated preset for 1D data scaling
        preset_counts: dict[str, int] = {}
        for r in v_runs:
            preset_counts[r["preset"]] = preset_counts.get(r["preset"], 0) + 1
        anchor_preset = max(preset_counts.items(), key=lambda kv: kv[1])[0]
        data_slice = sorted(
            [r for r in v_runs if r["preset"] == anchor_preset],
            key=lambda r: int(r["train_positions"]),
        )

        fits_1d: dict[str, dict[str, Any]] = {}
        for metric in ("best_val_total_loss", "best_val_policy_ce", "best_val_value_ce", "acpl_sims1", "acpl_sims32"):
            xs = [float(r["params_active_per_move"]) for r in param_slice if r.get(metric) is not None]
            ys = [float(r[metric]) for r in param_slice if r.get(metric) is not None]
            if len(xs) >= 2 and len(set(xs)) >= 2:
                fit = fit_power_law_1d(xs, ys, metric=metric, x_key="params_active_per_move", variant=variant)
                fits_1d[f"param_{metric}"] = fit.to_dict()

            dxs = [float(r["train_positions"]) for r in data_slice if r.get(metric) is not None]
            dys = [float(r[metric]) for r in data_slice if r.get(metric) is not None]
            if len(dxs) >= 2 and len(set(dxs)) >= 2:
                dfit = fit_power_law_1d(dxs, dys, metric=metric, x_key="train_positions", variant=variant)
                fits_1d[f"data_{metric}"] = dfit.to_dict()

        chinchilla = fit_chinchilla_surface(v_runs, variant=variant, metric="best_val_total_loss")

        # Extrapolation table for large models
        projections: list[dict[str, Any]] = []
        for n_target in targets:
            # Rule-of-thumb training positions scaled cleanly with model size (1 position = 65 tokens)
            # e.g., 10M params -> 2M positions (~130M tokens), 100M params -> 20M positions (~1.3B tokens)
            d_target = max(max_d, int(n_target * target_positions_ratio))
            row: dict[str, Any] = {
                "target_active_params": n_target,
                "assumed_train_positions": d_target,
            }
            if chinchilla is not None:
                row["pred_val_total_loss_joint"] = round(float(chinchilla.predict(n_target, d_target)), 4)

            for m_key in ("best_val_total_loss", "best_val_policy_ce", "acpl_sims1", "acpl_sims32"):
                f_dict = fits_1d.get(f"param_{m_key}")
                if f_dict is not None:
                    val = float(f_dict["e_floor"] + f_dict["a"] * (n_target ** (-f_dict["alpha"])))
                    row[f"pred_{m_key}_at_d{max_d // 1000}k"] = round(val, 4)

            # Rough compute estimate for 10 epochs (65 tokens/pos, 6 FLOPs/param/token; Dual JEPA ~= 3.5x single)
            tokens = float(d_target * 10 * 65)
            mult = 3.5 if variant == "dual" else 1.0
            est_flops = 6.0 * float(n_target) * tokens * mult
            a100_hours = est_flops / (a100_tflops_effective * 1e12 * 3600.0)
            row["est_train_flops_10ep"] = float(f"{est_flops:.3e}")
            row["est_a100_hours_10ep"] = round(a100_hours, 2)
            projections.append(row)

        report["variants"][variant] = {
            "num_runs": len(v_runs),
            "param_scaling_max_data": max_d,
            "data_scaling_anchor_preset": anchor_preset,
            "fits_1d": fits_1d,
            "chinchilla_fit": chinchilla.to_dict() if chinchilla is not None else None,
            "projections": projections,
        }

    return report


def plot_scaling_curves(
    runs: list[dict[str, Any]],
    report: dict[str, Any],
    output_dir: str | Path,
) -> list[str]:
    """Generate scaling overview and large-model extrapolation figures as PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    colors = {
        "dual": "#2563eb",
        "scratch_single": "#dc2626",
        "shared_adapter": "#059669",
        "single": "#7c3aed",
        "scratch_dual": "#ea580c",
    }
    labels = {
        "dual": "Dual JEPA (Pretrained)",
        "scratch_single": "Supervised Scratch (Single)",
        "shared_adapter": "Shared+Adapter JEPA",
        "single": "Single JEPA",
        "scratch_dual": "Supervised Scratch (Dual)",
    }

    variants = sorted({r["variant"] for r in runs})

    # Figure 1: 2x2 Scaling Overview
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
    ax_p, ax_d, ax_c, ax_acpl = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for v in variants:
        v_runs = [r for r in runs if r["variant"] == v]
        col = colors.get(v, "#334155")
        lbl = labels.get(v, v)

        max_d = max(int(r["train_positions"]) for r in v_runs)
        p_slice = sorted([r for r in v_runs if int(r["train_positions"]) == max_d], key=lambda r: r["params_active_per_move"])
        if p_slice:
            xs = [r["params_active_per_move"] for r in p_slice]
            ys = [r["best_val_total_loss"] for r in p_slice]
            ax_p.plot(xs, ys, "o-", color=col, linewidth=2, markersize=6, label=f"{lbl} (D={max_d:,})")

            acpl_pts = [(r["params_active_per_move"], r["acpl_sims1"]) for r in p_slice if r.get("acpl_sims1") is not None]
            if acpl_pts:
                ax_acpl.plot(
                    [p[0] for p in acpl_pts],
                    [p[1] for p in acpl_pts],
                    "o-",
                    color=col,
                    linewidth=2,
                    markersize=6,
                    label=f"{lbl} (sims=1)",
                )

        # Data scaling slice
        preset_counts: dict[str, int] = {}
        for r in v_runs:
            preset_counts[r["preset"]] = preset_counts.get(r["preset"], 0) + 1
        anchor = max(preset_counts.items(), key=lambda kv: kv[1])[0]
        d_slice = sorted([r for r in v_runs if r["preset"] == anchor], key=lambda r: r["train_positions"])
        if len(d_slice) >= 2:
            ax_d.plot(
                [r["train_positions"] for r in d_slice],
                [r["best_val_total_loss"] for r in d_slice],
                "s-",
                color=col,
                linewidth=2,
                markersize=6,
                label=f"{lbl} ({anchor})",
            )

        # Compute frontier (all runs)
        c_slice = sorted(v_runs, key=lambda r: r["total_flops"])
        ax_c.scatter(
            [r["total_flops"] for r in c_slice],
            [r["best_val_total_loss"] for r in c_slice],
            color=col,
            alpha=0.85,
            s=48,
            label=lbl,
        )

    ax_p.set_xscale("log")
    ax_p.set_title("Parameter Scaling (Fixed Max Data)")
    ax_p.set_xlabel("Active Parameters per Move (N)")
    ax_p.set_ylabel("Validation Loss (Policy CE + Value CE)")
    ax_p.grid(True, which="both", alpha=0.25)
    ax_p.legend(fontsize=8)

    ax_d.set_xscale("log")
    ax_d.set_title("Data Scaling (Fixed Model Preset)")
    ax_d.set_xlabel("Training Positions (D)")
    ax_d.set_ylabel("Validation Loss (Policy CE + Value CE)")
    ax_d.grid(True, which="both", alpha=0.25)
    ax_d.legend(fontsize=8)

    ax_c.set_xscale("log")
    ax_c.set_title("Compute Frontier (Total Training FLOPs)")
    ax_c.set_xlabel("Estimated Total Training FLOPs (Pretrain + Finetune)")
    ax_c.set_ylabel("Validation Loss (Policy CE + Value CE)")
    ax_c.grid(True, which="both", alpha=0.25)
    ax_c.legend(fontsize=8)

    ax_acpl.set_xscale("log")
    ax_acpl.set_title("Playing Strength Scaling (Stockfish ACPL, Lower is Better)")
    ax_acpl.set_xlabel("Active Parameters per Move (N)")
    ax_acpl.set_ylabel("Average Centipawn Loss (cp)")
    ax_acpl.grid(True, which="both", alpha=0.25)
    if ax_acpl.get_legend_handles_labels()[0]:
        ax_acpl.legend(fontsize=8)
    else:
        ax_acpl.text(0.5, 0.5, "Run with Stockfish installed\nto populate ACPL scaling", ha="center", va="center", transform=ax_acpl.transAxes)

    fig.suptitle("Chess JEPA Scaling Study: Dual-Side JEPA vs Supervised From-Scratch", fontsize=13, fontweight="bold")
    fig.tight_layout()
    overview_path = out_root / "scaling_overview.png"
    fig.savefig(overview_path)
    plt.close(fig)
    saved_paths.append(str(overview_path))

    # Figure 2: Extrapolation to 1B Active Parameters
    fig2, ax2 = plt.subplots(figsize=(9, 5.5), dpi=140)
    x_grid = np.geomspace(1e5, 1e9, 200)
    plotted_any = False

    for v in variants:
        v_rep = report.get("variants", {}).get(v)
        if not v_rep:
            continue
        col = colors.get(v, "#334155")
        lbl = labels.get(v, v)
        max_d = v_rep["param_scaling_max_data"]
        p_slice = [r for r in runs if r["variant"] == v and int(r["train_positions"]) == max_d]
        if p_slice:
            ax2.scatter(
                [r["params_active_per_move"] for r in p_slice],
                [r["best_val_total_loss"] for r in p_slice],
                color=col,
                s=65,
                zorder=5,
                label=f"{lbl} observed",
            )
            plotted_any = True

        fit_d = v_rep.get("fits_1d", {}).get("param_best_val_total_loss")
        if fit_d is not None:
            y_pred = fit_d["e_floor"] + fit_d["a"] * np.power(x_grid, -fit_d["alpha"])
            rmse = float(fit_d["rmse"])
            ax2.plot(
                x_grid,
                y_pred,
                "--",
                color=col,
                linewidth=2,
                label=f"{lbl} fit (alpha={fit_d['alpha']:.3f}, E={fit_d['e_floor']:.2f})",
            )
            ax2.fill_between(x_grid, np.maximum(0.0, y_pred - rmse), y_pred + rmse, color=col, alpha=0.12)
            plotted_any = True

    if plotted_any:
        ax2.set_xscale("log")
        ax2.set_title("Power-Law Extrapolation to 100M–1B Active Parameters")
        ax2.set_xlabel("Active Parameters per Move (N)")
        ax2.set_ylabel("Validation Loss (Policy CE + Value CE)")
        ax2.grid(True, which="both", alpha=0.25)
        ax2.legend(fontsize=8)
        fig2.tight_layout()
        extrap_path = out_root / "scaling_extrapolation.png"
        fig2.savefig(extrap_path)
        saved_paths.append(str(extrap_path))
    plt.close(fig2)

    return saved_paths
