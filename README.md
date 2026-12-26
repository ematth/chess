# Chess JEPA — Dual-Side Convergent Chess Model

A low-parameter ML chess research codebase implementing a **Dual-Side Convergent Joint Embedding Predictive Architecture (JEPA)** where a White model ($E_W, P_W$) and a Black model ($E_B, P_B$) converge on a shared latent board representation before fine-tuning into a compact playable chess engine.

## Core Architecture

- **Board Representation (`encoding.py`)**: 65 tokens (`[CLS]` + 64 square tokens) with piece embeddings, 2D square embeddings, direct en passant square markers, global state features (side to move, castling rights, halfmove clock), and exact `board.mirror()` color-flip symmetry.
- **2D Relative Positional Bias (`models.py`)**: Chess-aware 15×15 rank/file offset attention bias (captures ranks, files, diagonals, and knight jumps with <1.4k parameters).
- **Three Model Modes**:
  - `dual`: Independent encoders $E_W, E_B$ + action predictors $P_W, P_B$ converging on an objective shared latent space.
  - `shared_adapter`: Shared Transformer trunk + lightweight color-specific LoRA/FiLM adapters (~2–4% overhead) + dual predictors.
  - `single`: Canonical flipped-board single-encoder baseline.
- **Pretraining Losses (`losses.py`)**:
  - Cross-side transition JEPA: $P_W(E_W(s_t), a_W) \to \text{sg}[E_B(s_{t+1})]$ and $P_B(E_B(s_t), a_B) \to \text{sg}[E_W(s_{t+1})]$.
  - Same-board alignment: $\|E_W(s) - E_B(s)\|_2^2$ on both `[CLS]` and 64 square tokens.
  - Cross-side masked-square JEPA: predict opponent's unmasked square embeddings from masked boards.
  - Anti-collapse: **VICReg** (variance + covariance), **SIGReg** (LeJEPA sliced Epps-Pulley Gaussian test), or both, plus optional EMA target encoders.
- **Compact Player Heads & Compression (`models.py`, `finetune.py`)**:
  - Shared **Bilinear Spatial Policy Head** covering all 4,228 legal chess moves (4,096 base + 132 underpromotions) in ~35k–80k params.
  - Objective **WDL Value Head** (`[BlackWin, Draw, WhiteWin]`).
  - **Dual → Single Distillation**: Compresses a converged Dual JEPA player into a single canonical encoder (~50% fewer encoder parameters).
- **Search & Interfaces (`engine.py`, `eval_match.py`)**:
  - PUCT MCTS grounded in `python-chess` legal move generation.
  - Optional **JEPA Latent Lookahead** (`--latent-lookahead`) using $P_W / P_B$ for batched 1-ply imagination.
  - Interactive CLI (`play`) and standard **UCI** engine loop (`uci`).

## Quickstart

```bash
# Install environment (Python 3.12 + PyTorch w/ MPS on Apple Silicon)
uv sync --python 3.12 --extra dev

# Run tests
uv run pytest -v

# 1. Build dataset (from PGNs, JSONL with Stockfish evals, or fast built-in tactical games)
uv run chess-jepa generate-data --output data/games.npz --pgn path/to/lichess.pgn --max-positions 200000 --min-elo 2000
# Or bootstrap offline:
uv run chess-jepa generate-data --output data/bootstrap.npz --num-games 500

# 2. Pretrain Dual-Side Convergent JEPA (uses MPS automatically on Apple Silicon)
uv run chess-jepa pretrain --data data/bootstrap.npz --mode dual --preset tiny --reg vicreg --epochs 20 --save-dir runs/dual_tiny

# 3. Evaluate frozen representations (same-side W->W and cross-side W->B transfer probes)
uv run chess-jepa probe --data data/bootstrap.npz --ckpt runs/dual_tiny/best.pt

# 4. Fine-tune into a playable engine
uv run chess-jepa finetune --data data/bootstrap.npz --jepa-ckpt runs/dual_tiny/best.pt --epochs 20 --save-dir runs/dual_player

# 5. Optional: distill Dual player into a single canonical encoder (~50% fewer params)
uv run chess-jepa distill --data data/bootstrap.npz --teacher-ckpt runs/dual_player/best_player.pt --save-dir runs/distilled

# 6. Run full 4-way ablation (dual vs shared_adapter vs single vs scratch)
uv run chess-jepa ablate --data data/bootstrap.npz --preset tiny --pretrain-epochs 15 --finetune-epochs 15

# 7. Play or benchmark (supports random, heuristic, or local Stockfish binary)
uv run chess-jepa match --ckpt runs/dual_player/best_player.pt --opponent heuristic --games 10 --sims 64
uv run chess-jepa play --ckpt runs/dual_player/best_player.pt --sims 64
uv run chess-jepa uci --ckpt runs/dual_player/best_player.pt --sims 64
```

## Google Colab Pro GPU Scaling Pipeline

To scale from small models/datasets (`micro`, 10k positions) up to large models/datasets (`medium`/`large`/`xlarge`, 1M+ Stockfish-evaluated positions) and extrapolate power laws to 100M–1B parameter engines:

1. **Model Presets (`config.py`)**: `micro` (d=64, L=2), `tiny` (d=128, L=4), `small` (d=192, L=6), `medium` (d=256, L=8), `large` (d=384, L=12), and `xlarge` (d=512, L=16).
2. **GPU Acceleration & Crash Resilience**: Automatic CUDA `bf16`/`fp16` AMP + TF32, vectorized contiguous batch loading (`FastBatchLoader`), gradient accumulation tuned to GPU VRAM (L4 24GB / A100 40–80GB / T4 16GB), and epoch-level resumable checkpoints (`latest.pt`, `latest_player.pt`, `summary.json`) saved directly to Google Drive.
3. **HuggingFace Lichess Evaluations Loader**: Stream millions of deduplicated depth-14+ Stockfish evaluations directly from `Lichess/chess-position-evaluations` with built-in White/Black perspective verification.

### Run on Colab Pro

1. Push this repo to GitHub.
2. Open [`notebooks/colab_scaling_pipeline.ipynb`](notebooks/colab_scaling_pipeline.ipynb) in Google Colab (`Runtime -> Change runtime type -> A100 or L4 GPU`).
3. Set `GITHUB_REPO_URL` in Cell 1 and run top-to-bottom (`run_profile="pilot"` for a ~30 min check, then `"full"` for the 1M-position / `large`-model sweep).

### CLI Equivalents

```bash
# Stream 1M Stockfish depth-14+ evaluations from HuggingFace Lichess dataset
uv run chess-jepa generate-data --hf-lichess --max-positions 1000000 --min-depth 14 --workers 8 --output data/lichess_1m.npz

# Run a resumable parameter + data scaling sweep (Dual JEPA vs Supervised Scratch)
uv run chess-jepa scale-sweep --data data/lichess_1m.npz --presets micro tiny small medium large --data-sizes 50000 200000 1000000 --save-dir runs/scaling

# Refit scaling laws & regenerate power-law extrapolation plots
uv run chess-jepa scale-analyze --save-dir runs/scaling
```
