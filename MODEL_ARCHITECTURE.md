# Model Architecture: Chess JEPA

## TL;DR (30-Second Overview)
- **What it does:** Takes a chess position (64 squares plus turn, castling, en passant, and move-clock flags) and outputs move probabilities over all 4,228 legal chess moves plus an objective Win/Draw/Loss evaluation.
- **Architecture family & core twist:** A **Dual-Side Convergent JEPA** (*Joint Embedding Predictive Architecture* — learns by predicting future internal board summaries instead of raw pixels or tokens). Two separate Transformer encoders—one for White ($E_W$) and one for Black ($E_B$)—predict *each other's* next-board representation after a move until both agree on one shared latent (compressed internal) board language.
- **Stages & modes:** Supports three backbone modes (`dual`, `shared_adapter`, `single`) across 6 size presets (`micro` to `xlarge`). Training runs in up to three stages: **Self-Supervised JEPA Pretraining** -> **Policy + Value Fine-Tuning** -> optional **Dual-to-Single Distillation**, followed by **PUCT MCTS** (*Monte Carlo Tree Search* — tree search guided by neural move priors and value estimates) at play time.
- **Key source files:** `src/chess_jepa/models.py`, `src/chess_jepa/encoding.py`, `src/chess_jepa/losses.py`, `src/chess_jepa/config.py`, `src/chess_jepa/train_jepa.py`, `src/chess_jepa/finetune.py`, `src/chess_jepa/engine.py`.

---

## 1. End-to-End Data Flow

Chess JEPA uses different pieces of the network during **pretraining** versus **playing a game**. Both paths share the same board tokenization and Transformer encoders.

```mermaid
flowchart TD
    subgraph Pretrain["Stage 1: Self-Supervised Pretraining (Dual Mode — symmetric for Black turns)"]
        s_t["Board s_t (64 sq + 7 global + EP)"] --> ew["Encoder E_W [B, 65, D]"]
        s_t --> eb["Encoder E_B [B, 65, D]"]
        ew <-->|"Same-Board Alignment MSE"| eb
        ew --> pw["ActionPredictor P_W + Move a_W [B, 65, D]"]
        s_next["Next Board s_t+1"] --> eb_tgt["Target Encoder E_B (stop-grad) [B, 65, D]"]
        pw --> dyn["Cross-Side Transition MSE"]
        eb_tgt --> dyn
        ew --> reg["VICReg / SIGReg Anti-Collapse"]
        eb --> reg
    end

    subgraph Play["Stage 2 & Inference: ChessPlayer + Search"]
        board["Board s + Side-to-Move"] --> route{"Turn Router (encode_by_turn)"}
        route -->|"White turn"| ew2["Encoder E_W [B, 65, D]"]
        route -->|"Black turn"| eb2["Encoder E_B [B, 65, D]"]
        ew2 --> lat["Shared Latent z ([CLS] + 64 sq)"]
        eb2 --> lat
        lat --> pol["BilinearPolicyHead [B, 4228]"]
        lat --> val["WDLValueHead [B, 3]"]
        lat -.->|"Optional: top-K moves via P_W / P_B"| look["Latent Lookahead Value"]
        pol --> mcts["PUCT MCTS Search -> Best Move"]
        val --> mcts
        look -.->|"0.3 blend"| mcts
    end
```

During **pretraining**, both $E_W$ and $E_B$ encode the current board $s_t$. Whichever side moves next feeds its latent board state plus the move into its **ActionPredictor** ($P_W$ or $P_B$) to guess the *opponent* encoder's summary of the next board $s_{t+1}$, while alignment and anti-collapse losses keep both encoders synchronized and informative. At **play time**, only the moving side's encoder runs, feeding two compact heads—one for move selection and one for Win/Draw/Loss evaluation—inside a tree search loop.

---

## 2. Inputs, Representation & Shape Cheatsheet

### Dimension Key
| Symbol | Meaning | Default (`tiny` preset) |
| :--- | :--- | :--- |
| `B` | Batch size (number of board positions processed together) | `128` (training), `1` (MCTS eval) |
| `L` | Sequence length: 1 `[CLS]` summary token + 64 board squares | `65` |
| `D` | Model hidden width (`d_model`, numbers per token) | `128` (`64` to `512` across presets) |
| `H` | Number of attention heads (`n_heads`) | `4` (`4`, `6`, or `8`) |
| `d_h` | Width per attention head (`D / H`) | `32` (`16`, `32`, or `64`) |
| `D_p` | Predictor width (`predictor_dim`) | `128` (`64` to `320`) |
| `d_p` | Policy head bilinear projection width (`max(64, D // 2)`) | `64` (`64` to `256`) |
| `A` | Total policy action space (`4,096` base + `132` underpromotions) | `4228` |

### How Raw Chess Positions Become Tensors
- **Code:** `src/chess_jepa/encoding.py::encode_board`, `encode_move_factored`, `move_to_policy_index`, `flip_encoded_torch`
- **In plain words:** Every chess board becomes 64 integer piece IDs, a 7-number global state vector, and one integer pointing to the en passant target square (if any).
- **Exact layout & implementation choices:**
  - **Piece vocabulary (`PIECE_VOCAB_SIZE = 14`):** `0` = empty square, `1..6` = White `P, N, B, R, Q, K`, `7..12` = Black `p, n, b, r, q, k`, and `13` = `[MASK]` (used only during masked-square pretraining).
  - **Global state vector (`GLOBAL_FEAT_DIM = 7`, `float32`):** `[is_white_turn, white_kingside_castle, white_queenside_castle, black_kingside_castle, black_queenside_castle, min(halfmove_clock, 100) / 100.0, has_en_passant]`. Capping and scaling the 50-move halfmove clock to `[0, 1]` keeps all global features on a comparable numeric scale *(inferred)*.
  - **En passant square (`ep_square`):** Stored as `0..63` when legal, or `64` (`NO_EP_SQUARE`) when absent, so the encoder can tag that exact square token directly rather than making the network infer it from a global flag alone.
  - **Two move encodings for two jobs:**
    1. **Factored move `(from_sq, to_sq, promo_idx)`** for `ActionPredictor`, where `from_sq, to_sq` are in `0..63` and `promo_idx` is in `0..4` (`None, N, B, R, Q`).
    2. **Flat policy index `0..4227`** for `BilinearPolicyHead`: indices `0..4095` equal `from_sq * 64 + to_sq` (covering all normal moves *and* Queen promotions, inferred whenever a pawn lands on rank 1 or 8), while `4096..4227` list the 132 Knight/Bishop/Rook underpromotions. Splitting Queen promotions from rare underpromotions keeps the policy space tiny while remaining 100% lossless over legal chess moves.
  - **Exact color-flip symmetry (`board.mirror()`):** Flipping a board vertically uses bitwise XOR `sq ^ 56` (`rank r -> 7 - r`), swaps piece tokens `1..6 <-> 7..12` via `PIECE_COLOR_SWAP`, swaps castling rights and side-to-move in `global_feats`, remaps policy indices via `POLICY_FLIP_PERM`, and reverses `[BlackWin, Draw, WhiteWin]` to `[WhiteWin, Draw, BlackWin]`. Precomputed flip tensors are cached per device (`_FLIP_CACHE`) to avoid repeated CPU-to-GPU transfers.

---

## 3. Building Blocks (In Data-Flow Order)

### 3.1 `ChessEncoder` — Turning a Board into 65 Context-Aware Vectors
- **Code:** `src/chess_jepa/models.py::ChessEncoder`, `EncoderOutput`
- **Tensor shape:** `(squares [B, 64], global_feats [B, 7], ep_square [B]) -> EncoderOutput(cls [B, D], squares [B, 64, D], tokens [B, 65, D])`
- **Key config:** `d_model`, `n_layers`, `n_heads`, `mlp_ratio=4.0`, `dropout=0.0`, `use_2d_rel_bias=True`, `use_side_adapters`

**In plain words:** Reads the raw board and produces one summary vector for the whole position (`[CLS]`) plus one updated vector for each of the 64 squares that knows about every other piece on the board.

**How it works:**
1. Looks up each square's piece embedding (`piece_emb`, 14 × `D`) and adds a learned square-position embedding (`square_pos_emb`, 64 × `D`) to get 64 initial square tokens `[B, 64, D]`.
2. If any board in the batch has a legal en passant square (`ep_square < 64`), adds a single learned vector `ep_marker` (`[D]`) directly onto that specific square's token.
3. Builds token 0—the **`[CLS]` token** (*classification/summary token* — an extra scratchpad vector prepended to the sequence so global information has a dedicated home)—by adding a learned `cls_token` to a 2-layer **MLP** (*Multi-Layer Perceptron* — two linear layers with a nonlinear activation between them) projection of `global_feats` (`7 -> D -> GELU -> D`).
4. Concatenates `[CLS]` and the 64 square tokens into `[B, 65, D]`, passes them through `n_layers` copies of `ChessTransformerBlock` (sharing one `RelPos2DBias` bias tensor across all layers), and applies a final **LayerNorm** (*Layer Normalization* — rescales each token vector to mean 0 and variance 1 for stable downstream outputs).

**Implementation details & why:**
- **Direct spatial en passant tagging:** Instead of putting the en passant square only into `global_feats`, adding `ep_marker` directly onto the target square lets self-attention immediately link neighboring pawns to that square *(inferred)*. Notice `sq_tok = sq_tok.clone()` before in-place indexing so PyTorch **autograd** (*automatic differentiation* — tracks tensor operations for backpropagation) stays safe.
- **Small normal initialization (`std=0.02`):** `piece_emb`, `square_pos_emb`, `cls_token`, and `ep_marker` are initialized from $\mathcal{N}(0, 0.02^2)$, matching standard Vision Transformer / GPT scale so initial token magnitudes do not saturate attention softmax *(inferred)*.
- **Structured `EncoderOutput` container:** Explicitly splits token `0` (`cls`) from tokens `1..64` (`squares`) so every loss and head can target global summaries and per-square spatial features separately without error-prone slicing.
- **Non-persistent square index buffer:** `sq_indices` (`0..63`) is registered with `persistent=False`, so it moves to GPU automatically with `.to(device)` without cluttering checkpoint files.

---

### 3.2 `RelPos2DBias` — Chess-Geometry Attention Cheat Sheet
- **Code:** `src/chess_jepa/models.py::RelPos2DBias`
- **Tensor shape:** `() -> [1, H, 65, 65]`
- **Key config:** `n_heads`, `use_2d_rel_bias=True`

**In plain words:** Gives every attention head a small learnable lookup table of bonuses and penalties based on the exact 2D step `(rank difference, file difference)` between any two squares on the 8×8 board.

**How it works:**
1. Precomputes the rank offset `dr = rank_i - rank_j + 7` (`0..14`) and file offset `df = file_i - file_j + 7` (`0..14`) for every pair of the 64 squares, flattening `(dr, df)` into `rel_idx` in `0..224` (`15 × 15 = 225` unique relative displacements).
2. Looks up a learned scalar per attention head from `rel_table` (`[225, H]`) to produce a `[H, 64, 64]` bias matrix.
3. Places that matrix into the `1:, 1:` slice of a `[H, 65, 65]` attention bias tensor and fills the `[CLS]` row and column using three separate per-head parameters: `cls_to_sq`, `sq_to_cls`, and `cls_to_cls`.

*Intuition:* Think of `RelPos2DBias` as a translation-invariant chess ruler. Every `(dr=+2, df=+1)` pair shares the exact same parameter—so one attention head can specialize in knight jumps, another in diagonals (`|dr| == |df|`), and another in ranks or files, anywhere on the board.

**Implementation details & why:**
- **Tiny parameter count:** Costs only `228 × H` parameters (`912` for `micro`/`tiny`, `1,368` for `small`/`large`, `1,824` for `medium`/`xlarge`), shared across all layers of an encoder (or predictor).
- **Zero initialization:** `rel_table` and the `[CLS]` biases start at `0.0`, so at step 0 attention relies purely on piece and square content and gradually learns chess geometry during training *(inferred)*.
- **Separate `[CLS]` parameters:** Because `[CLS]` has no 2D board coordinate, giving it dedicated `cls_to_sq`, `sq_to_cls`, and `cls_to_cls` scalars prevents conflating global board summary queries with square-to-square geometry.
- **One shared table per stack vs. per-layer tables:** `ChessEncoder` and `ActionPredictor` each create *one* `RelPos2DBias` instance and pass its output to every block in the stack, saving parameters and enforcing one shared spatial bias per head index across depth *(inferred)*.

---

### 3.3 `ChessTransformerBlock` — Core Attention + Feed-Forward Layer
- **Code:** `src/chess_jepa/models.py::ChessTransformerBlock`
- **Tensor shape:** `(x [B, 65, D], rel_bias [1, H, 65, 65], cond [B, D]?, side_idx int?) -> [B, 65, D]`
- **Key config:** `d_model`, `n_heads`, `mlp_ratio=4.0`, `dropout=0.0`, `use_cond` (`False` in encoders, `True` in predictors), `adapter_rank` (`0` except in `shared_adapter`)

**In plain words:** Lets every square look at every other square to gather tactical context (self-attention), then updates each square's features independently (MLP), with optional hooks to inject a move condition or a side-specific adapter.

**How it works:**
1. **Self-attention (`_attention`):** Projects normalized tokens into **Q, K, V** (*Query, Key, Value* — what a token is looking for, what it advertises, and what info it passes along) via one fused `Linear(D, 3D)` layer, reshapes into `H` heads of width `d_h`, and runs PyTorch's `F.scaled_dot_product_attention` with `rel_bias` passed as an additive `attn_mask`. Merges heads and applies output projection `proj` (`Linear(D, D)`).
2. **Feed-forward MLP (`mlp`):** Expands each token from `D` to `4D` (`mlp_ratio=4.0`), applies **GELU** (*Gaussian Error Linear Unit* — a smooth nonlinear activation), optional dropout, and projects back to `D`.
3. **Two conditioning paths:**
   - **Standard Pre-LN path (used in `ChessEncoder`):** Applies `LayerNorm` *before* attention and MLP, adding each output back through a **residual connection** (*skip connection* — adds a block's update onto its original input so gradients flow cleanly through deep stacks):
     `x = x + attn(norm1(x))`, then `x = x + mlp(norm2(x))`.
   - **AdaLN conditioning path (used in `ActionPredictor`, `use_cond=True`):** Passes the conditioning vector `cond` (`[B, D_p]`) through `SiLU -> Linear(D_p, 6 * D_p)` and splits it into six vectors `(s1, g1, a1, s2, g2, a2)`—shift, scale, and gate for attention and MLP—updating tokens via:
     $$h_1 = \text{Norm}_1(x) \cdot (1 + g_1) + s_1, \quad x \leftarrow x + (1 + a_1) \cdot \text{Attn}(h_1)$$
     In plain words: the move vector nudges the normalized features' scale (`g1`) and offset (`s1`), and dials the strength of the attention update up or down around `1.0` (`1 + a1`), repeating the same pattern for the MLP with `(s2, g2, a2)`.
4. **Optional side adapter:** If `side_adapter` is enabled (`shared_adapter` mode), runs `SideLoRAAdapter(x, side_idx)` at the end of the block.

**Implementation details & why:**
- **Non-standard AdaLN-Zero residual gate (`1 + a1` instead of `a1`):** Classic **DiT** (*Diffusion Transformer*) AdaLN-Zero multiplies branches by `a1` alone after zero-initializing the linear layer, making blocks act as identity skips at step 0. Here, `ada_ln[1]` is still zero-initialized, **but** the gate is `(1.0 + a1)` and `(1.0 + a2)`. At step 0, every shift/scale/gate adjustment is `0`, so the predictor starts as a fully active standard Pre-LN Transformer and gradually learns how strongly the move vector should modulate each layer *(code-verified; stability motivation inferred)*.
- **Fused QKV + SDPA:** Packing Q, K, and V into a single matrix multiply and calling `F.scaled_dot_product_attention` lets PyTorch automatically dispatch to fused GPU kernels (FlashAttention / memory-efficient attention) where supported, casting `rel_bias` to `q.dtype` so mixed-precision runs do not upcast attention unnecessarily *(inferred)*.
- **Pre-LN over Post-LN:** Normalizing *before* attention and MLP stabilizes deep stacks (up to 16 layers in `xlarge`) without needing fragile learning-rate tuning *(inferred)*.

---

### 3.4 `SideLoRAAdapter` — Lightweight Color-Specific Tuning Knob
- **Code:** `src/chess_jepa/models.py::SideLoRAAdapter`
- **Tensor shape:** `(x [B, 65, D], side_idx in {0, 1}) -> [B, 65, D]`
- **Key config:** `adapter_rank=8` (active only in `mode="shared_adapter"`)

**In plain words:** A tiny plug-in attached to each Transformer block in `shared_adapter` mode that slightly bends a shared backbone's features depending on whether White (`side_idx=1`) or Black (`side_idx=0`) is encoding the board.

**How it works:**
1. **Nonlinear low-rank detour (LoRA-style):** Compresses `x` from width `D` down to a narrow bottleneck of width `rank=8` (`down[side_idx]`, bias-free), applies **SiLU** (*Sigmoid Linear Unit* — smooth self-gated activation $x \cdot \sigma(x)$), and expands back to `D` (`up[side_idx]`, bias-free) to compute a small correction `delta`.
2. **Per-channel scale & shift (FiLM):** Reads two side-specific vectors `scale` and `shift` from `film` (`[2, 2, D]`) and combines both effects:
   $$y = x \cdot (1 + \text{scale}) + \text{shift} + \text{delta}$$
   In plain words: stretches and shifts every feature channel using color-specific knobs, then adds the narrow bottleneck correction on top.

*Intuition:* Think of the shared Transformer trunk as a chess engine that understands general chess, while **FiLM** (*Feature-wise Linear Modulation* — per-channel volume and offset sliders) plus the narrow **LoRA** (*Low-Rank Adaptation* — a thin side branch that learns small weight updates cheaply) act as two cheap pairs of "White glasses" and "Black glasses."

**Implementation details & why:**
- **Exact identity at step 0:** Both `up[side_idx].weight` and `film` are initialized to exact zeros (`nn.init.zeros_`). On batch 1, `y == x` exactly, so both sides start completely synchronized and only specialize as gradients demand *(inferred)*.
- **Nonlinear LoRA:** Standard LoRA is purely linear (`B(A(x))`). Adding `F.silu` between `down` and `up` makes this a small nonlinear bottleneck adapter, giving extra expressiveness at almost zero parameter cost (`4 * D * (rank + 1)` params per block across both sides — `0.58%` to `3.99%` of encoder params across presets).

---

### 3.5 `ActionPredictor` — Imagination Network for Next-Move & Masked Prediction
- **Code:** `src/chess_jepa/models.py::ActionPredictor`
- **Tensor shape:** `(context EncoderOutput [B, 65, D], move_from [B]?, move_to [B]?, move_promo [B]?) -> EncoderOutput [B, 65, D]`
- **Key config:** `predictor_dim`, `predictor_layers` (`2` for `micro`–`medium`, `3` for `large`/`xlarge`), `use_2d_rel_bias=True`

**In plain words:** A smaller Transformer that takes the current latent board state and imagines what the latent board state will look like either *after a specific chess move* or *with hidden squares filled back in*.

**How it works:**
1. Projects `context.tokens` from `D` to `D_p` via `in_proj` (`nn.Identity()` when `D_p == D`, or a linear bottleneck on `large` and `xlarge`).
2. Switches behavior depending on whether move tensors are passed:
   - **Action-transition mode (move given):** Sums three learned move embeddings—`from_emb(move_from) + to_emb(move_to) + promo_emb(move_promo)`—into a global conditioning vector `cond` (`[B, D_p]`). It **also** injects spatial markers directly onto the two affected square tokens (offset by `+1` because token `0` is `[CLS]`): adds `from_marker` onto the origin square token, and adds `to_marker + promo_emb(move_promo)` onto the destination square token.
   - **Masked-square mode (`move_*` are `None`):** Sets `cond` to a single learned vector `mask_mode_cond`, telling the AdaLN layers "fill in the `[MASK]` squares instead of applying a move."
3. Runs `predictor_layers` conditioned `ChessTransformerBlock`s (with its own `RelPos2DBias` table), applies `LayerNorm`, and projects back from `D_p` to `D` via `out_proj`.

**Implementation details & why:**
- **Double move injection (global AdaLN + local square markers):** Putting the move into `cond` tells every layer globally what move is happening, while stamping `from_marker` and `to_marker` directly onto those two square tokens lets attention immediately locate where a piece vanished and where it landed (including captures and promotions) *(inferred)*.
- **Dual-purpose reuse:** Sharing one `ActionPredictor` across transition prediction and masked-square reconstruction avoids duplicating predictor parameters and forces both self-supervised tasks to shape the same dynamics network *(inferred)*.
- **Automatic bottleneck & head-count clamping:** On `large` (`D=384 -> D_p=256`) and `xlarge` (`D=512 -> D_p=320`), narrowing the predictor follows standard JEPA practice—forcing the *encoder* to do the heavy representation work rather than letting an oversized predictor memorize shortcuts *(inferred)*. Predictor attention heads are computed as `min(n_heads, predictor_dim // 16)` and stepped down until `predictor_dim % n_heads == 0`, keeping head width at least 16 dims.

---

### 3.6 Backbone Wrappers — How White and Black Split or Share Weights
- **Code:** `src/chess_jepa/models.py::ChessJEPABase`, `DualChessJEPA`, `SharedAdapterChessJEPA`, `SingleChessJEPA`, `build_jepa_model`
- **Key config:** `mode in {"dual", "shared_adapter", "single"}`, `use_ema_target=False`, `ema_decay=0.996`, `canonical_flip_for_single=True`

**In plain words:** Three drop-in backbone layouts that share the exact same `.encode()`, `.predict()`, and `.encode_by_turn()` interface so training, probing, fine-tuning, and MCTS work identically across ablations.

| Mode | Encoders | Predictors | Coordinate System | Active Encoder Params / Move |
| :--- | :--- | :--- | :--- | :--- |
| `dual` | Separate `encoder_w` ($E_W$) and `encoder_b` ($E_B$) | Separate `predictor_w` ($P_W$) and `predictor_b` ($P_B$) | Objective board (a1–h8 fixed) | 1× encoder (50% of stored encoders) |
| `shared_adapter` | One shared trunk + `SideLoRAAdapter` per block | Separate `predictor_w` ($P_W$) and `predictor_b` ($P_B$) | Objective board (a1–h8 fixed) | 1× shared encoder + tiny adapters |
| `single` | One `encoder` | One `predictor` | Canonical flipped board (`canonical_flip_for_single=True`) or objective (`False` after distillation) | 1× encoder |

**Implementation details & why:**
- **Turn-based routing (`encode_by_turn`):** During fine-tuning and play, mixed batches split positions by `turn == 1` (White) vs `turn == 0` (Black), run each subset through its side's encoder, and reassemble into `[B, 65, D]`. Fast paths skip masking overhead when an entire batch shares the same turn (such as single-board MCTS evaluation).
- **Optional EMA target encoders (`use_ema_target`):** When enabled, creates frozen deep copies (`requires_grad=False`) updated after each optimizer step via **EMA** (*Exponential Moving Average* — a slow rolling average of online weights: $\theta_{\text{tgt}} \leftarrow 0.996\,\theta_{\text{tgt}} + 0.004\,\theta_{\text{src}}$). Off by default (`False`) because cross-side stop-gradients plus VICReg/SIGReg already guard against collapse while keeping memory lower *(inferred)*.

---

### 3.7 `BilinearPolicyHead` — Low-Parameter Move Scorer Over All 4,228 Chess Moves
- **Code:** `src/chess_jepa/models.py::BilinearPolicyHead`
- **Tensor shape:** `EncoderOutput -> policy_logits [B, 4228]`
- **Key config:** `d_model`, `proj_dim = max(64, d_model // 2)`

**In plain words:** Scores every possible `(from_square, to_square)` move by comparing a "departure" vector for the starting square against an "arrival" vector for the destination square, plus a tiny extra scorer for the 132 rare underpromotions.

**How it works:**
1. **Global context injection:** Projects the `[CLS]` token via `cls_gate` (`Linear(D, D)`) and adds it to all 64 square tokens: `sq = enc.squares + cls_gate(enc.cls).unsqueeze(1)` (`[B, 64, D]`).
2. **Bilinear scoring of all 4,096 base moves:** Projects `sq` into 64 "from" vectors `q` (`[B, 64, d_p]`) and 64 "to" vectors `k` (`[B, 64, d_p]`), then computes all pairwise scaled dot products:
   $$\text{base\_logits}_{i, j} = \frac{q_i \cdot k_j}{\sqrt{d_p}}$$
   In plain words: each `(from_square i, to_square j)` move gets a score equal to how strongly square `i`'s "want to move from here" vector aligns with square `j`'s "want to land here" vector. Flattening `[B, 64, 64]` gives indices `0..4095`.
3. **Residual scoring for 132 underpromotions (Knight, Bishop, Rook):** Gathers the base `(from, to)` score for each of the 132 pawn-promotion pairs, concatenates `[sq_from, sq_to]` (`[B, 132, 2D]`), passes it through a tiny 2-layer MLP (`2D -> d_p -> GELU -> 3`) predicting adjustments for `[Knight, Bishop, Rook]`, selects the matching piece adjustment, and adds it to the base score.
4. Concatenates `[flat_base (4096), up_logits (132)]` into `[B, 4228]`.

*Intuition:* A **bilinear** head works like a single attention score matrix over the 64 squares: instead of memorizing 4,228 unrelated output rows from `[CLS]`, it directly uses the spatial geometry already stored in the 64 square tokens.

**Implementation details & why:**
- **Major parameter savings over a flat linear head:** At `tiny` (`D=128`), a flat `Linear(128, 4228)` head would take `545,412` parameters—nearly two-thirds the size of the entire encoder! `BilinearPolicyHead` takes only `49,667` parameters (~11× smaller), and stays compact up to `xlarge` (`788k` vs `2.17M` flat).
- **Shared head across White and Black (`ChessPlayer`):** Only *one* `BilinearPolicyHead` sits on top of `DualChessJEPA`. That works only because $E_W$ and $E_B$ converged onto the same shared latent space during pretraining.
- **Why `cls_gate` is added first:** Global facts like castling rights, side to move, and 50-move pressure live primarily in `[CLS]`; broadcasting `cls_gate(enc.cls)` into every square lets move scores condition on global game state *(inferred)*.
- **Residual underpromotion design:** Starting underpromotion logits from `pair_base` means the MLP only needs to learn *when underpromoting beats promoting to a Queen*, rather than re-learning pawn movement from scratch *(inferred)*.

---

### 3.8 `WDLValueHead` — Objective Win / Draw / Loss Scorer
- **Code:** `src/chess_jepa/models.py::WDLValueHead`
- **Tensor shape:** `EncoderOutput -> wdl_logits [B, 3]`
- **Key config:** `d_model`

**In plain words:** Reads the global `[CLS]` board summary and outputs three raw scores representing the chances of Black winning, a Draw, and White winning.

**How it works:**
1. Takes `enc.cls` (`[B, D]`) and runs `LayerNorm(D) -> Linear(D, D) -> GELU -> Linear(D, 3)`.
2. Output classes are ordered strictly as `[0: BlackWin, 1: Draw, 2: WhiteWin]`. Expected scalar score in `[-1, +1]` is computed downstream as $P(\text{WhiteWin}) - P(\text{BlackWin})$.

**Implementation details & why:**
- **Objective perspective (White-minus-Black) rather than side-to-move perspective:** Because $E_W(s)$ and $E_B(s)$ converge to represent the *same* board state $s$ identically, predicting objective `[BlackWin, Draw, WhiteWin]` lets both encoders share one consistent value head without flipping sign conventions inside the network *(inferred; note `single` mode with `canonical_flip_for_single=True` mirrors Black's board so "White" in the mirrored board represents the mover)*.
- **3-class WDL distribution over a single `tanh` scalar:** Separating decisive wins from draws distinguishes a dead-even drawn endgame (`[0.0, 1.0, 0.0]`) from a sharp, double-edged tactical mess (`[0.45, 0.10, 0.45]`)—both of which have scalar value `0.0` *(inferred)*.

---

## 4. Training Objectives, Losses & Stability

### Stage 1: Self-Supervised JEPA Pretraining (`src/chess_jepa/train_jepa.py`, `losses.py`)
- **Goal in plain words:** Teach the encoders and predictors the rules, tactics, and dynamics of chess from unlabeled `(board, move, next_board)` transitions—without move-quality labels or game outcomes—while forcing White's and Black's encoders to speak the exact same latent language.
- **Loss terms (for `dual` and `shared_adapter`):**
  - **Cross-Side Action-Conditioned Transition Loss (`loss_dyn`)** (*guess the opponent encoder's view of the board after your move*), default weight `1.0` (`losses.py::compute_jepa_pretrain_loss`):
    $$\mathcal{L}_{\text{dyn}} = \frac{1}{2}\Big(\mathcal{L}_{\text{lat}}\big(P_W(E_W(s_t), a_W),\, \text{sg}[E_B^{\text{tgt}}(s_{t+1})]\big) + \mathcal{L}_{\text{lat}}\big(P_B(E_B(s_t), a_B),\, \text{sg}[E_W^{\text{tgt}}(s_{t+1})]\big)\Big)$$
    In plain words: White encodes $s_t$, imagines the result of White's move $a_W$ with $P_W$, and tries to match Black's frozen (**stop-gradient**, `sg[...]`) encoding of $s_{t+1}$—and vice versa on Black's turns. Here $\mathcal{L}_{\text{lat}} = \text{MSE}_{\text{CLS}} + 0.5 \cdot \text{MSE}_{\text{squares}}$ (`token_loss_weight=0.5`, using **MSE**, *Mean Squared Error* — average squared distance between predicted and target vectors), weighting global summary accuracy twice as strongly as average per-square accuracy.
    - *Why it is here:* Forces the encoder to retain piece locations, movement rules, and tactical consequences, while tying $E_W$ and $E_B$ together across every half-move.
  - **Same-Board Convergence / Alignment Loss (`loss_align`)** (*pull White's and Black's view of the same board together*), default weight `1.5`:
    $$\mathcal{L}_{\text{align}} = \mathcal{L}_{\text{lat}}(E_W(s_t),\, E_B(s_t))$$
    In plain words: penalizes any squared difference between White's and Black's embeddings of the exact same board $s_t$ on both `[CLS]` and all 64 squares.
    - *Why it is here:* Directly drives $E_W$ and $E_B$ into one unified coordinate system so a single shared policy/value head can read either encoder seamlessly. By default `align_use_stop_grad=False`, letting gradients pull both encoders symmetrically toward a shared midpoint (setting it `True` switches to symmetric stop-grad MSE).
  - **Cross-Side Masked-Square Loss (`loss_mask`)** (*predict the opponent's embeddings of hidden squares*), default weight `0.5`, `mask_ratio=0.20`:
    Replaces 20% of the 64 squares (13 squares per board) with `MASK_TOKEN = 13`, encodes the masked board with the moving side's encoder, runs `ActionPredictor` in mask mode (`move=None`), and computes MSE on the masked positions only against the opponent encoder's detached unmasked square tokens.
    - *Why it is here:* Encourages strong local spatial reasoning and cross-side agreement on every individual square token, not just `[CLS]` *(inferred)*.
  - **Anti-Collapse Regularization (`loss_reg`)** (*prevent the trivial shortcut where every board maps to the exact same constant vector*), controlled by `reg_type in {"vicreg", "sigreg", "both"}` (default `"vicreg"`):
    - **VICReg** (*Variance-Invariance-Covariance Regularization*, `losses.py::vicreg_regularization`, default `var_weight=5.0`, `cov_weight=1.0`, `gamma=1.0`): Pushes every feature channel's batch standard deviation to stay at least `gamma = 1.0` (variance hinge loss) and pushes off-diagonal entries of the feature covariance matrix toward `0` (decorrelating channels so features do not all copy one number).
    - **SIGReg** (*Sliced Isotropic Gaussian Regularization* from LeJEPA, `losses.py::sigreg_regularization`, default `sigreg_weight=0.1`, `num_slices=64`, `num_knots=17`, `t_max=3.0`): Projects latent vectors onto 64 random 1D unit directions and runs a numerical Epps-Pulley characteristic-function test pushing each 1D slice to match a standard bell curve $\mathcal{N}(0, 1)$.
    - *Important implementation detail:* Both regularizers run on `[CLS]` **and** `k=8` randomly sampled square tokens per board (averaged 50/50) so spatial tokens cannot collapse either, while staying 8× cheaper than regularizing all 64 squares. Every loss and regularizer explicitly casts to `fp32` (`.float()`) for numerical stability under mixed precision.
  - **Single-mode ablation difference:** In `mode="single"`, `loss_align` is `0.0`; if `canonical_flip_for_single=True`, Black-to-move transitions are mirrored so the single encoder always sees White to move, and `loss_dyn`/`loss_mask` compare against the same encoder's detached (or EMA) targets.
- **Health & Convergence Diagnostics (`metrics.py`, `probes.py`):**
  - Logs **Linear CKA** (*Centered Kernel Alignment* — measures how similarly two encoders organize a dataset, `0` to `1`), cosine similarity, and L2 gap between $E_W$ and $E_B$, plus **spectral-entropy effective rank** (how many independent dimensions the latent space actually uses, spotting dimensional collapse early).
  - `probes.py::run_linear_probes` fits frozen linear probes on White's embeddings (`E_W`) for material balance (closed-form **ridge regression** — linear regression with a small L2 penalty against overfitting), check detection, per-square piece identity (13-way), and WDL value, then tests the **exact same probe weights** on Black's embeddings (`W -> B` zero-shot cross-side transfer) to verify real latent convergence.
- **Optimization & stability (`train_jepa.py`):**
  - Optimizer: `AdamW` (`lr=3e-4`, `weight_decay=1e-2`, applied uniformly to all trainable parameters; no norm/bias exclusion).
  - Schedule: Linear warmup (`100` steps) -> cosine decay down to `5%` of base LR (`min_lr_ratio=0.05`).
  - Stability & speed: Global gradient norm clipping (`grad_clip=1.0`), optional gradient accumulation (`grad_accum_steps`), automatic CUDA **AMP** (*Automatic Mixed Precision* — `bf16` when supported, else `fp16` with `GradScaler`, `fp32` on MPS/CPU) + **TF32** (*TensorFloat-32* — faster GPU matrix math precision), optional `torch.compile`, atomic `.tmp` checkpoint writes, and 50% random color-flip augmentation (`color_flip_augment=True`) during training.

---

### Stage 2: Policy & WDL Value Fine-Tuning (`src/chess_jepa/finetune.py::finetune_player`)
- **Goal in plain words:** Attach `BilinearPolicyHead` and `WDLValueHead` to a pretrained JEPA backbone (or random weights for scratch baselines) and train it to imitate strong moves and predict objective Win/Draw/Loss probabilities.
- **Loss terms:**
  - **Policy Cross-Entropy** (*standard classification loss that pushes probability onto the true move*, `policy_weight=1.0`): 4,228-way cross-entropy against the ground-truth move index.
  - **Soft WDL Cross-Entropy** (`value_weight=1.0`): $-\sum_{c=0}^{2} y_c \log p_c$ against soft engine-derived or game-result `[BlackWin, Draw, WhiteWin]` target probabilities (`encoding.py::wdl_from_cp`).
  - **Alignment Retention (`retain_align_weight=0.05`):** When fine-tuning end-to-end (`freeze_backbone=False`) in `dual` or `shared_adapter` mode, adds a gentle MSE term keeping $E_W$ and $E_B$ aligned so supervised fine-tuning does not pull them back apart. Note: this runs two extra full-batch encoder forward passes per step (`zw = encode(..., "white")` and `zb = encode(..., "black")`) on top of `encode_by_turn`.
- **Training & stability decisions:**
  - **Differential learning rate (`backbone_lr_scale=0.5`):** Trains the pretrained JEPA backbone at half the learning rate of the freshly initialized heads so early head gradients do not wreck pretrained representations *(inferred)*.
  - **Optional linear/head probing (`freeze_backbone=True`):** Freezes `player.jepa` parameters and pins `player.jepa.eval()` every epoch so only the policy and value heads train.
  - **Canonical flip vs. color-flip augmentation (`_prepare_batch_for_player`):** `single` mode with `canonical_flip_for_single=True` deterministically mirrors all Black-to-move positions (plus policy indices and WDL order) at both train and eval time. Dual/adapter modes keep objective coordinates and randomly color-flip 50% of training batches for data augmentation.

---

### Stage 3 (Optional): Dual-to-Single Distillation (`src/chess_jepa/finetune.py::distill_dual_to_single`)
- **Goal in plain words:** Compress a trained two-encoder `DualChessJEPA` player into a single-encoder `SingleChessJEPA` student (cutting encoder weights in half) while preserving the dual teacher's learned representations and playing strength.
- **Key implementation details:**
  - **Objective coordinates, NOT canonical flip:** Instantiates the student with `canonical_flip_for_single=False` so it operates in the exact same fixed-board coordinate space as the dual teacher.
  - **Head warm-start:** Copies `teacher.policy_head` and `teacher.value_head` weights directly into the student before training starts—possible only because the student targets the teacher's exact latent space.
  - **Combined distillation loss (`temperature=1.5`, `lr=5e-4`):**
    1. **Latent MSE:** Matches the student's `[CLS]` and square tokens to the *average* of the frozen dual teacher's encoders, $\frac{1}{2}(E_W(s) + E_B(s))$ (`squares` weighted `0.5`).
    2. **Policy & Value KL Divergence** (*Kullback-Leibler divergence* — measures how one probability distribution differs from a teacher's softer distribution): Temperature-scaled ($T=1.5$, multiplied by $T^2$) KL matching teacher policy and WDL logits.
    3. **Ground-truth anchor (`0.5×`):** Adds `0.5 * (policy_CE + value_CE)` against dataset labels so the student does not blindly copy teacher errors *(inferred)*.

---

## 5. Inference / Runtime Path (`src/chess_jepa/engine.py`)

- **Code:** `src/chess_jepa/engine.py::ChessJEPAEngine`, `MCTSNode`, `run_uci_loop`
- **What stays active vs. what is dropped:**
  - **Active every move:** Only *one* encoder (`E_W` if White to move, `E_B` if Black to move; or the single/shared encoder), `BilinearPolicyHead`, and `WDLValueHead`.
  - **Dropped:** EMA target encoders (if any) and dropout (`eval()` mode). `ActionPredictor` ($P_W, P_B$) is also unused **unless** `use_latent_lookahead=True`.
- **Board evaluation (`evaluate_board`):**
  1. Encodes the board (`B=1`), runs the moving side's encoder, and computes `policy_logits [1, 4228]` and `wdl_logits [1, 3]`.
  2. Masks illegal moves by indexing `policy_logits` strictly at legal move indices (`python-chess` legal move generator) and taking `softmax` only over legal moves.
  3. Converts WDL probabilities into a side-to-move scalar value in `[-1, +1]`: `P(WhiteWin) - P(BlackWin)` when White moves (or when canonically flipped), negated when Black moves in objective coordinates.
- **Optional JEPA Latent Lookahead (`_latent_lookahead_value`, default `False`):**
  - Takes the top `K=4` legal moves by prior probability, repeats the current latent `z` `K` times, and runs **one batched `ActionPredictor` pass** (zero board copies!) to imagine all `K` resulting next-turn latents.
  - Runs `WDLValueHead` directly on those imagined latents, takes the `max` score from the current player's perspective, and blends `0.7 * direct_value + 0.3 * imagined_value` (`latent_value_blend=0.3`).
- **PUCT MCTS Search (`search`):**
  - Fast path: if `num_simulations <= 1`, skips tree search and returns the highest-prior legal move immediately.
  - Otherwise runs `num_simulations` (default `100`) rollouts selecting children by the **PUCT** (*Predictor + Upper Confidence Bound applied to Trees*) formula:
    $$\text{score}(s, a) = -Q(s') + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s')}$$
    In plain words: picks moves that either already look winning (high $-Q$, negated because the child is evaluated from the opponent's perspective) or have high neural prior probability $P$ and few visits so far ($c_{\text{puct}} = 1.5$).
  - Supports optional root **Dirichlet noise** (*random exploration noise blended into root move priors so self-play tries varied openings*; `dirichlet_alpha=0.3`, `dirichlet_eps=0.0` by default), backpropagates alternating-sign values up the search path, and selects the most-visited move (`temperature=0.0` greedy, or proportional to $\text{visits}^{1/T}$).
  - **UCI Interface (`run_uci_loop`):** Exposes standard **UCI** (*Universal Chess Interface* — text protocol used by chess GUIs like Arena and CuteChess) commands (`uci`, `isready`, `position startpos/fen ... moves ...`, `go [nodes N]`, `quit`), reporting approximate centipawns as `round(value * 500)` clamped to `[-999, 999]`.

---

## 6. Key Implementation Decisions & Trade-Offs

| Decision | What This Code Does | Alternative(s) Not Used | Why / Trade-Off | Code Ref |
| :--- | :--- | :--- | :--- | :--- |
| **Dual encoders converging via cross-side prediction** | Trains separate $E_W, E_B$ (or side adapters) predicting each other's next-board latents + same-board MSE | Always-flipped single encoder (`single` baseline) | Core research hypothesis: preserves side-specific inductive specialization while forcing an objective shared latent space; doubles stored encoder params during training, zero extra FLOPs per move | `models.py::DualChessJEPA`, `losses.py::compute_jepa_pretrain_loss` |
| **2D relative attention bias** | Shared `15 × 15` `(dr, df)` per-head bias table (`228 × H` params) + 3 `[CLS]` scalars | Pure 1D positional embeddings, RoPE, or per-layer bias tables | Directly encodes chess geometry (ranks, files, diagonals, knight jumps) with `< 2k` params; assumes board geometry bias is useful uniformly across layers *(inferred)* | `models.py::RelPos2DBias` |
| **Non-standard AdaLN-Zero `(1 + gate)`** | Zero-initializes `ada_ln` linear output, then applies `(1 + a1) * attn(...)` and `(1 + a2) * mlp(...)` | DiT-style `a1 * attn(...)` (starts as zero-gated identity skip) | Predictor blocks start as active Pre-LN Transformers on step 0 instead of bypassed identity layers, gently modulated by the move vector *(inferred)* | `models.py::ChessTransformerBlock` |
| **Double move conditioning in `ActionPredictor`** | Injects move via global AdaLN `cond` **and** adds `from_marker` / `to_marker + promo_emb` onto those two square tokens | Global move token or AdaLN conditioning alone | Gives the predictor explicit spatial pointers to the origin and destination squares while still globally modulating every layer *(inferred)* | `models.py::ActionPredictor` |
| **Factored bilinear policy head + residual underpromotions** | `64 × 64` scaled dot-product over square embeddings + tiny MLP delta for 132 K/B/R underpromotions | Flat `Linear(D, 4228)` or AlphaZero `73 × 8 × 8` conv planes | Cuts head params ~3× to 11× (e.g. `49.7k` vs `545k` at `tiny`) and exploits 64-square spatial tokens; slightly more complex indexing than a flat linear layer | `models.py::BilinearPolicyHead`, `encoding.py` |
| **Objective WDL head + shared heads** | Single `WDLValueHead` predicting `[BlackWin, Draw, WhiteWin]` and single `BilinearPolicyHead` shared by both sides | Separate White/Black heads or scalar `tanh` value | Distinguishes draws from sharp positions, saves head params, and directly tests whether $E_W$ and $E_B$ truly converged *(inferred)* | `models.py::WDLValueHead`, `ChessPlayer` |
| **Sampled-square anti-collapse in `fp32` (EMA off by default)** | VICReg (or SIGReg) on `[CLS]` + `8` random squares per board in `fp32`; `use_ema_target=False` | Regularizing all 64 squares, or relying purely on EMA target encoders | Prevents spatial token collapse at 1/8th the cost of all 64 squares and avoids EMA memory doubling; VICReg/SIGReg hyperparameters must stay balanced against alignment loss *(inferred)* | `losses.py::compute_anti_collapse_loss`, `config.py::ModelConfig` |
| **Nonlinear `SideLoRAAdapter` with zero-init identity start** | Combines `down -> SiLU -> up` (rank 8) + per-channel FiLM, both zero-initialized | Full dual encoders or linear-only LoRA | Cuts `dual` encoder count nearly in half (only `0.58%–3.99%` overhead) while starting both sides identical at step 0 | `models.py::SideLoRAAdapter` |
| **Objective-coordinate distillation with head warm-start** | Distills `Dual -> Single` with `canonical_flip_for_single=False`, matching `0.5 * (E_W + E_B)` and copying teacher heads | Distilling into a canonically flipped single encoder | Lets the student reuse the teacher's converged latent space and policy/value heads immediately without relearning flipped geometry | `finetune.py::distill_dual_to_single` |
| **Retain-align loss during end-to-end fine-tuning** | Adds `0.05 * MSE(E_W, E_B)` during supervised fine-tuning alongside `0.5×` backbone LR | Pure policy + value loss after pretraining | Stops supervised gradients from pulling $E_W$ and $E_B$ apart; costs 2 extra encoder passes per batch when enabled (`estimate_flops_per_sample`) | `finetune.py::finetune_player` |
| **Batched 1-ply latent lookahead** | Runs `ActionPredictor` over top `K=4` legal moves in one GPU batch without copying `python-chess` boards | Full deep MCTS only | Cheaply tests whether the pretrained JEPA dynamics model improves leaf value estimates; currently fixed to 1-ply depth | `engine.py::_latent_lookahead_value` |
| **Uniform `AdamW` weight decay** | Applies `weight_decay=1e-2` to all trainable parameters | Excluding `LayerNorm`, biases, and embeddings from weight decay | Simpler optimizer setup; slightly regularizes norms/embeddings too *(inferred)* | `train_jepa.py::train_jepa`, `finetune.py::finetune_player` |

> **Code-vs-README Discrepancies Noted:**
> 1. **`RelPos2DBias` parameter count:** `README.md` states `<1.4k` parameters, which holds for `micro`/`tiny` (`912`) and `small`/`large` (`1,368`), but `medium` and `xlarge` (`n_heads=8`) use **`1,824`** parameters (`228 × n_heads`).
> 2. **`BilinearPolicyHead` parameter count:** `README.md` states `~35k–80k` params, which matches `tiny` (`49.7k`), but actual sizes scale from **`20.9k`** (`micro`) up to **`788.5k`** (`xlarge`).
> 3. **`shared_adapter` overhead:** `README.md` states `~2–4%` overhead, which holds for `micro` (`3.99%`) and `tiny` (`2.19%`), shrinking down to **`0.58%`** at `xlarge` because `adapter_rank=8` stays fixed while `d_model` grows.
> 4. **Distilled student coordinate system:** `README.md` calls the distilled model a "single canonical encoder", whereas `finetune.py::distill_dual_to_single` explicitly sets `canonical_flip_for_single=False` so it runs in **objective** (non-flipped) board coordinates matching the dual teacher.
> 5. **Unused `latent_lookahead_depth` knob:** `EngineConfig` defines `latent_lookahead_depth: int = 1`, but `engine.py::_latent_lookahead_value` always performs a single 1-ply imagination pass and does not iterate over `latent_lookahead_depth`.

---

## 7. Variants, Presets & Parameter Budget

All counts below were **measured directly** from instantiated PyTorch models via `models.py::player_parameter_breakdown` and `estimate_flops_per_sample` (using default `adapter_rank=8`, `use_2d_rel_bias=True`, `use_ema_target=False`).

### Preset Dimensions (`config.py::PRESET_SPECS`)
| Preset | `d_model` (`D`) | `n_layers` | `n_heads` (`H`) | `predictor_dim` (`D_p`) | `predictor_layers` | Policy Head Params | Value Head Params | Inference Forward MFLOPs / Board |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `micro` | 64 | 2 | 4 | 64 | 2 | 20,931 | 4,483 | 16.52 |
| `tiny` | 128 | 4 | 4 | 128 | 2 | 49,667 | 17,155 | 113.54 |
| `small` | 192 | 6 | 6 | 192 | 2 | 111,363 | 38,019 | 370.09 |
| `medium` | 256 | 8 | 8 | 256 | 2 | 197,635 | 67,075 | 862.07 |
| `large` | 384 | 12 | 6 | 256 | 3 | 443,907 | 149,763 | 2,858.99 |
| `xlarge` | 512 | 16 | 8 | 320 | 3 | 788,483 | 265,219 | 6,717.73 |

### Parameter Counts by Mode & Preset
- **Total Training (`params_total`):** Encoders + predictors + policy & value heads.
- **Inference (`params_inference`):** Encoders + policy & value heads (predictors dropped when lookahead is off).
- **Active / Move (`params_active_per_move`):** Only the parameters executed during a single move evaluation (one encoder + heads).

| Preset | `dual` Total | `dual` Inference | `dual` Active / Move | `shared_adapter` Total | `shared_adapter` Inference (Adapters % of Enc) | `single` Total | `single` Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `micro` | 566,278 | 247,014 | 136,214 | 460,086 | 140,822 (3.99%) | 295,846 | 136,214 |
| `tiny` | 2,937,414 | 1,710,886 | 888,854 | 2,133,814 | 907,286 (2.19%) | 1,502,118 | 888,854 |
| `small` | 8,323,686 | 5,599,158 | 2,874,270 | 5,640,270 | 2,915,742 (1.50%) | 4,236,534 | 2,874,270 |
| `medium` | 17,894,534 | 13,082,182 | 6,673,446 | 11,559,526 | 6,747,174 (1.14%) | 9,079,622 | 6,673,446 |
| `large` | 51,122,390 | 43,548,342 | 22,071,006 | 29,810,942 | 22,236,894 (0.77%) | 25,858,030 | 22,071,006 |
| `xlarge` | 114,395,782 | 102,551,110 | 51,802,406 | 63,941,990 | 52,097,318 (0.58%) | 57,724,742 | 51,802,406 |

**Where parameters live:** At `tiny`, each encoder (`822k`) holds ~28% of total `dual` params, each predictor (`613k`) holds ~21%, and both heads combined (`66.8k`) hold just `2.3%`. By `xlarge`, the two encoders dominate (~89% of total params) because predictor width stays bottlenecked at `320` and head size grows sub-quadratically. Notice `dual` and `single` execute the **exact same active parameters and FLOPs per move** at inference.

---

## 8. Plain-English Glossary (Jargon Decoder)

| Term / Acronym | Plain-English Meaning | Where It Appears Here |
| :--- | :--- | :--- |
| **AdaLN-Zero** | *Adaptive Layer Normalization* with zero-initialized outputs: uses a conditioning vector (here, the move) to shift, scale, and gate each Transformer layer starting gently from zero change. | Section 3.3, `models.py::ChessTransformerBlock` |
| **AMP (`bf16` / `fp16`)** | *Automatic Mixed Precision*: runs fast 16-bit math for matrix multiplies while keeping sensitive losses and stats in 32-bit floats (`fp32`). | Section 4, `train_jepa.py::resolve_amp_dtype` |
| **Anti-Collapse Regularization** | A penalty that stops a self-supervised model from cheating by mapping every single chess position to the exact same boring vector. | Section 4, `losses.py::compute_anti_collapse_loss` |
| **Bilinear Head** | Scores every `(from_square, to_square)` pair by taking the dot product of two learned projections of square embeddings instead of learning one huge flat output table. | Section 3.7, `models.py::BilinearPolicyHead` |
| **Canonical Flip** | Mirroring Black-to-move positions vertically and swapping piece colors so a single-encoder model always pretends it is White's turn. | Section 2 & 3.6, `encoding.py::flip_encoded_torch` |
| **CKA (Linear)** | *Centered Kernel Alignment*: a `0` to `1` similarity score checking whether two neural networks organize a set of positions in the same geometry. | Section 4, `metrics.py::linear_cka` |
| **`[CLS]` Token** | An extra summary token prepended to the 64 square tokens that collects whole-board facts (like castling, check, and winning chances) into one vector. | Section 3.1, `models.py::ChessEncoder` |
| **Distillation** | Training a smaller "student" model to copy both the internal representations and soft output probabilities of a larger frozen "teacher" model. | Section 4 (Stage 3), `finetune.py::distill_dual_to_single` |
| **Effective Rank** | Roughly how many independent feature directions a model is actually using out of `D` available dimensions; low rank warns of partial collapse. | Section 4, `metrics.py::effective_rank` |
| **EMA Target Encoder** | *Exponential Moving Average* copy of an encoder whose weights trail the live encoder slowly, giving smoother prediction targets without direct gradients. | Section 3.6, `models.py::DualChessJEPA::update_ema` |
| **FiLM** | *Feature-wise Linear Modulation*: stretches (`scale`) and offsets (`shift`) each feature channel based on a condition (here, White vs. Black). | Section 3.4, `models.py::SideLoRAAdapter` |
| **GELU / SiLU** | Smooth nonlinear activation functions used inside neural network layers so they can learn curved, non-linear patterns without sharp dead zones. | Sections 3.1, 3.3, 3.4, `models.py` |
| **JEPA** | *Joint Embedding Predictive Architecture*: learns representations by predicting future or masked internal embeddings rather than raw board inputs. | TL;DR & Section 4, `models.py`, `losses.py` |
| **KL Divergence** | *Kullback-Leibler divergence*: measures how far a student's predicted probability distribution drifts from a teacher's distribution. | Section 4 (Stage 3), `finetune.py::distill_dual_to_single` |
| **Latent Space** | The compressed internal vector space (`[B, 65, D]`) where the network represents positions, tactics, and transitions. | Throughout, `models.py::EncoderOutput` |
| **Linear Probe** | A tiny linear layer trained on *frozen* encoder outputs to test whether chess facts (material, check, piece identity) are cleanly encoded inside. | Section 4, `probes.py::run_linear_probes` |
| **LoRA** | *Low-Rank Adaptation*: a narrow bottleneck side branch (`D -> rank -> D`) that adds a tiny task- or side-specific adjustment without duplicating the whole network. | Section 3.4, `models.py::SideLoRAAdapter` |
| **Pre-LN** | *Pre-Layer Normalization*: normalizing token vectors *before* entering attention and MLP blocks, making deep Transformers easier to train stably. | Section 3.3, `models.py::ChessTransformerBlock` |
| **PUCT MCTS** | *Predictor + Upper Confidence Bound applied to Trees* Monte Carlo Tree Search: explores promising chess lines by balancing high win-rate estimates with high-prior, under-explored moves. | Section 5, `engine.py::ChessJEPAEngine` |
| **Relative Positional Bias (2D)** | A learnable bonus/penalty added to attention scores based solely on the `(rank delta, file delta)` vector between two squares. | Section 3.2, `models.py::RelPos2DBias` |
| **SDPA** | *Scaled Dot-Product Attention*: PyTorch's core attention kernel (`F.scaled_dot_product_attention`) that automatically picks fast fused GPU implementations. | Section 3.3, `models.py::ChessTransformerBlock` |
| **SIGReg** | *Sliced Isotropic Gaussian Regularization*: projects embeddings onto random 1D lines and pushes each slice toward a standard bell curve $\mathcal{N}(0, 1)$ to prevent collapse. | Section 4, `losses.py::sigreg_regularization` |
| **Stop-Gradient (`sg[...]`)** | Detaches a tensor (`.detach()`) so backpropagation cannot push gradients through that branch—forcing the predictor to move toward the target instead of both collapsing. | Section 1 & 4, `losses.py::compute_jepa_pretrain_loss` |
| **VICReg** | *Variance-Invariance-Covariance Regularization*: keeps every feature dimension active (variance >= 1) and stops different dimensions from duplicating each other (low covariance). | Section 4, `losses.py::vicreg_regularization` |
| **WDL** | *Win / Draw / Loss*: predicting three separate outcome probabilities `[BlackWin, Draw, WhiteWin]` instead of a single blended win-rate number. | Section 3.8, `models.py::WDLValueHead` |
