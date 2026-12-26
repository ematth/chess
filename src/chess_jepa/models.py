"""Chess JEPA architectures: Dual-Side, Shared+Adapter, Single baseline, and Player heads."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_jepa.config import ModelConfig
from chess_jepa.encoding import (
    GLOBAL_FEAT_DIM,
    NO_EP_SQUARE,
    NUM_POLICY_ACTIONS,
    NUM_PROMO_TYPES,
    NUM_SQUARES,
    PIECE_VOCAB_SIZE,
    UNDERPROMO_FROM_SQ,
    UNDERPROMO_PIECE_TYPE,
    UNDERPROMO_TO_SQ,
)

Side = Literal["white", "black"]


@dataclass
class EncoderOutput:
    """Structured latent output from a ChessEncoder."""

    cls: torch.Tensor  # [B, D]
    squares: torch.Tensor  # [B, 64, D]
    tokens: torch.Tensor  # [B, 65, D]

    def detach(self) -> "EncoderOutput":
        return EncoderOutput(
            cls=self.cls.detach(),
            squares=self.squares.detach(),
            tokens=self.tokens.detach(),
        )

    def index(self, mask: torch.Tensor) -> "EncoderOutput":
        return EncoderOutput(
            cls=self.cls[mask],
            squares=self.squares[mask],
            tokens=self.tokens[mask],
        )


class RelPos2DBias(nn.Module):
    """Learnable 2D relative positional attention bias for 65 tokens ([CLS] + 8x8 board)."""

    def __init__(self, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        # 15 rank deltas (-7..+7) x 15 file deltas (-7..+7) = 225 relative offsets
        self.rel_table = nn.Parameter(torch.zeros(225, n_heads))
        # Special biases for [CLS] interactions: cls->sq, sq->cls, cls->cls
        self.cls_to_sq = nn.Parameter(torch.zeros(n_heads))
        self.sq_to_cls = nn.Parameter(torch.zeros(n_heads))
        self.cls_to_cls = nn.Parameter(torch.zeros(n_heads))

        coords = torch.arange(NUM_SQUARES, dtype=torch.long)
        ranks = coords // 8
        files = coords % 8
        dr = ranks[:, None] - ranks[None, :] + 7  # [64, 64] in 0..14
        df = files[:, None] - files[None, :] + 7  # [64, 64] in 0..14
        rel_idx = dr * 15 + df  # [64, 64] in 0..224
        self.register_buffer("rel_idx", rel_idx, persistent=False)

    def forward(self) -> torch.Tensor:
        """Return attention bias tensor of shape [1, n_heads, 65, 65]."""
        sq_bias = self.rel_table[self.rel_idx].permute(2, 0, 1)  # [H, 64, 64]
        bias = sq_bias.new_zeros((self.n_heads, 65, 65))
        bias[:, 1:, 1:] = sq_bias
        bias[:, 0, 1:] = self.cls_to_sq[:, None]
        bias[:, 1:, 0] = self.sq_to_cls[:, None]
        bias[:, 0, 0] = self.cls_to_cls
        return bias.unsqueeze(0)


class SideLoRAAdapter(nn.Module):
    """Lightweight color-specific LoRA + FiLM residual adapter (index 0=black, 1=white)."""

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.down = nn.ModuleList([nn.Linear(d_model, rank, bias=False) for _ in range(2)])
        self.up = nn.ModuleList([nn.Linear(rank, d_model, bias=False) for _ in range(2)])
        self.film = nn.Parameter(torch.zeros(2, 2, d_model))  # [side, (scale, shift), D]
        for up_proj in self.up:
            nn.init.zeros_(up_proj.weight)

    def forward(self, x: torch.Tensor, side_idx: int) -> torch.Tensor:
        delta = self.up[side_idx](F.silu(self.down[side_idx](x)))
        scale = self.film[side_idx, 0].view(1, 1, -1)
        shift = self.film[side_idx, 1].view(1, 1, -1)
        return x * (1.0 + scale) + shift + delta


class ChessTransformerBlock(nn.Module):
    """Pre-LN Transformer block with optional 2D relative bias, AdaLN conditioning, and side adapter."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_cond: bool = False,
        adapter_rank: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_cond = use_cond

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = dropout

        self.norm2 = nn.LayerNorm(d_model)
        hidden_dim = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

        if use_cond:
            # AdaLN-Zero: shift1, scale1, gate1, shift2, scale2, gate2
            self.ada_ln = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_model, 6 * d_model),
            )
            nn.init.zeros_(self.ada_ln[1].weight)
            nn.init.zeros_(self.ada_ln[1].bias)
        else:
            self.ada_ln = None

        self.side_adapter = SideLoRAAdapter(d_model, adapter_rank) if adapter_rank > 0 else None

    def _attention(self, x: torch.Tensor, rel_bias: torch.Tensor | None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        mask = rel_bias.to(dtype=q.dtype) if rel_bias is not None else None
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj(attn_out)

    def forward(
        self,
        x: torch.Tensor,
        rel_bias: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        side_idx: int | None = None,
    ) -> torch.Tensor:
        if self.ada_ln is not None and cond is not None:
            s1, g1, a1, s2, g2, a2 = self.ada_ln(cond).unsqueeze(1).chunk(6, dim=-1)
            h1 = self.norm1(x) * (1.0 + g1) + s1
            x = x + (1.0 + a1) * self._attention(h1, rel_bias)
            h2 = self.norm2(x) * (1.0 + g2) + s2
            x = x + (1.0 + a2) * self.mlp(h2)
        else:
            x = x + self._attention(self.norm1(x), rel_bias)
            x = x + self.mlp(self.norm2(x))

        if self.side_adapter is not None and side_idx is not None:
            x = self.side_adapter(x, side_idx)
        return x


class ChessEncoder(nn.Module):
    """65-token ([CLS] + 64 squares) Transformer encoder for chess positions."""

    def __init__(self, cfg: ModelConfig, use_side_adapters: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.use_side_adapters = use_side_adapters

        self.piece_emb = nn.Embedding(PIECE_VOCAB_SIZE, cfg.d_model)
        self.square_pos_emb = nn.Embedding(NUM_SQUARES, cfg.d_model)
        self.ep_marker = nn.Parameter(torch.zeros(cfg.d_model))

        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_FEAT_DIM, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        self.rel_bias = RelPos2DBias(cfg.n_heads) if cfg.use_2d_rel_bias else None
        adapter_rank = cfg.adapter_rank if use_side_adapters else 0
        self.blocks = nn.ModuleList(
            [
                ChessTransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    use_cond=False,
                    adapter_rank=adapter_rank,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.register_buffer("sq_indices", torch.arange(NUM_SQUARES, dtype=torch.long), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.piece_emb.weight, std=0.02)
        nn.init.normal_(self.square_pos_emb.weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.ep_marker, std=0.02)

    def forward(
        self,
        squares: torch.Tensor,
        global_feats: torch.Tensor,
        ep_square: torch.Tensor,
        side_idx: int | None = None,
    ) -> EncoderOutput:
        bsz = squares.shape[0]
        sq_tok = self.piece_emb(squares) + self.square_pos_emb(self.sq_indices).unsqueeze(0)

        # Inject en passant square marker directly onto the target square token
        has_ep = ep_square < NO_EP_SQUARE
        if has_ep.any():
            batch_ids = torch.nonzero(has_ep, as_tuple=False).squeeze(-1)
            ep_sqs = ep_square[batch_ids]
            sq_tok = sq_tok.clone()
            sq_tok[batch_ids, ep_sqs] = sq_tok[batch_ids, ep_sqs] + self.ep_marker.to(dtype=sq_tok.dtype)

        cls_tok = self.cls_token.expand(bsz, -1, -1) + self.global_proj(global_feats).unsqueeze(1)
        x = torch.cat([cls_tok, sq_tok], dim=1)  # [B, 65, D]

        rel_bias = self.rel_bias() if self.rel_bias is not None else None
        for blk in self.blocks:
            x = blk(x, rel_bias=rel_bias, side_idx=side_idx)

        x = self.norm(x)
        return EncoderOutput(cls=x[:, 0], squares=x[:, 1:], tokens=x)


class ActionPredictor(nn.Module):
    """Lightweight action-conditioned JEPA predictor (supports transition + masked-square prediction)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_in = cfg.d_model
        self.d_pred = cfg.predictor_dim

        self.in_proj = nn.Linear(cfg.d_model, cfg.predictor_dim) if cfg.predictor_dim != cfg.d_model else nn.Identity()
        self.out_proj = nn.Linear(cfg.predictor_dim, cfg.d_model) if cfg.predictor_dim != cfg.d_model else nn.Identity()

        # Factored move conditioning
        self.from_emb = nn.Embedding(NUM_SQUARES, cfg.predictor_dim)
        self.to_emb = nn.Embedding(NUM_SQUARES, cfg.predictor_dim)
        self.promo_emb = nn.Embedding(NUM_PROMO_TYPES, cfg.predictor_dim)

        # Direct spatial markers injected onto from_square and to_square tokens
        self.from_marker = nn.Parameter(torch.zeros(cfg.predictor_dim))
        self.to_marker = nn.Parameter(torch.zeros(cfg.predictor_dim))

        # Conditioning vector for masked-square prediction mode (no action)
        self.mask_mode_cond = nn.Parameter(torch.zeros(cfg.predictor_dim))

        n_heads = min(cfg.n_heads, cfg.predictor_dim // 16) if cfg.predictor_dim >= 16 else 1
        while cfg.predictor_dim % n_heads != 0 and n_heads > 1:
            n_heads -= 1

        self.rel_bias = RelPos2DBias(n_heads) if cfg.use_2d_rel_bias else None
        self.blocks = nn.ModuleList(
            [
                ChessTransformerBlock(
                    d_model=cfg.predictor_dim,
                    n_heads=n_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    use_cond=True,
                    adapter_rank=0,
                )
                for _ in range(cfg.predictor_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.predictor_dim)

        nn.init.normal_(self.from_emb.weight, std=0.02)
        nn.init.normal_(self.to_emb.weight, std=0.02)
        nn.init.normal_(self.promo_emb.weight, std=0.02)
        nn.init.normal_(self.from_marker, std=0.02)
        nn.init.normal_(self.to_marker, std=0.02)
        nn.init.normal_(self.mask_mode_cond, std=0.02)

    def forward(
        self,
        context: EncoderOutput,
        move_from: torch.Tensor | None = None,
        move_to: torch.Tensor | None = None,
        move_promo: torch.Tensor | None = None,
    ) -> EncoderOutput:
        x = self.in_proj(context.tokens)  # [B, 65, D_p]
        bsz = x.shape[0]

        if move_from is not None and move_to is not None and move_promo is not None:
            cond = self.from_emb(move_from) + self.to_emb(move_to) + self.promo_emb(move_promo)
            x = x.clone()
            batch_ids = torch.arange(bsz, device=x.device)
            # +1 offset because token 0 is [CLS]
            x[batch_ids, move_from + 1] = x[batch_ids, move_from + 1] + self.from_marker.to(dtype=x.dtype)
            x[batch_ids, move_to + 1] = (
                x[batch_ids, move_to + 1]
                + self.to_marker.to(dtype=x.dtype)
                + self.promo_emb(move_promo).to(dtype=x.dtype)
            )
        else:
            cond = self.mask_mode_cond.unsqueeze(0).expand(bsz, -1)

        rel_bias = self.rel_bias() if self.rel_bias is not None else None
        for blk in self.blocks:
            x = blk(x, rel_bias=rel_bias, cond=cond)

        x = self.out_proj(self.norm(x))
        return EncoderOutput(cls=x[:, 0], squares=x[:, 1:], tokens=x)


class ChessJEPABase(nn.Module):
    """Common interface for Dual, Shared+Adapter, and Single Chess JEPA backbones."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def encode(
        self,
        squares: torch.Tensor,
        global_feats: torch.Tensor,
        ep_square: torch.Tensor,
        side: Side,
        use_target: bool = False,
    ) -> EncoderOutput:
        raise NotImplementedError

    def predict(
        self,
        context: EncoderOutput,
        side: Side,
        move_from: torch.Tensor | None = None,
        move_to: torch.Tensor | None = None,
        move_promo: torch.Tensor | None = None,
    ) -> EncoderOutput:
        raise NotImplementedError

    def encode_by_turn(
        self,
        squares: torch.Tensor,
        global_feats: torch.Tensor,
        ep_square: torch.Tensor,
        turn: torch.Tensor,
    ) -> EncoderOutput:
        """Encode a mixed batch using White's encoder where turn==1 and Black's where turn==0."""
        w_mask = turn == 1
        b_mask = ~w_mask
        if w_mask.all():
            return self.encode(squares, global_feats, ep_square, side="white")
        if b_mask.all():
            return self.encode(squares, global_feats, ep_square, side="black")

        bsz = squares.shape[0]
        out_tokens: torch.Tensor | None = None
        if w_mask.any():
            z_w = self.encode(squares[w_mask], global_feats[w_mask], ep_square[w_mask], side="white")
            out_tokens = z_w.tokens.new_zeros((bsz, 65, self.cfg.d_model))
            out_tokens[w_mask] = z_w.tokens
        if b_mask.any():
            z_b = self.encode(squares[b_mask], global_feats[b_mask], ep_square[b_mask], side="black")
            if out_tokens is None:
                out_tokens = z_b.tokens.new_zeros((bsz, 65, self.cfg.d_model))
            out_tokens[b_mask] = z_b.tokens.to(dtype=out_tokens.dtype)
        assert out_tokens is not None
        return EncoderOutput(cls=out_tokens[:, 0], squares=out_tokens[:, 1:], tokens=out_tokens)

    @torch.no_grad()
    def update_ema(self) -> None:
        """Update EMA target encoder weights if enabled."""
        return None


class DualChessJEPA(ChessJEPABase):
    """Two distinct tiny encoders (E_W, E_B) + predictors (P_W, P_B) converging on a shared space."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.encoder_w = ChessEncoder(cfg, use_side_adapters=False)
        self.encoder_b = ChessEncoder(cfg, use_side_adapters=False)
        self.predictor_w = ActionPredictor(cfg)
        self.predictor_b = ActionPredictor(cfg)

        if cfg.use_ema_target:
            self.target_encoder_w: ChessEncoder | None = copy.deepcopy(self.encoder_w)
            self.target_encoder_b: ChessEncoder | None = copy.deepcopy(self.encoder_b)
            for p in list(self.target_encoder_w.parameters()) + list(self.target_encoder_b.parameters()):
                p.requires_grad = False
        else:
            self.target_encoder_w = None
            self.target_encoder_b = None

    def encode(
        self,
        squares: torch.Tensor,
        global_feats: torch.Tensor,
        ep_square: torch.Tensor,
        side: Side,
        use_target: bool = False,
    ) -> EncoderOutput:
        if side == "white":
            enc = self.target_encoder_w if (use_target and self.target_encoder_w is not None) else self.encoder_w
        else:
            enc = self.target_encoder_b if (use_target and self.target_encoder_b is not None) else self.encoder_b
        return enc(squares, global_feats, ep_square)

    def predict(
        self,
        context: EncoderOutput,
        side: Side,
        move_from: torch.Tensor | None = None,
        move_to: torch.Tensor | None = None,
        move_promo: torch.Tensor | None = None,
    ) -> EncoderOutput:
        pred = self.predictor_w if side == "white" else self.predictor_b
        return pred(context, move_from, move_to, move_promo)

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.target_encoder_w is None or self.target_encoder_b is None:
            return
        decay = self.cfg.ema_decay
        for p_src, p_tgt in zip(self.encoder_w.parameters(), self.target_encoder_w.parameters()):
            p_tgt.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)
        for p_src, p_tgt in zip(self.encoder_b.parameters(), self.target_encoder_b.parameters()):
            p_tgt.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)


class SharedAdapterChessJEPA(ChessJEPABase):
    """Shared Transformer trunk + lightweight color-specific LoRA/FiLM adapters + dual predictors."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.encoder = ChessEncoder(cfg, use_side_adapters=True)
        self.predictor_w = ActionPredictor(cfg)
        self.predictor_b = ActionPredictor(cfg)

        if cfg.use_ema_target:
            self.target_encoder: ChessEncoder | None = copy.deepcopy(self.encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad = False
        else:
            self.target_encoder = None

    def encode(
        self,
        squares: torch.Tensor,
        global_feats: torch.Tensor,
        ep_square: torch.Tensor,
        side: Side,
        use_target: bool = False,
    ) -> EncoderOutput:
        side_idx = 1 if side == "white" else 0
        enc = self.target_encoder if (use_target and self.target_encoder is not None) else self.encoder
        return enc(squares, global_feats, ep_square, side_idx=side_idx)

    def predict(
        self,
        context: EncoderOutput,
        side: Side,
        move_from: torch.Tensor | None = None,
        move_to: torch.Tensor | None = None,
        move_promo: torch.Tensor | None = None,
    ) -> EncoderOutput:
        pred = self.predictor_w if side == "white" else self.predictor_b
        return pred(context, move_from, move_to, move_promo)

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.target_encoder is None:
            return
        decay = self.cfg.ema_decay
        for p_src, p_tgt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)


class SingleChessJEPA(ChessJEPABase):
    """Single shared-weight JEPA baseline (for ablation against Dual / Shared+Adapter)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.encoder = ChessEncoder(cfg, use_side_adapters=False)
        self.predictor = ActionPredictor(cfg)

        if cfg.use_ema_target:
            self.target_encoder: ChessEncoder | None = copy.deepcopy(self.encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad = False
        else:
            self.target_encoder = None

    def encode(
        self,
        squares: torch.Tensor,
        global_feats: torch.Tensor,
        ep_square: torch.Tensor,
        side: Side,
        use_target: bool = False,
    ) -> EncoderOutput:
        enc = self.target_encoder if (use_target and self.target_encoder is not None) else self.encoder
        return enc(squares, global_feats, ep_square)

    def predict(
        self,
        context: EncoderOutput,
        side: Side,
        move_from: torch.Tensor | None = None,
        move_to: torch.Tensor | None = None,
        move_promo: torch.Tensor | None = None,
    ) -> EncoderOutput:
        return self.predictor(context, move_from, move_to, move_promo)

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.target_encoder is None:
            return
        decay = self.cfg.ema_decay
        for p_src, p_tgt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)


def build_jepa_model(cfg: ModelConfig) -> ChessJEPABase:
    """Factory to instantiate the requested JEPA architecture."""
    if cfg.mode == "dual":
        return DualChessJEPA(cfg)
    if cfg.mode == "shared_adapter":
        return SharedAdapterChessJEPA(cfg)
    if cfg.mode == "single":
        return SingleChessJEPA(cfg)
    raise ValueError(f"Unknown model mode: {cfg.mode}")


class BilinearPolicyHead(nn.Module):
    """Low-parameter spatial bilinear policy head over all 4,228 legal chess actions."""

    def __init__(self, d_model: int, proj_dim: int | None = None) -> None:
        super().__init__()
        self.proj_dim = proj_dim or max(64, d_model // 2)
        self.cls_gate = nn.Linear(d_model, d_model)
        self.from_proj = nn.Linear(d_model, self.proj_dim)
        self.to_proj = nn.Linear(d_model, self.proj_dim)
        self.scale = 1.0 / math.sqrt(self.proj_dim)

        # Compact residual scorer for the 132 underpromotion moves (N, B, R)
        self.underpromo_head = nn.Sequential(
            nn.Linear(2 * d_model, self.proj_dim),
            nn.GELU(),
            nn.Linear(self.proj_dim, 3),
        )
        self.register_buffer("up_from", torch.as_tensor(UNDERPROMO_FROM_SQ, dtype=torch.long), persistent=False)
        self.register_buffer("up_to", torch.as_tensor(UNDERPROMO_TO_SQ, dtype=torch.long), persistent=False)
        self.register_buffer("up_piece", torch.as_tensor(UNDERPROMO_PIECE_TYPE, dtype=torch.long), persistent=False)

    def forward(self, enc: EncoderOutput) -> torch.Tensor:
        # Modulate square representations by global board summary
        sq = enc.squares + self.cls_gate(enc.cls).unsqueeze(1)  # [B, 64, D]
        q = self.from_proj(sq)  # [B, 64, d_p]
        k = self.to_proj(sq)  # [B, 64, d_p]
        base_logits = torch.einsum("bid,bjd->bij", q, k) * self.scale  # [B, 64, 64]
        flat_base = base_logits.reshape(sq.shape[0], 4096)

        # Underpromotions: start from base (from, to) score + piece-specific adjustment
        pair_base = base_logits[:, self.up_from, self.up_to]  # [B, 132]
        pair_feats = torch.cat([sq[:, self.up_from], sq[:, self.up_to]], dim=-1)  # [B, 132, 2D]
        piece_delta = self.underpromo_head(pair_feats)  # [B, 132, 3]
        idx = self.up_piece.view(1, -1, 1).expand(sq.shape[0], -1, 1)
        up_logits = pair_base + piece_delta.gather(-1, idx).squeeze(-1)  # [B, 132]

        return torch.cat([flat_base, up_logits], dim=-1)  # [B, 4228]


class WDLValueHead(nn.Module):
    """Win/Draw/Loss value head predicting objective [P(BlackWin), P(Draw), P(WhiteWin)]."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

    def forward(self, enc: EncoderOutput) -> torch.Tensor:
        return self.net(enc.cls)


class ChessPlayer(nn.Module):
    """Playable chess model attaching shared compact Policy + WDL Value heads to a JEPA backbone."""

    def __init__(self, jepa: ChessJEPABase) -> None:
        super().__init__()
        self.jepa = jepa
        self.policy_head = BilinearPolicyHead(jepa.cfg.d_model)
        self.value_head = WDLValueHead(jepa.cfg.d_model)

    def forward_from_latent(self, enc: EncoderOutput) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (policy_logits [B, 4228], wdl_logits [B, 3]) from an EncoderOutput."""
        return self.policy_head(enc), self.value_head(enc)

    def forward(
        self,
        squares: torch.Tensor,
        global_feats: torch.Tensor,
        ep_square: torch.Tensor,
        turn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, EncoderOutput]:
        enc = self.jepa.encode_by_turn(squares, global_feats, ep_square, turn)
        policy_logits, wdl_logits = self.forward_from_latent(enc)
        return policy_logits, wdl_logits, enc


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    """Count total (or trainable) parameters in a module."""
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))


def parameter_breakdown(jepa: ChessJEPABase) -> dict[str, int]:
    """Return a readable parameter count breakdown for logging and comparisons."""
    info: dict[str, int] = {"total": count_parameters(jepa)}
    if isinstance(jepa, DualChessJEPA):
        info["encoder_w"] = count_parameters(jepa.encoder_w)
        info["encoder_b"] = count_parameters(jepa.encoder_b)
        info["predictor_w"] = count_parameters(jepa.predictor_w)
        info["predictor_b"] = count_parameters(jepa.predictor_b)
        info["inference_encoders"] = info["encoder_w"] + info["encoder_b"]
    elif isinstance(jepa, SharedAdapterChessJEPA):
        info["encoder_shared_plus_adapters"] = count_parameters(jepa.encoder)
        adapter_params = sum(
            count_parameters(blk.side_adapter)
            for blk in jepa.encoder.blocks
            if blk.side_adapter is not None
        )
        info["side_adapters_only"] = adapter_params
        info["predictor_w"] = count_parameters(jepa.predictor_w)
        info["predictor_b"] = count_parameters(jepa.predictor_b)
        info["inference_encoders"] = info["encoder_shared_plus_adapters"]
    elif isinstance(jepa, SingleChessJEPA):
        info["encoder"] = count_parameters(jepa.encoder)
        info["predictor"] = count_parameters(jepa.predictor)
        info["inference_encoders"] = info["encoder"]
    return info


def player_parameter_breakdown(player: ChessPlayer) -> dict[str, int]:
    """Return full, inference, and per-move active parameter counts for scaling studies."""
    jepa_info = parameter_breakdown(player.jepa)
    policy_params = count_parameters(player.policy_head)
    value_params = count_parameters(player.value_head)
    head_params = policy_params + value_params

    if isinstance(player.jepa, DualChessJEPA):
        active_encoder = jepa_info["encoder_w"]
    elif isinstance(player.jepa, SharedAdapterChessJEPA):
        active_encoder = jepa_info["encoder_shared_plus_adapters"]
    else:
        active_encoder = jepa_info["encoder"]

    return {
        "params_total": count_parameters(player),
        "params_jepa_total": jepa_info["total"],
        "params_inference": jepa_info["inference_encoders"] + head_params,
        "params_active_per_move": active_encoder + head_params,
        "params_single_encoder": active_encoder,
        "params_heads": head_params,
        "params_policy_head": policy_params,
        "params_value_head": value_params,
    }


def _transformer_forward_flops(d_model: int, n_layers: int, mlp_ratio: float, seq_len: int = 65) -> float:
    """Approximate forward-pass FLOPs per sample for a Transformer stack (2 FLOPs per MAC)."""
    # Per block: QKV (3D^2) + OutProj (D^2) + MLP (2 * mlp_ratio * D^2) + Attention (2 * seq_len * D)
    linear_per_tok = 2.0 * (4.0 + 2.0 * mlp_ratio) * (d_model**2)
    attn_flops = 4.0 * (seq_len**2) * d_model
    return float(n_layers * (seq_len * linear_per_tok + attn_flops))


def estimate_flops_per_sample(cfg: ModelConfig) -> dict[str, float]:
    """Estimate forward+backward FLOPs per training sample for pretrain and finetune steps."""
    enc_fwd = _transformer_forward_flops(cfg.d_model, cfg.n_layers, cfg.mlp_ratio, seq_len=65)
    pred_fwd = _transformer_forward_flops(cfg.predictor_dim, cfg.predictor_layers, cfg.mlp_ratio, seq_len=65)
    # Bilinear policy head + value head forward FLOPs (small but exact)
    proj_dim = max(64, cfg.d_model // 2)
    head_fwd = 2.0 * (64.0 * 2.0 * cfg.d_model * proj_dim + 64.0 * 64.0 * proj_dim + cfg.d_model**2)

    # Standard rule: backward ~= 2x forward (total = 3x forward for grad-enabled passes, 1x for no_grad)
    if cfg.mode in ("dual", "shared_adapter"):
        # Pretrain per sample:
        # - encode s with E_W and E_B (2x fwd+bwd)
        # - encode s_{t+1} under no_grad (1x fwd)
        # - predict transition (1x fwd+bwd)
        # - masked encode + masked predict (1x enc fwd+bwd + 1x pred fwd+bwd)
        pretrain_step = 3.0 * (3.0 * enc_fwd + 2.0 * pred_fwd) + 1.0 * enc_fwd
        # Finetune per sample (with retain_align ~ 2 extra encodes; without = 1 encode)
        finetune_step_no_align = 3.0 * (enc_fwd + head_fwd)
        finetune_step_with_align = 3.0 * (3.0 * enc_fwd + head_fwd)
    else:
        # Single mode: encode s (fwd+bwd), encode s_{t+1} (no_grad), predict (fwd+bwd), mask enc+pred (fwd+bwd)
        pretrain_step = 3.0 * (2.0 * enc_fwd + 2.0 * pred_fwd) + 1.0 * enc_fwd
        finetune_step_no_align = 3.0 * (enc_fwd + head_fwd)
        finetune_step_with_align = finetune_step_no_align

    return {
        "inference_fwd_flops": enc_fwd + head_fwd,
        "pretrain_sample_flops": pretrain_step,
        "finetune_sample_flops": finetune_step_no_align,
        "finetune_sample_flops_with_align": finetune_step_with_align,
    }
