"""Board tokenization, factored move encoding, policy indexing, and color-flip symmetry."""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np
import torch

# Piece token vocabulary (64 squares):
# 0 = empty, 1..6 = White PNBRQK, 7..12 = Black pnbrqk, 13 = [MASK]
EMPTY_TOKEN = 0
MASK_TOKEN = 13
PIECE_VOCAB_SIZE = 14
NUM_SQUARES = 64
NO_EP_SQUARE = 64
GLOBAL_FEAT_DIM = 7

# Promotion indices for factored action encoding (ActionPredictor)
PROMO_NONE = 0
PROMO_KNIGHT = 1
PROMO_BISHOP = 2
PROMO_ROOK = 3
PROMO_QUEEN = 4
NUM_PROMO_TYPES = 5

_PIECE_TO_TOKEN: dict[tuple[bool, int], int] = {
    (chess.WHITE, chess.PAWN): 1,
    (chess.WHITE, chess.KNIGHT): 2,
    (chess.WHITE, chess.BISHOP): 3,
    (chess.WHITE, chess.ROOK): 4,
    (chess.WHITE, chess.QUEEN): 5,
    (chess.WHITE, chess.KING): 6,
    (chess.BLACK, chess.PAWN): 7,
    (chess.BLACK, chess.KNIGHT): 8,
    (chess.BLACK, chess.BISHOP): 9,
    (chess.BLACK, chess.ROOK): 10,
    (chess.BLACK, chess.QUEEN): 11,
    (chess.BLACK, chess.KING): 12,
}

_PROMO_CHESS_TO_IDX: dict[int | None, int] = {
    None: PROMO_NONE,
    chess.KNIGHT: PROMO_KNIGHT,
    chess.BISHOP: PROMO_BISHOP,
    chess.ROOK: PROMO_ROOK,
    chess.QUEEN: PROMO_QUEEN,
}

_PROMO_IDX_TO_CHESS: dict[int, int | None] = {v: k for k, v in _PROMO_CHESS_TO_IDX.items()}

# Piece values for probe labels (standard pawn units)
PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

# Precomputed square flip map: rank r -> 7 - r (same as sq ^ 56)
SQUARE_FLIP_PERM = np.array([sq ^ 56 for sq in range(NUM_SQUARES)], dtype=np.int64)

# Precomputed piece token color-swap lookup: 0->0, 1..6<->7..12, 13->13
PIECE_COLOR_SWAP = np.array([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 13], dtype=np.int64)

# Policy action indexing:
# 0..4095: from_sq * 64 + to_sq (all non-promotion moves AND Queen promotions)
# 4096..4227: 132 underpromotion moves (Knight, Bishop, Rook) from rank 7->8 (White) or 2->1 (Black)
_UNDERPROMO_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
_UNDERPROMO_LIST: list[tuple[int, int, int]] = []  # (from_sq, to_sq, chess_piece)
_UNDERPROMO_TO_IDX: dict[tuple[int, int, int], int] = {}

for _from_rank, _to_rank in ((6, 7), (1, 0)):
    for _from_file in range(8):
        _from_sq = _from_rank * 8 + _from_file
        for _df in (-1, 0, 1):
            _to_file = _from_file + _df
            if 0 <= _to_file < 8:
                _to_sq = _to_rank * 8 + _to_file
                for _piece in _UNDERPROMO_PIECES:
                    _idx = 4096 + len(_UNDERPROMO_LIST)
                    _UNDERPROMO_TO_IDX[(_from_sq, _to_sq, _piece)] = _idx
                    _UNDERPROMO_LIST.append((_from_sq, _to_sq, _piece))

NUM_UNDERPROMOS = len(_UNDERPROMO_LIST)  # 132
NUM_POLICY_ACTIONS = 4096 + NUM_UNDERPROMOS  # 4228

UNDERPROMO_FROM_SQ = np.array([x[0] for x in _UNDERPROMO_LIST], dtype=np.int64)
UNDERPROMO_TO_SQ = np.array([x[1] for x in _UNDERPROMO_LIST], dtype=np.int64)
UNDERPROMO_PIECE_TYPE = np.array([_UNDERPROMO_PIECES.index(x[2]) for x in _UNDERPROMO_LIST], dtype=np.int64)

# Precomputed policy action flip map under color-flip (board.mirror())
_POLICY_FLIP_LIST = [0] * NUM_POLICY_ACTIONS
for _f in range(64):
    for _t in range(64):
        _POLICY_FLIP_LIST[_f * 64 + _t] = (_f ^ 56) * 64 + (_t ^ 56)
for _offset, (_f, _t, _p) in enumerate(_UNDERPROMO_LIST):
    _POLICY_FLIP_LIST[4096 + _offset] = _UNDERPROMO_TO_IDX[(_f ^ 56, _t ^ 56, _p)]
POLICY_FLIP_PERM = np.array(_POLICY_FLIP_LIST, dtype=np.int64)


@dataclass
class EncodedBoard:
    """Encoded representation of a single chess position."""

    squares: np.ndarray  # int64[64], values in 0..12
    global_feats: np.ndarray  # float32[7]
    ep_square: int  # 0..63 or 64 (none)


def encode_board(board: chess.Board) -> EncodedBoard:
    """Convert a python-chess Board into token IDs, global state features, and EP square."""
    squares = np.zeros(NUM_SQUARES, dtype=np.int64)
    for sq, piece in board.piece_map().items():
        squares[sq] = _PIECE_TO_TOKEN[(piece.color, piece.piece_type)]

    has_ep = board.ep_square is not None
    ep_sq = int(board.ep_square) if has_ep else NO_EP_SQUARE

    global_feats = np.array(
        [
            1.0 if board.turn == chess.WHITE else 0.0,
            1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0,
            1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0,
            1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0,
            1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0,
            min(float(board.halfmove_clock), 100.0) / 100.0,
            1.0 if has_ep else 0.0,
        ],
        dtype=np.float32,
    )
    return EncodedBoard(squares=squares, global_feats=global_feats, ep_square=ep_sq)


def encode_board_pair(board: chess.Board) -> tuple[np.ndarray, np.ndarray, int]:
    """Convenience tuple wrapper for encode_board."""
    enc = encode_board(board)
    return enc.squares, enc.global_feats, enc.ep_square


def flip_encoded_numpy(
    squares: np.ndarray, global_feats: np.ndarray, ep_square: np.ndarray | int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | int]:
    """Apply exact color-flip symmetry (matching board.mirror()) in NumPy.

    Supports single positions (64,) or batched positions (N, 64).
    """
    flipped_sq = PIECE_COLOR_SWAP[squares[..., SQUARE_FLIP_PERM]]

    flipped_gf = global_feats.copy()
    flipped_gf[..., 0] = 1.0 - global_feats[..., 0]
    flipped_gf[..., 1] = global_feats[..., 3]
    flipped_gf[..., 2] = global_feats[..., 4]
    flipped_gf[..., 3] = global_feats[..., 1]
    flipped_gf[..., 4] = global_feats[..., 2]

    if isinstance(ep_square, (int, np.integer)):
        flipped_ep: np.ndarray | int = int(ep_square) ^ 56 if int(ep_square) < 64 else NO_EP_SQUARE
    else:
        flipped_ep = np.where(ep_square < 64, ep_square ^ 56, NO_EP_SQUARE)

    return flipped_sq, flipped_gf, flipped_ep


_FLIP_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_flip_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _FLIP_CACHE.get(device)
    if cached is None:
        sq_perm = torch.as_tensor(SQUARE_FLIP_PERM, dtype=torch.long, device=device)
        piece_swap = torch.as_tensor(PIECE_COLOR_SWAP, dtype=torch.long, device=device)
        policy_perm = torch.as_tensor(POLICY_FLIP_PERM, dtype=torch.long, device=device)
        cached = (sq_perm, piece_swap, policy_perm)
        _FLIP_CACHE[device] = cached
    return cached


def get_policy_flip_perm_torch(device: torch.device) -> torch.Tensor:
    """Return cached POLICY_FLIP_PERM tensor on the requested device."""
    return _get_flip_tensors(device)[2]


def flip_encoded_torch(
    squares: torch.Tensor, global_feats: torch.Tensor, ep_square: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact color-flip symmetry (matching board.mirror()) on PyTorch tensors."""
    sq_perm, piece_swap, _ = _get_flip_tensors(squares.device)
    if piece_swap.dtype != squares.dtype:
        piece_swap = piece_swap.to(squares.dtype)

    flipped_sq = piece_swap[squares.index_select(-1, sq_perm)]

    flipped_gf = global_feats.clone()
    flipped_gf[..., 0] = 1.0 - global_feats[..., 0]
    flipped_gf[..., 1] = global_feats[..., 3]
    flipped_gf[..., 2] = global_feats[..., 4]
    flipped_gf[..., 3] = global_feats[..., 1]
    flipped_gf[..., 4] = global_feats[..., 2]

    flipped_ep = torch.where(ep_square < 64, ep_square ^ 56, torch.full_like(ep_square, NO_EP_SQUARE))
    return flipped_sq, flipped_gf, flipped_ep


def encode_move_factored(move: chess.Move) -> tuple[int, int, int]:
    """Encode a chess.Move into (from_sq, to_sq, promo_idx)."""
    return int(move.from_square), int(move.to_square), _PROMO_CHESS_TO_IDX[move.promotion]


def flip_move_factored(from_sq: int, to_sq: int, promo_idx: int) -> tuple[int, int, int]:
    """Color-flip a factored move to match board.mirror()."""
    return from_sq ^ 56, to_sq ^ 56, promo_idx


def flip_move_factored_torch(
    from_sq: torch.Tensor, to_sq: torch.Tensor, promo_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Color-flip batched factored move tensors."""
    return from_sq ^ 56, to_sq ^ 56, promo_idx


def move_to_policy_index(move: chess.Move) -> int:
    """Map any legal chess.Move to an index in [0, NUM_POLICY_ACTIONS)."""
    if move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        return _UNDERPROMO_TO_IDX[(move.from_square, move.to_square, move.promotion)]
    return move.from_square * 64 + move.to_square


def policy_index_to_move(board: chess.Board, index: int) -> chess.Move:
    """Invert move_to_policy_index given the current board position."""
    if index >= 4096:
        from_sq, to_sq, promo = _UNDERPROMO_LIST[index - 4096]
        return chess.Move(from_sq, to_sq, promotion=promo)
    from_sq, to_sq = divmod(index, 64)
    piece = board.piece_at(from_sq)
    promo: int | None = None
    if piece is not None and piece.piece_type == chess.PAWN:
        to_rank = chess.square_rank(to_sq)
        if to_rank in (0, 7):
            promo = chess.QUEEN
    return chess.Move(from_sq, to_sq, promotion=promo)


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return boolean mask of shape (NUM_POLICY_ACTIONS,) for legal moves on board."""
    mask = np.zeros(NUM_POLICY_ACTIONS, dtype=bool)
    for move in board.legal_moves:
        mask[move_to_policy_index(move)] = True
    return mask


def material_balance(board: chess.Board) -> float:
    """White material minus Black material in pawn units (objective perspective)."""
    score = 0.0
    for piece in board.piece_map().values():
        val = PIECE_VALUES[piece.piece_type]
        score += val if piece.color == chess.WHITE else -val
    return score


def wdl_from_result(result_str: str) -> int:
    """Map PGN game result string to objective WDL class: 0=Black win, 1=Draw, 2=White win."""
    if result_str == "1-0":
        return 2
    if result_str == "0-1":
        return 0
    return 1


def wdl_from_cp(cp_white: float, scale: float = 200.0) -> np.ndarray:
    """Convert White-perspective centipawns to soft [P(BlackWin), P(Draw), P(WhiteWin)]."""
    # Smooth logistic conversion suitable for training value heads from engine evals
    win_prob_white = 1.0 / (1.0 + np.exp(-cp_white / scale))
    # Draw probability peaks around 0 cp
    draw_prob = float(np.exp(-((cp_white / (scale * 1.5)) ** 2)) * 0.5)
    rem = 1.0 - draw_prob
    p_white = rem * win_prob_white
    p_black = rem * (1.0 - win_prob_white)
    return np.array([p_black, draw_prob, p_white], dtype=np.float32)
