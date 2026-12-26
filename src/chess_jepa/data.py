"""Dataset storage, PGN/JSONL loaders, Stockfish annotator, and fast tactical bootstrap generator."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from typing import Iterable

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
from torch.utils.data import Dataset

from chess_jepa.encoding import (
    encode_board,
    encode_move_factored,
    material_balance,
    move_to_policy_index,
    wdl_from_cp,
    wdl_from_result,
)

# Simple Piece-Square Tables (White perspective, rank 1..8 = index 0..63) for fast bootstrap games
_PST_PAWN = np.array(
    [
        0, 0, 0, 0, 0, 0, 0, 0,
        5, 10, 10, -20, -20, 10, 10, 5,
        5, -5, -10, 0, 0, -10, -5, 5,
        0, 0, 0, 20, 20, 0, 0, 0,
        5, 5, 10, 25, 25, 10, 5, 5,
        10, 10, 20, 30, 30, 20, 10, 10,
        50, 50, 50, 50, 50, 50, 50, 50,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    dtype=np.float32,
)
_PST_KNIGHT = np.array(
    [
        -50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50,
    ],
    dtype=np.float32,
)
_PST_BISHOP = np.array(
    [
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10, 5, 0, 0, 0, 0, 5, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -20, -10, -10, -10, -10, -10, -10, -20,
    ],
    dtype=np.float32,
)
_PST_ROOK = np.array(
    [
        0, 0, 0, 5, 5, 0, 0, 0,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        5, 10, 10, 10, 10, 10, 10, 5,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    dtype=np.float32,
)
_PST_QUEEN = np.array(
    [
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 5, 0, 0, 0, 0, -10,
        -10, 5, 5, 5, 5, 5, 0, -10,
        0, 0, 5, 5, 5, 5, 0, -5,
        -5, 0, 5, 5, 5, 5, 0, -5,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20,
    ],
    dtype=np.float32,
)
_PST_KING = np.array(
    [
        20, 30, 10, 0, 0, 10, 30, 20,
        20, 20, 0, 0, 0, 0, 20, 20,
        -10, -20, -20, -20, -20, -20, -20, -10,
        -20, -30, -30, -40, -40, -30, -30, -20,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
    ],
    dtype=np.float32,
)

_PST_MAP = {
    chess.PAWN: _PST_PAWN,
    chess.KNIGHT: _PST_KNIGHT,
    chess.BISHOP: _PST_BISHOP,
    chess.ROOK: _PST_ROOK,
    chess.QUEEN: _PST_QUEEN,
    chess.KING: _PST_KING,
}

_CP_VALUES = {
    chess.PAWN: 100.0,
    chess.KNIGHT: 320.0,
    chess.BISHOP: 330.0,
    chess.ROOK: 500.0,
    chess.QUEEN: 900.0,
    chess.KING: 0.0,
}


def static_eval_cp_white(board: chess.Board) -> float:
    """Fast static evaluation in centipawns from White's perspective."""
    if board.is_checkmate():
        return -10000.0 if board.turn == chess.WHITE else 10000.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    score = 0.0
    for sq, piece in board.piece_map().items():
        val = _CP_VALUES[piece.piece_type]
        if piece.color == chess.WHITE:
            score += val + float(_PST_MAP[piece.piece_type][sq])
        else:
            score -= val + float(_PST_MAP[piece.piece_type][sq ^ 56])
    return score


def select_heuristic_move(
    board: chess.Board,
    rng: np.random.Generator,
    temperature: float = 45.0,
    epsilon: float = 0.12,
) -> chess.Move:
    """Choose a move using a fast 1-ply tactical/PST evaluator with controlled diversity."""
    legal = list(board.legal_moves)
    if len(legal) == 1:
        return legal[0]

    if rng.random() < epsilon:
        return legal[int(rng.integers(len(legal)))]

    sign = 1.0 if board.turn == chess.WHITE else -1.0
    scores = np.empty(len(legal), dtype=np.float64)

    for i, move in enumerate(legal):
        # Quick tactical bonus before pushing
        capture_bonus = 0.0
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            v_val = _CP_VALUES[victim.piece_type] if victim else 100.0
            a_val = _CP_VALUES[attacker.piece_type] if attacker else 100.0
            capture_bonus = 0.15 * (v_val - 0.1 * a_val)

        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move
        eval_side = sign * static_eval_cp_white(board)
        if board.is_check():
            eval_side += 20.0
        # Slight penalty for leaving the moved piece hanging to an immediate recapture
        if board.is_attacked_by(board.turn, move.to_square):
            moved = board.piece_at(move.to_square)
            if moved is not None:
                eval_side -= 0.45 * _CP_VALUES[moved.piece_type]
        board.pop()
        scores[i] = eval_side + capture_bonus

    if temperature <= 1e-6:
        return legal[int(np.argmax(scores))]

    shifted = (scores - np.max(scores)) / temperature
    probs = np.exp(np.clip(shifted, -30.0, 0.0))
    probs /= probs.sum()
    return legal[int(rng.choice(len(legal), p=probs))]


class TransitionDataset(Dataset):
    """Compact in-memory transition dataset for JEPA pretraining, linear probes, and fine-tuning."""

    ARRAY_KEYS = (
        "s_squares",
        "s_global",
        "s_ep",
        "next_squares",
        "next_global",
        "next_ep",
        "move_from",
        "move_to",
        "move_promo",
        "policy_idx",
        "turn",
        "wdl_target",
        "material",
        "in_check",
    )

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = {k: np.asarray(arrays[k]) for k in self.ARRAY_KEYS}
        self._length = len(self.arrays["s_squares"])

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        a = self.arrays
        return {
            "s_squares": torch.tensor(a["s_squares"][idx], dtype=torch.long),
            "s_global": torch.tensor(a["s_global"][idx], dtype=torch.float32),
            "s_ep": torch.tensor(a["s_ep"][idx], dtype=torch.long),
            "next_squares": torch.tensor(a["next_squares"][idx], dtype=torch.long),
            "next_global": torch.tensor(a["next_global"][idx], dtype=torch.float32),
            "next_ep": torch.tensor(a["next_ep"][idx], dtype=torch.long),
            "move_from": torch.tensor(a["move_from"][idx], dtype=torch.long),
            "move_to": torch.tensor(a["move_to"][idx], dtype=torch.long),
            "move_promo": torch.tensor(a["move_promo"][idx], dtype=torch.long),
            "policy_idx": torch.tensor(a["policy_idx"][idx], dtype=torch.long),
            "turn": torch.tensor(a["turn"][idx], dtype=torch.long),
            "wdl_target": torch.tensor(a["wdl_target"][idx], dtype=torch.float32),
            "material": torch.tensor(a["material"][idx], dtype=torch.float32),
            "in_check": torch.tensor(a["in_check"][idx], dtype=torch.float32),
        }

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **self.arrays)
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "TransitionDataset":
        with np.load(path) as data:
            arrays = {k: data[k] for k in cls.ARRAY_KEYS}
        return cls(arrays)

    def subset(self, indices: np.ndarray) -> "TransitionDataset":
        return TransitionDataset({k: v[indices] for k, v in self.arrays.items()})

    def train_val_split(
        self, val_fraction: float = 0.1, seed: int = 42
    ) -> tuple["TransitionDataset", "TransitionDataset"]:
        n = len(self)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * val_fraction)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        return self.subset(train_idx), self.subset(val_idx)


def _pack_records(records: list[dict]) -> TransitionDataset:
    if not records:
        raise ValueError("No chess transitions were collected.")
    return TransitionDataset(
        {
            "s_squares": np.stack([r["s_squares"] for r in records]).astype(np.uint8),
            "s_global": np.stack([r["s_global"] for r in records]).astype(np.float32),
            "s_ep": np.array([r["s_ep"] for r in records], dtype=np.uint8),
            "next_squares": np.stack([r["next_squares"] for r in records]).astype(np.uint8),
            "next_global": np.stack([r["next_global"] for r in records]).astype(np.float32),
            "next_ep": np.array([r["next_ep"] for r in records], dtype=np.uint8),
            "move_from": np.array([r["move_from"] for r in records], dtype=np.uint8),
            "move_to": np.array([r["move_to"] for r in records], dtype=np.uint8),
            "move_promo": np.array([r["move_promo"] for r in records], dtype=np.uint8),
            "policy_idx": np.array([r["policy_idx"] for r in records], dtype=np.int16),
            "turn": np.array([r["turn"] for r in records], dtype=np.uint8),
            "wdl_target": np.stack([r["wdl_target"] for r in records]).astype(np.float32),
            "material": np.array([r["material"] for r in records], dtype=np.float32),
            "in_check": np.array([r["in_check"] for r in records], dtype=np.uint8),
        }
    )


def _make_transition_record(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    wdl_target: np.ndarray,
) -> dict:
    enc_s = encode_board(board_before)
    enc_n = encode_board(board_after)
    f_sq, t_sq, promo = encode_move_factored(move)
    return {
        "s_squares": enc_s.squares,
        "s_global": enc_s.global_feats,
        "s_ep": enc_s.ep_square,
        "next_squares": enc_n.squares,
        "next_global": enc_n.global_feats,
        "next_ep": enc_n.ep_square,
        "move_from": f_sq,
        "move_to": t_sq,
        "move_promo": promo,
        "policy_idx": move_to_policy_index(move),
        "turn": 1 if board_before.turn == chess.WHITE else 0,
        "wdl_target": wdl_target,
        "material": material_balance(board_before),
        "in_check": 1 if board_before.is_check() else 0,
    }


def generate_heuristic_dataset(
    num_games: int = 200,
    max_plies: int = 100,
    temperature: float = 45.0,
    epsilon: float = 0.12,
    seed: int = 42,
    max_positions: int | None = None,
) -> TransitionDataset:
    """Generate realistic legal chess transitions via fast tactical/PST games."""
    rng = np.random.default_rng(seed)
    records: list[dict] = []

    for _ in range(num_games):
        board = chess.Board()
        game_steps: list[tuple[chess.Board, chess.Move, chess.Board, float]] = []

        for _ply in range(max_plies):
            if board.is_game_over():
                break
            move = select_heuristic_move(board, rng=rng, temperature=temperature, epsilon=epsilon)
            before = board.copy(stack=False)
            board.push(move)
            after = board.copy(stack=False)
            cp = static_eval_cp_white(before)
            game_steps.append((before, move, after, cp))

        # Game outcome WDL blended with positional static eval for cleaner signal
        if board.is_game_over():
            res_class = wdl_from_result(board.result())
            outcome_wdl = np.zeros(3, dtype=np.float32)
            outcome_wdl[res_class] = 1.0
            outcome_weight = 0.65
        else:
            final_cp = static_eval_cp_white(board)
            outcome_wdl = wdl_from_cp(final_cp, scale=220.0)
            outcome_weight = 0.50

        for before, move, after, cp in game_steps:
            pos_wdl = wdl_from_cp(cp, scale=250.0)
            target_wdl = (outcome_weight * outcome_wdl + (1.0 - outcome_weight) * pos_wdl).astype(np.float32)
            target_wdl /= target_wdl.sum()
            records.append(_make_transition_record(before, move, after, target_wdl))
            if max_positions is not None and len(records) >= max_positions:
                return _pack_records(records)

    return _pack_records(records)


def build_dataset_from_pgn(
    pgn_paths: Iterable[str | Path],
    max_games: int | None = None,
    max_positions: int | None = None,
    min_elo: int = 0,
    skip_first_plies: int = 0,
) -> TransitionDataset:
    """Extract transition records from one or more PGN files."""
    records: list[dict] = []
    games_parsed = 0

    for pgn_path in pgn_paths:
        with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                if max_games is not None and games_parsed >= max_games:
                    break
                game = chess.pgn.read_game(f)
                if game is None:
                    break

                # Optional Elo filtering
                if min_elo > 0:
                    try:
                        w_elo = int(game.headers.get("WhiteElo", "0"))
                        b_elo = int(game.headers.get("BlackElo", "0"))
                    except ValueError:
                        continue
                    if min(w_elo, b_elo) < min_elo:
                        continue

                result_str = game.headers.get("Result", "*")
                if result_str not in ("1-0", "0-1", "1/2-1/2"):
                    continue

                wdl_class = wdl_from_result(result_str)
                wdl_vec = np.zeros(3, dtype=np.float32)
                wdl_vec[wdl_class] = 1.0

                board = game.board()
                for ply_idx, move in enumerate(game.mainline_moves()):
                    if move not in board.legal_moves:
                        break
                    before = board.copy(stack=False)
                    board.push(move)
                    if ply_idx < skip_first_plies:
                        continue
                    after = board.copy(stack=False)
                    records.append(_make_transition_record(before, move, after, wdl_vec))
                    if max_positions is not None and len(records) >= max_positions:
                        return _pack_records(records)

                games_parsed += 1

    return _pack_records(records)


def build_dataset_from_jsonl(
    jsonl_path: str | Path,
    max_positions: int | None = None,
    cp_scale: float = 200.0,
) -> TransitionDataset:
    """Load positions from JSONL with keys: fen, move (UCI), and optional cp or wdl."""
    records: list[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            board = chess.Board(item["fen"])
            move = chess.Move.from_uci(item["move"])
            if move not in board.legal_moves:
                continue

            if "wdl" in item:
                wdl = np.asarray(item["wdl"], dtype=np.float32)
                wdl = wdl / max(float(wdl.sum()), 1e-6)
            elif "cp" in item:
                cp_val = float(item["cp"])
                if not math.isfinite(cp_val):
                    cp_val = 0.0
                wdl = wdl_from_cp(cp_val, scale=cp_scale)
            else:
                wdl = wdl_from_cp(static_eval_cp_white(board), scale=cp_scale)

            before = board.copy(stack=False)
            board.push(move)
            after = board.copy(stack=False)
            records.append(_make_transition_record(before, move, after, wdl))
            if max_positions is not None and len(records) >= max_positions:
                break

    return _pack_records(records)


def annotate_fens_with_stockfish(
    fens: Iterable[str],
    stockfish_path: str = "stockfish",
    depth: int = 10,
    cp_scale: float = 200.0,
) -> TransitionDataset:
    """Use a local Stockfish binary to label FEN positions with best move and WDL."""
    records: list[dict] = []
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    try:
        limit = chess.engine.Limit(depth=depth)
        for fen in fens:
            board = chess.Board(fen)
            if board.is_game_over():
                continue
            info = engine.analyse(board, limit)
            pv = info.get("pv")
            score = info.get("score")
            if not pv or score is None:
                continue
            best_move = pv[0]
            white_score = score.white()
            cp = float(white_score.score(mate_score=2000))
            wdl = wdl_from_cp(cp, scale=cp_scale)

            before = board.copy(stack=False)
            board.push(best_move)
            after = board.copy(stack=False)
            records.append(_make_transition_record(before, best_move, after, wdl))
    finally:
        engine.quit()

    return _pack_records(records)


def _stockfish_worker_generate(args: tuple) -> list[dict]:
    """Worker process generating Stockfish-annotated transitions from diverse games."""
    worker_id, num_games, max_plies, sf_path, analysis_depth, play_depth, cp_scale, seed = args
    rng = np.random.default_rng(seed + worker_id * 1009)
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    records: list[dict] = []
    try:
        engine.configure({"Threads": 1, "Hash": 16})
        an_limit = chess.engine.Limit(depth=analysis_depth)
        play_limit = chess.engine.Limit(depth=play_depth)

        for _ in range(num_games):
            board = chess.Board()
            # Random opening diversity (2..6 plies) so every game explores distinct lines
            open_plies = int(rng.integers(2, 7))
            for _ in range(open_plies):
                if board.is_game_over():
                    break
                legal = list(board.legal_moves)
                board.push(legal[int(rng.integers(len(legal)))])

            for _ply in range(max_plies):
                if board.is_game_over():
                    break

                # Analyze current position for high-quality training label (best move + cp WDL)
                info = engine.analyse(board, an_limit)
                pv = info.get("pv")
                score = info.get("score")
                if not pv or score is None:
                    break
                best_move = pv[0]
                if best_move not in board.legal_moves:
                    break
                cp = float(score.white().score(mate_score=2000))
                wdl = wdl_from_cp(cp, scale=cp_scale)

                before = board.copy(stack=False)
                after = board.copy(stack=False)
                after.push(best_move)
                records.append(_make_transition_record(before, best_move, after, wdl))

                # Advance the game with slight variety (80% strong SF move, 20% heuristic/noisy move)
                if rng.random() < 0.80:
                    if play_depth == analysis_depth:
                        play_mv = best_move
                    else:
                        res = engine.play(board, play_limit)
                        play_mv = res.move if res.move in board.legal_moves else best_move
                else:
                    play_mv = select_heuristic_move(board, rng=rng, temperature=60.0, epsilon=0.15)
                board.push(play_mv)
    finally:
        engine.quit()

    return records


def generate_stockfish_dataset(
    num_games: int = 120,
    max_plies: int = 80,
    stockfish_path: str = "stockfish",
    analysis_depth: int = 8,
    play_depth: int = 4,
    cp_scale: float = 200.0,
    workers: int = 4,
    seed: int = 42,
    max_positions: int | None = None,
) -> TransitionDataset:
    """Generate a diverse chess dataset with Stockfish best-move & centipawn WDL labels in parallel."""
    workers = max(1, min(workers, num_games))
    base = num_games // workers
    rem = num_games % workers
    tasks = []
    for wid in range(workers):
        g_count = base + (1 if wid < rem else 0)
        tasks.append((wid, g_count, max_plies, stockfish_path, analysis_depth, play_depth, cp_scale, seed))

    all_records: list[dict] = []
    if workers == 1:
        all_records = _stockfish_worker_generate(tasks[0])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for chunk in ex.map(_stockfish_worker_generate, tasks):
                all_records.extend(chunk)

    if max_positions is not None and len(all_records) > max_positions:
        all_records = all_records[:max_positions]
    return _pack_records(all_records)
