"""Head-to-head match runner, heuristic benchmark, and optional Stockfish UCI evaluator."""

from __future__ import annotations

import math
from typing import Callable

import chess
import chess.engine
import numpy as np

from chess_jepa.data import select_heuristic_move, static_eval_cp_white
from chess_jepa.engine import ChessJEPAEngine

MoveFn = Callable[[chess.Board], chess.Move]


def play_single_game(
    white_fn: MoveFn,
    black_fn: MoveFn,
    max_plies: int = 160,
    opening_moves: list[chess.Move] | None = None,
) -> dict:
    """Play a single legal chess game and return result, move count, and UCI move history."""
    board = chess.Board()
    history: list[str] = []

    if opening_moves:
        for mv in opening_moves:
            if mv in board.legal_moves:
                board.push(mv)
                history.append(mv.uci())

    for _ in range(max_plies):
        if board.is_game_over():
            break
        mv = white_fn(board) if board.turn == chess.WHITE else black_fn(board)
        if mv not in board.legal_moves:
            raise ValueError(f"Illegal move {mv} attempted on {board.fen()}")
        board.push(mv)
        history.append(mv.uci())

    if board.is_game_over():
        res = board.result()
        adjudicated = False
    else:
        # Adjudicate capped games cleanly by material/PST threshold or draw
        cp = static_eval_cp_white(board)
        if cp >= 450.0:
            res = "1-0"
        elif cp <= -450.0:
            res = "0-1"
        else:
            res = "1/2-1/2"
        adjudicated = True

    return {
        "result": res,
        "plies": len(history),
        "adjudicated": adjudicated,
        "moves": history,
    }


def _elo_from_score(score: float) -> float:
    clamped = min(max(score, 1e-3), 1.0 - 1e-3)
    return float(-400.0 * math.log10((1.0 - clamped) / clamped))


def run_match(
    player_a: MoveFn,
    player_b: MoveFn,
    num_games: int = 10,
    max_plies: int = 140,
    random_opening_plies: int = 4,
    seed: int = 42,
) -> dict:
    """Play an alternating-color match between player_a and player_b."""
    rng = np.random.default_rng(seed)
    wins, draws, losses = 0, 0, 0

    for g in range(num_games):
        # Generate shared opening book pair every 2 games so both sides play the same opening
        if g % 2 == 0:
            tmp = chess.Board()
            opening: list[chess.Move] = []
            for _ in range(random_opening_plies):
                if tmp.is_game_over():
                    break
                legal = list(tmp.legal_moves)
                mv = legal[int(rng.integers(len(legal)))]
                tmp.push(mv)
                opening.append(mv)
            a_is_white = True
        else:
            a_is_white = False

        if a_is_white:
            out = play_single_game(player_a, player_b, max_plies=max_plies, opening_moves=opening)
            if out["result"] == "1-0":
                wins += 1
            elif out["result"] == "0-1":
                losses += 1
            else:
                draws += 1
        else:
            out = play_single_game(player_b, player_a, max_plies=max_plies, opening_moves=opening)
            if out["result"] == "0-1":
                wins += 1
            elif out["result"] == "1-0":
                losses += 1
            else:
                draws += 1

    total = max(1, wins + draws + losses)
    score = (wins + 0.5 * draws) / total
    return {
        "games": total,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": score,
        "elo_diff": _elo_from_score(score),
    }


def benchmark_vs_random(engine: ChessJEPAEngine, num_games: int = 10, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed + 101)

    def random_player(board: chess.Board) -> chess.Move:
        legal = list(board.legal_moves)
        return legal[int(rng.integers(len(legal)))]

    return run_match(engine.choose_move, random_player, num_games=num_games, seed=seed)


def benchmark_vs_heuristic(
    engine: ChessJEPAEngine,
    num_games: int = 10,
    heuristic_epsilon: float = 0.25,
    heuristic_temp: float = 60.0,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed + 202)

    def heur_player(board: chess.Board) -> chess.Move:
        return select_heuristic_move(board, rng=rng, temperature=heuristic_temp, epsilon=heuristic_epsilon)

    return run_match(engine.choose_move, heur_player, num_games=num_games, seed=seed)


def benchmark_vs_stockfish(
    engine: ChessJEPAEngine,
    stockfish_path: str = "stockfish",
    skill_level: int = 0,
    uci_elo: int | None = None,
    movetime: float = 0.05,
    sf_nodes: int | None = None,
    num_games: int = 10,
    max_plies: int = 140,
    seed: int = 42,
) -> dict:
    sf = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    try:
        opts: dict = {"Threads": 1}
        if uci_elo is not None:
            opts["UCI_LimitStrength"] = True
            opts["UCI_Elo"] = int(uci_elo)
        else:
            opts["Skill Level"] = int(skill_level)
        sf.configure(opts)
        limit = (
            chess.engine.Limit(nodes=sf_nodes)
            if sf_nodes is not None
            else chess.engine.Limit(time=movetime)
        )

        def sf_player(board: chess.Board) -> chess.Move:
            res = sf.play(board, limit)
            assert res.move is not None
            return res.move

        return run_match(
            engine.choose_move,
            sf_player,
            num_games=num_games,
            max_plies=max_plies,
            seed=seed,
        )
    finally:
        sf.quit()


def evaluate_acpl_with_stockfish(
    engine: ChessJEPAEngine,
    boards: list[chess.Board],
    stockfish_path: str = "stockfish",
    depth: int = 10,
) -> dict[str, float]:
    """Measure Average Centipawn Loss (ACPL), best-move match, and blunder rate vs Stockfish."""
    sf = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    try:
        sf.configure({"Threads": 1, "Hash": 32})
        limit = chess.engine.Limit(depth=depth)

        cp_losses: list[float] = []
        exact_best = 0
        good_moves = 0
        blunders = 0

        for board in boards:
            if board.is_game_over():
                continue

            # Best move and baseline score from side-to-move perspective
            info_best = sf.analyse(board, limit)
            pv = info_best.get("pv")
            score_best = info_best.get("score")
            if not pv or score_best is None:
                continue
            best_mv = pv[0]
            best_cp = float(score_best.pov(board.turn).score(mate_score=1000))

            chosen_mv = engine.choose_move(board)
            if chosen_mv == best_mv:
                exact_best += 1
                loss_cp = 0.0
            else:
                after = board.copy(stack=False)
                after.push(chosen_mv)
                if after.is_checkmate():
                    chosen_cp = 1000.0
                elif after.is_game_over():
                    chosen_cp = 0.0
                else:
                    info_after = sf.analyse(after, limit)
                    score_after = info_after.get("score")
                    assert score_after is not None
                    # Evaluate from original mover's perspective (negate opponent's pov)
                    chosen_cp = -float(score_after.pov(after.turn).score(mate_score=1000))
                loss_cp = max(0.0, min(1000.0, best_cp - chosen_cp))

            cp_losses.append(loss_cp)
            if loss_cp <= 50.0:
                good_moves += 1
            if loss_cp >= 200.0:
                blunders += 1

        n = max(1, len(cp_losses))
        return {
            "positions": len(cp_losses),
            "acpl": float(np.mean(cp_losses)) if cp_losses else 0.0,
            "median_cpl": float(np.median(cp_losses)) if cp_losses else 0.0,
            "best_move_acc": exact_best / n,
            "good_move_rate_le50cp": good_moves / n,
            "blunder_rate_ge200cp": blunders / n,
        }
    finally:
        sf.quit()
