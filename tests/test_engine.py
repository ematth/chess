"""Unit tests for MCTS engine, JEPA latent lookahead, mate-in-1 detection, and matches."""

import chess
import pytest

from chess_jepa.config import EngineConfig, ModelConfig
from chess_jepa.engine import ChessJEPAEngine
from chess_jepa.eval_match import play_single_game
from chess_jepa.models import ChessPlayer, build_jepa_model


@pytest.mark.parametrize("mode", ["dual", "shared_adapter", "single"])
@pytest.mark.parametrize("use_latent", [False, True])
def test_engine_search_returns_legal_move(mode, use_latent):
    jepa = build_jepa_model(ModelConfig(mode=mode, preset="micro"))
    player = ChessPlayer(jepa)
    eng = ChessJEPAEngine(
        player,
        EngineConfig(
            num_simulations=8,
            use_latent_lookahead=use_latent,
            latent_lookahead_top_k=3,
            device="cpu",
        ),
    )

    for fen in (
        chess.STARTING_FEN,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    ):
        board = chess.Board(fen)
        move, info = eng.search(board)
        assert move in board.legal_moves
        assert info["visits"] >= 1


def test_mcts_finds_forced_mate_in_one():
    # White to move: Qxf7# (h5f7) is mate in 1 (Fool's/Scholar's mate position)
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    board = chess.Board(fen)
    jepa = build_jepa_model(ModelConfig(mode="dual", preset="micro"))
    player = ChessPlayer(jepa)
    eng = ChessJEPAEngine(player, EngineConfig(num_simulations=80, c_puct=2.0, device="cpu"))

    move, info = eng.search(board)
    assert move == chess.Move.from_uci("h5f7"), f"Expected mate h5f7, got {move.uci()}"
    assert info["value"] > 0.5


def test_play_single_game_completes():
    jepa = build_jepa_model(ModelConfig(mode="dual", preset="micro"))
    player = ChessPlayer(jepa)
    eng = ChessJEPAEngine(player, EngineConfig(num_simulations=4, device="cpu"))
    out = play_single_game(eng.choose_move, eng.choose_move, max_plies=20)
    assert out["result"] in ("1-0", "0-1", "1/2-1/2")
    assert out["plies"] <= 20
