"""Unit tests for board tokenization, move indexing, and color-flip symmetry."""

import chess
import numpy as np
import torch

from chess_jepa.encoding import (
    NUM_POLICY_ACTIONS,
    POLICY_FLIP_PERM,
    encode_board,
    encode_move_factored,
    flip_encoded_numpy,
    flip_encoded_torch,
    flip_move_factored,
    legal_move_mask,
    move_to_policy_index,
    policy_index_to_move,
)


TEST_FENS = [
    chess.STARTING_FEN,
    # En passant + castling rights
    "r3k2r/ppp2ppp/2n1bn2/3ppP2/3P4/2N1BN2/PPP2PPP/R3K2R w KQkq e6 0 10",
    # White pawn promotion (push and capture)
    "3r1n2/4P1k1/8/8/8/8/6K1/8 w - - 0 1",
    # Black pawn promotion (push and capture)
    "8/6k1/8/8/8/8/4p1K1/3R1N2 b - - 0 1",
    # Complex middlegame
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R b KQ - 2 8",
]


def test_board_flip_matches_python_chess_mirror():
    for fen in TEST_FENS:
        board = chess.Board(fen)
        mirrored = board.mirror()

        enc = encode_board(board)
        enc_m = encode_board(mirrored)

        f_sq, f_gf, f_ep = flip_encoded_numpy(enc.squares, enc.global_feats, enc.ep_square)
        np.testing.assert_array_equal(f_sq, enc_m.squares)
        np.testing.assert_allclose(f_gf, enc_m.global_feats)
        assert f_ep == enc_m.ep_square

        # Check torch version matches numpy version on batched tensors
        t_sq = torch.tensor(enc.squares, dtype=torch.long).unsqueeze(0)
        t_gf = torch.tensor(enc.global_feats, dtype=torch.float32).unsqueeze(0)
        t_ep = torch.tensor([enc.ep_square], dtype=torch.long)
        ft_sq, ft_gf, ft_ep = flip_encoded_torch(t_sq, t_gf, t_ep)
        np.testing.assert_array_equal(ft_sq[0].numpy(), enc_m.squares)
        np.testing.assert_allclose(ft_gf[0].numpy(), enc_m.global_feats)
        assert int(ft_ep[0].item()) == enc_m.ep_square


def test_policy_index_roundtrip_and_underpromotions():
    for fen in TEST_FENS:
        board = chess.Board(fen)
        mask = legal_move_mask(board)
        seen = set()
        for move in board.legal_moves:
            idx = move_to_policy_index(move)
            assert 0 <= idx < NUM_POLICY_ACTIONS
            assert idx not in seen, f"Duplicate policy index {idx} for {move}"
            seen.add(idx)
            assert mask[idx]
            recovered = policy_index_to_move(board, idx)
            assert recovered == move
        assert int(mask.sum()) == len(seen)


def test_policy_and_factored_move_flip_symmetry():
    for fen in TEST_FENS:
        board = chess.Board(fen)
        mirrored = board.mirror()
        mirrored_legal = set(mirrored.legal_moves)

        for move in board.legal_moves:
            m_move = chess.Move(move.from_square ^ 56, move.to_square ^ 56, promotion=move.promotion)
            assert m_move in mirrored_legal

            idx = move_to_policy_index(move)
            m_idx = move_to_policy_index(m_move)
            assert int(POLICY_FLIP_PERM[idx]) == m_idx

            f, t, p = encode_move_factored(move)
            assert flip_move_factored(f, t, p) == encode_move_factored(m_move)
