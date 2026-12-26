"""Phase 4: PUCT MCTS engine with optional JEPA latent lookahead and UCI protocol support."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_jepa.config import EngineConfig
from chess_jepa.encoding import (
    POLICY_FLIP_PERM,
    encode_board,
    encode_move_factored,
    flip_encoded_numpy,
    flip_move_factored,
    move_to_policy_index,
)
from chess_jepa.models import ChessPlayer, EncoderOutput
from chess_jepa.train_jepa import resolve_device


@dataclass
class MCTSNode:
    """Single node in the PUCT search tree."""

    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[chess.Move, "MCTSNode"] = field(default_factory=dict)

    @property
    def is_expanded(self) -> bool:
        return len(self.children) > 0

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / float(self.visit_count)


class ChessJEPAEngine:
    """Playable chess engine combining ChessPlayer policy/value, PUCT MCTS, and optional JEPA lookahead."""

    def __init__(
        self,
        player: ChessPlayer,
        cfg: EngineConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg or EngineConfig()
        self.device = resolve_device(self.cfg.device)
        self.player = player.to(self.device)
        self.player.eval()
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def evaluate_board(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        """Evaluate board -> (legal move probability dict, value in [-1, 1] for board.turn)."""
        legal = list(board.legal_moves)
        if not legal:
            if board.is_checkmate():
                return {}, -1.0
            return {}, 0.0

        enc = encode_board(board)
        squares_np, gf_np, ep_val = enc.squares, enc.global_feats, enc.ep_square
        canonical_flip = (
            self.player.jepa.cfg.mode == "single"
            and self.player.jepa.cfg.canonical_flip_for_single
            and board.turn == chess.BLACK
        )
        if canonical_flip:
            squares_np, gf_np, ep_val = flip_encoded_numpy(squares_np, gf_np, ep_val)

        sq_t = torch.tensor(squares_np, dtype=torch.long, device=self.device).unsqueeze(0)
        gf_t = torch.tensor(gf_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        ep_t = torch.tensor([ep_val], dtype=torch.long, device=self.device)

        side = "white" if (board.turn == chess.WHITE or canonical_flip) else "black"
        z = self.player.jepa.encode(sq_t, gf_t, ep_t, side=side)
        p_logits, v_logits = self.player.forward_from_latent(z)

        # Value from current side-to-move's perspective
        v_probs = F.softmax(v_logits[0], dim=-1)  # [BlackWin, Draw, WhiteWin]
        white_score = float((v_probs[2] - v_probs[0]).item())
        if canonical_flip:
            # In canonical flip, "White" in the flipped board IS the current player
            direct_value = white_score
        else:
            direct_value = white_score if board.turn == chess.WHITE else -white_score

        # Legal move priors
        logits_1d = p_logits[0]
        if canonical_flip:
            # Map raw move policy indices to flipped indices
            idxs = [int(POLICY_FLIP_PERM[move_to_policy_index(m)]) for m in legal]
        else:
            idxs = [move_to_policy_index(m) for m in legal]

        legal_logits = logits_1d[torch.tensor(idxs, dtype=torch.long, device=self.device)]
        priors_t = F.softmax(legal_logits, dim=-1).cpu().numpy()
        priors = {m: float(p) for m, p in zip(legal, priors_t)}

        # Optional JEPA latent-space lookahead using predictor P_W / P_B (batched, no board copy!)
        final_value = direct_value
        if self.cfg.use_latent_lookahead and len(legal) > 0:
            imagined_val = self._latent_lookahead_value(
                z=z,
                board=board,
                priors=priors,
                canonical_flip=canonical_flip,
                side=side,
            )
            blend = float(self.cfg.latent_value_blend)
            final_value = (1.0 - blend) * direct_value + blend * imagined_val

        return priors, final_value

    @torch.no_grad()
    def _latent_lookahead_value(
        self,
        z: EncoderOutput,
        board: chess.Board,
        priors: dict[chess.Move, float],
        canonical_flip: bool,
        side: str,
    ) -> float:
        """1-ply batched imagination via JEPA predictor over top-K legal moves."""
        top_moves = sorted(priors.items(), key=lambda kv: kv[1], reverse=True)[: self.cfg.latent_lookahead_top_k]
        k = len(top_moves)
        if k == 0:
            return 0.0

        f_list, t_list, p_list = [], [], []
        for mv, _ in top_moves:
            f_sq, t_sq, promo = encode_move_factored(mv)
            if canonical_flip:
                f_sq, t_sq, promo = flip_move_factored(f_sq, t_sq, promo)
            f_list.append(f_sq)
            t_list.append(t_sq)
            p_list.append(promo)

        z_rep = EncoderOutput(
            cls=z.cls.expand(k, -1),
            squares=z.squares.expand(k, -1, -1),
            tokens=z.tokens.expand(k, -1, -1),
        )
        m_f = torch.tensor(f_list, dtype=torch.long, device=self.device)
        m_t = torch.tensor(t_list, dtype=torch.long, device=self.device)
        m_p = torch.tensor(p_list, dtype=torch.long, device=self.device)

        z_next = self.player.jepa.predict(z_rep, side=side, move_from=m_f, move_to=m_t, move_promo=m_p)
        _, v_next_logits = self.player.forward_from_latent(z_next)
        v_probs = F.softmax(v_next_logits, dim=-1)
        white_scores = (v_probs[:, 2] - v_probs[:, 0]).cpu().numpy()

        # Max over our candidate moves in our own perspective
        if canonical_flip or board.turn == chess.WHITE:
            return float(np.max(white_scores))
        return float(np.max(-white_scores))

    def _select_child(self, node: MCTSNode) -> tuple[chess.Move, MCTSNode]:
        sqrt_n = math.sqrt(max(1, node.visit_count))
        best_score = -float("inf")
        best_move: chess.Move | None = None
        best_child: MCTSNode | None = None

        for move, child in node.children.items():
            # child.q_value is from child's side-to-move perspective, so negate for parent!
            q = -child.q_value
            u = self.cfg.c_puct * child.prior * sqrt_n / (1.0 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child

        assert best_move is not None and best_child is not None
        return best_move, best_child

    def search(self, board: chess.Board, num_simulations: int | None = None) -> tuple[chess.Move, dict[str, float]]:
        """Run PUCT MCTS from board and return (chosen_move, info_dict)."""
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError("Cannot search a terminal position with no legal moves.")
        if len(legal) == 1:
            return legal[0], {"value": 0.0, "visits": 1}

        sims = num_simulations if num_simulations is not None else self.cfg.num_simulations

        # Policy-only fast path if sims <= 1
        if sims <= 1:
            priors, val = self.evaluate_board(board)
            best_mv = max(priors.items(), key=lambda kv: kv[1])[0]
            return best_mv, {"value": val, "visits": 1}

        root = MCTSNode(prior=1.0)
        priors, root_val = self.evaluate_board(board)
        if self.cfg.dirichlet_eps > 0.0 and len(legal) > 1:
            noise = self.rng.dirichlet([self.cfg.dirichlet_alpha] * len(legal))
            eps = self.cfg.dirichlet_eps
            for mv, n_val in zip(legal, noise):
                priors[mv] = (1.0 - eps) * priors[mv] + eps * float(n_val)

        for mv, p in priors.items():
            root.children[mv] = MCTSNode(prior=p)
        root.visit_count = 1
        root.value_sum = root_val

        for _ in range(sims):
            sim_board = board.copy(stack=False)
            node = root
            path = [node]

            # Selection
            while node.is_expanded and not sim_board.is_game_over():
                move, node = self._select_child(node)
                sim_board.push(move)
                path.append(node)

            # Evaluation / Expansion
            if sim_board.is_game_over():
                if sim_board.is_checkmate():
                    # Side to move is checkmated -> loss (-1.0)
                    leaf_val = -1.0
                else:
                    leaf_val = 0.0
            else:
                child_priors, leaf_val = self.evaluate_board(sim_board)
                for mv, p in child_priors.items():
                    node.children[mv] = MCTSNode(prior=p)

            # Backpropagation (alternating signs up the tree)
            val = leaf_val
            for n in reversed(path):
                n.visit_count += 1
                n.value_sum += val
                val = -val

        moves = list(root.children.keys())
        visits = np.array([root.children[m].visit_count for m in moves], dtype=np.float64)

        if self.cfg.temperature <= 1e-6:
            chosen = moves[int(np.argmax(visits))]
        else:
            probs = visits ** (1.0 / self.cfg.temperature)
            probs /= probs.sum()
            chosen = moves[int(self.rng.choice(len(moves), p=probs))]

        return chosen, {
            "value": float(-root.children[chosen].q_value),
            "root_value": float(root.q_value),
            "visits": int(root.visit_count),
            "chosen_visits": int(root.children[chosen].visit_count),
        }

    def choose_move(self, board: chess.Board) -> chess.Move:
        move, _ = self.search(board)
        return move


def run_uci_loop(engine: ChessJEPAEngine, name: str = "ChessJEPA") -> None:
    """Minimal UCI protocol loop for playing via Arena, CuteChess, or python-chess."""
    board = chess.Board()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]

        if cmd == "uci":
            print(f"id name {name}", flush=True)
            print("id author Chess-JEPA", flush=True)
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            idx = 1
            if idx < len(parts) and parts[idx] == "startpos":
                board = chess.Board()
                idx += 1
            elif idx < len(parts) and parts[idx] == "fen":
                idx += 1
                fen_parts = []
                while idx < len(parts) and parts[idx] != "moves":
                    fen_parts.append(parts[idx])
                    idx += 1
                board = chess.Board(" ".join(fen_parts))
            if idx < len(parts) and parts[idx] == "moves":
                for uci_mv in parts[idx + 1 :]:
                    board.push_uci(uci_mv)
        elif cmd == "go":
            sims = engine.cfg.num_simulations
            if "nodes" in parts:
                n_idx = parts.index("nodes")
                if n_idx + 1 < len(parts):
                    sims = max(1, int(parts[n_idx + 1]))
            move, info = engine.search(board, num_simulations=sims)
            cp = int(max(-999, min(999, round(info.get("value", 0.0) * 500))))
            print(f"info score cp {cp} nodes {info.get('visits', sims)}", flush=True)
            print(f"bestmove {move.uci()}", flush=True)
        elif cmd == "quit":
            break
