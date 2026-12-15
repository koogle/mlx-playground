"""Estimate the Elo of a saved ChessZero checkpoint via a batched gauntlet on Modal.

Plays 20 games (10 White, 10 Black) against calibrated opponents:
- RandomPlayer (~250 Elo)
- Greedy 1-ply Material Bot (~600 Elo)
- 2-ply Material Alpha-Beta Bot (~900 Elo)
- Stockfish Skill Level 0 (movetime=10ms, ~1150 Elo)
- Stockfish UCI_Elo=1320 (movetime=50ms, calibrated 1320 Elo)

Usage:
    modal run chesszero/modal_eval_elo.py --run-name pure_selfplay_t4_v2 --epoch 60
"""

from __future__ import annotations

import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import modal

APP_NAME = "chesszero-elo-eval"
VOLUME_NAME = "chesszero-checkpoints"
CHESSZERO_LOCAL_DIR = Path(__file__).resolve().parent

eval_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12"
    )
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install(
        "mlx[cuda12]>=0.32.3",
        "numpy>=2.2.0",
        "cachetools>=6.2.0",
        "tqdm>=4.67.1",
        "psutil>=6.1.1",
    )
    .pip_install("python-chess>=1.999")
    .env({"LD_LIBRARY_PATH": ""})
    .apt_install("stockfish")
    .add_local_dir(str(CHESSZERO_LOCAL_DIR), remote_path="/root/chesszero")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
app = modal.App(APP_NAME)


def _setup_sys_path():
    if "/root/chesszero" not in sys.path:
        sys.path.insert(0, "/root/chesszero")


def _elo_from_score(opp_elo: float, score: float) -> str:
    if score <= 0.0:
        return f"< {opp_elo - 400:.0f}"
    if score >= 1.0:
        return f"> {opp_elo + 400:.0f}"
    delta = -400.0 * math.log10(1.0 / score - 1.0)
    return f"{opp_elo + delta:.0f} ({delta:+.0f})"


@app.function(
    image=eval_image,
    gpu="T4",
    cpu=4.0,
    volumes={"/checkpoints": volume},
    timeout=1800,
)
def run_elo_gauntlet(
    run_name: str = "pure_selfplay_t4_v2",
    epoch: int = 60,
    n_games: int = 20,
    n_simulations: int = 128,
    max_moves: int = 250,
):
    _setup_sys_path()
    import chess
    import chess.engine
    import chess.pgn
    from config.model_config import ModelConfig
    from model.batched_self_play import (
        _ActiveGame,
        _evaluate_pending_batch,
        _init_root_if_needed,
        _step_simulation_until_leaf,
    )
    from model.fast_board import FastChessGame, _move_to_tuple
    from model.mcts import GameSearchCache, MCTS
    from model.network import ChessNet

    ckpt_dir = Path("/checkpoints") / run_name
    model, state = ChessNet.load_checkpoint(ckpt_dir, epoch)
    model.eval()
    config = model.config
    eval_config = ModelConfig(**vars(config))
    eval_config.n_simulations = n_simulations

    PIECE_VAL = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
        chess.KING: 0,
    }

    def material_score(board: chess.Board, perspective: bool) -> float:
        if board.is_checkmate():
            return -10000.0 if board.turn == perspective else 10000.0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0
        s = 0.0
        for pt, val in PIECE_VAL.items():
            if val:
                s += val * (
                    bin(board.pieces_mask(pt, perspective)).count("1")
                    - bin(board.pieces_mask(pt, not perspective)).count("1")
                )
        return s

    def random_bot(board: chess.Board) -> chess.Move:
        return random.choice(list(board.legal_moves))

    def greedy_1ply_bot(board: chess.Board) -> chess.Move:
        me = board.turn
        best_val = -1e9
        best_moves = []
        for mv in board.legal_moves:
            board.push(mv)
            val = material_score(board, me)
            board.pop()
            if val > best_val:
                best_val = val
                best_moves = [mv]
            elif val == best_val:
                best_moves.append(mv)
        return random.choice(best_moves)

    def alphabeta(
        board: chess.Board, depth: int, alpha: float, beta: float, me: bool
    ) -> float:
        if depth == 0 or board.is_game_over():
            return material_score(board, me)
        maximizing = board.turn == me
        if maximizing:
            val = -1e9
            for mv in board.legal_moves:
                board.push(mv)
                val = max(val, alphabeta(board, depth - 1, alpha, beta, me))
                board.pop()
                alpha = max(alpha, val)
                if alpha >= beta:
                    break
            return val
        else:
            val = 1e9
            for mv in board.legal_moves:
                board.push(mv)
                val = min(val, alphabeta(board, depth - 1, alpha, beta, me))
                board.pop()
                beta = min(beta, val)
                if alpha >= beta:
                    break
            return val

    def alphabeta_2ply_bot(board: chess.Board) -> chess.Move:
        me = board.turn
        best_val = -1e9
        best_moves = []
        moves = list(board.legal_moves)
        random.shuffle(moves)
        for mv in moves:
            board.push(mv)
            val = alphabeta(board, 1, -1e9, 1e9, me)
            board.pop()
            if val > best_val:
                best_val = val
                best_moves = [mv]
            elif val == best_val:
                best_moves.append(mv)
        return random.choice(best_moves)

    sf_path = shutil.which("stockfish") or "/usr/games/stockfish"
    print(f"Loaded {run_name} epoch {epoch} | Stockfish: {sf_path}")

    def make_sf_bot(options: dict, limit: chess.engine.Limit):
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        engine.configure(options)

        def bot(board: chess.Board) -> chess.Move:
            res = engine.play(board, limit)
            return res.move

        return bot, engine

    def play_match_batched(
        opp_name: str,
        opp_bot: Callable[[chess.Board], chess.Move],
        opp_elo: float,
    ) -> Tuple[Dict[str, float], List[str]]:
        t0 = time.time()
        colors = [0] * (n_games // 2) + [1] * (n_games - n_games // 2)
        active: List[Tuple[_ActiveGame, int, List[str]]] = []
        for gid, color in enumerate(colors):
            cache = GameSearchCache(model)
            mcts = MCTS(model, eval_config, cache=cache, exploration_noise=False)
            slot = _ActiveGame(game_id=gid, game=FastChessGame(), mcts=mcts, cache=cache)
            active.append((slot, color, []))

        wins = losses = draws = total_moves = 0
        sample_pgns: List[str] = []

        while active:
            next_active = []
            for slot, model_color, uci_log in active:
                while (
                    not slot.game.board.is_game_over()
                    and slot.game.board.get_current_turn() != model_color
                    and len(uci_log) < max_moves
                ):
                    mv = opp_bot(slot.game.board._board)
                    if mv is None:
                        break
                    mv_tuple = _move_to_tuple(mv)
                    slot.game.make_move(mv_tuple[0], mv_tuple[1])
                    slot.mcts.advance_root(mv_tuple, slot.game.board)
                    uci_log.append(mv.uci())

                hit_cap = len(uci_log) >= max_moves
                if slot.game.board.is_game_over() or hit_cap:
                    res = slot.game.board.get_game_result(perspective_color=model_color)
                    if res is None or res == 0:
                        draws += 1
                    elif res > 0:
                        wins += 1
                        if len(sample_pgns) < 1:
                            sample_pgns.append(
                                f"[Model={'White' if model_color == 0 else 'Black'} WIN vs {opp_name}] "
                                + " ".join(uci_log[:80])
                            )
                    else:
                        losses += 1
                    total_moves += len(uci_log)
                    slot.cache.clear()
                else:
                    next_active.append((slot, model_color, uci_log))
            active = next_active
            if not active:
                break

            pending = []
            for slot, _, _ in active:
                root_req = _init_root_if_needed(slot)
                if root_req is not None:
                    pending.append(root_req)
                    continue
                leaf_req = _step_simulation_until_leaf(slot, n_simulations)
                if leaf_req is not None:
                    pending.append(leaf_req)

            if pending:
                _evaluate_pending_batch(model, pending)

            remaining = []
            for slot, model_color, uci_log in active:
                if (
                    slot.mcts.root_node is None
                    or not slot.mcts.root_node.is_expanded
                    or slot.sims_done < n_simulations
                ):
                    remaining.append((slot, model_color, uci_log))
                    continue

                root = slot.mcts.root_node
                had_children = bool(root.children)
                if had_children:
                    move = slot.mcts._select_move_with_temperature(root, temperature=0.0)
                    from_sq = move[0][0] * 8 + move[0][1]
                    to_sq = move[1][0] * 8 + move[1][1]
                    promo = (move[1][2] + 1) if len(move[1]) == 3 else None
                    uci_log.append(chess.Move(from_sq, to_sq, promotion=promo).uci())
                    slot.game.make_move(move[0], move[1])
                    slot.mcts.advance_root(move, slot.game.board)
                slot.sims_done = 0
                slot.root_priors = None

                hit_cap = len(uci_log) >= max_moves
                if slot.game.board.is_game_over() or hit_cap or not had_children:
                    res = slot.game.board.get_game_result(perspective_color=model_color)
                    if res is None or res == 0:
                        draws += 1
                    elif res > 0:
                        wins += 1
                        if len(sample_pgns) < 1:
                            sample_pgns.append(
                                f"[Model={'White' if model_color == 0 else 'Black'} WIN vs {opp_name}] "
                                + " ".join(uci_log[:80])
                            )
                    else:
                        losses += 1
                    total_moves += len(uci_log)
                    slot.cache.clear()
                else:
                    remaining.append((slot, model_color, uci_log))
            active = remaining

        total = max(wins + draws + losses, 1)
        score = (wins + 0.5 * draws) / total
        elapsed = time.time() - t0
        elo_est = _elo_from_score(opp_elo, score)
        print(
            f"{opp_name:24s} (ref ~{opp_elo:4.0f}): W/D/L={wins:2d}/{draws:2d}/{losses:2d} | "
            f"score={score*100:5.1f}% | est_Elo={elo_est:14s} | avg_moves={total_moves/total:5.1f} ({elapsed:.1f}s)"
        )
        return {
            "opponent": opp_name,
            "ref_elo": opp_elo,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": score,
            "est_elo": elo_est,
            "avg_moves": total_moves / total,
            "elapsed_s": elapsed,
        }, sample_pgns

    results = []
    all_pgns = []

    opponents = [
        ("RandomPlayer", random_bot, 250.0, None),
        ("Greedy-1ply-Material", greedy_1ply_bot, 600.0, None),
        ("AlphaBeta-2ply-Material", alphabeta_2ply_bot, 900.0, None),
    ]

    sf0_bot, sf0_eng = make_sf_bot(
        {"Skill Level": 0}, chess.engine.Limit(depth=1)
    )
    sf1350_bot, sf1350_eng = make_sf_bot(
        {"UCI_LimitStrength": True, "UCI_Elo": 1350}, chess.engine.Limit(time=0.05)
    )
    opponents.append(("Stockfish-Skill0-d1", sf0_bot, 1100.0, sf0_eng))
    opponents.append(("Stockfish-UCI1350", sf1350_bot, 1350.0, sf1350_eng))

    try:
        for name, bot, ref_elo, _ in opponents:
            res, pgns = play_match_batched(name, bot, ref_elo)
            results.append(res)
            all_pgns.extend(pgns)
    finally:
        sf0_eng.quit()
        sf1350_eng.quit()

    return {"results": results, "sample_pgns": all_pgns}


@app.local_entrypoint()
def main(
    run_name: str = "pure_selfplay_t4_v2",
    epoch: int = 60,
    n_games: int = 20,
    n_simulations: int = 128,
):
    out = run_elo_gauntlet.remote(
        run_name=run_name,
        epoch=epoch,
        n_games=n_games,
        n_simulations=n_simulations,
    )
    print("\n=== ELO GAUNTLET SUMMARY ===")
    for r in out["results"]:
        print(
            f"{r['opponent']:24s}: W/D/L={r['wins']:2d}/{r['draws']:2d}/{r['losses']:2d} "
            f"({r['score']*100:5.1f}%) -> est Elo {r['est_elo']}"
        )
    if out["sample_pgns"]:
        print("\n=== SAMPLE WINS ===")
        for pgn in out["sample_pgns"]:
            print(pgn)
