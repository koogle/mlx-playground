"""Lockstep batched multi-game MCTS for high-throughput GPU self-play and evaluation.

Each concurrent game maintains its own exact sequential MCTS tree (zero virtual-loss
distortion), while pending neural-network leaf evaluations across all active games are
stacked into a single batched forward pass on the GPU.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
import numpy as np

from chess_engine.game import ChessGame
from config.model_config import ModelConfig
from model.mcts import GameSearchCache, MCTS, Node
from model.move_encoding import encode_move
from model.network import ChessNet

try:
    import chesszero_rs as _rust_mcts
except ImportError:
    _rust_mcts = None

_SelfPlayGame = ChessGame


def _select_random_move(board):
    if hasattr(board, "get_all_valid_moves_list"):
        valid_moves = board.get_all_valid_moves_list()
        return random.choice(valid_moves) if valid_moves else None
    current_color = board.get_current_turn()
    valid_moves = [
        (pos, move)
        for pos, _ in board.get_all_pieces(current_color)
        for move in board.get_valid_moves(pos)
    ]
    return random.choice(valid_moves) if valid_moves else None


@dataclass
class CompactGameRecord:
    """Memory-efficient self-play game record (sparse policies, float32 states)."""

    states: np.ndarray  # shape [T, 19, 8, 8], float32
    policy_indices: List[np.ndarray]  # length T, int32 arrays of visited move indices
    policy_probs: List[np.ndarray]  # length T, float32 arrays of visit proportions
    white_result: float  # +1.0, -1.0, or 0.0
    n_moves: int
    terminated_by_cap: bool = False


@dataclass
class _ActiveGame:
    game_id: int
    game: ChessGame
    mcts: MCTS
    cache: GameSearchCache
    states: List[np.ndarray] = field(default_factory=list)
    policy_indices: List[np.ndarray] = field(default_factory=list)
    policy_probs: List[np.ndarray] = field(default_factory=list)
    sims_done: int = 0
    root_priors: Optional[np.ndarray] = None


def _extract_sparse_policy(root: Node) -> Tuple[np.ndarray, np.ndarray]:
    """Return (move_indices, probs) from MCTS root visit counts."""
    indices = []
    counts = []
    for move, child in root.children.items():
        if child.visit_count > 0:
            indices.append(encode_move(*move))
            counts.append(child.visit_count)
    if not counts:
        # Fallback to uniform over legal moves if no visits occurred (e.g., single legal move)
        for move in root.children.keys():
            indices.append(encode_move(*move))
            counts.append(1.0)
    idx_arr = np.asarray(indices, dtype=np.int32)
    prob_arr = np.asarray(counts, dtype=np.float32)
    total = float(prob_arr.sum())
    if total > 0:
        prob_arr /= total
    return idx_arr, prob_arr


def _init_root_if_needed(slot: _ActiveGame) -> Optional[Tuple[_ActiveGame, Node, None]]:
    """Ensure the game's MCTS root matches the current board.

    Returns a pending-eval tuple if the root needs neural-network expansion.
    """
    mcts = slot.mcts
    board = slot.game.board
    mcts.cache.bind(mcts.model, mcts.model_version)
    if (
        mcts.root_node is None
        or mcts._root_model_version != mcts.cache.model_version
        or not mcts._same_position(mcts.root_node.board, board)
    ):
        mcts.root_node = Node(
            mcts._get_root_board(board),
            exploration_noise=mcts.exploration_noise,
            board_factory=mcts._get_child_board,
        )
        mcts._root_model_version = mcts.cache.model_version
        slot.root_priors = None

    if not mcts.root_node.is_expanded:
        inputs = np.asarray(mcts.root_node.board.state, dtype=np.float32)
        key = (mcts.cache.model_version, inputs.shape, inputs.tobytes())
        if key in mcts._evaluation_cache:
            policy, value = mcts._evaluation_cache[key]
            mcts._expand_node(mcts.root_node, policy, value)
            slot.root_priors = mcts._root_search_priors(mcts.root_node)
            return None
        return (slot, mcts.root_node, None)

    if slot.root_priors is None:
        slot.root_priors = mcts._root_search_priors(mcts.root_node)
    return None


def _step_simulation_until_leaf(
    slot: _ActiveGame, n_simulations: int
) -> Optional[Tuple[_ActiveGame, Node, List[Node]]]:
    """Run cached/terminal simulations until one uncached leaf is needed or budget is done."""
    mcts = slot.mcts
    root = mcts.root_node
    if root is None or not root.children:
        slot.sims_done = n_simulations
        return None

    # Single legal move does not need search
    if len(root.children) == 1:
        slot.sims_done = n_simulations
        return None

    while slot.sims_done < n_simulations:
        if slot.sims_done >= 70 and mcts.should_stop(root):
            slot.sims_done = n_simulations
            return None

        node = root
        path = [node]
        visited = set()

        while True:
            board_hash = node.board.get_hash()
            if board_hash in visited:
                mcts.backup(path, 0.0, value_player=node.board.get_current_turn())
                slot.sims_done += 1
                break
            visited.add(board_hash)

            if node.board.is_game_over():
                value = node.board.get_game_result()
                if value is None:
                    raise ValueError("Terminal board has no game result")
                mcts.backup(path, value, value_player=node.board.get_current_turn())
                slot.sims_done += 1
                break

            if not node.is_expanded:
                inputs = np.asarray(node.board.state, dtype=np.float32)
                key = (mcts.cache.model_version, inputs.shape, inputs.tobytes())
                if key in mcts._evaluation_cache:
                    policy, value = mcts._evaluation_cache[key]
                    mcts._expand_node(node, policy, value)
                    mcts.backup(
                        path,
                        node.evaluation,
                        value_player=node.board.get_current_turn(),
                    )
                    slot.sims_done += 1
                    break
                return (slot, node, path)

            if len(path) - 1 >= 50 or not node.children:
                mcts.backup(
                    path,
                    node.evaluation,
                    value_player=node.board.get_current_turn(),
                )
                slot.sims_done += 1
                break

            _, node = node.select_child(
                mcts.config.c_puct, slot.root_priors if node is root else None
            )
            path.append(node)

    return None


def _evaluate_pending_batch(
    model, pending: List[Tuple[_ActiveGame, Node, Optional[List[Node]]]]
) -> int:
    """Evaluate all pending leaves in a single deduplicated GPU forward pass."""
    if not pending:
        return 0

    unique_inputs: List[np.ndarray] = []
    key_to_idx: Dict[bytes, int] = {}
    item_keys: List[Tuple[int, bytes, Tuple[int, ...]]] = []

    for _, node, _ in pending:
        arr = np.asarray(node.board.state, dtype=np.float32)
        raw = arr.tobytes()
        idx = key_to_idx.get(raw)
        if idx is None:
            idx = len(unique_inputs)
            key_to_idx[raw] = idx
            unique_inputs.append(arr)
        item_keys.append((idx, raw, arr.shape))

    batch_np = np.stack(unique_inputs, axis=0)
    policies_mx, values_mx = model(mx.array(batch_np))
    mx.eval(policies_mx, values_mx)

    policies_np = np.array(policies_mx)
    values_np = np.array(values_mx).reshape(-1)

    for (slot, node, path), (idx, raw, shape) in zip(pending, item_keys):
        policy = policies_np[idx].copy()
        policy.flags.writeable = False
        value = float(values_np[idx])

        cache_key = (slot.mcts.cache.model_version, shape, raw)
        slot.mcts._evaluation_cache[cache_key] = (policy, value)
        slot.mcts._expand_node(node, policy, value)

        if path is None:
            slot.root_priors = slot.mcts._root_search_priors(node)
        else:
            slot.mcts.backup(
                path,
                node.evaluation,
                value_player=node.board.get_current_turn(),
            )
            slot.sims_done += 1

    return len(unique_inputs)


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm, dtype) -> nn.Conv2d:
    """Mathematically fold an eval-mode BatchNorm into its preceding Conv2d."""
    w = conv.weight.astype(mx.float32)
    b = (
        conv.bias.astype(mx.float32)
        if getattr(conv, "bias", None) is not None
        else mx.zeros((w.shape[0],), dtype=mx.float32)
    )
    gamma = bn.weight.astype(mx.float32)
    beta = bn.bias.astype(mx.float32)
    mean = bn.running_mean.astype(mx.float32)
    var = bn.running_var.astype(mx.float32)
    scale = gamma * mx.rsqrt(var + bn.eps)

    folded = nn.Conv2d(
        in_channels=w.shape[-1],
        out_channels=w.shape[0],
        kernel_size=(w.shape[1], w.shape[2]),
        stride=conv.stride,
        padding=conv.padding,
        bias=True,
    )
    folded.weight = (w * scale[:, None, None, None]).astype(dtype)
    folded.bias = ((b - mean) * scale + beta).astype(dtype)
    return folded


class _FoldedResidualBlock(nn.Module):
    def __init__(self, conv1: nn.Conv2d, conv2: nn.Conv2d):
        super().__init__()
        self.conv1 = conv1
        self.conv2 = conv2

    def __call__(self, x: mx.array) -> mx.array:
        out = nn.relu(self.conv1(x))
        out = self.conv2(out)
        return nn.relu(out + x)


class _FoldedChessNet(nn.Module):
    """BN-folded, no-clip inference mirror of ChessNet (~20% faster, ~98k boards/s on L4)."""

    def __init__(self, model: ChessNet, dtype):
        super().__init__()
        self.conv_input = _fold_conv_bn(model.conv_input, model.bn_input, dtype)
        self.blocks = [
            _FoldedResidualBlock(
                _fold_conv_bn(blk.conv1, blk.bn1, dtype),
                _fold_conv_bn(blk.conv2, blk.bn2, dtype),
            )
            for blk in model.residual_tower.layers
        ]
        self.policy_conv = _fold_conv_bn(model.policy_conv, model.policy_bn, dtype)
        self.policy_fc = nn.Linear(
            model.policy_fc.weight.shape[1], model.policy_fc.weight.shape[0]
        )
        self.policy_fc.weight = model.policy_fc.weight.astype(dtype)
        self.policy_fc.bias = model.policy_fc.bias.astype(dtype)

        self.value_conv = _fold_conv_bn(model.value_conv, model.value_bn, dtype)
        self.value_fc1 = nn.Linear(
            model.value_fc1.weight.shape[1], model.value_fc1.weight.shape[0]
        )
        self.value_fc1.weight = model.value_fc1.weight.astype(dtype)
        self.value_fc1.bias = model.value_fc1.bias.astype(dtype)
        self.value_fc2 = nn.Linear(
            model.value_fc2.weight.shape[1], model.value_fc2.weight.shape[0]
        )
        self.value_fc2.weight = model.value_fc2.weight.astype(dtype)
        self.value_fc2.bias = model.value_fc2.bias.astype(dtype)

    def forward_logits(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        x = mx.transpose(x, (0, 2, 3, 1))
        x = nn.relu(self.conv_input(x))
        for blk in self.blocks:
            x = blk(x)
        p = nn.relu(self.policy_conv(x))
        p = self.policy_fc(mx.reshape(p, (-1, 32 * 8 * 8)))
        v = nn.relu(self.value_conv(x))
        v = nn.relu(self.value_fc1(mx.reshape(v, (-1, 32 * 8 * 8))))
        v = mx.tanh(self.value_fc2(v))
        return p, v


def _make_fast_inference_fn(model, use_fp16: bool = True):
    """Build a compiled, BN-folded, GPU-legal-gathering inference callable.

    - Folds BatchNorm into Conv2d (no mutation of the training ChessNet).
    - Uses FP16 Tensor Cores on GPU + float16 H2D/D2H transfers.
    - Gathers only legal move probabilities on GPU via mx.take_along_axis, cutting
      D2H PCIe transfer by ~150x ([B, ~64] fp16 vs [B, 4672] fp32).
    - Pads batch size & legal-move width to power-of-2 buckets for static mx.compile.
    """
    on_gpu = mx.default_device() == mx.gpu
    dtype = mx.float16 if (on_gpu and use_fp16) else mx.float32
    np_in_dtype = np.float16 if dtype == mx.float16 else np.float32

    if isinstance(model, ChessNet):
        infer_net = _FoldedChessNet(model, dtype)
        mx.eval(infer_net.parameters())

        def _raw_gathered(x: mx.array, legal_idx: mx.array):
            logits, values = infer_net.forward_logits(x)
            probs = mx.softmax(logits.astype(mx.float32), axis=-1)
            gathered = mx.take_along_axis(probs, legal_idx, axis=-1)
            if on_gpu:
                return gathered.astype(mx.float16), values.astype(mx.float16)
            return gathered, values
    else:
        def _raw_gathered(x: mx.array, legal_idx: mx.array):
            probs, values = model(x)
            gathered = mx.take_along_axis(probs.astype(mx.float32), legal_idx, axis=-1)
            if on_gpu:
                return gathered.astype(mx.float16), values.astype(mx.float16)
            return gathered, values

    forward_gathered = mx.compile(_raw_gathered) if on_gpu else _raw_gathered

    def _bucket_b(n: int) -> int:
        if n <= 16:
            return 16
        if n <= 32:
            return 32
        if n <= 64:
            return 64
        if n <= 128:
            return 128
        if n <= 256:
            return 256
        return ((n + 63) // 64) * 64

    def _bucket_k(k: int) -> int:
        if k <= 64:
            return 64
        if k <= 128:
            return 128
        return 256

    def submit_gathered(leaves_np: np.ndarray, legal_idx_np: np.ndarray):
        """Launch GPU inference asynchronously via mx.async_eval; returns a handle."""
        n = len(leaves_np)
        k = legal_idx_np.shape[1]
        if on_gpu:
            tb = _bucket_b(n)
            tk = _bucket_k(k)
            if tb > n:
                padded_x = np.zeros((tb, *leaves_np.shape[1:]), dtype=np_in_dtype)
                padded_x[:n] = leaves_np.astype(np_in_dtype, copy=False)
                x = mx.array(padded_x)
            else:
                x = mx.array(leaves_np.astype(np_in_dtype, copy=False))
            if tb > n or tk > k:
                padded_idx = np.zeros((tb, tk), dtype=np.int32)
                padded_idx[:n, :k] = legal_idx_np
                idx_mx = mx.array(padded_idx)
            else:
                idx_mx = mx.array(legal_idx_np)

            gathered_mx, values_mx = forward_gathered(x, idx_mx)
            mx.async_eval(gathered_mx, values_mx)
            return gathered_mx, values_mx, n, k

        gathered_mx, values_mx = forward_gathered(
            mx.array(leaves_np), mx.array(legal_idx_np)
        )
        mx.async_eval(gathered_mx, values_mx)
        return gathered_mx, values_mx, n, k

    def finish_gathered(handle) -> Tuple[np.ndarray, np.ndarray]:
        """Synchronize handle and copy compact [n, k] legal probs + [n] values to CPU."""
        gathered_mx, values_mx, n, k = handle
        mx.eval(gathered_mx, values_mx)
        gathered_np = np.ascontiguousarray(
            np.array(gathered_mx[:n, :k]), dtype=np.float32
        )
        values_np = np.ascontiguousarray(
            np.array(values_mx[:n]).reshape(-1), dtype=np.float32
        )
        return gathered_np, values_np

    def infer_gathered(
        leaves_np: np.ndarray, legal_idx_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        return finish_gathered(submit_gathered(leaves_np, legal_idx_np))

    def cleanup():
        pass

    return infer_gathered, submit_gathered, finish_gathered, cleanup


def generate_games_batched(
    model,
    config: ModelConfig,
    n_games: Optional[int] = None,
    parallel_games: Optional[int] = None,
    max_moves: Optional[int] = None,
) -> Tuple[List[CompactGameRecord], Dict[str, float]]:
    """Play n_games in parallel using lockstep batched GPU inference.

    Uses the multithreaded Rust MCTS + bitboard engine (chesszero_rs) with async
    double-buffering (overlapping GPU forward passes with parallel Rust MCTS) when
    installed, falling back to pure-Python BitBoard MCTS otherwise.
    """
    logger = logging.getLogger(__name__)
    total_games = n_games if n_games is not None else config.n_games_per_iteration
    concurrency = min(
        total_games,
        parallel_games if parallel_games is not None else config.parallel_games,
    )
    move_cap = max_moves if max_moves is not None else config.max_game_moves
    n_simulations = config.n_simulations

    if _rust_mcts is not None:
        was_training = getattr(model, "training", False)
        model.eval()
        infer_fn, submit_fn, finish_fn, cleanup_fn = _make_fast_inference_fn(model)
        start_time = time.time()
        base_seed = int(np.random.randint(0, 2**31 - 1))

        def _make_runner(ng: int, pg: int, seed: int):
            return _rust_mcts.BatchedSelfPlayRunner(
                n_games=ng,
                parallel_games=pg,
                n_simulations=n_simulations,
                c_puct=float(config.c_puct),
                dirichlet_alpha=float(config.dirichlet_alpha),
                dirichlet_epsilon=float(config.dirichlet_epsilon),
                temperature=float(config.temperature),
                temp_decay_steps=int(config.temp_decay_steps),
                temp_final=float(config.temp_final),
                max_moves=int(move_cap),
                seed=seed,
                eval_vs_random=False,
            )

        # Use double-buffering (2 game groups) when enough games/concurrency exist
        use_double_buffer = total_games >= 4 and concurrency >= 4
        if use_double_buffer:
            n_a = total_games // 2
            n_b = total_games - n_a
            p_a = max(1, concurrency // 2)
            p_b = max(1, concurrency - p_a)
            runners = [
                _make_runner(n_a, p_a, base_seed),
                _make_runner(n_b, p_b, base_seed ^ 0x5A5A5A5A),
            ]
        else:
            runners = [_make_runner(total_games, concurrency, base_seed)]

        try:
            if len(runners) == 2:
                r_a, r_b = runners

                def _step_and_submit(runner):
                    if runner.is_done():
                        return None
                    leaves, legal_idx = runner.step_to_leaves_with_legal()
                    if len(leaves) == 0:
                        return None
                    return submit_fn(leaves, legal_idx)

                handle_a = _step_and_submit(r_a)
                while handle_a is not None or not r_b.is_done():
                    # While GPU evaluates group A, Rust steps group B across all CPU cores
                    handle_b = _step_and_submit(r_b)
                    if handle_a is not None:
                        g_np, v_np = finish_fn(handle_a)
                        r_a.apply_gathered_evaluations(g_np, v_np)
                    # While GPU evaluates group B, Rust steps group A across all CPU cores
                    handle_a = _step_and_submit(r_a)
                    if handle_b is not None:
                        g_np, v_np = finish_fn(handle_b)
                        r_b.apply_gathered_evaluations(g_np, v_np)
            else:
                runner = runners[0]
                while not runner.is_done():
                    leaves, legal_idx = runner.step_to_leaves_with_legal()
                    if len(leaves) == 0:
                        break
                    gathered_np, values_np = infer_fn(leaves, legal_idx)
                    runner.apply_gathered_evaluations(gathered_np, values_np)
        finally:
            cleanup_fn()
            model.train(was_training)

        completed: List[CompactGameRecord] = []
        total_w = total_b = total_d = total_capped = total_pos = total_batches = 0
        weighted_evals = 0.0
        for runner in runners:
            raw_games, st = runner.take_results()
            for states, pi_list, pp_list, w_res, n_mv, capped in raw_games:
                completed.append(
                    CompactGameRecord(
                        states=states,
                        policy_indices=pi_list,
                        policy_probs=pp_list,
                        white_result=float(w_res),
                        n_moves=int(n_mv),
                        terminated_by_cap=bool(capped),
                    )
                )
            total_w += int(st["white_wins"])
            total_b += int(st["black_wins"])
            total_d += int(st["draws"])
            total_capped += int(st["capped_draws"])
            total_pos += int(st["total_positions"])
            total_batches += int(st["nn_batches"])
            weighted_evals += float(st["avg_batch_size"]) * int(st["nn_batches"])

        elapsed = max(time.time() - start_time, 1e-6)
        n_completed = len(completed)
        stats = {
            "n_games": n_completed,
            "white_wins": total_w,
            "black_wins": total_b,
            "draws": total_d,
            "capped_draws": total_capped,
            "decisive_rate": (total_w + total_b) / max(n_completed, 1),
            "total_positions": total_pos,
            "avg_moves": total_pos / max(n_completed, 1),
            "elapsed_s": elapsed,
            "games_per_min": n_completed / elapsed * 60.0,
            "positions_per_sec": total_pos / elapsed,
            "nn_batches": total_batches,
            "avg_batch_size": weighted_evals / max(total_batches, 1),
        }
        logger.info(
            "Rust batched self-play: %d games in %.1fs (%.1f games/min, %.1f pos/s, avg batch=%.1f) | "
            "W/D/B: %d/%d/%d (decisive=%.1f%%, avg_moves=%.1f, capped=%d)",
            stats["n_games"],
            stats["elapsed_s"],
            stats["games_per_min"],
            stats["positions_per_sec"],
            stats["avg_batch_size"],
            total_w,
            total_d,
            total_b,
            stats["decisive_rate"] * 100.0,
            stats["avg_moves"],
            total_capped,
        )
        return completed, stats

    was_training = getattr(model, "training", False)
    model.eval()

    start_time = time.time()
    next_game_id = 0
    active: List[_ActiveGame] = []
    completed: List[CompactGameRecord] = []
    nn_batches = 0
    nn_evals = 0

    def spawn_game() -> _ActiveGame:
        nonlocal next_game_id
        gid = next_game_id
        next_game_id += 1
        cache = GameSearchCache(model)
        mcts = MCTS(model, config, cache=cache, exploration_noise=True)
        return _ActiveGame(game_id=gid, game=_SelfPlayGame(), mcts=mcts, cache=cache)

    try:
        for _ in range(concurrency):
            active.append(spawn_game())

        while active:
            pending: List[Tuple[_ActiveGame, Node, Optional[List[Node]]]] = []

            for slot in active:
                root_req = _init_root_if_needed(slot)
                if root_req is not None:
                    pending.append(root_req)
                    continue
                leaf_req = _step_simulation_until_leaf(slot, n_simulations)
                if leaf_req is not None:
                    pending.append(leaf_req)

            if pending:
                nn_evals += _evaluate_pending_batch(model, pending)
                nn_batches += 1

            # Advance moves for games that completed their simulation budget
            still_active: List[_ActiveGame] = []
            for slot in active:
                if slot.mcts.root_node is None or not slot.mcts.root_node.is_expanded:
                    still_active.append(slot)
                    continue
                if slot.sims_done < n_simulations:
                    still_active.append(slot)
                    continue

                root = slot.mcts.root_node
                if not root.children:
                    # Terminal position reached without move
                    white_result = slot.game.board.get_game_result(perspective_color=0)
                    if white_result is None:
                        white_result = 0.0
                    completed.append(
                        CompactGameRecord(
                            states=np.stack(slot.states, axis=0)
                            if slot.states
                            else np.zeros((0, 19, 8, 8), dtype=np.float32),
                            policy_indices=slot.policy_indices,
                            policy_probs=slot.policy_probs,
                            white_result=float(white_result),
                            n_moves=len(slot.states),
                        )
                    )
                    slot.cache.clear()
                    if next_game_id < total_games:
                        still_active.append(spawn_game())
                    continue

                temperature = (
                    config.temperature
                    if len(slot.states) < config.temp_decay_steps
                    else config.temp_final
                )
                move = slot.mcts._select_move_with_temperature(root, temperature)
                idx_arr, prob_arr = _extract_sparse_policy(root)
                slot.states.append(np.asarray(slot.game.board.state, dtype=np.float32).copy())
                slot.policy_indices.append(idx_arr)
                slot.policy_probs.append(prob_arr)

                if not slot.game.make_move(move[0], move[1]):
                    raise RuntimeError(f"Batched MCTS returned illegal move {move}")

                slot.mcts.advance_root(move, slot.game.board)
                slot.sims_done = 0
                slot.root_priors = None

                hit_cap = move_cap > 0 and len(slot.states) >= move_cap
                if slot.game.board.is_game_over() or hit_cap:
                    white_result = slot.game.board.get_game_result(perspective_color=0)
                    if white_result is None:
                        white_result = 0.0
                    completed.append(
                        CompactGameRecord(
                            states=np.stack(slot.states, axis=0),
                            policy_indices=slot.policy_indices,
                            policy_probs=slot.policy_probs,
                            white_result=float(white_result),
                            n_moves=len(slot.states),
                            terminated_by_cap=hit_cap and not slot.game.board.is_game_over(),
                        )
                    )
                    slot.cache.clear()
                    if next_game_id < total_games:
                        still_active.append(spawn_game())
                else:
                    still_active.append(slot)

            active = still_active
    finally:
        model.train(was_training)

    elapsed = max(time.time() - start_time, 1e-6)
    white_wins = sum(1 for g in completed if g.white_result > 0)
    black_wins = sum(1 for g in completed if g.white_result < 0)
    draws = sum(1 for g in completed if g.white_result == 0)
    capped = sum(1 for g in completed if g.terminated_by_cap)
    total_positions = sum(g.n_moves for g in completed)

    stats = {
        "n_games": len(completed),
        "white_wins": white_wins,
        "black_wins": black_wins,
        "draws": draws,
        "capped_draws": capped,
        "decisive_rate": (white_wins + black_wins) / max(len(completed), 1),
        "total_positions": total_positions,
        "avg_moves": total_positions / max(len(completed), 1),
        "elapsed_s": elapsed,
        "games_per_min": len(completed) / elapsed * 60.0,
        "positions_per_sec": total_positions / elapsed,
        "nn_batches": nn_batches,
        "avg_batch_size": nn_evals / max(nn_batches, 1),
    }
    logger.info(
        "Batched self-play: %d games in %.1fs (%.1f games/min, %.1f pos/s, avg batch=%.1f) | "
        "W/D/B: %d/%d/%d (decisive=%.1f%%, avg_moves=%.1f, capped=%d)",
        stats["n_games"],
        stats["elapsed_s"],
        stats["games_per_min"],
        stats["positions_per_sec"],
        stats["avg_batch_size"],
        white_wins,
        draws,
        black_wins,
        stats["decisive_rate"] * 100.0,
        stats["avg_moves"],
        capped,
    )
    return completed, stats


def evaluate_vs_random_batched(
    model,
    config: ModelConfig,
    n_games: int = 20,
    n_simulations: int = 64,
    max_moves: int = 200,
) -> Dict[str, float]:
    """Evaluate the model against RandomPlayer using batched MCTS inference."""
    if _rust_mcts is not None:
        was_training = getattr(model, "training", False)
        model.eval()
        infer_fn, _, _, cleanup_fn = _make_fast_inference_fn(model)
        seed = int(np.random.randint(0, 2**31 - 1))
        runner = _rust_mcts.BatchedSelfPlayRunner(
            n_games=n_games,
            parallel_games=n_games,
            n_simulations=n_simulations,
            c_puct=float(config.c_puct),
            dirichlet_alpha=float(config.dirichlet_alpha),
            dirichlet_epsilon=0.0,
            temperature=0.0,
            temp_decay_steps=0,
            temp_final=0.0,
            max_moves=int(max_moves),
            seed=seed,
            eval_vs_random=True,
        )
        try:
            while not runner.is_done():
                leaves, legal_idx = runner.step_to_leaves_with_legal()
                if len(leaves) == 0:
                    break
                gathered_np, values_np = infer_fn(leaves, legal_idx)
                runner.apply_gathered_evaluations(gathered_np, values_np)
        finally:
            cleanup_fn()
            model.train(was_training)
        _, stats = runner.take_results()
        return stats

    eval_config = ModelConfig(**vars(config))
    eval_config.n_simulations = n_simulations

    was_training = getattr(model, "training", False)
    model.eval()

    # Half games as White (0), half as Black (1)
    colors = [0] * (n_games // 2) + [1] * (n_games - n_games // 2)
    active: List[Tuple[_ActiveGame, int]] = []
    for gid, color in enumerate(colors):
        cache = GameSearchCache(model)
        mcts = MCTS(model, eval_config, cache=cache, exploration_noise=False)
        slot = _ActiveGame(game_id=gid, game=_SelfPlayGame(), mcts=mcts, cache=cache)
        active.append((slot, color))

    wins = 0
    losses = 0
    draws = 0
    total_moves = 0

    try:
        while active:
            # First let RandomPlayer make any moves where it's RandomPlayer's turn
            next_active: List[Tuple[_ActiveGame, int]] = []
            for slot, model_color in active:
                while (
                    not slot.game.board.is_game_over()
                    and slot.game.board.get_current_turn() != model_color
                    and (max_moves <= 0 or len(slot.states) < max_moves)
                ):
                    move = _select_random_move(slot.game.board)
                    if move is None:
                        break
                    slot.game.make_move(move[0], move[1])
                    slot.mcts.advance_root(move, slot.game.board)
                    slot.states.append(None)  # move counter only

                hit_cap = max_moves > 0 and len(slot.states) >= max_moves
                if slot.game.board.is_game_over() or hit_cap:
                    res = slot.game.board.get_game_result(perspective_color=model_color)
                    if res is None or res == 0:
                        draws += 1
                    elif res > 0:
                        wins += 1
                    else:
                        losses += 1
                    total_moves += len(slot.states)
                    slot.cache.clear()
                else:
                    next_active.append((slot, model_color))
            active = next_active
            if not active:
                break

            # Now step MCTS for all games where it's the model's turn
            pending: List[Tuple[_ActiveGame, Node, Optional[List[Node]]]] = []
            for slot, _ in active:
                root_req = _init_root_if_needed(slot)
                if root_req is not None:
                    pending.append(root_req)
                    continue
                leaf_req = _step_simulation_until_leaf(slot, n_simulations)
                if leaf_req is not None:
                    pending.append(leaf_req)

            if pending:
                _evaluate_pending_batch(model, pending)

            remaining: List[Tuple[_ActiveGame, int]] = []
            for slot, model_color in active:
                if (
                    slot.mcts.root_node is None
                    or not slot.mcts.root_node.is_expanded
                    or slot.sims_done < n_simulations
                ):
                    remaining.append((slot, model_color))
                    continue

                root = slot.mcts.root_node
                had_children = bool(root.children)
                if had_children:
                    move = slot.mcts._select_move_with_temperature(root, temperature=0.0)
                    slot.game.make_move(move[0], move[1])
                    slot.mcts.advance_root(move, slot.game.board)
                    slot.states.append(None)
                slot.sims_done = 0
                slot.root_priors = None

                hit_cap = max_moves > 0 and len(slot.states) >= max_moves
                if slot.game.board.is_game_over() or hit_cap or not had_children:
                    res = slot.game.board.get_game_result(perspective_color=model_color)
                    if res is None or res == 0:
                        draws += 1
                    elif res > 0:
                        wins += 1
                    else:
                        losses += 1
                    total_moves += len(slot.states)
                    slot.cache.clear()
                else:
                    remaining.append((slot, model_color))
            active = remaining
    finally:
        model.train(was_training)

    total = max(wins + losses + draws, 1)
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / total,
        "score": (wins + 0.5 * draws) / total,
        "avg_moves": total_moves / total,
    }
