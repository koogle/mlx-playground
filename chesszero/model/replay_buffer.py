"""Sliding-window replay buffer for self-play positions with sparse policy storage.

Supports balanced decisive/draw sampling (decisive_fraction > 0) so that high early
draw rates in pure self-play cannot drown out the value head or evict decisive games.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Iterable, List, Tuple

import mlx.core as mx
import numpy as np

from model.batched_self_play import CompactGameRecord


class _PositionPool:
    """Bounded FIFO pool of (state, policy_indices, policy_probs, value)."""

    def __init__(self, maxlen: int):
        self.states: Deque[np.ndarray] = deque(maxlen=maxlen)
        self.policy_indices: Deque[np.ndarray] = deque(maxlen=maxlen)
        self.policy_probs: Deque[np.ndarray] = deque(maxlen=maxlen)
        self.values: Deque[float] = deque(maxlen=maxlen)

    def __len__(self) -> int:
        return len(self.states)

    def append(
        self,
        state: np.ndarray,
        policy_indices: np.ndarray,
        policy_probs: np.ndarray,
        value: float,
    ) -> None:
        self.states.append(state)
        self.policy_indices.append(policy_indices)
        self.policy_probs.append(policy_probs)
        self.values.append(value)


class ReplayBuffer:
    """Stores recent self-play positions and yields shuffled training mini-batches."""

    def __init__(
        self,
        max_positions: int = 100_000,
        policy_output_dim: int = 4672,
        decisive_fraction: float = 0.0,
    ):
        if max_positions < 1:
            raise ValueError("max_positions must be positive")
        if not (0.0 <= decisive_fraction <= 1.0):
            raise ValueError("decisive_fraction must be in [0, 1]")
        self.max_positions = max_positions
        self.policy_output_dim = policy_output_dim
        self.decisive_fraction = decisive_fraction

        if decisive_fraction > 0.0:
            decisive_cap = max(1, max_positions // 2)
            draw_cap = max(1, max_positions - decisive_cap)
            self._decisive = _PositionPool(decisive_cap)
            self._draws = _PositionPool(draw_cap)
            self._unified = None
        else:
            self._decisive = None
            self._draws = None
            self._unified = _PositionPool(max_positions)

    def __len__(self) -> int:
        if self._unified is not None:
            return len(self._unified)
        return len(self._decisive) + len(self._draws)

    def add_games(self, games: Iterable[CompactGameRecord]) -> int:
        """Append all positions from compact game records, converting values to side-to-move."""
        added = 0
        for game in games:
            white_result = float(game.white_result)
            for idx in range(game.n_moves):
                state = game.states[idx]
                # Plane 12 is 1 for White to move, 0 for Black to move.
                value_target = white_result if state[12, 0, 0] == 1 else -white_result
                if self._unified is not None:
                    self._unified.append(
                        state,
                        game.policy_indices[idx],
                        game.policy_probs[idx],
                        value_target,
                    )
                elif value_target != 0.0:
                    self._decisive.append(
                        state,
                        game.policy_indices[idx],
                        game.policy_probs[idx],
                        value_target,
                    )
                else:
                    self._draws.append(
                        state,
                        game.policy_indices[idx],
                        game.policy_probs[idx],
                        value_target,
                    )
                added += 1
        return added

    def _sample_from_pool(
        self, pool: _PositionPool, count: int, rng: np.random.Generator | None
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[float]]:
        n = len(pool)
        if count <= 0 or n == 0:
            return [], [], [], []
        replace = count > n
        if rng is None:
            indices = np.random.choice(n, size=count, replace=replace)
        else:
            indices = rng.choice(n, size=count, replace=replace)
        return (
            [pool.states[i] for i in indices],
            [pool.policy_indices[i] for i in indices],
            [pool.policy_probs[i] for i in indices],
            [pool.values[i] for i in indices],
        )

    def sample_numpy_batch(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a shuffled mini-batch as numpy arrays (for local or remote GPU training)."""
        n = len(self)
        if n == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer")
        actual_bs = min(batch_size, n)

        if self._unified is not None:
            s_list, pi_list, pp_list, v_list = self._sample_from_pool(
                self._unified, actual_bs, rng
            )
        else:
            n_dec = len(self._decisive)
            n_drw = len(self._draws)
            if n_dec == 0:
                want_dec, want_drw = 0, actual_bs
            elif n_drw == 0:
                want_dec, want_drw = actual_bs, 0
            elif self.decisive_fraction <= 0.0:
                # Uniform proportional sampling across decisive and draw pools
                frac = n_dec / (n_dec + n_drw)
                want_dec = int(round(actual_bs * frac))
                want_drw = actual_bs - want_dec
            else:
                want_dec = int(round(actual_bs * self.decisive_fraction))
                want_dec = max(1, min(want_dec, actual_bs - 1))
                want_drw = actual_bs - want_dec

            s1, pi1, pp1, v1 = self._sample_from_pool(self._decisive, want_dec, rng)
            s2, pi2, pp2, v2 = self._sample_from_pool(self._draws, want_drw, rng)
            s_list = s1 + s2
            pi_list = pi1 + pi2
            pp_list = pp1 + pp2
            v_list = v1 + v2

            # Shuffle combined decisive + draw samples
            perm = (
                np.random.permutation(len(s_list))
                if rng is None
                else rng.permutation(len(s_list))
            )
            s_list = [s_list[i] for i in perm]
            pi_list = [pi_list[i] for i in perm]
            pp_list = [pp_list[i] for i in perm]
            v_list = [v_list[i] for i in perm]

        bs = len(s_list)
        states = np.stack(s_list, axis=0).astype(np.float32, copy=False)
        policies = np.zeros((bs, self.policy_output_dim), dtype=np.float32)
        for row, (p_idx, p_prob) in enumerate(zip(pi_list, pp_list)):
            if len(p_idx):
                policies[row, p_idx] = p_prob
        values = np.asarray(v_list, dtype=np.float32)
        return states, policies, values

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """Sample a random mini-batch and materialize dense policy targets as mx.arrays."""
        states, policies, values = self.sample_numpy_batch(batch_size, rng=rng)
        return mx.array(states), mx.array(policies), mx.array(values)

    def sample_compact_batches(
        self, n_steps: int, batch_size: int, rng: np.random.Generator | None = None
    ) -> List[Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], np.ndarray]]:
        """Sample n_steps compact mini-batches (sparse policies) for low-bandwidth RPC."""
        n = len(self)
        if n == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer")
        actual_bs = min(batch_size, n)
        out = []
        for _ in range(n_steps):
            if self._unified is not None:
                s_list, pi_list, pp_list, v_list = self._sample_from_pool(
                    self._unified, actual_bs, rng
                )
            else:
                n_dec = len(self._decisive)
                n_drw = len(self._draws)
                if n_dec == 0:
                    want_dec, want_drw = 0, actual_bs
                elif n_drw == 0:
                    want_dec, want_drw = actual_bs, 0
                else:
                    want_dec = int(round(actual_bs * self.decisive_fraction))
                    want_dec = max(1, min(want_dec, actual_bs - 1))
                    want_drw = actual_bs - want_dec
                s1, pi1, pp1, v1 = self._sample_from_pool(self._decisive, want_dec, rng)
                s2, pi2, pp2, v2 = self._sample_from_pool(self._draws, want_drw, rng)
                s_list = s1 + s2
                pi_list = pi1 + pi2
                pp_list = pp1 + pp2
                v_list = v1 + v2
                perm = (
                    np.random.permutation(len(s_list))
                    if rng is None
                    else rng.permutation(len(s_list))
                )
                s_list = [s_list[i] for i in perm]
                pi_list = [pi_list[i] for i in perm]
                pp_list = [pp_list[i] for i in perm]
                v_list = [v_list[i] for i in perm]

            states = np.stack(s_list, axis=0).astype(np.float16, copy=False)
            values = np.asarray(v_list, dtype=np.float32)
            out.append((states, pi_list, pp_list, values))
        return out

    def value_stats(self) -> Tuple[int, int, int]:
        """Return (positive, zero, negative) counts in the current buffer."""
        if self._unified is not None:
            vals = self._unified.values
            pos = sum(1 for v in vals if v > 0)
            neg = sum(1 for v in vals if v < 0)
            zero = len(vals) - pos - neg
            return pos, zero, neg
        pos = sum(1 for v in self._decisive.values if v > 0)
        neg = len(self._decisive) - pos
        zero = len(self._draws)
        return pos, zero, neg
