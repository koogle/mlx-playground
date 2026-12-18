import tempfile
import unittest

import mlx.core as mx
import numpy as np

from config.model_config import ModelConfig
from model.batched_self_play import (
    CompactGameRecord,
    evaluate_vs_random_batched,
    generate_games_batched,
)
from model.network import ChessNet
from model.replay_buffer import ReplayBuffer
from model.training import Trainer


class TestBatchedSelfPlayAndReplay(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        mx.random.seed(0)
        self.config = ModelConfig(
            n_residual_blocks=1,
            n_filters=8,
            n_simulations=6,
            c_puct=3.0,
            batch_size=8,
            n_epochs=1,
            n_games_per_iteration=4,
            use_batched_self_play=True,
            parallel_games=4,
            max_game_moves=12,
            replay_buffer_size=500,
            train_steps_per_iteration=4,
            eval_interval_epochs=1,
            eval_vs_random_games=2,
            eval_vs_random_sims=4,
        )

    def test_batched_self_play_generates_valid_compact_games(self):
        model = ChessNet(self.config)
        games, stats = generate_games_batched(
            model,
            self.config,
            n_games=4,
            parallel_games=4,
            max_moves=10,
        )
        self.assertEqual(len(games), 4)
        self.assertEqual(stats["n_games"], 4)
        self.assertGreater(stats["avg_batch_size"], 1.0)
        for game in games:
            self.assertGreater(game.n_moves, 0)
            self.assertEqual(game.states.shape, (game.n_moves, 19, 8, 8))
            self.assertIn(game.white_result, (-1.0, 0.0, 1.0))
            for probs in game.policy_probs:
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)

    def test_replay_buffer_perspective_and_sampling(self):
        buf = ReplayBuffer(max_positions=4, policy_output_dim=10)
        states = np.zeros((3, 19, 8, 8), dtype=np.float32)
        states[0, 12] = 1.0  # White to move
        states[1, 12] = 0.0  # Black to move
        states[2, 12] = 1.0  # White to move
        rec = CompactGameRecord(
            states=states,
            policy_indices=[np.array([1, 2]), np.array([3]), np.array([4, 5])],
            policy_probs=[
                np.array([0.25, 0.75], dtype=np.float32),
                np.array([1.0], dtype=np.float32),
                np.array([0.5, 0.5], dtype=np.float32),
            ],
            white_result=1.0,
            n_moves=3,
        )
        added = buf.add_games([rec])
        self.assertEqual(added, 3)
        self.assertEqual(len(buf), 3)
        self.assertEqual(buf.value_stats(), (2, 0, 1))

        s_b, p_b, v_b = buf.sample_batch(3)
        self.assertEqual(s_b.shape, (3, 19, 8, 8))
        self.assertEqual(p_b.shape, (3, 10))
        self.assertEqual(v_b.shape, (3,))
        np.testing.assert_allclose(np.array(p_b).sum(axis=-1), np.ones(3), atol=1e-5)

        # Sliding window evicts oldest positions
        buf.add_games([rec])
        self.assertEqual(len(buf), 4)

    def test_balanced_replay_buffer_oversamples_decisive_positions(self):
        buf = ReplayBuffer(max_positions=100, policy_output_dim=10, decisive_fraction=0.5)
        dec_states = np.zeros((2, 19, 8, 8), dtype=np.float32)
        dec_states[0, 12] = 1.0
        dec_states[1, 12] = 0.0
        dec_rec = CompactGameRecord(
            states=dec_states,
            policy_indices=[np.array([1]), np.array([2])],
            policy_probs=[np.array([1.0], dtype=np.float32)] * 2,
            white_result=1.0,
            n_moves=2,
        )
        draw_states = np.zeros((20, 19, 8, 8), dtype=np.float32)
        draw_rec = CompactGameRecord(
            states=draw_states,
            policy_indices=[np.array([0])] * 20,
            policy_probs=[np.array([1.0], dtype=np.float32)] * 20,
            white_result=0.0,
            n_moves=20,
        )
        buf.add_games([dec_rec, draw_rec])
        self.assertEqual(buf.value_stats(), (1, 20, 1))
        _, _, v_b = buf.sample_batch(10)
        vals = np.array(v_b)
        self.assertEqual(int(np.sum(vals != 0.0)), 5)
        self.assertEqual(int(np.sum(vals == 0.0)), 5)
        compact = buf.sample_compact_batches(2, 10)
        self.assertEqual(len(compact), 2)
        self.assertEqual(int(np.sum(compact[0][3] != 0.0)), 5)

        # Annealing decisive_fraction to 0.0 switches compact batches to proportional uniform sampling
        buf.add_games([dec_rec] * 9)  # now 20 decisive, 20 draws (50/50)
        buf.decisive_fraction = 0.0
        compact_unif = buf.sample_compact_batches(1, 20)
        self.assertEqual(int(np.sum(compact_unif[0][3] != 0.0)), 10)

    def test_end_to_end_batched_trainer_and_random_eval(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(self.config, checkpoint_dir=tmpdir)
            trainer.train(n_epochs=1)
            self.assertEqual(int(trainer.optimizer.state["step"]), 4)
            self.assertIsNotNone(trainer.replay_buffer)
            self.assertGreater(len(trainer.replay_buffer), 0)

    def test_evaluate_vs_random_batched(self):
        model = ChessNet(self.config)
        res = evaluate_vs_random_batched(
            model, self.config, n_games=4, n_simulations=4, max_moves=10
        )
        self.assertEqual(res["wins"] + res["draws"] + res["losses"], 4)
        self.assertGreater(res["avg_moves"], 2.0)

    def test_folded_chessnet_matches_eval_chessnet(self):
        from model.batched_self_play import _FoldedChessNet

        model = ChessNet(self.config)
        model.eval()
        folded = _FoldedChessNet(model, mx.float32)
        x = mx.array(np.random.randn(4, 19, 8, 8).astype(np.float32) * 0.2)
        p1, v1 = model.forward_logits(x)
        p2, v2 = folded.forward_logits(x)
        mx.eval(p1, v1, p2, v2)
        np.testing.assert_allclose(np.array(p1), np.array(p2), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.array(v1), np.array(v2), atol=1e-4, rtol=1e-4)

    def test_rust_board_matches_bitboard_state_and_moves(self):
        import random
        import chesszero_rs
        from chess_engine.bitboard import BitBoard

        rng = random.Random(7)
        b1, b2 = BitBoard(), chesszero_rs.RustBoard()
        for _ in range(40):
            np.testing.assert_array_equal(b1.state, b2.state())
            m1 = {
                (s, t)
                for s, _ in b1.get_all_pieces(b1.get_current_turn())
                for t in b1.get_valid_moves(s)
            }
            m2 = set(b2.legal_moves())
            self.assertEqual(m1, m2)
            self.assertEqual(b1.is_game_over(), b2.is_game_over())
            if b1.is_game_over():
                self.assertEqual(b1.get_game_result(0), b2.game_result(0))
                break
            s, t = rng.choice(sorted(m2))
            self.assertTrue(b1.make_move(s, t))
            promo = t[2] if len(t) == 3 else None
            self.assertTrue(b2.make_move(s[0], s[1], t[0], t[1], promo))


if __name__ == "__main__":
    unittest.main()
