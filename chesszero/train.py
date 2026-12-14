import argparse
from config.model_config import ModelConfig
from model.training import Trainer
import logging
from pathlib import Path
from datetime import datetime
import cProfile


def setup_logging(checkpoint_dir: str):
    # Set up logging to file and console
    log_dir = Path(checkpoint_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"training_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=int, help="Resume from epoch number")
    parser.add_argument(
        "--resume-interrupted",
        action="store_true",
        help="Load the separate interrupted checkpoint for --resume",
    )
    parser.add_argument(
        "--checkpoint-dir", default="checkpoints", help="Directory for checkpoints"
    )
    parser.add_argument(
        "--profile", action="store_true", help="Enable cProfile profiling"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel workers for game generation",
    )
    parser.add_argument(
        "--games-per-iteration",
        type=int,
        help="Fresh games collected before one training update (defaults to at least --workers)",
    )
    parser.add_argument(
        "--batched",
        action="store_true",
        help="Use lockstep batched multi-game GPU MCTS self-play",
    )
    parser.add_argument(
        "--parallel-games",
        type=int,
        default=64,
        help="Concurrent games in batched MCTS mode",
    )
    parser.add_argument(
        "--replay-buffer-size",
        type=int,
        default=0,
        help="Sliding replay buffer capacity (positions); 0 disables replay buffer",
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=0,
        help="Mini-batch Adam steps per iteration in batched mode (0 = auto)",
    )
    parser.add_argument(
        "--no-gating",
        action="store_true",
        help="Disable evaluation revert gate (AlphaZero-style continuous training)",
    )
    parser.add_argument("--blocks", type=int, help="Residual blocks (default: 19)")
    parser.add_argument("--filters", type=int, help="Conv filters (default: 256)")
    parser.add_argument("--simulations", type=int, help="MCTS simulations per move")
    parser.add_argument("--batch-size", type=int, help="Training mini-batch size")
    parser.add_argument("--lr", type=float, help="Adam learning rate")
    parser.add_argument("--epochs", type=int, help="Number of training iterations")
    parser.add_argument("--eval-interval", type=int, help="Epochs between evaluations")
    parser.add_argument(
        "--max-moves",
        type=int,
        default=0,
        help="Optional ply cap per self-play game (0 = standard chess draw rules)",
    )
    args = parser.parse_args()
    if args.workers < 1 or (
        args.games_per_iteration is not None and args.games_per_iteration < 1
    ):
        parser.error("Worker and game counts must be positive")

    if args.resume_interrupted and args.resume is None:
        parser.error("--resume-interrupted requires --resume")

    # Setup logging
    logger = setup_logging(args.checkpoint_dir)

    # Initialize
    config = ModelConfig()
    if args.batched:
        config.use_batched_self_play = True
        config.parallel_games = args.parallel_games
        config.replay_buffer_size = args.replay_buffer_size or 100_000
        config.train_steps_per_iteration = args.train_steps
        config.c_puct = 3.0  # Effective c_puct=1.5 with Node.select_child's 0.5 factor
    if args.replay_buffer_size > 0:
        config.replay_buffer_size = args.replay_buffer_size
    if args.no_gating:
        config.use_gating = False
    if args.blocks is not None:
        config.n_residual_blocks = args.blocks
    if args.filters is not None:
        config.n_filters = args.filters
    if args.simulations is not None:
        config.n_simulations = args.simulations
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.epochs is not None:
        config.n_epochs = args.epochs
    if args.eval_interval is not None:
        config.eval_interval_epochs = args.eval_interval
    if args.max_moves > 0:
        config.max_game_moves = args.max_moves

    trainer = Trainer(
        config,
        checkpoint_dir=args.checkpoint_dir,
        resume_epoch=args.resume,
        resume_interrupted=args.resume_interrupted,
    )

    trainer.config.n_games_per_iteration = args.games_per_iteration or (
        trainer.config.parallel_games
        if trainer.config.use_batched_self_play
        else max(trainer.config.n_games_per_iteration, args.workers)
    )

    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        logger.info("Profiling enabled")

    try:
        # Start training with specified number of workers
        trainer.train(n_workers=args.workers)
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted.")
        if args.profile:
            profiler.disable()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stats_file = Path(f"mcts_stats_{timestamp}.stats")
            profiler.dump_stats(str(stats_file))
            logger.info(f"Profile stats saved to {stats_file}")


if __name__ == "__main__":
    main()
