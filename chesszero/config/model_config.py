from dataclasses import dataclass


@dataclass
class ModelConfig:
    """
    Training hyperparameters:
    - Network architecture details
    - MCTS simulation count
    - Training batch size, learning rate etc.
    - Self-play settings
    """

    # Network Architecture
    n_residual_blocks: int = 19
    n_filters: int = 256
    input_shape: tuple = (8, 8, 19)  # Board size + input planes (19 channels)
    policy_output_dim: int = 4672  # From/to moves + reserved underpromotion outputs

    # MCTS
    n_simulations: int = 256  # Search budget per move; increase for longer runs
    c_puct: float = 1  # Increased exploration
    dirichlet_alpha: float = 0.55  # More noise
    dirichlet_epsilon: float = 0.3  # Stronger noise influence

    # Training
    batch_size: int = 1024  # 2048
    n_epochs: int = 1000
    learning_rate: float = 1e-3  # Conservative starting rate for Adam

    # Self-play
    n_games_per_iteration: int = 25  # Fewer games per iteration for more frequent evals
    temperature: float = 1.0  # Initial temperature for move selection
    temp_decay_steps: int = 30  # Slower decay
    temp_final: float = 0.5  # Maintain some exploration

    # Debug options
    debug: bool = False

    # Logging
    eval_interval_epochs: int = 5  # Run evaluation every 5 epochs

    # Batched self-play & AlphaZero-style continuous training
    use_batched_self_play: bool = False
    parallel_games: int = 64
    max_game_moves: int = 0  # 0 = standard chess draw rules only
    replay_buffer_size: int = 0  # 0 = legacy single-generation mode
    decisive_fraction: float = 0.0  # 0.0 = uniform; e.g. 0.5 = 50% decisive / 50% draws
    train_steps_per_iteration: int = 0  # 0 = legacy 1-step gradient accumulation
    use_gating: bool = True  # False = continuous AlphaZero updates (no revert)
    eval_vs_random_games: int = 20
    eval_vs_random_sims: int = 64
