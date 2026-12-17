# ChessZero

A chess engine implementation inspired by AlphaZero, using MLX for neural network computations and Monte Carlo Tree Search (MCTS) for move selection.

## Key Features
- Neural MCTS implementation with extensive caching
- Highly parallelized self-play and evaluation pipeline
- Process-isolated MCTS for memory safety and parallel execution
- MLX-based neural network with residual blocks
- Automated model selection through competitive self-play evaluation
- Bitboard-based chess engine
- Real-time move evaluation

## Architecture

### Neural Network
- 19 residual blocks
- 256 filters per layer
- Policy head: 4672 possible moves
- Value head: Position evaluation
- Input: 19-channel board state

```
Model Configuration:
- Residual Blocks: 19
- Filters: 256
- Policy Output: 4672 moves
- Input Shape: (8, 8, 19)
- Batch Size: 2048
```

### MCTS Implementation
- Process-isolated for memory safety
- Extensive caching system:
  - Position cache
  - Valid moves cache
  - Policy/value cache
  - Transposition table
- Early stopping with clear dominance detection
- Configurable simulation count (default 1000)
- Temperature-based exploration

### Training Pipeline
1. Parallel self-play game generation
   - Multiple worker processes generating games simultaneously
   - Configurable number of workers for hardware optimization
   - Process isolation for memory safety and parallel execution

2. Evaluation through self-play
   - Regular evaluation against best model checkpoint
   - Parallel evaluation games for faster assessment
   - Winning evaluation games recycled into training data
   - Automatic model selection based on win rate

3. Training optimization
   - Efficient batch creation from both self-play and evaluation games
   - Regular checkpointing with best model tracking
   - Memory-optimized training process
   - Using Adam optimizer

## Performance Features
- Multi-process game generation for both training and evaluation
- Configurable number of worker processes
- Memory-efficient process isolation
- Progress tracking for individual game workers

## Known Limitations
- Memory leaks in core MCTS implementation, fixed through process isolation
- Process isolation adds overhead

## Sample Output
```
  a b c d e f g h
8 · · · · · · · · 8
7 · · · · · ♘ · · 7
6 · · · · · · ♛ · 6
5 · · · ♙ · · · · 5
4 · ♟ · · · · ♝ ♟ 4
3 · · · · ♟ · · · 3
2 · · · ♗ · · ♚ · 2
1 ♔ · · · · · · · 1
  a b c d e f g h
```

## Usage

1. Training with parallel processing:
```bash
python train.py --workers 8  # Adjust worker count based on CPU cores
```

2. Play against AI:
```bash
python chess_engine/main.py --mode ai
```

3. Watch AI self-play:
```bash
python chess_engine/main.py --mode auto
```

## Project Structure
- `chess_engine/`: Core chess engine implementation
  - `bitboard.py`: Efficient chess board representation
  - `game.py`: High-level chess game interface
  - `main.py`: CLI interface for playing/watching games
- `model/`: Neural network and learning components
  - `network.py`: MLX neural network architecture
  - `mcts.py`: Monte Carlo Tree Search implementation
  - `self_play.py`: Self-play game generation
  - `training.py`: Training loop implementation
- `config/`: Configuration files
- `utils/`: Utility functions
- `tests/`: Unit tests
- `train.py`: Main training script
- `modal_train.py`: Distributed pure self-play training on Modal (`mlx[cuda12]` + Rust MCTS)
- `modal_eval_elo.py`: Batched Elo gauntlet evaluation on Modal (Random, Greedy 1-ply, AlphaBeta 2-ply, Stockfish)
- `rust_mcts/`: Rust PyO3 extension (`chesszero_rs`) implementing 64-bit bitboards and lockstep batched MCTS

## Batched Self-Play, Modal Training & What Fixed Learning

### Building the Rust MCTS Extension (Optional locally, automatic on Modal)
```bash
pip install maturin
maturin develop --release -m chesszero/rust_mcts/Cargo.toml
```

### Running Batched Self-Play (Local Mac/Linux or Modal CUDA)
```bash
# Local batched GPU MCTS with balanced replay buffer & continuous training
python chesszero/train.py --batched --parallel-games 64 \
  --blocks 8 --filters 128 --simulations 64 --replay-buffer-size 150000

# Distributed pure self-play on Modal (CPU coordinator + 4 T4 workers + short L4 train steps)
modal run --detach chesszero/modal_train.py \
  --epochs 60 --self-play-workers 4 --games-per-worker 128 --parallel-games 128 \
  --simulations 64 --max-moves 300 --decisive-fraction 0.5

# Evaluate a saved Modal checkpoint with the Elo gauntlet
modal run chesszero/modal_eval_elo.py --run-name pure_selfplay_t4_v2 --epoch 60
```

### What Fixed Pure Self-Play Training Progression
1. **Sliding replay buffer + multiple shuffled mini-batch updates (`model/replay_buffer.py`):** Replaced 1 averaged Adam step per epoch (which discarded all games immediately) with a 200k-position sliding replay buffer and 150 shuffled mini-batch Adam steps (`batch_size=512`) per epoch.
2. **Removed the revert-on-draw evaluation gate:** Early chess self-play produces many draws; scoring `wins / total > 0.55` with draws = 0 caused the trainer to revert weights every 5 epochs. Removing gating entirely in favor of continuous AlphaZero-style updates eliminated regressions and simplified checkpoints.
3. **Balanced decisive vs. draw sampling (`decisive_fraction=0.5`):** With uniform sampling, ~85% draws drowned out the value head (predicting `≈ 0` everywhere) and evicted older checkmates. Splitting the replay buffer into separate decisive (`z = ±1`) and draw (`z = 0`) pools and sampling 50/50 per mini-batch kept the value signal strong without using any chess engine.
4. **Higher move cap (`max_moves=300`) + deeper search (`64` sims):** Prevented winning positions from being artificially cut off as draws at ply 150 (capped draws fell from ~75% down to ~5% by Epoch 60).
5. **Better exploration & right-sized network:** Effective `c_puct = 1.5` (`c_puct = 3.0` with `Node.select_child`'s 0.5 factor) and an `8×128` ResNet for faster iteration.
6. **Rust MCTS + 64-bit bitboards (`rust_mcts/`, `model/batched_self_play.py`):** Replaced batch-size-1 inference, slow NumPy `BitBoard` move generation (~6.7 ms/expansion), and `python-chess` with a compiled Rust PyO3 extension (`chesszero_rs`, ~55,500 sims/sec pure MCTS — 61× faster than Python MCTS + `python-chess` and ~430× faster than original `BitBoard`).

### Verified Pure Self-Play Results (Epoch 60, ~15,360 Games, Zero Engine)
Evaluated at 128 sims/move (20 games per opponent, 10 White / 10 Black) — estimated strength **~650–700 Elo**:

| Opponent | Ref Elo | W / D / L | Score | Est. Elo |
|---|---:|---:|---:|---:|
| RandomPlayer | ~250 | `17 / 3 / 0` | 92.5% | ~686 |
| Greedy-1ply-Material | ~600 | `8 / 8 / 4` | 60.0% | ~670 |
| AlphaBeta-2ply-Material | ~900 | `0 / 2 / 18` | 5.0% | ~388–550 |
| Stockfish Skill 0 (depth 1) | ~1100 | `0 / 0 / 20` | 0.0% | `< 700` |
| Stockfish UCI 1350 | ~1350 | `0 / 0 / 20` | 0.0% | `< 950` |
