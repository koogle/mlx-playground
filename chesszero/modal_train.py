"""Cost-optimized distributed pure self-play ChessZero training on Modal with MLX.

Architecture:
- Coordinator runs on cheap CPU-only container (zero idle GPU billing while waiting
  for self-play workers) and manages the balanced ReplayBuffer + checkpoints.
- N parallel self-play workers run on T4 GPUs (cheapest Turing SM 7.5 GPU supported
  by mlx[cuda12]), each running lockstep batched MCTS with FastBoard.
- Dedicated L4 GPU trainer spins up only for the ~20s mini-batch Adam update each epoch.

Usage:
    modal run chesszero/modal_train.py
    modal run chesszero/modal_train.py --epochs 10 --self-play-workers 16 --games-per-worker 16 --simulations 64
"""

from __future__ import annotations

import logging
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "chesszero-mlx-selfplay"
VOLUME_NAME = "chesszero-checkpoints"
CHESSZERO_LOCAL_DIR = Path(__file__).resolve().parent

gpu_image = (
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
    .env({"LD_LIBRARY_PATH": ""})
    .apt_install("curl", "build-essential")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
        "python -m pip install maturin>=1.7",
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .add_local_dir(
        str(CHESSZERO_LOCAL_DIR / "rust_mcts"),
        remote_path="/root/rust_mcts",
        copy=True,
        ignore=["target", ".git"],
    )
    .run_commands(
        "cd /root/rust_mcts && maturin build --release && python -m pip install --force-reinstall target/wheels/*.whl"
    )
    .add_local_dir(
        str(CHESSZERO_LOCAL_DIR),
        remote_path="/root/chesszero",
        ignore=["rust_mcts/target", "__pycache__", "*.pyc"],
    )
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "mlx[cpu]>=0.32.3",
        "numpy>=2.2.0",
        "cachetools>=6.2.0",
        "tqdm>=4.67.1",
        "psutil>=6.1.1",
    )
    .add_local_dir(
        str(CHESSZERO_LOCAL_DIR),
        remote_path="/root/chesszero",
        ignore=["rust_mcts/target", "__pycache__", "*.pyc"],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


def _setup_sys_path():
    if "/root/chesszero" not in sys.path:
        sys.path.insert(0, "/root/chesszero")


def _serialize_weights(model) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "weights.safetensors"
        model.save_weights(str(path))
        return path.read_bytes()


def _load_weights_bytes(model, weights_bytes: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "weights.safetensors"
        path.write_bytes(weights_bytes)
        model.load_weights(str(path))


def _serialize_optimizer_state(opt_state: Optional[dict]) -> Optional[bytes]:
    if not opt_state:
        return None
    import mlx.core as mx
    from mlx.utils import tree_flatten

    tensors = {k: mx.array(v) for k, v in tree_flatten(opt_state)}
    if not tensors:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "opt.safetensors"
        mx.save_safetensors(str(path), tensors)
        return path.read_bytes()


def _load_optimizer_state_bytes(opt_bytes: Optional[bytes]) -> Optional[dict]:
    if not opt_bytes:
        return None
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "opt.safetensors"
        path.write_bytes(opt_bytes)
        return tree_unflatten(list(mx.load(str(path)).items()))


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4.0,
    timeout=3600,
    retries=modal.Retries(max_retries=3, initial_delay=5.0),
)
def run_self_play_worker(
    worker_id: int,
    config_dict: dict,
    weights_bytes: bytes,
    n_games: int,
    parallel_games: int,
    seed: int,
) -> Tuple[List, Dict[str, float]]:
    """Run n_games of batched MCTS self-play on one T4 GPU container."""
    _setup_sys_path()
    import mlx.core as mx
    import numpy as np
    from config.model_config import ModelConfig
    from model.batched_self_play import generate_games_batched
    from model.network import ChessNet

    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [worker-{worker_id}] %(message)s",
    )
    np.random.seed(seed)
    mx.random.seed(seed)

    config = ModelConfig(**config_dict)
    model = ChessNet(config)
    _load_weights_bytes(model, weights_bytes)
    model.eval()

    games, stats = generate_games_batched(
        model,
        config,
        n_games=n_games,
        parallel_games=parallel_games,
        max_moves=config.max_game_moves,
    )
    return games, stats


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4.0,
    timeout=1800,
    retries=modal.Retries(max_retries=3, initial_delay=5.0),
)
def eval_vs_random_gpu(
    config_dict: dict,
    weights_bytes: bytes,
    n_games: int,
    n_simulations: int,
    max_moves: int,
) -> Dict[str, float]:
    """Run batched evaluation vs RandomPlayer on a T4 GPU."""
    _setup_sys_path()
    from config.model_config import ModelConfig
    from model.batched_self_play import evaluate_vs_random_batched
    from model.network import ChessNet

    config = ModelConfig(**config_dict)
    model = ChessNet(config)
    _load_weights_bytes(model, weights_bytes)
    model.eval()
    return evaluate_vs_random_batched(
        model,
        config,
        n_games=n_games,
        n_simulations=n_simulations,
        max_moves=max_moves,
    )


def _find_latest_checkpoint_epoch(ckpt_dir: Path) -> Optional[int]:
    """Return the highest completed epoch manifest in ckpt_dir, or None."""
    latest = None
    for path in ckpt_dir.glob("state_epoch_*.json"):
        m = re.fullmatch(r"state_epoch_(\d+)\.json", path.name)
        if m:
            ep = int(m.group(1))
            if latest is None or ep > latest:
                latest = ep
    return latest


def _cosine_lr(epoch: int, total_epochs: int, lr_max: float, lr_min: float) -> float:
    if total_epochs <= 1 or lr_min >= lr_max:
        return lr_max
    progress = min(max(epoch / (total_epochs - 1), 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def _scheduled_decisive_fraction(
    epoch: int,
    start_frac: float,
    final_frac: float,
    anneal_start: int,
    anneal_end: int,
) -> float:
    if anneal_end <= anneal_start or epoch < anneal_start:
        return start_frac
    if epoch >= anneal_end:
        return final_frac
    t = (epoch - anneal_start) / (anneal_end - anneal_start)
    return start_frac + t * (final_frac - start_frac)


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=2.0,
    timeout=1800,
    retries=modal.Retries(max_retries=3, initial_delay=5.0),
)
def train_step_gpu(
    config_dict: dict,
    weights_bytes: bytes,
    opt_state_bytes: Optional[bytes],
    compact_batches: List[Tuple],
    learning_rate_override: Optional[float] = None,
) -> Tuple[bytes, Optional[bytes], Tuple[float, float, float, float], int]:
    """Run mini-batch Adam updates on a short-lived L4 GPU container."""
    _setup_sys_path()
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.nn.losses as mx_losses
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from config.model_config import ModelConfig
    from model.network import ChessNet

    config = ModelConfig(**config_dict)
    model = ChessNet(config)
    _load_weights_bytes(model, weights_bytes)
    lr = learning_rate_override if learning_rate_override is not None else config.learning_rate
    optimizer = optim.Adam(learning_rate=lr)
    loaded_opt = _load_optimizer_state_bytes(opt_state_bytes)
    if loaded_opt is not None:
        optimizer.state = loaded_opt
        optimizer.learning_rate = lr

    def loss_fn(states, policies, values):
        policy_logits, pred_values = model.forward_logits(states)
        p_loss = mx_losses.cross_entropy(
            logits=policy_logits, targets=policies, reduction="mean"
        )
        v_loss = mx_losses.mse_loss(
            predictions=pred_values.reshape(-1), targets=values, reduction="mean"
        )
        l2_loss = sum(
            1e-6 * mx.sum(mx.square(parameter))
            for _, parameter in tree_flatten(model.trainable_parameters())
            if len(parameter.shape) > 1
        )
        return p_loss + v_loss + l2_loss, (p_loss, v_loss, l2_loss)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    model.train()

    loss_totals = mx.zeros(4)
    n_steps = len(compact_batches)
    for states_np, pi_list, pp_list, values_np in compact_batches:
        bs = len(states_np)
        policies_np = np.zeros((bs, config.policy_output_dim), dtype=np.float32)
        for row, (p_idx, p_prob) in enumerate(zip(pi_list, pp_list)):
            if len(p_idx):
                policies_np[row, p_idx] = p_prob

        (loss, components), grads = loss_and_grad(
            mx.array(states_np.astype(np.float32, copy=False)),
            mx.array(policies_np),
            mx.array(values_np),
        )
        optimizer.update(model, grads)
        loss_totals = loss_totals + mx.stack([loss, *components])
        mx.eval(model.parameters(), optimizer.state, loss_totals)

    avg_losses = tuple((loss_totals / max(n_steps, 1)).tolist())
    adam_step = int(optimizer.state.get("step", 0))
    return (
        _serialize_weights(model),
        _serialize_optimizer_state(optimizer.state),
        avg_losses,
        adam_step,
    )


@app.function(
    image=cpu_image,
    cpu=2.0,
    memory=12288,
    volumes={"/checkpoints": volume},
    timeout=86400,
)
def train_coordinator(
    epochs: int = 10,
    self_play_workers: int = 4,
    games_per_worker: int = 256,
    parallel_games: int = 256,
    simulations: int = 64,
    simulations_late: int = 0,
    simulations_step_epoch: int = 0,
    blocks: int = 8,
    filters: int = 128,
    batch_size: int = 512,
    train_steps: int = 150,
    learning_rate: float = 1e-3,
    min_learning_rate: float = 1e-4,
    replay_buffer_size: int = 200_000,
    decisive_fraction: float = 0.5,
    decisive_fraction_final: float = 0.0,
    decisive_anneal_start: int = 0,
    decisive_anneal_end: int = 0,
    max_moves: int = 300,
    eval_interval: int = 10,
    eval_vs_random_games: int = 20,
    eval_vs_random_sims: int = 64,
    run_name: str = "pure_selfplay_l4",
    resume_run_name: str = "",
    resume_epoch: Optional[int] = None,
    auto_resume: bool = True,
):
    """CPU-only coordinator: fans out L4 self-play workers and short L4 train steps."""
    _setup_sys_path()
    import gc
    from config.model_config import ModelConfig
    from model.network import ChessNet
    from model.replay_buffer import ReplayBuffer

    ckpt_dir = Path("/checkpoints") / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    volume.reload()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )
    logger = logging.getLogger("modal_coordinator")

    config = ModelConfig(
        n_residual_blocks=blocks,
        n_filters=filters,
        n_simulations=simulations,
        c_puct=3.0,  # Effective c_puct=1.5 with Node.select_child's 0.5 factor
        batch_size=batch_size,
        n_epochs=epochs,
        learning_rate=learning_rate,
        n_games_per_iteration=self_play_workers * games_per_worker,
        use_batched_self_play=True,
        parallel_games=parallel_games,
        max_game_moves=max_moves,
        replay_buffer_size=replay_buffer_size,
        decisive_fraction=decisive_fraction,
        train_steps_per_iteration=train_steps,
        eval_interval_epochs=eval_interval,
        eval_vs_random_games=eval_vs_random_games,
        eval_vs_random_sims=eval_vs_random_sims,
    )

    effective_resume = resume_epoch
    resume_dir = ckpt_dir
    if auto_resume:
        latest_in_run = _find_latest_checkpoint_epoch(ckpt_dir)
        if latest_in_run is not None:
            effective_resume = latest_in_run
            resume_dir = ckpt_dir
            logger.info("Auto-resuming from latest checkpoint epoch %d in %s", effective_resume, ckpt_dir)
    if effective_resume is not None and resume_run_name and resume_dir == ckpt_dir and not (ckpt_dir / f"state_epoch_{effective_resume}.json").exists():
        resume_dir = Path("/checkpoints") / resume_run_name

    if effective_resume is not None:
        model, state = ChessNet.load_checkpoint(resume_dir, effective_resume)
        start_epoch = state["completed_epochs"]
        opt_state_bytes = _serialize_optimizer_state(state.get("optimizer_state"))
        logger.info("Resumed from epoch %d in %s", effective_resume, resume_dir)
    else:
        model = ChessNet(config)
        start_epoch = 0
        opt_state_bytes = None

    weights_bytes = _serialize_weights(model)
    config_dict = vars(config)
    replay_buffer = ReplayBuffer(
        max_positions=replay_buffer_size,
        policy_output_dim=config.policy_output_dim,
        decisive_fraction=decisive_fraction,
    )

    logger.info("=== CPU Coordinator Started (run=%s) ===", run_name)
    logger.info(
        "Config: %dx%d ResNet | %d L4 workers x %d games (%d/epoch) | sims=%d | max_moves=%d | decisive_frac=%.2f",
        blocks,
        filters,
        self_play_workers,
        games_per_worker,
        self_play_workers * games_per_worker,
        simulations,
        max_moves,
        decisive_fraction,
    )

    if start_epoch == 0 and eval_vs_random_games > 0:
        base_eval = eval_vs_random_gpu.remote(
            config_dict,
            weights_bytes,
            eval_vs_random_games,
            eval_vs_random_sims,
            max_moves or 300,
        )
        logger.info(
            "Baseline vs Random (epoch 0): W/D/L=%d/%d/%d (win=%.1f%%, score=%.1f%%, avg_moves=%.1f)",
            base_eval["wins"],
            base_eval["draws"],
            base_eval["losses"],
            base_eval["win_rate"] * 100.0,
            base_eval["score"] * 100.0,
            base_eval["avg_moves"],
        )

    start_wall = time.time()
    for epoch in range(start_epoch, epochs):
        iter_start = time.time()
        cur_sims = (
            simulations_late
            if (simulations_late > 0 and simulations_step_epoch > 0 and epoch >= simulations_step_epoch)
            else simulations
        )
        cur_lr = _cosine_lr(epoch, epochs, learning_rate, min_learning_rate)
        cur_dec_frac = _scheduled_decisive_fraction(
            epoch,
            decisive_fraction,
            decisive_fraction_final,
            decisive_anneal_start,
            decisive_anneal_end,
        )
        replay_buffer.decisive_fraction = cur_dec_frac
        epoch_config_dict = dict(config_dict)
        epoch_config_dict["n_simulations"] = cur_sims
        epoch_config_dict["learning_rate"] = cur_lr
        epoch_config_dict["decisive_fraction"] = cur_dec_frac

        logger.info(
            "=== Epoch %d/%d: launching %d L4 workers x %d games (%d total, sims=%d, lr=%.2e, dec_frac=%.2f, max_moves=%d) ===",
            epoch + 1,
            epochs,
            self_play_workers,
            games_per_worker,
            self_play_workers * games_per_worker,
            cur_sims,
            cur_lr,
            cur_dec_frac,
            max_moves,
        )

        worker_args = [
            (
                worker_id,
                epoch_config_dict,
                weights_bytes,
                games_per_worker,
                parallel_games,
                int(time.time() * 1000) % 2**31 + epoch * 1000 + worker_id,
            )
            for worker_id in range(self_play_workers)
        ]

        sp_start = time.time()
        worker_outputs = list(run_self_play_worker.starmap(worker_args))
        sp_elapsed = time.time() - sp_start

        all_games = []
        total_w = total_b = total_d = total_capped = 0
        for games, stats in worker_outputs:
            all_games.extend(games)
            total_w += int(stats["white_wins"])
            total_b += int(stats["black_wins"])
            total_d += int(stats["draws"])
            total_capped += int(stats["capped_draws"])

        added = replay_buffer.add_games(all_games)
        n_games_total = len(all_games)
        avg_moves = added / max(n_games_total, 1)
        decisive_pct = (total_w + total_b) / max(n_games_total, 1) * 100.0
        del all_games, worker_outputs
        gc.collect()

        pos_c, zero_c, neg_c = replay_buffer.value_stats()
        logger.info(
            "Self-play done in %.1fs: %d games (%.1f games/min) | W/D/B=%d/%d/%d "
            "(decisive=%.1f%%, avg_moves=%.1f, capped=%d) | buffer=%d (+%d; val +1/0/-1=%d/%d/%d)",
            sp_elapsed,
            n_games_total,
            n_games_total / max(sp_elapsed, 1e-6) * 60.0,
            total_w,
            total_d,
            total_b,
            decisive_pct,
            avg_moves,
            total_capped,
            len(replay_buffer),
            added,
            pos_c,
            zero_c,
            neg_c,
        )

        # Sample compact balanced mini-batches on CPU and train on short-lived L4 GPU
        compact_batches = replay_buffer.sample_compact_batches(train_steps, batch_size)
        tr_start = time.time()
        weights_bytes, opt_state_bytes, avg_losses, adam_step = train_step_gpu.remote(
            epoch_config_dict, weights_bytes, opt_state_bytes, compact_batches, cur_lr
        )
        del compact_batches
        tr_elapsed = time.time() - tr_start
        avg_loss, avg_p, avg_v, avg_l2 = avg_losses
        logger.info(
            "Train (%d steps, bs=%d, L4) in %.1fs: total=%.4f policy=%.4f value=%.4f l2=%.5f (adam_step=%d)",
            train_steps,
            batch_size,
            tr_elapsed,
            avg_loss,
            avg_p,
            avg_v,
            avg_l2,
            adam_step,
        )

        if (epoch + 1) % eval_interval == 0:
            if eval_vs_random_games > 0:
                eval_res = eval_vs_random_gpu.remote(
                    config_dict,
                    weights_bytes,
                    eval_vs_random_games,
                    eval_vs_random_sims,
                    max_moves or 300,
                )
                logger.info(
                    "Eval vs Random (epoch %d): W/D/L=%d/%d/%d (win=%.1f%%, score=%.1f%%, avg_moves=%.1f)",
                    epoch + 1,
                    eval_res["wins"],
                    eval_res["draws"],
                    eval_res["losses"],
                    eval_res["win_rate"] * 100.0,
                    eval_res["score"] * 100.0,
                    eval_res["avg_moves"],
                )
            _load_weights_bytes(model, weights_bytes)
            opt_state = _load_optimizer_state_bytes(opt_state_bytes)
            model.save_checkpoint(
                ckpt_dir,
                epoch + 1,
                optimizer_state=opt_state,
                completed_epochs=epoch + 1,
            )
            volume.commit()
            logger.info("Saved checkpoint for epoch %d to %s", epoch + 1, ckpt_dir)

        logger.info("Epoch %d total wall time: %.1fs", epoch + 1, time.time() - iter_start)

    logger.info(
        "Training complete (%d epochs) in %.1f minutes.",
        epochs,
        (time.time() - start_wall) / 60.0,
    )


@app.local_entrypoint()
def main(
    epochs: int = 10,
    self_play_workers: int = 4,
    games_per_worker: int = 256,
    parallel_games: int = 256,
    simulations: int = 64,
    simulations_late: int = 0,
    simulations_step_epoch: int = 0,
    blocks: int = 8,
    filters: int = 128,
    batch_size: int = 512,
    train_steps: int = 150,
    learning_rate: float = 1e-3,
    min_learning_rate: float = 1e-4,
    replay_buffer_size: int = 200_000,
    decisive_fraction: float = 0.5,
    decisive_fraction_final: float = 0.0,
    decisive_anneal_start: int = 0,
    decisive_anneal_end: int = 0,
    max_moves: int = 300,
    eval_interval: int = 10,
    eval_vs_random_games: int = 20,
    eval_vs_random_sims: int = 64,
    run_name: str = "pure_selfplay_l4",
    resume_run_name: str = "",
    resume_epoch: int = -1,
    auto_resume: bool = True,
):
    train_coordinator.remote(
        epochs=epochs,
        self_play_workers=self_play_workers,
        games_per_worker=games_per_worker,
        parallel_games=parallel_games,
        simulations=simulations,
        simulations_late=simulations_late,
        simulations_step_epoch=simulations_step_epoch,
        blocks=blocks,
        filters=filters,
        batch_size=batch_size,
        train_steps=train_steps,
        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
        replay_buffer_size=replay_buffer_size,
        decisive_fraction=decisive_fraction,
        decisive_fraction_final=decisive_fraction_final,
        decisive_anneal_start=decisive_anneal_start,
        decisive_anneal_end=decisive_anneal_end,
        max_moves=max_moves,
        eval_interval=eval_interval,
        eval_vs_random_games=eval_vs_random_games,
        eval_vs_random_sims=eval_vs_random_sims,
        run_name=run_name,
        resume_run_name=resume_run_name,
        resume_epoch=None if resume_epoch < 0 else resume_epoch,
        auto_resume=auto_resume,
    )
