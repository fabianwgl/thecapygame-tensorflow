import argparse
import os
import random
import time
import json
from datetime import datetime
from collections import deque

import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception as e:
    raise SystemExit("TensorFlow is required for this script. Install with `pip install tensorflow`.\n" + str(e))

import pygame

# Import the game
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import Game, FPS  # noqa: E402


class DQNAgent:
    def __init__(self, obs_dim, n_actions, lr=1e-3, gamma=0.99, tau=0.005):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.tau = tau

        self.q = self._build_model()
        self.q_target = self._build_model()
        self.q_target.set_weights(self.q.get_weights())
        self.opt = keras.optimizers.Adam(learning_rate=lr)

    def _build_model(self):
        inputs = keras.Input(shape=(self.obs_dim,))
        x = layers.Dense(128, activation="relu")(inputs)
        x = layers.Dense(128, activation="relu")(x)
        outputs = layers.Dense(self.n_actions, activation=None)(x)
        model = keras.Model(inputs, outputs)
        return model

    def act(self, obs, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        qvals = self.q(np.asarray([obs]), training=False).numpy()[0]
        return int(np.argmax(qvals))

    def train_batch(self, batch):
        # batch: list of (obs, act, rew, next_obs, done)
        obs = np.asarray([b[0] for b in batch], dtype=np.float32)
        act = np.asarray([b[1] for b in batch], dtype=np.int32)
        rew = np.asarray([b[2] for b in batch], dtype=np.float32)
        next_obs = np.asarray([b[3] for b in batch], dtype=np.float32)
        done = np.asarray([b[4] for b in batch], dtype=np.float32)

        next_q = self.q_target(next_obs, training=False)
        target = rew + (1.0 - done) * self.gamma * tf.reduce_max(next_q, axis=1)

        with tf.GradientTape() as tape:
            q_vals = self.q(obs, training=True)
            act_one_hot = tf.one_hot(act, self.n_actions)
            q_selected = tf.reduce_sum(q_vals * act_one_hot, axis=1)
            loss = tf.reduce_mean(keras.losses.Huber()(target, q_selected))
        grads = tape.gradient(loss, self.q.trainable_variables)
        self.opt.apply_gradients(zip(grads, self.q.trainable_variables))
        return float(loss.numpy())

    def soft_update(self):
        # Polyak averaging
        new_weights = []
        target_vars = self.q_target.get_weights()
        for var, targ in zip(self.q.get_weights(), target_vars):
            new_weights.append(self.tau * var + (1.0 - self.tau) * targ)
        self.q_target.set_weights(new_weights)


def _ensure_opt_slots(agent: DQNAgent):
    # Ensure optimizer slot variables are built so set_weights works
    try:
        weights = agent.opt.get_weights()
        if weights:  # already built
            return
    except Exception:
        pass
    zero_grads = [tf.zeros_like(v) for v in agent.q.trainable_variables]
    agent.opt.apply_gradients(zip(zero_grads, agent.q.trainable_variables))


def _save_optimizer(opt: keras.optimizers.Optimizer, path_npz: Path):
    try:
        weights = opt.get_weights()
        if not weights:
            return
        np.savez_compressed(path_npz, **{f"arr{i}": w for i, w in enumerate(weights)})
    except Exception as e:
        print(f"[checkpoint] warning: could not save optimizer: {e}")


def _load_optimizer(opt: keras.optimizers.Optimizer, path_npz: Path) -> bool:
    try:
        if not path_npz.exists():
            return False
        data = np.load(path_npz, allow_pickle=True)
        weights = [data[k] for k in sorted(data.files, key=lambda s: int(s.replace('arr', '')))]
        opt.set_weights(weights)
        return True
    except Exception as e:
        print(f"[checkpoint] warning: could not load optimizer: {e}")
        return False


def action_to_flags(action):
    # 0: idle, 1: left, 2: right, 3: jump, 4: right+jump
    if action == 0:
        return False, False, False
    if action == 1:
        return True, False, False
    if action == 2:
        return False, True, False
    if action == 3:
        return False, False, True
    if action == 4:
        return False, True, True
    return False, False, False


def run_training(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # Headless mode: disable window creation
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    game = Game()
    game.ai_control = True
    if args.headless and args.render:
        print("[warn] --headless overrides --render; running without drawing.")
        args.render = False
    if args.render:
        # Force an initial draw so the window appears immediately
        game.draw()

    obs_dim = len(game.get_observation())
    n_actions = 5
    agent = DQNAgent(obs_dim, n_actions, lr=args.lr, gamma=args.gamma, tau=args.tau)

    # Hybrid auto-resume priority:
    # 1) Latest snapshot (stateful) from ai/checkpoints/snaps
    # 2) Latest weights-only (--save-path)
    # 3) Best weights-only (dqn_best.keras)
    snaps_dir = (Path(args.save_path).parent / "snaps").resolve()
    latest_snapshot = None
    if snaps_dir.exists():
        candidates = sorted(snaps_dir.glob("ep*_latest.keras"))
        if candidates:
            latest_snapshot = candidates[-1]
    resumed_from_snapshot = False
    if latest_snapshot is not None:
        snap_base = latest_snapshot.with_suffix("").with_suffix("")
        snap_state = snap_base.with_suffix(".json")
        snap_opt = snap_base.with_suffix(".npz")
        try:
            agent.q = keras.models.load_model(latest_snapshot)
            agent.q_target.set_weights(agent.q.get_weights())
            # Load state
            if snap_state.exists():
                with open(snap_state, "r") as f:
                    s = json.load(f)
                # Restore epsilon and step if present
                epsilon = float(s.get('epsilon', epsilon))
                global_step = int(s.get('global_step', global_step))
                print(
                    f"[resume] snapshot {latest_snapshot.name} | ep={s.get('episode','?')} step={s.get('global_step','?')} eps={s.get('epsilon','?')}"
                )
            # Build optimizer slots then restore
            _ensure_opt_slots(agent)
            if _load_optimizer(agent.opt, snap_opt):
                print(f"[resume] optimizer restored from {snap_opt.name}")
            resumed_from_snapshot = True
        except Exception as e:
            print(f"[resume] failed to load snapshot {latest_snapshot}: {e}")

    if not resumed_from_snapshot:
        latest_ckpt = Path(args.save_path).resolve()
        best_ckpt = (Path(args.save_path).parent / "dqn_best.keras").resolve()
        for ckpt in (latest_ckpt, best_ckpt):
            if ckpt.exists():
                try:
                    agent.q = keras.models.load_model(ckpt)
                    agent.q_target.set_weights(agent.q.get_weights())
                    print(f"[resume] weights loaded from {ckpt}")
                    break
                except Exception as e:
                    print(f"[resume] failed to load {ckpt}: {e}")
    else:
        # Hybrid: overlay best weights on top of snapshot state if available
        best_ckpt = (Path(args.save_path).parent / "dqn_best.keras").resolve()
        if best_ckpt.exists():
            try:
                best_model = keras.models.load_model(best_ckpt)
                agent.q.set_weights(best_model.get_weights())
                agent.q_target.set_weights(agent.q.get_weights())
                print(f"[resume] applied best weights from {best_ckpt} over snapshot state")
            except Exception as e:
                print(f"[resume] failed to apply best over snapshot: {e}")

    buffer = deque(maxlen=args.replay_size)
    epsilon = args.eps_start
    eps_decay = (args.eps_start - args.eps_end) / max(1, args.eps_decay_steps)

    global_step = 0
    # Track best-so-far by episode score (native feature)
    best_score = float("-inf")
    best_path = (Path(args.save_path).parent / "dqn_best.keras").resolve()
    def run_episode(ep_idx: int):
        nonlocal epsilon, global_step, best_score
        # Reset episode
        game.reset()
        if args.render:
            game.draw()
        print(f"[episode] {ep_idx:04d} start | eps={epsilon:5.3f}")
        prev_x = game.player.pos.x
        prev_score = game.score
        obs = np.asarray(game.get_observation(), dtype=np.float32)
        ep_reward = 0.0
        ep_steps = 0

        while True:
            # Pump events so window stays responsive
            game.handle_events()
            if not game.running:
                print("Window closed. Exiting training.")
                return

            # Choose action
            action = agent.act(obs, epsilon)
            left, right, jump = action_to_flags(action)
            game.ai_left, game.ai_right, game.ai_jump = left, right, jump

            # Step
            # Time step: sync to FPS when rendering; fixed step otherwise
            if args.render:
                dt = game.clock.tick(FPS) / 1000.0
            else:
                dt = 1.0 / FPS
            game.game_step(dt)

            # Optional rendering
            if args.render:
                game.draw()

            # Rewards (focus on score/fruit collection)
            dx = game.player.pos.x - prev_x
            prev_x = game.player.pos.x
            score_gain = game.score - prev_score
            prev_score = game.score

            reward = args.r_progress * dx + args.r_score * score_gain
            if dx < 0:
                reward += 0.0005 * dx  # tiny penalty for moving left

            done = False
            if game.game_over:
                reward -= 1.0
                done = True

            next_obs = np.asarray(game.get_observation(), dtype=np.float32)
            buffer.append((obs, action, reward, next_obs, float(done)))
            obs = next_obs
            ep_reward += reward
            ep_steps += 1
            global_step += 1

            # Train
            if len(buffer) >= args.batch_size and global_step > args.learn_starts:
                batch = random.sample(buffer, args.batch_size)
                loss = agent.train_batch(batch)
                agent.soft_update()
            else:
                loss = None

            # Epsilon schedule
            if epsilon > args.eps_end:
                epsilon = max(args.eps_end, epsilon - eps_decay)

            # Periodic logs
            if args.log_every > 0 and (ep_steps % args.log_every == 0):
                print(
                    f"[step] ep={ep_idx:04d} step={ep_steps:5d} x={game.player.pos.x:8.1f} "
                    f"y={game.player.pos.y:7.1f} score={game.score:5d} done={done}"
                )

            if done or ep_steps >= args.max_steps:
                reason = "death" if game.game_over else "timeout"
                print(
                    f"[episode] {ep_idx:04d} end | reason={reason} | steps={ep_steps:4d} "
                    f"score={game.score:5d} | fruits={game.fruits_collected:3d} | return={ep_reward:8.3f} | eps={epsilon:5.3f}"
                )
                # Save best-by-score checkpoint automatically
                if game.score > best_score:
                    best_score = game.score
                    best_path.parent.mkdir(parents=True, exist_ok=True)
                    agent.q.save(best_path)
                    try:
                        bsize = best_path.stat().st_size
                    except Exception:
                        bsize = None
                    msg = f"[checkpoint] new best score={best_score} saved to {best_path}"
                    if bsize is not None:
                        msg += f" ({bsize/1024:.1f} KB)"
                    print(msg)

                # Periodic stateful snapshot every 50 episodes; keep last 6
                if ep_idx % 50 == 0:
                    snaps_dir.mkdir(parents=True, exist_ok=True)
                    snap_base = snaps_dir / f"ep{ep_idx:04d}_latest"
                    snap_model = snap_base.with_suffix(".keras")
                    snap_state = snap_base.with_suffix(".json")
                    snap_opt = snap_base.with_suffix(".npz")
                    agent.q.save(snap_model)
                    state = {
                        "episode": ep_idx,
                        "global_step": int(global_step),
                        "epsilon": float(epsilon),
                        "time": datetime.utcnow().isoformat() + "Z",
                        "r_score": float(args.r_score),
                        "r_progress": float(args.r_progress),
                    }
                    with open(snap_state, "w") as f:
                        json.dump(state, f)
                    _ensure_opt_slots(agent)
                    _save_optimizer(agent.opt, snap_opt)
                    print(f"[checkpoint] snapshot saved -> {snap_model}")

                    snaps = sorted(snaps_dir.glob("ep*_latest.keras"))
                    if len(snaps) > 6:
                        to_remove = snaps[: len(snaps) - 6]
                        for m in to_remove:
                            base = m.with_suffix("").with_suffix("")
                            for ext in (".keras", ".json", ".npz"):
                                p = base.with_suffix(ext)
                                try:
                                    if p.exists():
                                        p.unlink()
                                except Exception:
                                    pass
                # Save rolling latest model periodically as well (every 10 episodes)
                if ep_idx % 10 == 0:
                    save_path = Path(args.save_path)
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    agent.q.save(save_path)
                    try:
                        size_kb = save_path.stat().st_size / 1024
                    except Exception:
                        size_kb = None
                    msg = f"[checkpoint] latest saved to {save_path}"
                    if size_kb is not None:
                        msg += f" ({size_kb:.1f} KB)"
                    print(msg)
                return

    # Episode driver: finite or infinite
    try:
        if args.episodes and args.episodes > 0:
            for ep in range(1, args.episodes + 1):
                run_episode(ep)
        else:
            ep = 0
            print("[run] infinite training mode (Ctrl+C to stop)")
            while True:
                ep += 1
                run_episode(ep)
    except KeyboardInterrupt:
        print("\n[run] interrupted by user; saving latest checkpoint...")
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        agent.q.save(save_path)
        try:
            size_kb = save_path.stat().st_size / 1024
        except Exception:
            size_kb = None
        msg = f"[checkpoint] latest saved to {save_path}"
        if size_kb is not None:
            msg += f" ({size_kb:.1f} KB)"
        print(msg)
        # Also report best checkpoint status
        if best_path.exists():
            try:
                bsize = best_path.stat().st_size / 1024
            except Exception:
                bsize = None
            info = f"[checkpoint] best score={best_score} at {best_path}"
            if bsize is not None:
                info += f" ({bsize:.1f} KB)"
            print(info)
        return

    # Save checkpoint
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    agent.q.save(save_path)

    # Print checkpoint info and weights stats
    try:
        size = save_path.stat().st_size
    except Exception:
        size = None
    print("[checkpoint] saved", save_path)
    if size is not None:
        print(f"[checkpoint] size={(size/1024):.1f} KB")

    # Report best checkpoint summary
    if best_score > float("-inf") and best_path.exists():
        try:
            bsize = best_path.stat().st_size
        except Exception:
            bsize = None
        print(f"[checkpoint] best score={best_score} at {best_path}")
        if bsize is not None:
            print(f"[checkpoint] best size={(bsize/1024):.1f} KB")

    # Summarize weights
    print("[weights] summary")
    for var in agent.q.trainable_variables:
        arr = var.numpy().ravel()
        if arr.size == 0:
            continue
        print(
            f"- {var.name:30s} shape={tuple(var.shape)} min={arr.min(): .5f} max={arr.max(): .5f} "
            f"mean={arr.mean(): .5f} std={arr.std(): .5f} sample={arr[:5].tolist()}"
        )

    # Print a few Q-values for reference
    zero_obs = np.zeros((1, obs_dim), dtype=np.float32)
    q_zero = agent.q(zero_obs, training=False).numpy()[0]
    print(f"[weights] Q(zero_obs)={q_zero.tolist()}")

    print("Training finished.")


def main():
    parser = argparse.ArgumentParser(description="Train a DQN to play Capybara Fruit Run (TensorFlow)")
    parser.add_argument("--episodes", type=int, default=0, help="Number of episodes (0 = infinite)")
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--replay-size", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learn-starts", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-every", type=int, default=1)
    parser.add_argument("--headless", action="store_true", help="Run without opening a window")
    parser.add_argument("--log-every", type=int, default=250, help="Log step status every N steps (0=off)")
    parser.add_argument("--save-path", type=str, default=str(ROOT / "ai" / "checkpoints" / "dqn_latest.keras"))
    parser.add_argument("--r-score", type=float, default=1.0, help="Reward weight for score gain (fruits)")
    parser.add_argument("--r-progress", type=float, default=0.001, help="Reward weight per pixel moved right")
    args = parser.parse_args()

    run_training(args)


if __name__ == "__main__":
    main()
