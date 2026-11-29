"""RL self-driving on highway-env: random baseline vs a DQN agent (CPU only)."""
import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless (WSL has no display)

import gymnasium as gym
import highway_env  # noqa: F401  (registers the environments)
import numpy as np

ENV_ID = "highway-fast-v0"
MODEL_PATH = "dqn_highway"


def make_env(render=False):
    return gym.make(ENV_ID, render_mode="rgb_array" if render else None)


def run_episode(env, policy, seed, frames=None):
    obs, _ = env.reset(seed=seed)
    done, total, steps, crashed = False, 0.0, 0, False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        total += r; steps += 1; done = term or trunc
        crashed = crashed or bool(info.get("crashed", False))
        if frames is not None:
            frames.append(env.render())
    return total, steps, crashed


def evaluate(policy, episodes=50, seed0=1000):
    env = make_env()
    res = [run_episode(env, policy, seed0 + i) for i in range(episodes)]
    env.close()
    rewards, steps, crashes = zip(*res)
    return dict(reward=float(np.mean(rewards)), length=float(np.mean(steps)),
                crash_rate=float(np.mean(crashes)))


def load_policy():
    from stable_baselines3 import DQN
    model = DQN.load(MODEL_PATH)
    return lambda obs: int(model.predict(obs, deterministic=True)[0])


def cmd_baseline(a):
    env = make_env()
    rnd = lambda obs: env.action_space.sample()
    env.reset(seed=0)
    r = evaluate(rnd, a.episodes)
    print(f"random   reward={r['reward']:.1f}  length={r['length']:.1f}  crash_rate={r['crash_rate']:.0%}")


def cmd_train(a):
    from stable_baselines3 import DQN
    env = make_env()
    model = DQN("MlpPolicy", env,
                policy_kwargs=dict(net_arch=[256, 256]),
                learning_rate=5e-4, buffer_size=15000, learning_starts=200,
                batch_size=32, gamma=0.8, train_freq=1, gradient_steps=1,
                target_update_interval=50, exploration_fraction=0.7,
                verbose=1, seed=0)
    model.learn(total_timesteps=a.steps)
    model.save(MODEL_PATH)
    print(f"saved {MODEL_PATH}.zip")


def cmd_eval(a):
    env = make_env()
    rnd = lambda obs: env.action_space.sample()
    env.reset(seed=0)
    base = evaluate(rnd, a.episodes)
    trained = evaluate(load_policy(), a.episodes)
    print(f"{'policy':<10}{'reward':>10}{'length':>10}{'crash rate':>12}")
    for name, r in (("random", base), ("DQN", trained)):
        print(f"{name:<10}{r['reward']:>10.1f}{r['length']:>10.1f}{r['crash_rate']:>12.0%}")


def cmd_video(a):
    import cv2
    env = make_env(render=True)
    if a.random:
        policy = lambda obs: env.action_space.sample()
    else:
        policy = load_policy()
    frames = []
    for seed in range(a.episodes):
        run_episode(env, policy, 2000 + seed, frames)
    env.close()
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    print(f"saved {a.out} ({len(frames)} frames)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("baseline"); s.add_argument("--episodes", type=int, default=50); s.set_defaults(f=cmd_baseline)
    s = sub.add_parser("train"); s.add_argument("--steps", type=int, default=30000); s.set_defaults(f=cmd_train)
    s = sub.add_parser("eval"); s.add_argument("--episodes", type=int, default=50); s.set_defaults(f=cmd_eval)
    s = sub.add_parser("video"); s.add_argument("--episodes", type=int, default=3)
    s.add_argument("--out", default="drive.mp4"); s.add_argument("--random", action="store_true"); s.set_defaults(f=cmd_video)
    a = p.parse_args(); a.f(a)
