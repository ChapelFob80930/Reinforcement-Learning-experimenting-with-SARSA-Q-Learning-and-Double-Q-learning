"""Render greedy Taxi-v4 episodes from a saved Q-table to a gif.

usage: python tools/make_taxi_gif.py <algo: sarsa|q_learning|double_q> <seed or first-last, e.g. 42-51> <out.gif> [max_steps]
A seed range plays one episode per seed back to back. max_steps cuts each episode after that many steps.
Needs gymnasium[toy-text], pygame, imageio. No training happens here.
"""
import os, sys
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np, gymnasium as gym, imageio

algo, out = sys.argv[1], sys.argv[3]
lo, _, hi = sys.argv[2].partition("-")
seeds = range(int(lo), int(hi or lo) + 1)
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else None
if algo == "double_q":
    d = np.load("q_tables/taxi_double_q_qtables.npz")
    q = d["q_table_1"] + d["q_table_2"]
else:
    name = "sarsa" if algo == "sarsa" else "q_learning"
    q = np.load(f"q_tables/taxi_{name}_qtable.npz")["q_table"]

env = gym.make("Taxi-v4", is_rainy=False, render_mode="rgb_array")
frames, total_steps, rewards = [], 0, []
for seed in seeds:
    obs, _ = env.reset(seed=seed)
    frames.append(env.render())
    done, total, steps = False, 0, 0
    while not done:
        obs, r, term, trunc, _ = env.step(int(np.argmax(q[obs])))
        total += r
        steps += 1
        frames.append(env.render())
        done = term or trunc or (max_steps is not None and steps >= max_steps)
    rewards.append(total)
    print(algo, "seed", seed, "steps", steps, "reward", total)
imageio.mimsave(out, frames, duration=0.33, loop=0)
