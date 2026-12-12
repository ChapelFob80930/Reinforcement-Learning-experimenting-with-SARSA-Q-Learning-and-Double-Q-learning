"""Render one greedy Taxi-v4 episode from a saved Q-table to a gif.

usage: python tools/make_taxi_gif.py <algo: sarsa|q_learning|double_q> <seed> <out.gif> [max_steps]
Needs gymnasium[toy-text], pygame, imageio. No training happens here.
"""
import os, sys
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np, gymnasium as gym, imageio

algo, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else None
if algo == "double_q":
    d = np.load("q_tables/taxi_double_q_qtables.npz")
    q = d["q_table_1"] + d["q_table_2"]
else:
    name = "sarsa" if algo == "sarsa" else "q_learning"
    q = np.load(f"q_tables/taxi_{name}_qtable.npz")["q_table"]

env = gym.make("Taxi-v4", is_rainy=False, render_mode="rgb_array")
obs, _ = env.reset(seed=seed)
frames, done, total = [env.render()], False, 0
while not done:
    obs, r, term, trunc, _ = env.step(int(np.argmax(q[obs])))
    total += r
    frames.append(env.render())
    done = term or trunc or (max_steps is not None and len(frames) - 1 >= max_steps)
imageio.mimsave(out, frames, duration=0.33, loop=0)
print(algo, "seed", seed, "steps", len(frames) - 1, "reward", total)
