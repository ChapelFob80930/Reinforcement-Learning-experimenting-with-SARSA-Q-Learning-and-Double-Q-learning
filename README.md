# Reinforcement Learning: SARSA, Q-learning and Double Q-learning in different environments

I wrote three tabular temporal-difference control algorithms from scratch (no RL libraries), built my own Gymnasium GridWorld, and compared the algorithms on it and on Gymnasium's Taxi-v4. This repo has the notebooks with their saved outputs, the trained Q-tables, and gifs of what the agents actually do.

## Results at a glance

Greedy policy after training (no exploration, no learning).

| Environment | Agent | Eval. reward | Steps | Goal reached |
|---|---|---|---|---|
| Custom GridWorld (5x5) | Random (10 episodes) | -440.2 | 101.0 | 80% |
| Custom GridWorld (5x5) | SARSA | 93 | 8 | 100% |
| Custom GridWorld (5x5) | Q-learning | 93 | 8 | 100% |
| Custom GridWorld (5x5) | Double Q-learning | 93 | 8 | 100% |
| Taxi-v4 (10 start states) | SARSA | 6.2 | 14.8 | 100% (10/10) |
| Taxi-v4 (10 start states) | Q-learning | 6.2 | 14.8 | 100% (10/10) |
| Taxi-v4 (10 start states) | Double Q-learning | -96.4 | 106.9 | 50% (5/10) |

Mean reward over all 30,000 Taxi training episodes: SARSA -49.0, Q-learning -50.2, Double Q-learning -76.9.

The three algorithms tie on the small GridWorld. Taxi is where they separate: Double Q-learning learned more slowly and, with the same settings and 30,000-episode budget as the other two, solved half of the evaluation starts. It may simply be undertrained: each of its two tables gets about half the updates. Raw rewards aren't comparable across the two environments (the goal pays +100 in GridWorld and +20 in Taxi), so compare success rate and steps.

## The environments

### Custom GridWorld

A 5x5 warehouse grid: start top left, goal bottom right, four walls and one hazard. Four actions. Rewards: -1 per step, -10 for hitting a wall or the edge (the move is undone), -25 for the hazard, +100 for the goal. Details are in `01_custom_gridworld_environment.ipynb`.

![An 8-step greedy route through the GridWorld](assets/gifs/gridworld_greedy_route.gif)

*An 8-step greedy route to the goal (the one SARSA's table follows).*

### Taxi-v4

Gymnasium's benchmark: 500 states, 6 actions, a random taxi, passenger and destination every episode. +20 for a correct drop-off, -1 per step, -10 for an illegal pick-up or drop-off, 200-step limit.

## Watching the agents learn

### SARSA training on the GridWorld

Every sixth frame of the recorded training run, from episode 1 to episode 1000. Early episodes wander, the last one goes straight to the goal.

![SARSA learning the GridWorld](assets/gifs/gridworld_sarsa_training.gif)

### Taxi: greedy policies

SARSA over the 10 evaluation start states (seeds 42 to 51):

![SARSA greedy policy on Taxi-v4](assets/gifs/taxi_sarsa_10_greedy_episodes.gif)

Q-learning over the same 10 start states:

![Q-learning greedy policy on Taxi-v4](assets/gifs/taxi_q_learning_10_greedy_episodes.gif)

A single Q-learning episode (seed 42, 13 steps, reward 8):

![Q-learning, one episode](assets/gifs/taxi_q_learning_seed42.gif)

SARSA on the same seed 42 start (13 steps, reward 8):

![SARSA, one episode](assets/gifs/taxi_sarsa_seed42.gif)

Double Q-learning over the same 10 start states. The 5 episodes that fail (seeds 44, 48, 49, 50, 51) run 200 steps in the evaluation, so here each is cut after its first 20 steps:

![Double Q-learning greedy policy on Taxi-v4](assets/gifs/taxi_double_q_10_greedy_episodes.gif)

Double Q-learning on the same seed 42 start (13 steps, reward 8):

![Double Q-learning succeeding on Taxi-v4](assets/gifs/taxi_double_q_seed42_success.gif)

### Error analysis: where Double Q-learning fails

Double Q-learning failed on 5 of the 10 evaluation starts (seeds 44, 48, 49, 50, 51), each ending at the 200-step limit with a reward of -200. In seed 44 the greedy action in the taxi's state is "move north" while it is already against the top wall. Nothing changes, so it repeats that action until time runs out. First 12 of the 200 steps:

![Double Q-learning stuck against a wall](assets/gifs/taxi_double_q_seed44_stuck.gif)

## Learning curves

GridWorld, 1000 episodes, moving average over 50 episodes. All three converge together.

![GridWorld learning curves](assets/plots/gridworld_learning_curves_smoothed.png)

Taxi, 30,000 episodes, moving average over 50 episodes. Double Q-learning climbs more slowly than the other two.

![Taxi learning curves](assets/plots/taxi_learning_curves_smoothed.png)

## Hyperparameter sweep (Double Q-learning, GridWorld)

One change at a time against the baseline (alpha 0.01, gamma 0.9), 1000 episodes each.

| Run | Parameter | Value | Eval. reward | Steps |
|---|---|---|---|---|
| Baseline | original settings | - | 93 | 8 |
| 1 | alpha | 0.1 | 93 | 8 |
| 2 | alpha | 0.5 | 93 | 8 |
| 3 | alpha | 1 | 93 | 8 |
| 4 | gamma | 0.8 | 93 | 8 |
| 5 | gamma | 0.85 | 93 | 8 |
| 6 | gamma | 0.99 | 93 | 8 |

Every setting ends on the optimal 8-step route. The GridWorld is too easy for this sweep to separate them, which is why I moved to Taxi.

The greedy routes themselves differ between algorithms even though they score the same: SARSA, Q-learning and Double Q-learning each pick a different 8-step path.

## Limitations and what I'd change next

- Double Q-learning may be undertrained on Taxi. All three algorithms used identical settings and episode budgets, but each of its two tables is updated about half as often. More episodes or a higher learning rate for Double Q-learning would test this, ideally over several seeds.
- Next step: replace the tables with a neural network (Deep Q-learning) for environments too big for a table.

## Repo layout

```
01_custom_gridworld_environment.ipynb        the environment, with a random-agent check
02_sarsa_qlearning_double_q_gridworld.ipynb  the three algorithms, hyperparameter sweep, comparison
03_taxi_benchmark.ipynb                      the same algorithms on Taxi-v4
q_tables/                                    trained Q-tables (.npz) for both environments
assets/gifs/, assets/plots/                  the gifs and plots used above
tools/make_taxi_gif.py                       renders greedy Taxi episodes (one seed or a range) from a saved table
```

The notebooks keep the outputs from the original runs. Replaying the greedy policies from the saved Q-tables reproduces the Taxi numbers in the table above. The SARSA and Q-learning Taxi gifs and the GridWorld gifs are the recordings from those runs, shrunk where needed. The Double Q-learning Taxi gifs and the SARSA seed 42 gif were rendered from the saved table with `tools/make_taxi_gif.py`.

## Running it

```
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks from the repo root so the `q_tables/` paths resolve. Loading a saved table:

```python
import numpy as np
q = np.load("q_tables/taxi_q_learning_qtable.npz")["q_table"]
action = int(np.argmax(q[state]))
```

To re-render Taxi episodes: `python tools/make_taxi_gif.py double_q 42 out.gif` for one seed, or `python tools/make_taxi_gif.py double_q 42-51 out.gif 20` for seeds 42 to 51 with each episode cut at 20 steps.
