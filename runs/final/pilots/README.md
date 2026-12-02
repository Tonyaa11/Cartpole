# Pilot runs (development logs)

Short runs used to choose the learning algorithm and the game parameters. They were produced by
earlier development versions of `src/train.py` / `src/agents` and are kept as evidence of the
negative results reported in the System Design document (Section "Learning algorithm").

| Log | Setting | Outcome |
|---|---|---|
| `pilot1.log` | 3 self-play generations with Double DQN (W3 algorithm), push peak 1.2 N, 150k steps/phase | team falls in 98-100 % of the episodes in every team phase |
| `bt3.log` | DQN balancer from scratch, no pushes, 8 updates / vector step | still ~100 steps per episode after 90k steps |
| `bt4.log` | DQN balancer from the W3 DQN vs random pushes (0.8 N) | ~100 steps per episode after 90k steps |
| `pp1.log` | PPO balancer from scratch, no pushes | solves CartPole (497.6 steps, 2 % falls) by 140k steps |
| `pp3.log` | PPO balancer from scratch vs the three heuristic pushers (0.8 N) | fall rate 0.51, 357 steps by 96k steps |
| `pp4.log` | PPO balancer initialised from the W3 DQN (logits Q/T) vs the same pushers | fall rate 0.98 after 153k steps (negative transfer) |
