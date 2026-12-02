"""Final project - agents of the Push-and-Balance game.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

* ``dqn``        - Double DQN with replay and target network; supports SMDP transitions
                   (options of several steps, discount gamma^k), used by every learner.
* ``roles``      - the three learning roles (balancer, guardian, pusher): observation builders,
                   networks and transfer from earlier workshops.
* ``heuristics`` - Workshop 1-style rule-based agents (PD, greedy, minimax look-ahead,
                   threshold and W1/W2 risk-model guardians) used as baselines.
"""
