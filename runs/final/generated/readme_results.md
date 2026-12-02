### Main results (held-out game seeds; learned agents: 3 training seeds)

| Team | vs Random | vs Greedy | vs Minimax | vs learned pushers | Assist |
|---|---|---|---|---|---|
| PD, never assist | 24.5 % | 6.2 % | 12.2 % | 100.0 % | 0.0 % |
| PD + XcoM rule | 76.8 % | 70.9 % | 100.0 % | 100.0 % | 12.8 % |
| Minimax + XcoM rule | 68.6 % | 100.0 % | 100.0 % | 100.0 % | 2.5 % |
| learned balancer + never | 59.1 % | 100.0 % | 76.2 % | 100.0 % | 0.0 % |
| learned balancer + always | 8.7 % | 14.2 % | 28.1 % | 22.7 % | 100.0 % |
| learned team | 0.7 % | 2.8 % | 0.0 % | 30.7 % | 12.9 % |

*Fall rate (lower is better for the team).*

- **Arms race**: a team survives 80.5 % of the games against pushers of its own or older generations and 49.8 % against newer ones.
- **Nash equilibria** of the empirical meta-games (survival): value 50.9 / 94.0 / 81.6 % (seeds 42 / 7 / 99); rule-based agents get 0.0 % of the equilibrium weight.
- **Emergent strategies**: pusher *barrage* (68.6 % of launches in the first 2 s, median gap 0.64 s), specialisation on two GAN shapes (80.3 %), guardian assist peaking 0.22 s after a push (learned XcoM-like rule), balancer that depends on its guardian (83.8 % falls without it vs 8.5 %).

| Variant | Team falls vs rule-based pushers | Team falls vs main pushers | Pusher: falls caused on main teams |
|---|---|---|---|
| Full system | 1.2 % | 30.7 % | 30.7 % |
| No GAN (pulses) | 0.7 % | 43.4 % | 100.0 % |
| No W2/W4 perception | 0.3 % | 9.1 % | 38.5 % |
| Linear policies (no DL) | 0.7 % | 47.9 % | 12.7 % |
| No self-play (gen-0 opponents) | 7.3 % | 93.5 % | 24.4 % |
| No guardian (2 agents) | 2.4 % | 91.5 % | 67.7 % |
| Balancer from W3 DQN | 3.1 % | 24.3 % | 50.3 % |

**Rehab session, 100 held-out W6 test patients × 4 trials (protocol therapist unless stated)**

| Care team | Therapist | Falls / trial | Near-fall time (s) | Assist share | Ankle torque (N m) |
|---|---|---|---|---|---|
| No assist | Protocol | 18.0 % | 0.25 | 0.0 % | 0.0 |
| No assist | learned clinical s42 | 73.8 % | 1.12 | 0.0 % | 0.0 |
| No assist | learned clinical s7 | 74.2 % | 1.05 | 0.0 % | 0.0 |
| No assist | learned stress s42 | 33.0 % | 0.47 | 0.0 % | 0.0 |
| W6 PD always | Protocol | 0.0 % | 0.07 | 90.0 % | 3.4 |
| W6 PD always | learned clinical s42 | 2.0 % | 1.00 | 88.7 % | 8.1 |
| W6 PD always | learned clinical s7 | 2.2 % | 1.05 | 88.6 % | 8.3 |
| W6 PD always | learned stress s42 | 0.8 % | 0.18 | 89.6 % | 4.9 |
| W6 DQN-5 | Protocol | 3.2 % | 0.27 | 0.0 % | 25.6 |
| W6 DQN-5 | learned clinical s42 | 25.5 % | 1.00 | 0.0 % | 23.4 |
| W6 DQN-5 | learned clinical s7 | 26.8 % | 0.97 | 0.0 % | 23.0 |
| W6 DQN-5 | learned stress s42 | 8.0 % | 0.39 | 0.0 % | 25.7 |
| W6 risk-gated | Protocol | 1.8 % | 0.12 | 19.9 % | 1.3 |
| W6 risk-gated | learned clinical s42 | 9.5 % | 1.18 | 26.2 % | 5.3 |
| W6 risk-gated | learned clinical s7 | 11.0 % | 1.15 | 26.3 % | 5.2 |
| W6 risk-gated | learned stress s42 | 4.5 % | 0.25 | 17.9 % | 2.0 |
| learned clinical s42 | Protocol | 1.2 % | 0.08 | 0.1 % | 1.0 |
| learned clinical s42 | learned clinical s42 | 6.2 % | 1.26 | 1.0 % | 4.0 |
| learned clinical s42 | learned clinical s7 | 7.5 % | 1.19 | 0.9 % | 3.9 |
| learned clinical s42 | learned stress s42 | 2.0 % | 0.23 | 0.3 % | 1.8 |
| learned clinical s7 | Protocol | 1.2 % | 0.08 | 0.2 % | 2.8 |
| learned clinical s7 | learned clinical s42 | 4.0 % | 1.09 | 0.8 % | 5.7 |
| learned clinical s7 | learned clinical s7 | 4.5 % | 1.08 | 0.8 % | 5.7 |
| learned clinical s7 | learned stress s42 | 1.5 % | 0.20 | 0.3 % | 3.9 |
| learned stress s42 | Protocol | 1.2 % | 0.14 | 1.5 % | 3.7 |
| learned stress s42 | learned clinical s42 | 12.5 % | 1.34 | 3.7 % | 5.9 |
| learned stress s42 | learned clinical s7 | 13.5 % | 1.29 | 3.6 % | 5.8 |
| learned stress s42 | learned stress s42 | 3.0 % | 0.35 | 2.0 % | 4.5 |
