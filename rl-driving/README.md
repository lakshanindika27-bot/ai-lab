# RL Highway Driving (highway-env + DQN)

A DQN agent learns to drive on a simulated multi-lane highway (`highway-fast-v0`), trained on CPU
with stable-baselines3. Compared against a random-action baseline.

- Observation: kinematics of nearby vehicles, 5x5 matrix
- Actions: 5 discrete (lane left/right, faster/slower, idle)
- Reward: speed, staying on the road, avoiding collisions
- Agent: DQN, MlpPolicy [256, 256], 30k steps, seed 0

## Results (50 evaluation episodes, same seeds for both policies)

| Policy | Mean reward | Mean episode length | Crash rate |
|---|---|---|---|
| Random | 10.5 | 13.8 | 96% |
| DQN | 18.8 | 20.9 | 70% |

## Run
```bash
pip install highway-env gymnasium pygame opencv-python-headless stable-baselines3 torch
python rl_drive.py baseline
python rl_drive.py train --steps 30000
python rl_drive.py eval
python rl_drive.py video --out trained.mp4
```

## Limitations
- Single training run with one seed; RL results vary a lot between seeds.
- Trained and evaluated on the same environment configuration (no generalisation test).
- Simulation only, simplified physics. Not a real driving system.

## Takeaway
After 30k training steps (about 58 minutes on CPU) the DQN agent roughly doubles the reward and cuts the crash rate
from 96% to 70% versus random actions. It learned to avoid some collisions but still crashes in most episodes,
so it is not a competent driver yet; more training steps or a different algorithm would be the next experiment.

## Demo
[Watch the 3-minute demo video](PASTE_YOUTUBE_LINK_HERE)
