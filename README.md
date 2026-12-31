# Racing RL Lab

A complete 2D racing simulator and continuous-control reinforcement learning project. A PPO agent learns to steer and control speed using nine distance rays, vehicle state, and track preview. The project includes a Pygame viewer, a manual driving mode, a reference controller, training checkpoints, evaluation metrics, and tests.

## Quick start

Use Python 3.11. In PowerShell, from the project folder

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Watch a locally saved policy, if the checkpoint is present

```powershell
python main.py evaluate --checkpoint runs/progress.best.pt --episodes 3 --render
```

Use your own checkpoint path if this file is unavailable. Train a new model using the commands below.

Try the reference driver or drive manually

```powershell
python main.py demo --track club --render
python main.py drive --track technical
```

Use W/S or the up/down arrows for acceleration and braking, A/D or left/right for steering, and Escape to close the window. Cyan lines show the sensor rays and red marks nearby boundaries.

## Train

```powershell
python main.py train --steps 100000 --checkpoint checkpoints/my_racer.pt
```

Training runs headless by default. PPO uses four sequential simulation instances by default. The requested step count rounds up to a complete rollout. Checkpoints contain model weights, optimizer state, environment configuration, and the step count. The latest checkpoint and the best evaluation-return checkpoint are saved separately. Existing checkpoints are protected unless you pass `--resume` or `--overwrite`.

To watch every training episode, use one environment and enable rendering

```powershell
python main.py train --steps 20000 --envs 1 --rollout 128 --fixed-start --render --checkpoint runs/my_live_racer.pt
```

The viewer shows the training episode, total steps, return, steering, throttle, speed, nearby walls, and lap/crash/stall counts. A crash, stall, timeout, or completed lap stays visible briefly before the next episode. A blue trail shows recent movement. The initial policy is exploratory and can still stall or crash. `--fixed-start` starts every episode at the start line. Omit it for randomized starts. With multiple environments, only the first is displayed. Rendering slows training. Escape or closing the window stops training and saves the current model.

Use `--render-fps 20` for faster playback or `--terminal-pause 2` for a longer outcome display. `--render-every 2` skips alternate visual frames while retaining all training steps. Evaluation pauses the training scene briefly and displays an evaluation banner.

```powershell
python main.py train --steps 50000 --checkpoint checkpoints/my_racer.pt --resume
python main.py evaluate --checkpoint checkpoints/my_racer.best.pt --episodes 10 --seed 2026 --output runs/holdout.json
python main.py report --input checkpoints/my_racer.metrics.jsonl --output runs/training_report.html
```

For mixed-track training and weight initialization from an existing policy

```powershell
python main.py train --steps 100000 --envs 6 --tracks club oval technical --checkpoint checkpoints/my_multi.pt
```

When resuming a mixed-track run, pass the same `--tracks` list. `--init-from` starts a fresh optimizer and step count. `--resume` restores both. Periodic evaluations write JSONL metrics next to the checkpoint. Best checkpoints are selected by mean evaluation return across the training tracks.

Resume adds the requested number of steps and requires the same track and episode limit. Evaluation uses deterministic actions. To test another track, add `--track oval` or `--track technical`. For a quick training smoke test, use a new checkpoint path

```powershell
python main.py train --steps 512 --envs 2 --rollout 64 --epochs 2 --eval-episodes 1 --checkpoint runs/quick.pt
```

Run `python main.py train --help` for PPO settings. CPU is the default. Use `--device cuda` only with a CUDA-enabled PyTorch installation and compatible hardware.

## How the simulator works

- **Track geometry** uses closed Catmull–Rom curves sampled into a centerline. Offset boundaries define a 12 m wide road. Club, oval, and technical layouts are available.
- **Sensors** cast nine straight rays from the front of the car at angles from −90° to +90°. Each ray returns the distance to the closest road boundary, capped at 35 m.
- **Observation** has 20 values. Nine normalized ray distances, speed, steering, signed lateral offset, sine/cosine of heading error, and sine/cosine of the upcoming track directions at 10, 25, and 45 m.
- **Actions** are two continuous values in [−1, 1]. Steering sets a target wheel angle with a rate limit. Positive throttle accelerates and negative throttle brakes. Speed cannot go below zero.
- **Physics** use a simplified kinematic bicycle model with drag, a speed limit, and three substeps per 0.1 s action. Collision uses a conservative circular footprint against centerline distance.
- **Reward** is signed centerline progress divided by 5, minus a small time and steering-change cost. Crashes cost 5 and completing a lap adds 5. By default, less than 2 m of forward progress over 50 steps ends the episode with a penalty of 2. A lap ends the episode. Time limits are truncated separately from terminal events.
- **Learning** uses a squashed Gaussian actor, a value network, generalized advantage estimation, clipped PPO updates, and gradient clipping. Time-limit truncations bootstrap the value estimate.
- **Evaluation** reports lap completion, crashes, stalls, return, distance, speed, and lap time. Each run uses seeded random starting positions and small heading offsets. The pure-pursuit controller provides a geometry and performance reference.

This is a simplified simulator. It has no tire-slip, aerodynamic, or realistic vehicle dynamics model. Track preview and centerline rewards use simulator geometry, so results describe this simulated task.

## Tests

```powershell
python -m unittest discover -v
```

Tests cover track projection, ray distances, lap wrapping, seeded resets, collision and timeout handling, reference laps, PPO advantage calculation, and checkpoint round trips.

## Optional Gymnasium adapter

```powershell
python -m pip install -r requirements-gym.txt
```

`racing_rl.gym_adapter.GymRacingEnv` exposes Gymnasium spaces and reset/step signatures for external RL tools. The built-in trainer does not require Gymnasium.

## Files

```
main.py                    Command-line entry point
racing_rl/track.py         Track generation and ray intersections
racing_rl/env.py           Physics, observations, rewards, reference controller
racing_rl/render.py        Pygame visualization
racing_rl/ppo.py           PPO training and checkpoint handling
racing_rl/cli.py           Training, evaluation, and manual driving commands
racing_rl/report.py        HTML charts from training metrics
tests/                     Current project tests
checkpoints/               Local model checkpoints and metrics
runs/                      Local evaluation outputs and reports
```

Checkpoints and generated run outputs are ignored by Git. Copy any models you want to distribute separately.
