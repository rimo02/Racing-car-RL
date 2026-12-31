"""Clipped PPO with a tanh-squashed Gaussian policy and GAE."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal
from .env import OBS_SIZE, ACTION_SIZE, RacingEnv, EnvConfig


class ViewerClosed(Exception):
    pass


def mlp(inputs, outputs, final_gain):
    layers = nn.Sequential(nn.Linear(inputs, 128), 
                           nn.Tanh(),
                           nn.Linear(128, 128), 
                           nn.Tanh(), 
                           nn.Linear(128, outputs))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=final_gain)
    return layers


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(OBS_SIZE, ACTION_SIZE, 0.01)
        # Start with a mild throttle preference so new agents explore the track.
        with torch.no_grad():
            self.actor[-1].bias[1] = 0.6
        self.critic = mlp(OBS_SIZE, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((ACTION_SIZE,), -0.5))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-4, 1).exp())

    @staticmethod
    def log_probability(dist, latent):
        # Change of variables for action = tanh(latent), stable near +/-1.
        correction = 2*(math.log(2) - latent - F.softplus(-2*latent))
        return (dist.log_prob(latent) - correction).sum(-1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        dist = self.distribution(obs)
        latent = dist.mean if deterministic else dist.sample()
        return (latent.tanh(), latent, self.log_probability(dist, latent), self.value(obs))

    def evaluate(self, obs, latent):
        dist = self.distribution(obs)
        # Base Gaussian entropy is used as an exploration regularizer.
        return self.log_probability(dist, latent), dist.entropy().sum(-1), self.value(obs)


def tensor(array, device):
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def gae(rewards, values, next_values, terminated, done, gamma, lam):
    """Bootstrap time limits, while stopping traces across all episode resets."""
    advantages = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma*next_values[t]*(1-terminated[t]) - values[t]
        last = delta + gamma*lam*(1-done[t])*last
        advantages[t] = last
    return advantages, advantages + values


def save_checkpoint(path, model, optimizer, config, steps, best_return, train_tracks=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "env_config": asdict(config), "steps": steps, "best_return": best_return,
                "train_tracks": train_tracks or [config.track]}, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    # Earlier checkpoints predate stall detection.
    data["env_config"].setdefault("stall_steps", 0)
    model = ActorCritic().to(device)
    model.load_state_dict(data["model"])
    model.eval()
    return model, data


def train(args, evaluate):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    config = EnvConfig(
        track=args.track, max_steps=args.max_steps, stall_steps=args.stall_steps,
        random_start=not args.fixed_start)
    tracks = args.tracks or [args.track]
    path = Path(args.checkpoint)
    best_path = path.with_name(path.stem + ".best" + path.suffix)
    if not args.resume and not args.overwrite and (path.exists() or best_path.exists()):
        raise FileExistsError(
            "Checkpoint exists. Choose a new path or use --resume / --overwrite.")
    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    steps = 0
    best_return = -float("inf")
    if args.resume:
        saved_model, data = load_checkpoint(path, device)
        if data["env_config"] != asdict(config):
            raise ValueError(
                "Resume requires the same environment configuration")
        if data.get("train_tracks", [config.track]) != tracks:
            raise ValueError("Resume requires the same training tracks")
        model.load_state_dict(saved_model.state_dict())
        optimizer.load_state_dict(data["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        steps, best_return = data["steps"], data["best_return"]
    elif args.init_from:
        saved_model, _ = load_checkpoint(args.init_from, device)
        model.load_state_dict(saved_model.state_dict())
    model.train()
    render = getattr(args, "render", False)
    envs = [
        RacingEnv(replace(config, track=tracks[i % len(tracks)]),
                  render_mode="human" if render and i == 0 else None)
        for i in range(args.envs)
    ]
    if render:
        envs[0].render_fps = args.render_fps
    obs = np.stack([
        env.reset(seed=args.seed+i)[0]
        for i, env in enumerate(envs)
    ])
    target = steps + args.steps
    rollout = args.rollout
    n = len(envs)
    updates = 0
    episodes = np.ones(args.envs, dtype=np.int64)
    episode_returns = np.zeros(args.envs, dtype=np.float64)
    totals = {"lap": 0, "crash": 0, "stall": 0, "timeout": 0}
    last_heartbeat = 0.0

    def heartbeat():
        nonlocal last_heartbeat
        if not render or time.monotonic() - last_heartbeat < 0.2:
            return
        envs[0].display_info = {"context": f"Training evaluation  |  {steps:,} steps  |  Updates {updates}",
                                "status": "Evaluating checkpoint"}
        if not envs[0].render():
            raise ViewerClosed()
        last_heartbeat = time.monotonic()
    next_eval = steps + args.eval_every if args.eval_every else float("inf")
    try:
        while steps < target:
            shape = (rollout, n)
            states = np.empty((*shape, OBS_SIZE), np.float32)
            latents = np.empty((*shape, ACTION_SIZE), np.float32)
            logp = np.empty(shape, np.float32)
            values = np.empty(shape, np.float32)
            next_values = np.empty(shape, np.float32)
            rewards = np.empty(shape, np.float32)
            terminated = np.empty(shape, np.float32)
            done = np.empty(shape, np.float32)
            for t in range(rollout):
                states[t] = obs
                action, latent, lp, value = model.act(tensor(obs, device))
                actions = action.cpu().numpy()
                latents[t] = latent.cpu().numpy()
                logp[t], values[t] = lp.cpu().numpy(), value.cpu().numpy()
                next_obs = []
                for i, env in enumerate(envs):
                    state, reward, term, trunc, info = env.step(actions[i])
                    episode_returns[i] += reward
                    if term or trunc:
                        kind = ("crash" if info["crashed"] else "stall" if info["stalled"] else
                                "lap" if info["completed"] else "timeout")
                        totals[kind] += 1
                    if i == 0 and render:
                        from .cli import outcome
                        from .render import show_terminal
                        env.display_info = {
                            "context": (f"Training  |  Env 1/{n}  |  Episode {episodes[i]}  |  "
                                        f"Steps {steps+t*n+n:,}  |  Return {episode_returns[i]:+.1f}  |  "
                                        f"Laps {totals['lap']}  Crashes {totals['crash']}  Stalls {totals['stall']}"),
                            "status": outcome(info, trunc) if term or trunc else ""}
                        if term or trunc:
                            if not env.render() or not show_terminal(env, args.terminal_pause):
                                raise ViewerClosed()
                        elif (t+1) % args.render_every == 0 and not env.render():
                            raise ViewerClosed()
                    rewards[t, i], terminated[t, i], done[t,
                                                          i] = reward, term, term or trunc
                    next_obs.append(state)
                with torch.no_grad():
                    next_values[t] = model.value(
                        tensor(np.stack(next_obs), device)).cpu().numpy()
                for i, env in enumerate(envs):
                    if done[t, i]:
                        next_obs[i] = env.reset()[0]
                        episodes[i] += 1
                        episode_returns[i] = 0.0
                obs = np.stack(next_obs)
            advantages, returns = gae(
                rewards, values, next_values, terminated, done, args.gamma, args.lam)

            def flat(x): return tensor(x.reshape((-1,) + x.shape[2:]), device)
            s, z, old_lp, adv, ret = map(
                flat, (states, latents, logp, advantages, returns))
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            size = rollout*n
            losses = []
            for _ in range(args.epochs):
                for indices in np.array_split(rng.permutation(size), math.ceil(size/args.minibatch)):
                    idx = torch.as_tensor(indices, device=device)
                    lp, entropy, value = model.evaluate(s[idx], z[idx])
                    ratio = (lp - old_lp[idx]).exp()
                    unclipped = ratio*adv[idx]
                    clipped = ratio.clamp(1-args.clip, 1+args.clip)*adv[idx]
                    policy_loss = -torch.minimum(unclipped, clipped).mean()
                    value_loss = (value-ret[idx]).square().mean()
                    loss = policy_loss + args.value_coef * \
                        value_loss - args.entropy_coef*entropy.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
            steps += size
            updates += 1
            if updates == 1 or updates % 10 == 0 or steps >= target:
                print(f"steps={steps} update={updates} loss={np.mean(losses):.3f} "
                      f"reward/step={rewards.mean():.3f}", flush=True)
            if steps >= next_eval or steps >= target:
                model.eval()
                results = {track: evaluate(replace(config, track=track), model=model,
                                           episodes=args.eval_episodes, seed=args.seed+10000,
                                           device=device, heartbeat=heartbeat)["summary"] for track in tracks}
                score = float(np.mean([r["mean_return"]
                              for r in results.values()]))
                summary = {key: float(np.mean([r[key] for r in results.values() if r[key] is not None]))
                           if any(r[key] is not None for r in results.values()) else None
                           for key in ("mean_return", "completion_rate", "crash_rate", "stall_rate", "mean_lap_s")}
                print(f"evaluation: {results}", flush=True)
                log_path = path.with_suffix(".metrics.jsonl")
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"steps": steps, "seed": args.seed,
                                          **summary, "tracks": results}) + "\n")
                if score > best_return:
                    best_return = score
                    save_checkpoint(best_path, model, optimizer,
                                    config, steps, best_return, tracks)
                model.train()
                next_eval = steps + \
                    args.eval_every if args.eval_every else float("inf")
                save_checkpoint(path, model, optimizer, config,
                                steps, best_return, tracks)
    except (KeyboardInterrupt, ViewerClosed):
        print("Training stopped. Saving current model weights.", flush=True)
    finally:
        for env in envs:
            env.close()
    save_checkpoint(path, model, optimizer, config, steps, best_return, tracks)
    print(f"Saved {path}" +
          (f" and best model {best_path}" if best_path.exists() else ""), flush=True)
