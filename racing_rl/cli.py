"""Training, evaluation, and visualization commands."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .env import RacingEnv, EnvConfig, pursuit_action
from .track import TRACKS


def evaluate(config, model=None, episodes=5, seed=1000, device="cpu", render=False,
             controller="pursuit", heartbeat=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    env = RacingEnv(config, render_mode="human" if render else None)
    rng = np.random.default_rng(seed)
    records = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed+episode)
            total = 0.0
            while True:
                if model is not None:
                    import torch
                    from .ppo import tensor
                    action = model.act(tensor(obs[None, :], device), deterministic=True)[
                        0][0].cpu().numpy()
                elif controller == "pursuit":
                    action = pursuit_action(env)
                else:
                    action = rng.uniform(-1, 1, size=2)
                obs, reward, term, trunc, info = env.step(action)
                total += reward
                if heartbeat:
                    heartbeat()
                if render:
                    env.display_info = {"context": f"Evaluation  |  Episode {episode+1}/{episodes}  |  Return {total:.2f}"}
                    if term or trunc:
                        from .render import show_terminal
                        env.display_info["status"] = outcome(info, trunc)
                    if not env.render():
                        return summarize(records)
                    if (term or trunc) and not show_terminal(env, 1.5):
                        return summarize(records)
                if term or trunc:
                    records.append({"episode": episode+1, "return": float(total),
                                    "completed": info["completed"], "crashed": info["crashed"],
                                    "stalled": info["stalled"],
                                    "elapsed_s": info["elapsed_s"], "progress_m": info["progress_m"],
                                    "mean_speed_mps": info["distance_m"]/max(info["elapsed_s"], config.dt),
                                    "truncated": bool(trunc)})
                    break
    finally:
        env.close()
    return summarize(records)


def outcome(info, truncated=False):
    if info.get("crashed"):
        return "CRASH  |  Episode ended"
    if info.get("stalled"):
        return "STALL  |  Insufficient forward progress"
    if info.get("completed"):
        return f"LAP COMPLETE  |  {info['elapsed_s']:.1f} s"
    return "TIME LIMIT  |  Episode ended" if truncated else "Episode ended"


def summarize(records):
    if not records:
        return {"summary": {"episodes": 0}, "episodes": []}
    laps = [r["elapsed_s"] for r in records if r["completed"]]
    return {"summary": {"episodes": len(records),
                        "completion_rate": float(np.mean([r["completed"] for r in records])),
                        "crash_rate": float(np.mean([r["crashed"] for r in records])),
                        "stall_rate": float(np.mean([r.get("stalled", False) for r in records])),
                        "mean_return": float(np.mean([r["return"] for r in records])),
                        "mean_progress_m": float(np.mean([r["progress_m"] for r in records])),
                        "mean_speed_mps": float(np.mean([r["mean_speed_mps"] for r in records])),
                        "mean_lap_s": float(np.mean(laps)) if laps else None},
            "episodes": records}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def make_parser():
    parser = argparse.ArgumentParser(
        description="Racing RL track simulator and PPO trainer")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser(
        "train", help="Train a continuous-control PPO policy")
    train.add_argument("--track", choices=TRACKS, default="club")
    train.add_argument("--tracks", nargs="+", choices=TRACKS,
                       help="Train across several tracks")
    train.add_argument("--steps", type=positive_int,
                       default=200000, help="Additional environment steps")
    train.add_argument("--envs", type=positive_int, default=4)
    train.add_argument("--rollout", type=positive_int,
                       default=256, help="Steps per environment per update")
    train.add_argument("--minibatch", type=positive_int, default=128)
    train.add_argument("--epochs", type=positive_int, default=4)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--gamma", type=float, default=0.99)
    train.add_argument("--lam", type=float, default=0.95)
    train.add_argument("--clip", type=float, default=0.2)
    train.add_argument("--value-coef", type=float, default=0.5)
    train.add_argument("--entropy-coef", type=float, default=0.0)
    train.add_argument("--checkpoint", default="checkpoints/ppo_racing.pt")
    train.add_argument("--resume", action="store_true")
    train.add_argument(
        "--init-from", help="Initialize weights from a checkpoint with a fresh optimizer")
    train.add_argument("--overwrite", action="store_true")
    train.add_argument("--eval-every", type=int, default=20000,
                       help="Steps between evaluations, 0 for final only")
    train.add_argument("--eval-episodes", type=positive_int, default=3)
    train.add_argument("--max-steps", type=positive_int, default=1200)
    train.add_argument("--stall-steps", type=int, default=50,
                       help="Progress check interval, 0 disables")
    train.add_argument("--fixed-start", action="store_true",
                       help="Start each episode at the start line")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cpu")
    train.add_argument("--render", action="store_true", help="Show the first training environment live")
    train.add_argument("--render-fps", type=positive_int, default=10)
    train.add_argument("--render-every", type=positive_int, default=1, help="Display every N simulation steps")
    train.add_argument("--terminal-pause", type=float, default=1.5, help="Seconds to show episode outcomes")
    drive = sub.add_parser(
        "drive", help="Drive manually with WASD or arrow keys")
    drive.add_argument("--track", choices=TRACKS, default="club")
    report = sub.add_parser(
        "report", help="Create an HTML chart from a training metrics log")
    report.add_argument("--input", required=True)
    report.add_argument("--output", default="runs/report.html")
    for command, help_text in (("demo", "Run the reference controller or random actions"),
                               ("evaluate", "Evaluate a trained checkpoint")):
        p = sub.add_parser(command, help=help_text)
        p.add_argument("--track", choices=TRACKS, default=None)
        p.add_argument("--episodes", type=positive_int, default=3)
        p.add_argument("--seed", type=int, default=123)
        p.add_argument("--render", action="store_true")
        p.add_argument("--output", help="Optional JSON metrics file")
        if command == "demo":
            p.add_argument("--controller", choices=("pursuit",
                           "random"), default="pursuit")
            p.add_argument("--max-steps", type=positive_int, default=1200)
        else:
            p.add_argument(
                "--checkpoint", default="runs/progress.best.pt")
            p.add_argument("--device", default="cpu")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "drive":
        import pygame
        env = RacingEnv(EnvConfig(track=args.track,
                        random_start=False), render_mode="human")
        env.reset()
        try:
            while env.render():
                keys = pygame.key.get_pressed()
                steer = float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - \
                    float(keys[pygame.K_a] or keys[pygame.K_LEFT])
                throttle = float(keys[pygame.K_w] or keys[pygame.K_UP]) - \
                    float(keys[pygame.K_s] or keys[pygame.K_DOWN])
                _, _, term, trunc, info = env.step([steer, throttle])
                if term or trunc:
                    print(
                        "Lap completed" if info["completed"] else "Episode ended", flush=True)
                    env.reset()
        finally:
            env.close()
        return
    if args.command == "report":
        from .report import make_report
        make_report(args.input, args.output)
        print(f"Report saved to {args.output}")
        return
    if args.command == "train":
        if not (args.lr > 0 and 0 < args.gamma <= 1 and 0 <= args.lam <= 1 and
                0 < args.clip < 1 and args.eval_every >= 0 and args.value_coef >= 0 and args.entropy_coef >= 0 and
                args.stall_steps >= 0 and args.terminal_pause >= 0 and not (args.resume and args.init_from)):
            parser.error("Invalid PPO hyperparameters")
        if args.tracks and (len(set(args.tracks)) != len(args.tracks) or args.envs < len(args.tracks)):
            parser.error(
                "Use distinct tracks and at least one environment per track")
        import torch
        torch.set_num_threads(1)
        from .ppo import train
        train(args, evaluate)
        return
    model = None
    device = "cpu"
    if args.command == "evaluate":
        import torch
        torch.set_num_threads(1)
        from .ppo import load_checkpoint
        if not Path(args.checkpoint).is_file():
            parser.error(
                f"Checkpoint not found: {args.checkpoint}. Train a model first.")
        device = args.device
        model, data = load_checkpoint(args.checkpoint, device)
        config = EnvConfig(**data["env_config"])
        if args.track:
            config.track = args.track
    else:
        config = EnvConfig(track=args.track or "club",
                           max_steps=args.max_steps)
    result = evaluate(config, model=model, episodes=args.episodes, seed=args.seed,
                      device=device, render=args.render, controller=getattr(args, "controller", "pursuit"))
    print(json.dumps(result["summary"], indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
