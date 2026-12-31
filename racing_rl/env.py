"""Continuous-control racing simulation. Coordinates and speeds use metres and seconds."""
from dataclasses import dataclass
from collections import deque
import numpy as np
from .track import Track, wrap_angle

RAY_ANGLES = np.deg2rad(np.linspace(-90, 90, 9))
LOOKAHEAD = (10.0, 25.0, 45.0)
OBS_SIZE = 20
ACTION_SIZE = 2


@dataclass
class EnvConfig:
    track: str = "club"
    dt: float = 0.1
    substeps: int = 3
    max_steps: int = 1200
    max_speed: float = 22.0
    wheelbase: float = 2.6
    max_steer: float = 0.50
    steer_rate: float = 1.2
    car_radius: float = 1.1
    ray_range: float = 35.0
    random_start: bool = True
    stall_steps: int = 50

    def __post_init__(self):
        if (self.dt <= 0 or self.substeps < 1 or self.max_steps < 1 or
            self.max_speed <= 0 or self.wheelbase <= 0 or self.max_steer <= 0 or
                self.steer_rate <= 0 or self.car_radius <= 0 or self.ray_range <= 0 or self.stall_steps < 0):
            raise ValueError("Invalid environment configuration")


class RacingEnv:
    """Native API returns (obs, info) on reset and Gymnasium-style step results."""

    def __init__(self, config=None, render_mode=None):
        self.config = config or EnvConfig()
        self.track = Track(self.config.track)
        if self.config.car_radius >= self.track.half_width:
            raise ValueError(
                "Car radius must be smaller than track half-width")
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")
        self.render_mode = render_mode
        self.renderer = None
        self.render_fps = 10
        self.display_info = {}
        self.rng = np.random.default_rng()
        self.finished = True

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        if "start_s" in options:
            s = float(options["start_s"]) % self.track.length
        elif self.config.random_start:
            s = float(self.rng.uniform(0, self.track.length))
        else:
            s = 0.0
        point, heading = self.track.at(s)
        lateral = float(options.get(
            "lateral", self.rng.uniform(-1, 1) if self.config.random_start else 0))
        heading_offset = float(options.get(
            "heading_offset", self.rng.uniform(-0.08, 0.08) if self.config.random_start else 0))
        self.position = point + lateral * \
            np.array([-np.sin(heading), np.cos(heading)])
        self.heading = float(wrap_angle(heading + heading_offset))
        self.speed = 0.0
        self.steering = 0.0
        self.steps = 0
        self.progress = 0.0
        self.distance = 0.0
        self.stall_anchor = 0.0
        self.stall_count = 0
        self.projection = self.track.project(self.position)
        self.finished = False
        self.trail = deque([self.position.copy()], maxlen=180)
        self.last_action = np.zeros(2)
        self.last_reward = 0.0
        return self._observation(), self._info()

    def _observation(self):
        c = self.config
        self.sensor_origin = self.position + c.car_radius * \
            np.array([np.cos(self.heading), np.sin(self.heading)])
        self.rays = self.track.raycast(
            self.sensor_origin, self.heading + RAY_ANGLES, c.ray_range)
        error = float(wrap_angle(self.projection.heading - self.heading))
        preview = []
        for ahead in LOOKAHEAD:
            _, direction = self.track.at(self.projection.s + ahead)
            angle = float(wrap_angle(direction - self.heading))
            preview.extend((np.sin(angle), np.cos(angle)))
        obs = np.r_[self.rays / c.ray_range, self.speed / c.max_speed,
                    self.steering / c.max_steer,
                    np.clip(self.projection.lateral /
                            self.track.half_width, -1, 1),
                    np.sin(error), np.cos(error), preview]
        return obs.astype(np.float32)

    def _info(self):
        return {"progress_m": float(self.progress), "distance_m": float(self.distance),
                "speed_mps": float(self.speed), "lateral_m": float(self.projection.lateral),
                "elapsed_s": self.steps * self.config.dt, "lap_fraction": self.progress / self.track.length}

    def step(self, action):
        if self.finished:
            raise RuntimeError(
                "Call reset() before stepping a finished episode")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError("Action must contain two finite values")
        steer_cmd, throttle = np.clip(action, -1, 1)
        self.last_action = np.array([steer_cmd, throttle])
        c = self.config
        h = c.dt / c.substeps
        old_steering = self.steering
        delta = 0.0
        crashed = False
        for _ in range(c.substeps):
            self.steering += float(np.clip(steer_cmd*c.max_steer - self.steering,
                                           -c.steer_rate*h, c.steer_rate*h))
            acceleration = (5.0*throttle if throttle >= 0 else 8.0*throttle)
            acceleration -= 0.015*self.speed**2 + \
                (0.2 if self.speed > 0 else 0.0)
            self.speed = float(
                np.clip(self.speed + acceleration*h, 0, c.max_speed))
            self.heading = float(wrap_angle(
                self.heading + self.speed/c.wheelbase * np.tan(self.steering)*h))
            travel = self.speed*h
            self.position += travel * \
                np.array([np.cos(self.heading), np.sin(self.heading)])
            projection = self.track.project(self.position)
            delta += self.track.progress_delta(self.projection.s, projection.s)
            self.projection = projection
            self.distance += travel
            if projection.distance > self.track.half_width - c.car_radius:
                crashed = True
                break
        self.steps += 1
        self.progress += delta
        self.stall_count += 1
        stalled = False
        if c.stall_steps and self.stall_count >= c.stall_steps:
            stalled = self.progress - self.stall_anchor < 2.0
            self.stall_anchor = self.progress
            self.stall_count = 0
        completed = self.progress >= self.track.length
        terminated = bool(crashed or completed or stalled)
        truncated = bool(self.steps >= c.max_steps and not terminated)
        self.finished = terminated or truncated
        # Signed progress provides feedback every step. Small time and steering
        # costs discourage stopping and rapid oscillation.
        reward = delta / 5.0 - 0.01 - 0.02 * \
            abs(self.steering-old_steering)/c.max_steer
        if crashed:
            reward -= 5.0
        if stalled:
            reward -= 2.0
        if completed and not crashed:
            reward += 5.0
        self.last_reward = float(reward)
        if self.render_mode == "human":
            self.trail.append(self.position.copy())
        info = self._info()
        info.update(crashed=crashed, stalled=stalled,
                    completed=bool(completed and not crashed))
        return self._observation(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            raise RuntimeError("Set render_mode='human' to render")
        if self.renderer is None:
            from .render import Renderer
            self.renderer = Renderer(self.track)
        return self.renderer.draw(self)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def pursuit_action(env):
    """A pure-pursuit reference controller for checking geometry and performance."""
    look = 5.0 + 0.40*env.speed
    target, _ = env.track.at(env.projection.s + look)
    offset = target - env.position
    alpha = float(wrap_angle(np.arctan2(offset[1], offset[0]) - env.heading))
    steer = np.arctan2(2*env.config.wheelbase*np.sin(alpha),
                       max(1.0, np.linalg.norm(offset)))
    # Estimate upcoming curvature over several metres to slow before bends.
    headings = [env.track.at(env.projection.s + d)[1] for d in (0, 5, 10, 15)]
    curvature = max(abs(float(wrap_angle(b-a)))/5 for a,
                    b in zip(headings, headings[1:]))
    target_speed = min(17.0, np.sqrt(4.0 / max(curvature, 0.001)))
    throttle = np.clip(0.45*(target_speed-env.speed) +
                       0.015*env.speed**2/5 + 0.04, -1, 1)
    return np.array([np.clip(steer/env.config.max_steer, -1, 1), throttle], dtype=np.float32)
