import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from racing_rl.cli import make_parser
from racing_rl.ppo import train


class TrainingRenderTests(unittest.TestCase):
    def test_render_option_displays_only_first_training_environment(self):
        render_modes = []
        rendered_frames = []
        render_resets = []

        class FakeEnv:
            def __init__(self, config, render_mode=None):
                self.render_mode = render_mode
                self.steps = 0
                render_modes.append(render_mode)

            def reset(self, seed=None, options=None):
                if self.render_mode == "human":
                    render_resets.append(options)
                return np.zeros(20, dtype=np.float32), {}

            def step(self, action):
                self.steps += 1
                crashed = self.render_mode == "human" and self.steps == 1
                return np.ones(20, dtype=np.float32), 0.1, crashed, False, {
                    "crashed": crashed, "stalled": False, "completed": False,
                }

            def render(self):
                rendered_frames.append(True)
                return True

            def close(self):
                pass

        def evaluate(*args, **kwargs):
            return {"summary": {
                "mean_return": 1.0,
                "completion_rate": 0.0,
                "crash_rate": 0.0,
                "stall_rate": 0.0,
                "mean_lap_s": None,
            }}

        with tempfile.TemporaryDirectory() as directory:
            args = make_parser().parse_args([
                "train", "--steps", "1", "--envs", "2", "--rollout", "2",
                "--minibatch", "4", "--epochs", "1", "--eval-every", "0",
                "--eval-episodes", "1", "--render", "--terminal-pause", "0", "--fixed-start", "--checkpoint",
                str(Path(directory) / "render_test.pt"),
            ])
            with patch("racing_rl.ppo.RacingEnv", FakeEnv):
                train(args, evaluate)

        self.assertEqual(render_modes, ["human", None])
        self.assertEqual(len(rendered_frames), 2)
        # Rendering must not override the environment's reset configuration.
        self.assertEqual(render_resets, [None, None])


if __name__ == "__main__":
    unittest.main()
