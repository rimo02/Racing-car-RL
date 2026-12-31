import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from racing_rl.ppo import ActorCritic, gae, save_checkpoint, load_checkpoint
from racing_rl.env import EnvConfig


class PPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gae_bootstrap_and_reset(self):
        rewards = np.array([[1.], [2.]], dtype=np.float32)
        values = np.zeros_like(rewards)
        next_values = np.array([[10.], [10.]], dtype=np.float32)
        terminated = np.array([[0.], [1.]], dtype=np.float32)
        done = np.ones_like(rewards)
        adv, returns = gae(rewards, values, next_values, terminated, done, 0.9, 0.95)
        np.testing.assert_allclose(adv[:, 0], [10, 2])
        np.testing.assert_array_equal(adv, returns)

    def test_policy_and_checkpoint_round_trip(self):
        torch.manual_seed(1)
        model = ActorCritic()
        obs = torch.zeros(3, 20)
        action, latent, lp, value = model.act(obs)
        lp2, _, value2 = model.evaluate(obs, latent)
        self.assertTrue(torch.all(action.abs() <= 1))
        torch.testing.assert_close(lp, lp2)
        torch.testing.assert_close(value, value2)
        optimizer = torch.optim.Adam(model.parameters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, optimizer, EnvConfig(), 123, 4.0)
            loaded, data = load_checkpoint(path)
            self.assertEqual(data["steps"], 123)
            torch.testing.assert_close(model.act(obs, True)[0], loaded.act(obs, True)[0])


if __name__ == "__main__":
    unittest.main()
