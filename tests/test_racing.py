import unittest
import numpy as np
from racing_rl import Track, RacingEnv, EnvConfig
from racing_rl.env import pursuit_action, OBS_SIZE
from racing_rl.track import wrap_angle


class TrackTests(unittest.TestCase):
    def test_projection_and_wrap(self):
        for name in ("club", "oval", "technical"):
            track = Track(name)
            point, heading = track.at(12)
            normal = np.array([-np.sin(heading), np.cos(heading)])
            p = track.project(point + 2*normal)
            self.assertAlmostEqual(p.lateral, 2, delta=0.08)
            self.assertAlmostEqual(track.progress_delta(track.length-1, 1), 2)
            self.assertAlmostEqual(track.progress_delta(1, track.length-1), -2)

    def test_rays_hit_both_road_edges(self):
        track = Track()
        point, heading = track.at(12)
        distances = track.raycast(point, np.array([heading-np.pi/2, heading+np.pi/2]), 35)
        np.testing.assert_allclose(distances, [6, 6], atol=0.15)
        self.assertTrue(np.all(track.raycast(point, np.array([heading]), 2) <= 2))


class EnvironmentTests(unittest.TestCase):
    def test_seed_and_action_validation(self):
        env = RacingEnv()
        obs, _ = env.reset(seed=7)
        self.assertEqual(obs.shape, (OBS_SIZE,))
        self.assertEqual(obs.dtype, np.float32)
        np.testing.assert_array_equal(obs, env.reset(seed=7)[0])
        self.assertTrue(np.all(np.abs(obs) <= 1.00001))
        with self.assertRaises(ValueError):
            env.step([np.nan, 0])
        with self.assertRaises(ValueError):
            env.step([0])

    def test_time_limit_and_reset(self):
        env = RacingEnv(EnvConfig(max_steps=1))
        env.reset(seed=1)
        _, _, term, trunc, _ = env.step([0, 0])
        self.assertFalse(term)
        self.assertTrue(trunc)
        with self.assertRaises(RuntimeError):
            env.step([0, 0])

    def test_stationary_car_stalls(self):
        env = RacingEnv(EnvConfig(stall_steps=2))
        env.reset(seed=3)
        env.step([0, 0])
        _, reward, term, trunc, info = env.step([0, 0])
        self.assertTrue(term and info["stalled"])
        self.assertFalse(trunc)
        self.assertLess(reward, -2)

    def test_collision_penalty(self):
        env = RacingEnv(EnvConfig(random_start=False))
        env.reset()
        point, heading = env.track.at(0)
        env.position = point + 5.5*np.array([-np.sin(heading), np.cos(heading)])
        env.projection = env.track.project(env.position)
        _, reward, term, _, info = env.step([0, 0])
        self.assertTrue(term and info["crashed"])
        self.assertLess(reward, -4)

    def test_backward_motion_has_negative_progress(self):
        env = RacingEnv(EnvConfig(random_start=False))
        env.reset()
        env.heading = float(wrap_angle(env.heading + np.pi))
        env.speed = 3
        _, reward, _, _, info = env.step([0, 0])
        self.assertLess(info["progress_m"], 0)
        self.assertLess(reward, 0)

    def test_reference_controller_completes_laps(self):
        for name in ("club", "oval", "technical"):
            env = RacingEnv(EnvConfig(track=name))
            env.reset(seed=11)
            while True:
                _, _, term, trunc, info = env.step(pursuit_action(env))
                if term or trunc:
                    break
            self.assertTrue(info["completed"], (name, info))
            self.assertFalse(info["crashed"])
            env.close()


if __name__ == "__main__":
    unittest.main()
