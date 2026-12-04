import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dataSimulationA import dataSimulationA
from rbpf import (initialize_landmark, polar_prediction, run_filter,
                  systematic_resample, wrap_angle)


class RBPFTests(unittest.TestCase):
    def simulate(self, model):
        old_state = np.random.get_state()
        try:
            np.random.seed(2)
            steps, _, landmarks, observations, transition, offset, _, _, q, r, _ = (
                dataSimulationA(int(model == "polar"))
            )
        finally:
            np.random.set_state(old_state)
        return steps, landmarks, (observations, transition, offset, q, r, model)

    def test_simulator_dimensions_weights_and_covariances(self):
        for model in ("cartesian", "polar"):
            with self.subTest(model=model):
                steps, landmarks, arguments = self.simulate(model)
                count = 128
                result = run_filter(*arguments, particles=count, seed=3)
                self.assertEqual(result.robot_mean.shape, (steps, 2))
                self.assertEqual(result.robot_covariance.shape, (steps, 2, 2))
                self.assertEqual(result.map_mean.shape, (steps, landmarks, 2))
                self.assertEqual(result.map_covariance.shape, (steps, 2 * landmarks, 2 * landmarks))
                self.assertEqual(result.weights.shape, (steps, count))
                assert_allclose(result.weights.sum(axis=1), 1)
                assert_allclose(result.ess, 1 / (result.weights**2).sum(axis=1))
                self.assertTrue(result.resampled.any())
                self.assertTrue(result.initialized[-1].all())
                for step in range(steps):
                    active = np.flatnonzero(np.repeat(result.initialized[step], 2))
                    blocks = (result.robot_covariance[step],
                              result.map_covariance[step][np.ix_(active, active)])
                    for matrix in blocks:
                        assert_allclose(matrix, matrix.T, atol=1e-12)
                        self.assertTrue(np.all(np.linalg.eigvalsh(matrix) >= -1e-12))

    def test_known_origin_and_missing_observations(self):
        observations = np.array([[np.nan, 2, np.nan, 4], [np.nan, 1, np.nan, 3]])
        result = run_filter(observations, np.eye(2), [0, 0], np.zeros((2, 2)),
                            np.eye(2), "cartesian", particles=10)
        assert_array_equal(result.robot_mean, np.zeros((4, 2)))
        assert_array_equal(result.robot_covariance, np.zeros((4, 2, 2)))
        assert_array_equal(result.initialized[:, 0], [False, True, True, True])
        self.assertTrue(np.isnan(result.map_mean[0]).all())
        self.assertTrue(np.isnan(result.map_covariance[0]).all())
        assert_allclose(result.map_mean[1:, 0], [[2, 1], [2, 1], [3, 2]])
        assert_allclose(result.map_covariance[1:], [np.eye(2), np.eye(2), np.eye(2) / 2], atol=1e-12)
        assert_allclose(result.weights, 0.1)
        with self.assertRaises(ValueError):
            run_filter([[0], [np.nan]], np.eye(2), [0, 0], np.eye(2),
                       np.eye(2), "cartesian")

    def test_cross_landmark_covariance_from_shared_robot(self):
        observations = np.array([[np.nan, 1], [np.nan, 2], [np.nan, 3], [np.nan, 4]])
        result = run_filter(observations, np.eye(2), [0, 0], np.eye(2),
                            np.eye(2), "cartesian", particles=512, seed=2)
        robot_covariance = result.robot_covariance[-1]
        assert_allclose(result.map_covariance[-1, :2, 2:], robot_covariance)
        assert_allclose(result.map_covariance[-1, :2, :2], robot_covariance + np.eye(2))
        assert_allclose(result.weights, 1 / 512)

    def test_angle_wrapping_and_bearing_innovation(self):
        assert_allclose(wrap_angle(np.pi * np.array([-3, -1, 0, 1, 3])), [-np.pi, -np.pi, 0, -np.pi, -np.pi])
        noise = np.diag([0.01, 0.001])
        observations = [[2, 2], [np.pi - 0.01, -np.pi + 0.01]]
        result = run_filter(observations, np.eye(2), [0, 0], np.zeros((2, 2)),
                            noise, "polar", particles=8)
        assert_allclose(result.map_mean[-1, 0], [-2, 0], atol=2e-4)

    def test_polar_forward_and_inverse_jacobians(self):
        displacement = np.array([-2.2, 0.8])
        observation, jacobian, valid = polar_prediction(displacement)
        self.assertTrue(valid)
        epsilon = 1e-6
        numeric = np.column_stack([
            (polar_prediction(displacement + epsilon * axis)[0]
             - polar_prediction(displacement - epsilon * axis)[0]) / (2 * epsilon)
            for axis in np.eye(2)
        ])
        assert_allclose(jacobian, numeric, atol=1e-8)
        robot = np.array([3.0, -2.0])
        noise = np.array([[0.08, 0.003], [0.003, 0.02]])
        position, covariance = initialize_landmark(robot, observation, noise, "polar")
        assert_allclose(position, robot + displacement)
        numeric_inverse = np.column_stack([
            (initialize_landmark(robot, observation + epsilon * axis, noise, "polar")[0]
             - initialize_landmark(robot, observation - epsilon * axis, noise, "polar")[0])
            / (2 * epsilon) for axis in np.eye(2)
        ])
        assert_allclose(numeric_inverse @ jacobian, np.eye(2), atol=1e-8)
        assert_allclose(covariance, numeric_inverse @ noise @ numeric_inverse.T, atol=1e-8)

    def test_singular_prediction(self):
        result = run_filter([[0, 0.1], [0, 1]], np.eye(2), [0, 0], np.zeros((2, 2)),
                            np.eye(2), "polar", particles=5)
        assert_allclose(result.weights, 0.2)
        assert_array_equal(result.singular_predictions, [0, 5])
        assert_allclose(result.map_mean[:, 0], 0)
        self.assertTrue(np.isfinite(result.map_covariance).all())

    def test_reproducibility(self):
        _, _, arguments = self.simulate("polar")
        first = run_filter(*arguments, particles=128, seed=6)
        second = run_filter(*arguments, particles=128, seed=6)
        for key in vars(first):
            assert_array_equal(getattr(first, key), getattr(second, key))

    def test_systematic_resampling(self):
        rng = np.random.default_rng(42)
        assert_array_equal(systematic_resample(np.full(4, 0.25), rng), np.arange(4))
        assert_array_equal(systematic_resample(np.array([0, 0, 1, 0]), rng), [2] * 4)
        weights = np.array([0.08, 0.22, 0.5, 0.2])
        ancestors = systematic_resample(weights, rng)
        self.assertTrue(np.all(np.diff(ancestors) >= 0))
        counts = np.bincount(ancestors, minlength=4)
        self.assertTrue(np.all(np.abs(counts - 4 * weights) < 1))

    def test_estimates_at_resampling_step_use_original_weights(self):
        _, _, arguments = self.simulate("cartesian")
        with_resampling = run_filter(*arguments, particles=80, threshold=0.5, seed=7)
        without_resampling = run_filter(*arguments, particles=80, threshold=0, seed=7)
        first = np.flatnonzero(with_resampling.resampled)[0]
        self.assertFalse(without_resampling.resampled.any())
        for field in ("robot_mean", "robot_covariance", "map_mean", "map_covariance", "weights"):
            assert_allclose(getattr(with_resampling, field)[:first + 1],
                            getattr(without_resampling, field)[:first + 1])


if __name__ == "__main__":
    unittest.main()
