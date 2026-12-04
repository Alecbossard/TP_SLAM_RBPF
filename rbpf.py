"""Bootstrap Rao-Blackwellized particle filter for labeled, static landmarks."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class FilterResult:
    robot_mean: np.ndarray
    robot_covariance: np.ndarray
    map_mean: np.ndarray
    map_covariance: np.ndarray
    weights: np.ndarray
    ess: np.ndarray
    resampled: np.ndarray
    initialized: np.ndarray
    singular_predictions: np.ndarray


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def polar_prediction(displacement):
    """Return range and bearing, their landmark Jacobian, and a validity mask."""
    dx, dy = displacement[..., 0], displacement[..., 1]
    distance = np.hypot(dx, dy)
    valid = distance > 1e-8
    safe_distance = np.where(valid, distance, 1.0)
    unit = displacement / safe_distance[..., None]
    jacobian = np.stack(
        (unit, np.stack((-unit[..., 1], unit[..., 0]), axis=-1)
         / safe_distance[..., None]),
        axis=-2,
    )
    jacobian = np.where(valid[..., None, None], jacobian, 0.0)
    return np.stack((distance, np.arctan2(dy, dx)), axis=-1), jacobian, valid


def initialize_landmark(robots, measurement, noise, model):
    if model == "cartesian":
        return robots + measurement, noise
    distance, angle = measurement
    cosine, sine = np.cos(angle), np.sin(angle)
    jacobian = np.array([[cosine, -distance * sine], [sine, distance * cosine]])
    return robots + distance * jacobian[:, 0], jacobian @ noise @ jacobian.T


def systematic_resample(weights, rng):
    cumulative = np.cumsum(weights, dtype=float)
    cumulative /= cumulative[-1]
    positions = (rng.random() + np.arange(weights.size)) / weights.size
    return np.searchsorted(cumulative, positions, side="right")


def symmetrize(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) / 2


def weighted_moments(samples, weights):
    mean = weights @ samples
    centered = samples - mean
    covariance = centered.T @ (weights[:, None] * centered)
    return mean, symmetrize(covariance)


def innovation_terms(robots, means, covariances, measurement, noise, model):
    relative = means - robots
    if model == "polar":
        predicted, jacobian, valid = polar_prediction(relative)
        residual = measurement - predicted
        residual[:, 1] = wrap_angle(residual[:, 1])
    else:
        jacobian = np.broadcast_to(np.eye(2), covariances.shape)
        residual = measurement - relative
        valid = np.ones(robots.shape[0], dtype=bool)

    cross = covariances @ jacobian.swapaxes(-1, -2)
    innovation_covariance = symmetrize(jacobian @ cross + noise)
    lower = np.linalg.cholesky(innovation_covariance)
    white = np.linalg.solve(lower, residual[..., None])[..., 0]
    log_likelihood = (
        -np.log(2 * np.pi)
        - np.log(np.diagonal(lower, axis1=-2, axis2=-1)).sum(axis=-1)
        - 0.5 * np.sum(white**2, axis=-1)
    )
    if not valid.all():
        # Near coincidence, bearing is undefined. Retain the predicted range
        # with inflated range variance and use a uniform angular density.
        variance = noise[0, 0] + np.trace(covariances[~valid], axis1=-2, axis2=-1)
        log_likelihood[~valid] = (
            -0.5 * (np.log(2 * np.pi * variance) + residual[~valid, 0]**2 / variance)
            - np.log(2 * np.pi)
        )
    return log_likelihood, jacobian, lower, cross, residual, valid


def run_filter(observations, transition, offset, process_noise, measurement_noise,
               model, particles=1000, threshold=0.5, seed=0):
    """Filter Z shaped (2*M, N), with NaN pairs for unavailable measurements.

    The robot starts at the known origin. Map moments contain NaNs for
    landmarks whose diffuse prior has not yet been updated. Histories use
    time as their first dimension and store moments before resampling.
    """
    if model not in {"cartesian", "polar"}:
        raise ValueError("model must be cartesian or polar")
    if particles < 1 or not 0 <= threshold <= 1:
        raise ValueError("particles must be positive and threshold in [0, 1]")
    observations = np.asarray(observations, dtype=float)
    if observations.ndim != 2 or observations.shape[0] % 2:
        raise ValueError("observations must have shape (2*M, N)")
    landmark_count, steps = observations.shape[0] // 2, observations.shape[1]
    measurements = observations.T.reshape(steps, landmark_count, 2)
    missing = np.isnan(measurements).all(axis=-1)
    if not np.all(missing | np.isfinite(measurements).all(axis=-1)):
        raise ValueError("each observation must be a finite pair or a pair of NaNs")

    motion_rng, resampling_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)
    )
    # An eigenfactor supports singular process covariances, including Q = 0.
    eigenvalues, eigenvectors = np.linalg.eigh(process_noise)
    if eigenvalues.min() < -1e-12:
        raise ValueError("process noise must be positive semidefinite")
    process_factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    offset = np.asarray(offset).reshape(2)
    robots = np.zeros((particles, 2))
    means = np.zeros((particles, landmark_count, 2))
    covariances = np.zeros((particles, landmark_count, 2, 2))
    seen = np.zeros(landmark_count, dtype=bool)
    uniform_log_weight = -np.log(particles)
    log_weights = np.full(particles, uniform_log_weight)
    result = FilterResult(
        np.empty((steps, 2)),
        np.empty((steps, 2, 2)),
        np.full((steps, landmark_count, 2), np.nan),
        np.full((steps, 2 * landmark_count, 2 * landmark_count), np.nan),
        np.empty((steps, particles)),
        np.empty(steps),
        np.zeros(steps, dtype=bool),
        np.empty((steps, landmark_count), dtype=bool),
        np.zeros(steps, dtype=int),
    )

    for step, frame in enumerate(measurements):
        if step:
            robots = (robots @ transition.T + offset
                      + motion_rng.standard_normal(robots.shape) @ process_factor.T)
        observed = ~missing[step]
        # Static map: the Kalman time update leaves its moments unchanged.
        updates = {}
        for landmark in np.flatnonzero(observed & seen):
            log_likelihood, *terms = innovation_terms(
                robots, means[:, landmark], covariances[:, landmark],
                frame[landmark], measurement_noise, model,
            )
            log_weights += log_likelihood
            updates[landmark] = terms
            result.singular_predictions[step] += np.count_nonzero(~terms[-1])

        log_weights -= logsumexp(log_weights)
        weights = np.exp(log_weights)
        result.weights[step] = weights
        result.ess[step] = np.clip(1 / (weights @ weights), 1, particles)

        for landmark, (jacobian, lower, cross, residual, valid) in updates.items():
            # Solve S K^T = (P H^T)^T using the same Cholesky factor as the likelihood.
            upper = lower.swapaxes(-1, -2)
            gain = np.linalg.solve(
                upper, np.linalg.solve(lower, cross.swapaxes(-1, -2))
            ).swapaxes(-1, -2)
            gain[~valid] = 0.0
            means[:, landmark] += (gain @ residual[..., None])[..., 0]
            remainder = np.eye(2) - gain @ jacobian
            corrected = (
                remainder @ covariances[:, landmark] @ remainder.swapaxes(-1, -2)
                + gain @ measurement_noise @ gain.swapaxes(-1, -2)
            )
            covariances[:, landmark] = symmetrize(corrected)

        for landmark in np.flatnonzero(observed & ~seen):
            means[:, landmark], covariances[:, landmark] = initialize_landmark(
                robots, frame[landmark], measurement_noise, model
            )
        seen |= observed
        result.initialized[step] = seen

        result.robot_mean[step], result.robot_covariance[step] = weighted_moments(
            robots, weights
        )
        if seen.any():
            active = np.flatnonzero(seen)
            coordinate_indices = np.flatnonzero(np.repeat(seen, 2))
            stacked = means[:, seen].reshape(particles, -1)
            mean, full_covariance = weighted_moments(stacked, weights)
            within = np.einsum("p,plij->lij", weights, covariances[:, seen])
            starts = 2 * np.arange(active.size)
            full_covariance[starts[:, None, None] + np.arange(2)[None, :, None],
                            starts[:, None, None] + np.arange(2)[None, None, :]] += within
            result.map_mean[step, active] = mean.reshape(-1, 2)
            result.map_covariance[step][np.ix_(coordinate_indices, coordinate_indices)] = (
                symmetrize(full_covariance)
            )

        if step + 1 < steps and result.ess[step] < threshold * particles:
            ancestors = systematic_resample(weights, resampling_rng)
            robots, means, covariances = robots[ancestors], means[ancestors], covariances[ancestors]
            log_weights.fill(uniform_log_weight)
            result.resampled[step] = True
    return result
