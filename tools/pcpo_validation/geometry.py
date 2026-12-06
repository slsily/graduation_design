"""Offline projection onto a frozen HJR zero contour in the CBV position plane."""

from typing import NamedTuple

import contourpy
import numpy as np


class Projection(NamedTuple):
    status: str
    distance: float
    point: np.ndarray
    value: float
    residual: float
    contours: list


def project(observation, predict, radius, spacing, *, evaluate_grid=False):
    """Use metres in the recorded Ego frame. Interpolate the sampled zero contour."""
    observation = np.asarray(observation, dtype=np.float32)
    if observation.shape != (3, 6) or not np.isfinite(observation).all():
        raise ValueError("Expected one finite (3, 6) HJR observation")
    if spacing <= 0 or radius <= 0 or not np.isclose(radius / spacing, round(radius / spacing)):
        raise ValueError("Radius must be a positive integer multiple of spacing")
    point = observation[1, :2].astype(float)
    offsets = np.linspace(-radius, radius, 2 * round(radius / spacing) + 1)
    x, y = point[0] + offsets, point[1] + offsets
    xy = np.stack(np.meshgrid(x, y), axis=-1)
    samples = np.repeat(observation[None], xy.shape[0] * xy.shape[1], axis=0)
    samples[:, 1, :2] = xy.reshape(-1, 2)
    grid = np.asarray(predict(samples)).reshape(xy.shape[:2])
    value = float(grid[len(y) // 2, len(x) // 2])
    missing = np.full(2, np.nan)
    if not np.isfinite(grid).all():
        result = Projection("nonfinite_grid", np.nan, missing, value, np.nan, [])
    elif value == 0:
        lines = contourpy.contour_generator(x=x, y=y, z=grid).lines(0)
        result = Projection("ok", 0., point, value, 0., lines)
    else:
        lines = contourpy.contour_generator(x=x, y=y, z=grid).lines(0)
        if not lines:
            result = Projection("no_contour", np.nan, missing, value, np.nan, lines)
        else:
            nearest, distance = nearest_on_contours(point, lines)
            query = observation.copy()
            query[1, :2] = nearest
            residual = abs(float(np.asarray(predict(query[None])).item()))
            # The observed window contains the whole open disk of this radius.
            status = "ok" if distance < radius else "window_edge"
            signed = -np.sign(value) * distance
            result = Projection(status, signed, nearest, value, residual, lines)
    return (result, (x, y, grid)) if evaluate_grid else result


def nearest_on_contours(point, contours):
    """Project onto line segments from every connected component."""
    starts = np.concatenate([line[:-1] for line in contours])
    ends = np.concatenate([line[1:] for line in contours])
    segments = ends - starts
    square_norm = np.sum(segments ** 2, axis=1)
    scale = np.divide(np.sum((point - starts) * segments, axis=1), square_norm,
                      out=np.zeros_like(square_norm), where=square_norm != 0)
    candidates = starts + np.clip(scale, 0, 1)[:, None] * segments
    distances = np.linalg.norm(candidates - point, axis=1)
    nearest = int(np.argmin(distances))
    return candidates[nearest], float(distances[nearest])
