"""Deterministic nearest-node strain rosette sampling."""
import numpy as np


def extract_rosettes(coords, strain, positions, noise_percent=0, seed=0):
    """Return nearest-node readings (exx, eyy, exy), node indices and readings."""
    coords, strain, positions = map(lambda a: np.asarray(a, dtype=float), (coords, strain, positions))
    if strain.ndim != 2 or strain.shape[0] != len(coords) or strain.shape[1] < 4:
        raise ValueError("strain must have one row per coordinate and at least four components")
    if not np.isfinite(noise_percent) or noise_percent < 0:
        raise ValueError("noise_percent must be finite and nonnegative")
    if positions.ndim != 2 or positions.shape[1] != 2 or not np.isfinite(positions).all():
        raise ValueError("positions must be a finite (m, 2) array")
    idx = np.argmin(np.sum((positions[:, None, :] - coords[None, :, :]) ** 2, axis=2), axis=1)
    values = strain[idx][:, [0, 1, 3]].copy()
    if noise_percent:
        rng = np.random.default_rng(seed)
        scale = float(np.sqrt(np.mean(strain[:, [0, 1, 3]] ** 2)))
        values += rng.normal(size=values.shape) * (noise_percent / 100.0) * scale
    return idx, values
