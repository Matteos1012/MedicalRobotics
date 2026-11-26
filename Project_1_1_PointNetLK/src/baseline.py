"""Four-point Procrustes / Arun SVD baseline registration."""

import numpy as np


def register_four_points(measured_pts: np.ndarray, model_pts: np.ndarray) -> np.ndarray:
    """
    Closed-form rigid transform T (4x4) mapping measured_pts -> model_pts
    via Arun et al. (1987) SVD least-squares fitting.
    """
    p1 = np.asarray(measured_pts, dtype=np.float64)
    p2 = np.asarray(model_pts, dtype=np.float64)
    if p1.shape != p2.shape or p1.ndim != 2 or p1.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {p1.shape} and {p2.shape}")

    c1 = p1.mean(axis=0)
    c2 = p2.mean(axis=0)
    q1 = p1 - c1
    q2 = p2 - c2

    H = q1.T @ q2
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    t = c2 - R @ c1
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = t.astype(np.float32)
    return T
