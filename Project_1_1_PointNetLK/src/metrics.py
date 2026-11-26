"""Evaluation metrics: Target Registration Error (TRE), rotation and translation errors."""

import numpy as np


def compute_tre(targets: np.ndarray, T_est: np.ndarray, T_gt_polaris_to_phantom: np.ndarray) -> float:
    """
    Compute mean Target Registration Error (mm) at phantom target points.
    Given ground-truth transform T_phantom_to_polaris = inv(T_gt_polaris_to_phantom)
    or T_gt mapping phantom -> polaris:
    Let p_polaris = R_gt @ p_phantom + t_gt.
    Estimated inverse T_est maps polaris -> phantom: p_hat = R_est @ p_polaris + t_est.
    TRE = mean(||p_hat - p_phantom||).
    """
    pts = np.asarray(targets, dtype=np.float64)
    # T_gt maps phantom -> polaris
    R_gt = T_gt_polaris_to_phantom[:3, :3]
    t_gt = T_gt_polaris_to_phantom[:3, 3]
    pts_polaris = pts @ R_gt.T + t_gt

    R_est = T_est[:3, :3]
    t_est = T_est[:3, 3]
    pts_recovered = pts_polaris @ R_est.T + t_est
    errors = np.linalg.norm(pts_recovered - pts, axis=1)
    return float(np.mean(errors))


def pose_errors(T_est: np.ndarray, T_gt_phantom_to_polaris: np.ndarray) -> tuple[float, float]:
    """
    Compare T_est (polaris -> phantom) against inv(T_gt_phantom_to_polaris).
    Returns (rotation_error_deg, translation_error_mm).
    """
    T_gt_inv = np.linalg.inv(np.asarray(T_gt_phantom_to_polaris, dtype=np.float64))
    T_est_64 = np.asarray(T_est, dtype=np.float64)

    R_rel = T_est_64[:3, :3] @ T_gt_inv[:3, :3].T
    trace = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    rot_deg = float(np.rad2deg(np.arccos(trace)))
    trans_mm = float(np.linalg.norm(T_est_64[:3, 3] - T_gt_inv[:3, 3]))
    return rot_deg, trans_mm
