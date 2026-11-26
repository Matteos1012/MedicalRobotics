"""Synthetic dataset generator for sweep and sparse Polaris probe acquisitions."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from src.phantom import (
    EXPOSED_PARTS,
    LAB_FIDUCIALS_MM,
    SPINAL_CORD_MESH,
    get_evaluation_targets,
    sample_exposed_surface,
)

TIP_RMS_3D_MM = 0.30  # Vega XT probe tip noise (0.25-0.35 mm RMS)


def simulate_sweep(pool: np.ndarray, tree: cKDTree, num_points: int = 256, rng=None) -> np.ndarray:
    """
    Emulate a continuous dense sweep patch on the exposed phantom surface:
    selects a random reachable seed point and extracts a dense connected patch
    of `num_points` surface points around it.
    """
    rng = np.random.default_rng() if rng is None else rng
    seed_idx = int(rng.integers(len(pool)))
    # Sample a local neighborhood (~2000 nearest points) and subsample num_points
    # to emulate a realistic multi-pass surface sweep (~35-50 mm span)
    k = min(len(pool), max(num_points * 4, 1000))
    _, idxs = tree.query(pool[seed_idx], k=k)
    chosen = rng.choice(idxs, size=num_points, replace=False)
    return pool[chosen].astype(np.float32)


def simulate_sparse(pool: np.ndarray, num_points: int = 35, rng=None) -> np.ndarray:
    """Emulate 20-50 arbitrary unordered probe touches across the exposed surface."""
    rng = np.random.default_rng() if rng is None else rng
    idxs = rng.choice(len(pool), size=num_points, replace=False)
    return pool[idxs].astype(np.float32)


def random_rigid_transform(max_rot_deg: float = 25.0, max_trans_mm: float = 20.0, rng=None) -> np.ndarray:
    """Generate a random 4x4 SE(3) rigid transformation matrix."""
    rng = np.random.default_rng() if rng is None else rng
    angles = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg, size=3))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    R = Rz @ Ry @ Rx
    t = rng.uniform(-max_trans_mm, max_trans_mm, size=3)

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = t.astype(np.float32)
    return T


def apply_pose_and_noise(points: np.ndarray, T: np.ndarray, rms_3d_mm: float = TIP_RMS_3D_MM, rng=None) -> np.ndarray:
    """Map phantom points into Polaris frame via T and add isotropic 3D RMS tip noise."""
    rng = np.random.default_rng() if rng is None else rng
    pts = np.asarray(points, dtype=np.float32)
    out = pts @ T[:3, :3].T + T[:3, 3]
    if rms_3d_mm > 0:
        sigma = rms_3d_mm / np.sqrt(3.0)
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    return out


def generate_dataset(
    out_dir: Path,
    train_count: int = 600,
    val_count: int = 60,
    test_count: int = 30,
    max_rot_deg: float = 25.0,
    max_trans_mm: float = 20.0,
    seed: int = 2026,
) -> Path:
    """Generate and save reproducible train/val/test splits for sweep and sparse."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    template = sample_exposed_surface(2048, seed=42)
    targets = get_evaluation_targets(20, seed=2026)
    np.save(out_dir / "template.npy", template)
    np.save(out_dir / "fiducials.npy", LAB_FIDUCIALS_MM)
    np.save(out_dir / "targets.npy", targets)

    pool = sample_exposed_surface(25000, seed=123)
    tree = cKDTree(pool)

    for split, count, split_seed in (("train", train_count, seed), ("val", val_count, seed + 1), ("test", test_count, seed + 2)):
        for m_idx, modality in enumerate(("sweep", "sparse")):
            rng = np.random.default_rng(split_seed + 1000 * m_idx)
            sources, fid_meas, gts = [], [], []
            for _ in range(count):
                scan = simulate_sweep(pool, tree, rng=rng) if modality == "sweep" else simulate_sparse(pool, rng=rng)
                T_gt = random_rigid_transform(max_rot_deg, max_trans_mm, rng=rng)
                sources.append(apply_pose_and_noise(scan, T_gt, TIP_RMS_3D_MM, rng=rng))
                fid_meas.append(apply_pose_and_noise(LAB_FIDUCIALS_MM, T_gt, TIP_RMS_3D_MM, rng=rng))
                gts.append(T_gt)

            np.savez_compressed(
                out_dir / f"{split}_{modality}.npz",
                source=np.stack(sources),
                measured_fiducials=np.stack(fid_meas),
                ground_truth=np.stack(gts),
            )

    meta = {
        "exposed_parts": list(EXPOSED_PARTS),
        "spinal_cord_mesh": SPINAL_CORD_MESH,
        "lab_fiducials_mm": LAB_FIDUCIALS_MM.tolist(),
        "tip_rms_3d_mm": TIP_RMS_3D_MM,
        "max_rot_deg": max_rot_deg,
        "max_trans_mm": max_trans_mm,
        "counts": {"train": train_count, "val": val_count, "test": test_count},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


class SyntheticPhantomDataset(Dataset):
    """PyTorch Dataset yielding (template (3, N_t), source (3, N_s), T_gt (4, 4))."""

    def __init__(self, data_dir: Path, modality: str, split: str):
        root = Path(data_dir)
        self.template = np.load(root / "template.npy")
        with np.load(root / f"{split}_{modality}.npz") as data:
            self.sources = data["source"]
            self.gts = data["ground_truth"]

    def __len__(self) -> int:
        return len(self.gts)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.template.T.copy()),
            torch.from_numpy(self.sources[idx].T.copy()),
            torch.from_numpy(self.gts[idx].copy()),
        )
