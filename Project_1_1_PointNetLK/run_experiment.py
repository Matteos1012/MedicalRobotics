"""End-to-end pipeline for Project 1.1: Data generation, PointNetLK training, 2x2 benchmark & basin study."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from src.baseline import register_four_points
from src.dataset import (
    TIP_RMS_3D_MM,
    SyntheticPhantomDataset,
    apply_pose_and_noise,
    generate_dataset,
    random_rigid_transform,
    simulate_sparse,
    simulate_sweep,
)
from src.metrics import compute_tre, pose_errors
from src.phantom import LAB_FIDUCIALS_MM, sample_exposed_surface
from src.pointnetlk import PointNetLK

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def train_modality(modality: str, epochs: int = 50, batch_size: int = 16, lr: float = 1e-3, device: str = "cuda"):
    torch.manual_seed(2026)
    np.random.seed(2026)
    train_ds = SyntheticPhantomDataset(DATA_DIR, modality, "train")
    val_ds = SyntheticPhantomDataset(DATA_DIR, modality, "val")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = PointNetLK(feature_dim=1024, pooling="avg", max_iterations=5, scale=150.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"pointnetlk_{modality}.pth"
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for template, source, gt in train_loader:
            template, source, gt = template.to(device), source.to(device), gt.to(device)
            optimizer.zero_grad()
            _, aligned = model(template, source)
            target = model.apply_transform(source, torch.linalg.inv(gt))
            loss = torch.mean((aligned - target) ** 2)
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for template, source, gt in val_loader:
                template, source, gt = template.to(device), source.to(device), gt.to(device)
                _, aligned = model(template, source)
                target = model.apply_transform(source, torch.linalg.inv(gt))
                val_losses.append(torch.mean((aligned - target) ** 2).item())

        val_mse = float(np.mean(val_losses))
        scheduler.step(val_mse)
        if val_mse < best_val:
            best_val = val_mse
            torch.save(model.state_dict(), ckpt_path)
        if epoch % 10 == 0 or epoch == 1:
            print(f"[{modality}] Epoch {epoch:02d}/{epochs} | train MSE: {np.mean(tr_losses):.3f} | val MSE: {val_mse:.3f}", flush=True)


def evaluate_2x2(device: str = "cuda"):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    targets = np.load(DATA_DIR / "targets.npy")
    fiducials = np.load(DATA_DIR / "fiducials.npy")
    template_np = np.load(DATA_DIR / "template.npy")
    template = torch.from_numpy(template_np.T.copy()).unsqueeze(0).to(device)

    summary = []
    all_trials = []

    for modality in ("sweep", "sparse"):
        model = PointNetLK(feature_dim=1024, pooling="avg", max_iterations=25, scale=150.0).to(device)
        model.load_state_dict(torch.load(CKPT_DIR / f"pointnetlk_{modality}.pth", map_location=device, weights_only=True))
        model.eval()

        with np.load(DATA_DIR / f"test_{modality}.npz") as data:
            sources = data["source"]
            meas_fids = data["measured_fiducials"]
            gts = data["ground_truth"]

        for idx in range(len(gts)):
            T_gt = gts[idx]
            T_4pt = register_four_points(meas_fids[idx], fiducials)
            src_t = torch.from_numpy(sources[idx].T.copy()).unsqueeze(0).to(device)
            with torch.no_grad():
                T_pnlk = model(template, src_t)[0][0].cpu().numpy()

            for method, T_est in (("Four known points", T_4pt), ("PointNetLK", T_pnlk)):
                tre = compute_tre(targets, T_est, T_gt)
                cord_tre = compute_tre(targets[:3], T_est, T_gt)
                rot_err, trans_err = pose_errors(T_est, T_gt)
                all_trials.append({
                    "modality": modality, "trial": idx, "method": method,
                    "tre_mm": tre, "cord_tre_mm": cord_tre,
                    "rot_deg": rot_err, "trans_mm": trans_err,
                    "success_10mm": int(tre < 10.0),
                })

        for method in ("Four known points", "PointNetLK"):
            sub = [r for r in all_trials if r["modality"] == modality and r["method"] == method]
            summary.append({
                "modality": modality, "method": method, "n": len(sub),
                "tre_mean_mm": float(np.mean([r["tre_mm"] for r in sub])),
                "tre_std_mm": float(np.std([r["tre_mm"] for r in sub])),
                "cord_tre_mean_mm": float(np.mean([r["cord_tre_mm"] for r in sub])),
                "rot_mean_deg": float(np.mean([r["rot_deg"] for r in sub])),
                "trans_mean_mm": float(np.mean([r["trans_mm"] for r in sub])),
                "success_rate": float(np.mean([r["success_10mm"] for r in sub])),
            })

    with (RESULTS_DIR / "summary_2x2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)

    print("\n=== 2x2 COMPARISON MATRIX ===")
    print(json.dumps(summary, indent=2))
    return summary


def evaluate_basin_of_attraction(device: str = "cuda"):
    """Study convergence basin across initial misalignment bounds (5..35 deg, 5..30 mm)."""
    targets = np.load(DATA_DIR / "targets.npy")
    template_np = np.load(DATA_DIR / "template.npy")
    template = torch.from_numpy(template_np.T.copy()).unsqueeze(0).to(device)
    pool = sample_exposed_surface(25000, seed=999)
    tree = cKDTree(pool)

    rows = []
    for modality in ("sweep", "sparse"):
        model = PointNetLK(feature_dim=1024, pooling="avg", max_iterations=25, scale=150.0).to(device)
        model.load_state_dict(torch.load(CKPT_DIR / f"pointnetlk_{modality}.pth", map_location=device, weights_only=True))
        model.eval()

        for rot_lim, trans_lim in ((5.0, 5.0), (15.0, 10.0), (25.0, 20.0), (35.0, 30.0)):
            rng = np.random.default_rng(777)
            tres_pnlk, tres_4pt = [], []
            for _ in range(20):
                scan = simulate_sweep(pool, tree, rng=rng) if modality == "sweep" else simulate_sparse(pool, rng=rng)
                T_gt = random_rigid_transform(rot_lim, trans_lim, rng=rng)
                src = apply_pose_and_noise(scan, T_gt, TIP_RMS_3D_MM, rng=rng)
                meas_fid = apply_pose_and_noise(LAB_FIDUCIALS_MM, T_gt, TIP_RMS_3D_MM, rng=rng)

                T_4pt = register_four_points(meas_fid, LAB_FIDUCIALS_MM)
                with torch.no_grad():
                    T_pnlk = model(template, torch.from_numpy(src.T.copy()).unsqueeze(0).to(device))[0][0].cpu().numpy()

                tres_4pt.append(compute_tre(targets, T_4pt, T_gt))
                tres_pnlk.append(compute_tre(targets, T_pnlk, T_gt))

            rows.append({
                "modality": modality, "rot_limit_deg": rot_lim, "trans_limit_mm": trans_lim,
                "pnlk_tre_mean_mm": float(np.mean(tres_pnlk)),
                "pnlk_success_rate": float(np.mean(np.array(tres_pnlk) < 10.0)),
                "four_pt_tre_mean_mm": float(np.mean(tres_4pt)),
            })

    with (RESULTS_DIR / "basin_of_attraction.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\n=== BASIN OF ATTRACTION ===")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {dev}")
    generate_dataset(DATA_DIR, train_count=600, val_count=60, test_count=30)
    train_modality("sweep", epochs=50, device=dev)
    train_modality("sparse", epochs=50, device=dev)
    evaluate_2x2(device=dev)
    evaluate_basin_of_attraction(device=dev)
