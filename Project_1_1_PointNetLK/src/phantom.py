"""Digital twin loading, real laboratory fiducials, and TRE clinical targets."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

PHANTOM_STL_DIR = Path(__file__).resolve().parents[2] / "Modello Phantom"

# Exact 4 physical registration screws from MJC12N_registration/mujoco_connector.py (mm)
LAB_FIDUCIALS_MM = np.array(
    [
        [2.5, -65.0, 82.5],    # vite centrale lato sinistro
        [50.0, -65.0, 77.5],   # vite laterale lato sinistro verso l'utente
        [50.0, 25.0, 50.0],    # vite centrale staffa centrale
        [42.5, 102.5, 27.5],   # vite laterale lato destro in basso
    ],
    dtype=np.float32,
)

# Exposed internal anatomy accessible after removing outer shell and pink skin
EXPOSED_PARTS = (
    "Prototipo_Muscoli_SX.stl",
    "Prototipo_Muscoli_DX.stl",
    "Prototipo_Flessori Spinali.stl",
    "Prototipo_Vertebra C3.stl",
    "Prototipo_Vertebra C4.stl",
    "Prototipo_Vertebra C5.stl",
)

SPINAL_CORD_MESH = "Prototipo_Midollo Parte Esterna.stl"


@lru_cache(maxsize=None)
def load_mesh(filename: str) -> trimesh.Trimesh:
    """Load an STL mesh from Modello Phantom in native millimetres."""
    path = PHANTOM_STL_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing STL mesh: {path}")
    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        raise ValueError(f"Invalid mesh: {path}")
    return mesh


def sample_exposed_surface(num_points: int, seed: int = 42) -> np.ndarray:
    """Area-weighted uniform surface sampling across all exposed anatomical parts."""
    rng = np.random.default_rng(seed)
    meshes = [load_mesh(name) for name in EXPOSED_PARTS]
    areas = np.array([m.area for m in meshes], dtype=np.float64)
    counts = rng.multinomial(num_points, areas / areas.sum())
    chunks = []
    for mesh, n in zip(meshes, counts):
        if n > 0:
            pts, _ = trimesh.sample.sample_surface(mesh, int(n), seed=rng)
            chunks.append(np.asarray(pts, dtype=np.float32))
    points = np.vstack(chunks)
    return points[rng.permutation(len(points))]


@lru_cache(maxsize=1)
def get_evaluation_targets(num_targets: int = 20, seed: int = 2026) -> np.ndarray:
    """Return TRE evaluation targets; index 0-2 lie near/on the spinal cord."""
    cord = load_mesh(SPINAL_CORD_MESH)
    verts = np.asarray(cord.vertices, dtype=np.float32)
    centre = verts.mean(axis=0)
    # Central spinal cord target + cranial/caudal cord targets
    order = np.argsort(verts[:, 1])
    cord_targets = np.vstack(
        [
            verts[np.argmin(np.linalg.norm(verts - centre, axis=1))],
            verts[order[len(order) // 4]],
            verts[order[3 * len(order) // 4]],
        ]
    )
    surface_targets = sample_exposed_surface(num_targets - len(cord_targets), seed=seed)
    return np.vstack([cord_targets, surface_targets]).astype(np.float32)
