"""Interactive Streamlit web dashboard for Project 1.1 (PointNetLK Cervical Phantom Registration).

Renders actual STL mesh surfaces (Mesh3d) instead of just point clouds
so the anatomy is immediately recognizable.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import trimesh
from scipy.spatial import cKDTree

from src.baseline import register_four_points
from src.dataset import (
    TIP_RMS_3D_MM,
    apply_pose_and_noise,
    random_rigid_transform,
    simulate_sparse,
    simulate_sweep,
)
from src.metrics import compute_tre, pose_errors
from src.phantom import (
    EXPOSED_PARTS,
    LAB_FIDUCIALS_MM,
    SPINAL_CORD_MESH,
    load_mesh,
    sample_exposed_surface,
)
from src.pointnetlk import PointNetLK

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# Colour palette for anatomical parts
PART_COLORS = {
    "Prototipo_Muscoli_SX.stl":       "rgb(205, 92, 92)",    # rosso muscolo
    "Prototipo_Muscoli_DX.stl":       "rgb(220, 110, 110)",   # rosso chiaro
    "Prototipo_Flessori Spinali.stl":  "rgb(178, 34, 34)",    # rosso scuro
    "Prototipo_Vertebra C3.stl":       "rgb(255, 228, 181)",   # beige osso
    "Prototipo_Vertebra C4.stl":       "rgb(245, 222, 179)",   # wheat
    "Prototipo_Vertebra C5.stl":       "rgb(222, 184, 135)",   # tan
    SPINAL_CORD_MESH:                  "rgb(255, 215, 0)",     # gold midollo
}

PART_LABELS = {
    "Prototipo_Muscoli_SX.stl":       "Muscoli SX",
    "Prototipo_Muscoli_DX.stl":       "Muscoli DX",
    "Prototipo_Flessori Spinali.stl":  "Flessori Spinali",
    "Prototipo_Vertebra C3.stl":       "Vertebra C3",
    "Prototipo_Vertebra C4.stl":       "Vertebra C4",
    "Prototipo_Vertebra C5.stl":       "Vertebra C5",
    SPINAL_CORD_MESH:                  "Midollo Spinale",
}

st.set_page_config(page_title="Progetto 1.1 — PointNetLK Registration", layout="wide")


@st.cache_resource
def load_assets():
    template = np.load(DATA_DIR / "template.npy")
    targets = np.load(DATA_DIR / "targets.npy")
    fiducials = np.load(DATA_DIR / "fiducials.npy")
    pool = sample_exposed_surface(25000, seed=123)
    tree = cKDTree(pool)

    models = {}
    for mod in ("sweep", "sparse"):
        m = PointNetLK(feature_dim=1024, pooling="avg", max_iterations=25, scale=150.0)
        ckpt = CKPT_DIR / f"pointnetlk_{mod}.pth"
        if ckpt.is_file():
            m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        models[mod] = m
    return template, targets, fiducials, pool, tree, models


@st.cache_resource
def load_meshes_for_viz():
    """Load all STL meshes and extract vertex/face arrays for Mesh3d rendering."""
    mesh_data = {}
    all_parts = list(EXPOSED_PARTS) + [SPINAL_CORD_MESH]
    for name in all_parts:
        try:
            m = load_mesh(name)
            verts = np.asarray(m.vertices, dtype=np.float32)
            faces = np.asarray(m.faces, dtype=np.int32)
            mesh_data[name] = (verts, faces)
        except FileNotFoundError:
            pass
    return mesh_data


def transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def add_mesh_traces(fig, mesh_data, opacity=0.65, show_legend=True):
    """Add Mesh3d traces for each anatomical part."""
    for name, (verts, faces) in mesh_data.items():
        color = PART_COLORS.get(name, "rgb(180, 180, 180)")
        label = PART_LABELS.get(name, name)
        fig.add_trace(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=color,
            opacity=opacity,
            name=label,
            showlegend=show_legend,
            flatshading=True,
            lighting=dict(ambient=0.5, diffuse=0.7, specular=0.3, roughness=0.4),
            lightposition=dict(x=100, y=200, z=300),
        ))


st.title("Progetto 1.1 — Registrazione PointNetLK su Phantom Cervicale")

if not (DATA_DIR / "template.npy").is_file():
    st.error("Dataset non trovato. Esegui prima `python run_experiment.py`.")
    st.stop()

template, targets, fiducials, pool, tree, models = load_assets()
mesh_data = load_meshes_for_viz()

tab1, tab2, tab3, tab4 = st.tabs([
    "🏥 Anatomia Phantom",
    "🎯 Registrazione Interattiva",
    "📊 Benchmark 2×2 e Bacino",
    "ℹ️ Info Progetto",
])

# ── TAB 1: Pure anatomy viewer ──────────────────────────────────────────────
with tab1:
    st.subheader("Modello 3D del Phantom Cervicale")
    st.markdown("""
    Questa vista mostra le **superfici reali delle mesh STL** del phantom:
    - 🔴 **Muscoli** (SX, DX, Flessori Spinali) — anatomia esposta di tessuto molle
    - 🟤 **Vertebre** (C3, C4, C5) — anatomia ossea esposta
    - 🟡 **Midollo Spinale** — target clinico critico per il TRE
    - ⭐ **Target TRE** — 20 punti di valutazione (3 sul midollo)
    - 🔷 **Fiduciali laboratorio** — 4 viti fisiche per la registrazione baseline
    """)

    col_opt, _ = st.columns([1, 3])
    with col_opt:
        mesh_opacity = st.slider("Opacità mesh", 0.1, 1.0, 0.65, 0.05, key="anat_op")
        show_targets_anat = st.checkbox("Mostra target TRE", value=True, key="anat_tgt")
        show_fiducials_anat = st.checkbox("Mostra fiduciali", value=True, key="anat_fid")
        show_template_pts = st.checkbox("Mostra template 2048 punti", value=False, key="anat_tpl")

    fig_anat = go.Figure()
    add_mesh_traces(fig_anat, mesh_data, opacity=mesh_opacity)

    if show_targets_anat:
        # Spinal cord targets (first 3)
        fig_anat.add_trace(go.Scatter3d(
            x=targets[:3, 0], y=targets[:3, 1], z=targets[:3, 2],
            mode="markers", name="Target Midollo (3)",
            marker=dict(size=7, color="gold", symbol="diamond",
                        line=dict(width=1, color="black")),
        ))
        # Other targets
        fig_anat.add_trace(go.Scatter3d(
            x=targets[3:, 0], y=targets[3:, 1], z=targets[3:, 2],
            mode="markers", name="Target Superficie (17)",
            marker=dict(size=5, color="orange", symbol="circle",
                        line=dict(width=0.5, color="black")),
        ))

    if show_fiducials_anat:
        fig_anat.add_trace(go.Scatter3d(
            x=fiducials[:, 0], y=fiducials[:, 1], z=fiducials[:, 2],
            mode="markers+text", name="Fiduciali Lab (4 viti)",
            text=[f"F{i+1}" for i in range(len(fiducials))],
            textposition="top center",
            marker=dict(size=8, color="dodgerblue", symbol="cross",
                        line=dict(width=1, color="navy")),
        ))

    if show_template_pts:
        fig_anat.add_trace(go.Scatter3d(
            x=template[:, 0], y=template[:, 1], z=template[:, 2],
            mode="markers", name="Template 2048 pts",
            marker=dict(size=1.5, color="white", opacity=0.4),
        ))

    fig_anat.update_layout(
        height=750,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            aspectmode="data",
            xaxis_title="X (mm)", yaxis_title="Y (mm)", zaxis_title="Z (mm)",
            bgcolor="rgb(20, 20, 30)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        paper_bgcolor="rgb(14, 17, 23)",
        font_color="white",
    )
    st.plotly_chart(fig_anat, use_container_width=True)


# ── TAB 2: Interactive registration ─────────────────────────────────────────
with tab2:
    st.subheader("Registrazione: Baseline 4-Punti vs PointNetLK")
    col_ctrl, col_viz = st.columns([1, 3])
    with col_ctrl:
        st.markdown("#### Controlli Prova")
        modality = st.radio("Modalità acquisizione", ["sparse", "sweep"], horizontal=True)
        source_mode = st.radio("Origine dati", ["Test set salvato", "Simulazione live"])

        if source_mode == "Test set salvato":
            trial_idx = st.slider("Indice prova test", 0, 29, 0)
            with np.load(DATA_DIR / f"test_{modality}.npz") as d:
                scan_polaris = d["source"][trial_idx]
                meas_fids = d["measured_fiducials"][trial_idx]
                T_gt = d["ground_truth"][trial_idx]
        else:
            rot_deg = st.slider("Rotazione max (°)", 0.0, 40.0, 20.0, 1.0)
            trans_mm = st.slider("Traslazione max (mm)", 0.0, 35.0, 15.0, 1.0)
            noise_rms = st.slider("Rumore Polaris RMS (mm)", 0.0, 0.50, TIP_RMS_3D_MM, 0.05)
            seed = st.number_input("Seed casuale", min_value=0, max_value=9999, value=42)
            rng = np.random.default_rng(int(seed))
            scan_phantom = simulate_sweep(pool, tree, rng=rng) if modality == "sweep" else simulate_sparse(pool, rng=rng)
            T_gt = random_rigid_transform(rot_deg, trans_mm, rng=rng)
            scan_polaris = apply_pose_and_noise(scan_phantom, T_gt, noise_rms, rng=rng)
            meas_fids = apply_pose_and_noise(LAB_FIDUCIALS_MM, T_gt, noise_rms, rng=rng)

        T_4pt = register_four_points(meas_fids, fiducials)
        with torch.no_grad():
            t_ten = torch.from_numpy(template.T.copy()).unsqueeze(0)
            s_ten = torch.from_numpy(scan_polaris.T.copy()).unsqueeze(0)
            T_pnlk = models[modality](t_ten, s_ten)[0][0].numpy()

        aligned_4pt = transform_points(scan_polaris, T_4pt)
        aligned_pnlk = transform_points(scan_polaris, T_pnlk)

        st.markdown("---")
        st.markdown("**Errori sulla prova corrente:**")
        for name, T_est in (("Baseline 4 punti", T_4pt), ("PointNetLK", T_pnlk)):
            tre = compute_tre(targets, T_est, T_gt)
            cord_tre = compute_tre(targets[:3], T_est, T_gt)
            rot_e, tr_e = pose_errors(T_est, T_gt)
            st.metric(f"{name} — TRE", f"{tre:.2f} mm",
                      delta=f"Midollo: {cord_tre:.2f} mm", delta_color="off")
            st.caption(f"Rot: {rot_e:.2f}° | Trasl: {tr_e:.2f} mm")

    with col_viz:
        c1, c2, c3, c4 = st.columns(4)
        show_mesh_bg = c1.checkbox("Mesh anatomia", value=True, key="reg_mesh")
        show_init = c2.checkbox("Scansione iniziale", value=True, key="reg_init")
        show_4pt = c3.checkbox("Allineato Baseline", value=True, key="reg_4pt")
        show_pnlk = c4.checkbox("Allineato PointNetLK", value=True, key="reg_pnlk")

        fig = go.Figure()

        # Background anatomy mesh (semi-transparent)
        if show_mesh_bg:
            add_mesh_traces(fig, mesh_data, opacity=0.25, show_legend=True)

        # Scan and aligned points
        if show_init:
            fig.add_trace(go.Scatter3d(
                x=scan_polaris[:, 0], y=scan_polaris[:, 1], z=scan_polaris[:, 2],
                mode="markers", name="Scansione iniziale (Polaris)",
                marker=dict(size=4, color="crimson", opacity=0.85),
            ))
        if show_4pt:
            fig.add_trace(go.Scatter3d(
                x=aligned_4pt[:, 0], y=aligned_4pt[:, 1], z=aligned_4pt[:, 2],
                mode="markers", name="Allineato: Baseline 4 punti",
                marker=dict(size=4, color="limegreen"),
            ))
        if show_pnlk:
            fig.add_trace(go.Scatter3d(
                x=aligned_pnlk[:, 0], y=aligned_pnlk[:, 1], z=aligned_pnlk[:, 2],
                mode="markers", name="Allineato: PointNetLK",
                marker=dict(size=4, color="dodgerblue"),
            ))

        # Always show targets
        fig.add_trace(go.Scatter3d(
            x=targets[:3, 0], y=targets[:3, 1], z=targets[:3, 2],
            mode="markers", name="Target Midollo",
            marker=dict(size=6, color="gold", symbol="diamond"),
        ))

        fig.update_layout(
            height=700,
            margin=dict(l=0, r=0, t=30, b=0),
            scene=dict(
                aspectmode="data",
                xaxis_title="X (mm)", yaxis_title="Y (mm)", zaxis_title="Z (mm)",
                bgcolor="rgb(20, 20, 30)",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
            paper_bgcolor="rgb(14, 17, 23)",
            font_color="white",
        )
        st.plotly_chart(fig, use_container_width=True)


# ── TAB 3: Benchmark ────────────────────────────────────────────────────────
with tab3:
    st.subheader("Matrice di confronto 2×2 (Test Set: 30 prove)")
    summary_path = RESULTS_DIR / "summary_2x2.csv"
    basin_path = RESULTS_DIR / "basin_of_attraction.csv"

    if summary_path.is_file():
        df_sum = pd.read_csv(summary_path)
        st.dataframe(df_sum, use_container_width=True)
        fig_bar = px.bar(
            df_sum, x="modality", y="tre_mean_mm", color="method", barmode="group",
            error_y="tre_std_mm", title="TRE medio (mm) per modalità e metodo",
            labels={"modality": "Modalità", "tre_mean_mm": "TRE medio (mm)", "method": "Metodo"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    if basin_path.is_file():
        st.subheader("Bacino di convergenza (Disallineamento iniziale)")
        df_basin = pd.read_csv(basin_path)
        df_basin["bound"] = df_basin.apply(
            lambda r: f"±{int(r['rot_limit_deg'])}° / ±{int(r['trans_limit_mm'])}mm", axis=1
        )
        st.dataframe(df_basin, use_container_width=True)
        fig_basin = px.line(
            df_basin, x="bound", y="pnlk_tre_mean_mm", color="modality", markers=True,
            title="PointNetLK TRE medio al crescere del disallineamento iniziale",
            labels={"bound": "Limite iniziale", "pnlk_tre_mean_mm": "TRE medio PointNetLK (mm)"},
        )
        st.plotly_chart(fig_basin, use_container_width=True)


# ── TAB 4: Info ──────────────────────────────────────────────────────────────
with tab4:
    st.markdown("""
    ### Architettura del Progetto 1.1

    **Obiettivo:** confrontare la registrazione rigida basata su PointNetLK
    (correspondence-free) con il metodo baseline a 4 punti noti (SVD/Procrustes)
    su un phantom cervicale, misurando il TRE con target clinici sul midollo spinale.

    ---

    #### Superfici Esposte (6 mesh STL)
    | Parte | File | Tipo |
    |---|---|---|
    | Muscoli SX | `Prototipo_Muscoli_SX.stl` | Tessuto molle |
    | Muscoli DX | `Prototipo_Muscoli_DX.stl` | Tessuto molle |
    | Flessori Spinali | `Prototipo_Flessori Spinali.stl` | Tessuto molle |
    | Vertebra C3 | `Prototipo_Vertebra C3.stl` | Osso |
    | Vertebra C4 | `Prototipo_Vertebra C4.stl` | Osso |
    | Vertebra C5 | `Prototipo_Vertebra C5.stl` | Osso |

    #### Modalità di Acquisizione
    * **Sweep (256 punti):** patch connessa su singola superficie — simula uno striscio continuo del Polaris
    * **Sparse (35 punti):** punti sparsi casuali su tutta l'anatomia esposta — simula tocchi singoli non ordinati

    #### Fiduciali Laboratorio
    4 viti fisiche su `Scocca Interna`, coordinate estratte da `MJC12N_registration/mujoco_connector.py`.

    #### Target TRE
    20 target totali: 3 sul midollo spinale + 17 sulla superficie esposta.

    #### Pipeline
    1. Generazione dati sintetici (600 train / 60 val / 30 test)
    2. Training PointNetLK (50 epoche, GPU)
    3. Valutazione 2×2: (sweep/sparse) × (baseline/PointNetLK)
    4. Studio bacino di convergenza
    """)
