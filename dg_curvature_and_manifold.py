"""
dg_curvature_and_manifold_viz_fixed.py

- Robust, ready-to-run script for:
  * loading a filled pivot CSV (sensors x time) with index=moteid
  * row-wise standardization (each sensor's time-series)
  * k-NN neighborhoods between sensors
  * two curvature proxies:
      - eigenvalue-variance proxy (fast)
      - quadratic-fit mean & Gaussian curvature proxy (local quadratic on PCA plane)
  * 2D manifold embedding (Isomap; falls back to PCA if Isomap fails)
  * plots and CSV outputs

Edit:
  PIVOT_PATH -> path to your filled pivot (sensors x time) CSV
  K         -> neighborhood size (4-6 usually)
"""

import os
import numpy as np
import pandas as pd
from numpy.linalg import lstsq, eigh
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
import matplotlib.pyplot as plt

# ---------- user params ----------
PIVOT_PATH = "temperature_filled_matrix.csv"   # path to your filled pivot (index = moteid)
K = 5            # local neighborhood size (4-6 reasonable for ~18 sensors)
OUT_PREFIX = "dg_viz_fixed"
# ---------------------------------

# Helpers
def safe_n_components(max_c, samples, features):
    """Return a valid n_components for PCA: between 1 and min(samples, features, max_c)."""
    return max(1, min(max_c, samples, features))

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

# 1) Load pivot
pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print("Loaded pivot shape (sensors x time):", pivot.shape)

# 2) Standardize per sensor (row-wise z-score)
data = pivot.values.astype(float)  # shape (n_sensors, n_time)
n_sensors, n_time = data.shape
row_mean = data.mean(axis=1, keepdims=True)
row_std  = data.std(axis=1, ddof=0, keepdims=True)
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std

sensors = pivot.index.astype(str).tolist()

# 3) Build k-NN among sensors (each sensor is a point in time-dim)
k_use = min(K, max(1, n_sensors - 1))
nbrs = NearestNeighbors(n_neighbors=k_use, algorithm='auto').fit(data_scaled)
distances, indices = nbrs.kneighbors(data_scaled)  # indices shape (n_sensors, k_use)
print(f"Using K={k_use} neighbors. Computed neighbors for {n_sensors} sensors.")

# 4) Curvature proxy: eigenvalue-variance
def curvature_proxy_eigvar(data_array, neighbor_idx):
    curv = np.zeros(len(neighbor_idx))
    for i, nbrs_i in enumerate(neighbor_idx):
        pts = data_array[nbrs_i]   # (K, n_time)
        if pts.shape[0] < 2:
            curv[i] = 0.0
            continue
        # covariance across time-dim (columns)
        cov = np.cov(pts, rowvar=False)
        # eigenvalues
        ev = np.real(eigh(cov)[0])
        curv[i] = float(np.var(ev))
    return curv

# 5) Curvature proxy: quadratic-fit (mean & Gaussian curvature)
def curvature_quadric(data_array, neighbor_idx, max_pca_comp=6):
    n = len(neighbor_idx)
    mean_curv = np.zeros(n)
    gauss_curv = np.zeros(n)

    for i, nbrs_i in enumerate(neighbor_idx):
        pts = data_array[nbrs_i]   # (K, n_time)
        if pts.shape[0] < 3:
            mean_curv[i] = 0.0
            gauss_curv[i] = 0.0
            continue

        # center
        pts_centered = pts - pts.mean(axis=0, keepdims=True)
        n_samples = pts_centered.shape[0]
        n_features = pts_centered.shape[1]
        n_comp = safe_n_components(max_pca_comp, n_samples, n_features)

        pca = PCA(n_components=n_comp)
        try:
            scores = pca.fit_transform(pts_centered)  # (samples, n_comp)
        except Exception:
            # degenerate PCA; fallback to SVD-like numeric
            scores = pts_centered[:, :min(2, pts_centered.shape[1])]

        u = scores[:, 0]
        v = scores[:, 1] if scores.shape[1] > 1 else np.zeros_like(u)
        if scores.shape[1] > 2:
            h = scores[:, 2]
        else:
            # compute residual after projecting onto first 2 PCs (or 1)
            if scores.shape[1] == 1:
                comp0 = pca.components_[0] if hasattr(pca, 'components_') else np.zeros(n_features)
                recon = np.outer(scores[:, 0], comp0)
            else:
                if hasattr(pca, 'components_'):
                    recon = scores[:, :scores.shape[1]].dot(pca.components_[:scores.shape[1]])
                else:
                    recon = np.zeros_like(pts_centered)
            residuals = pts_centered - recon
            h = np.linalg.norm(residuals, axis=1)

        # center coords
        u = u - u.mean()
        v = v - v.mean()
        h = h - h.mean()

        # build quadratic basis and solve least squares
        G = np.column_stack([u**2, v**2, u*v, u, v, np.ones_like(u)])
        try:
            coef, *_ = lstsq(G, h, rcond=None)
        except Exception:
            mean_curv[i] = 0.0
            gauss_curv[i] = 0.0
            continue

        A, B, C, D, E, F = coef
        H = A + B
        Kgauss = 4.0 * A * B - C**2

        mean_curv[i] = float(H)
        gauss_curv[i] = float(Kgauss)

    return mean_curv, gauss_curv

# compute both curvature metrics
eigvar_curv = curvature_proxy_eigvar(data_scaled, indices)
mean_curv_quad, gauss_curv_quad = curvature_quadric(data_scaled, indices)

# assemble DataFrame
out_df = pd.DataFrame({
    'sensor': sensors,
    'eigvar_curvature': eigvar_curv,
    'mean_curvature_quad': mean_curv_quad,
    'gauss_curvature_quad': gauss_curv_quad
}).set_index('sensor').sort_values('eigvar_curvature', ascending=False)

# save CSV
ensure_dir("outputs")
out_csv = os.path.join("outputs", OUT_PREFIX + "_curvatures.csv")
out_df.to_csv(out_csv)
print("Saved curvature table to", out_csv)

# 6) 2D manifold embedding (Isomap); fallback to PCA 2D if Isomap fails
embedding2d = None
try:
    iso_neighbors = min(10, max(2, n_sensors - 1))
    iso = Isomap(n_components=2, n_neighbors=iso_neighbors)
    embedding2d = iso.fit_transform(data_scaled)
    print("Isomap embedding computed with neighbors=", iso_neighbors)
except Exception as e:
    print("Isomap failed, falling back to PCA 2D. Error:", e)
    pca2 = PCA(n_components=2)
    embedding2d = pca2.fit_transform(data_scaled)

# plotting helpers
ensure_dir("outputs/plots")
def scatter_colored(coords, values, title, filename, annotate=True):
    plt.figure(figsize=(8,6))
    sc = plt.scatter(coords[:,0], coords[:,1], c=values, cmap='viridis', s=90, edgecolors='k', linewidths=0.4)
    plt.colorbar(sc, label=title)
    if annotate:
        for i, txt in enumerate(sensors):
            plt.annotate(txt, (coords[i,0], coords[i,1]), fontsize=8, xytext=(4,4), textcoords='offset points')
    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.tight_layout()
    outp = os.path.join("outputs", "plots", filename)
    plt.savefig(outp, dpi=150)
    plt.show()
    print("Saved:", outp)

# plots
scatter_colored(embedding2d, out_df['eigvar_curvature'].values,
                "Eigenvalue-variance curvature proxy (eigvar)", OUT_PREFIX + "_eigvar.png")

scatter_colored(embedding2d, out_df['mean_curvature_quad'].values,
                "Quadratic-fit mean curvature proxy (A+B)", OUT_PREFIX + "_mean_quad.png")

scatter_colored(embedding2d, out_df['gauss_curvature_quad'].values,
                "Quadratic-fit Gaussian curvature proxy", OUT_PREFIX + "_gauss_quad.png")

# 7) optional: save neighbor indices for inspection
neighbors_df = pd.DataFrame(indices, index=sensors, columns=[f"nbr_{i}" for i in range(indices.shape[1])])
neighbors_df.to_csv(os.path.join("outputs", OUT_PREFIX + "_neighbors.csv"))
print("Saved neighbor indices to", os.path.join("outputs", OUT_PREFIX + "_neighbors.csv"))

# 8) local quadratic illustration for a chosen sensor (0 by default)
def plot_local_quadratic(i_sensor, neighbor_idx, save_folder="outputs/plots"):
    ensure_dir(save_folder)
    nbrs_i = neighbor_idx[i_sensor]
    pts = data_scaled[nbrs_i]
    pts_centered = pts - pts.mean(axis=0, keepdims=True)

    n_samples = pts_centered.shape[0]
    n_features = pts_centered.shape[1]
    n_comp = safe_n_components(6, n_samples, n_features)
    pca = PCA(n_components=n_comp)
    try:
        scores = pca.fit_transform(pts_centered)
    except Exception:
        scores = pts_centered[:, :min(2, pts_centered.shape[1])]

    u = scores[:,0] - np.mean(scores[:,0])
    v = scores[:,1] - np.mean(scores[:,1]) if scores.shape[1] > 1 else np.zeros_like(u)
    if scores.shape[1] > 2:
        h = scores[:,2] - np.mean(scores[:,2])
    else:
        if scores.shape[1] == 1:
            comp0 = pca.components_[0] if hasattr(pca, 'components_') else np.zeros(n_features)
            recon = np.outer(scores[:, 0], comp0)
        else:
            if hasattr(pca, 'components_'):
                recon = scores[:, :scores.shape[1]].dot(pca.components_[:scores.shape[1]])
            else:
                recon = np.zeros_like(pts_centered)
        residuals = pts_centered - recon
        h = np.linalg.norm(residuals, axis=1)
        h = h - h.mean()

    # fit quadratic
    G = np.column_stack([u**2, v**2, u*v, u, v, np.ones_like(u)])
    coef, *_ = lstsq(G, h, rcond=None)
    A, B, C, D, E, F = coef

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(10,4))
    ax1 = fig.add_subplot(121)
    sc = ax1.scatter(u, v, c=h, cmap='coolwarm', s=80, edgecolors='k', linewidths=0.4)
    plt.colorbar(sc, ax=ax1)
    ax1.set_title(f"Sensor {sensors[i_sensor]} neighborhood (u,v) colored by h")
    ax1.set_xlabel("u (PC1)")
    ax1.set_ylabel("v (PC2)")

    uu = np.linspace(u.min(), u.max(), 40)
    vv = np.linspace(v.min(), v.max(), 40)
    UU, VV = np.meshgrid(uu, vv)
    HH = A*UU**2 + B*VV**2 + C*UU*VV + D*UU + E*VV + F

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot_surface(UU, VV, HH, cmap='viridis', alpha=0.8, linewidth=0, antialiased=True)
    ax2.scatter(u, v, h, c='r', s=60)
    ax2.set_title(f"Quadratic fit (Sensor {sensors[i_sensor]})\nmean_curv~{A+B:.4g}, gauss~{4*A*B - C*C:.4g}")
    ax2.set_xlabel("u")
    ax2.set_ylabel("v")
    ax2.set_zlabel("h")
    plt.tight_layout()
    fname = os.path.join(save_folder, f"sensor_{sensors[i_sensor]}_local_quad.png")
    plt.savefig(fname, dpi=150)
    plt.show()
    print("Saved local quad plot to", fname)

# run local quad plot for sensor 0 (if exists)
if n_sensors > 0:
    plot_local_quadratic(0, indices)

print("\nDone. Outputs written to ./outputs/")
print(" - curvature CSV:", out_csv)
print(" - plots in ./outputs/plots/")
print(" - neighbors CSV:", os.path.join("outputs", OUT_PREFIX + "_neighbors.csv"))
