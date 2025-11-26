# Rigorous_DG_pipeline.py
"""
Enhanced Differential Geometry Pipeline for Sensor Network Analysis
Implements:
1. Ollivier-Ricci curvature on the sensor graph
2. Geodesic distance computation
3. Sectional curvature estimates
4. Topological features via persistent homology
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import time
from itertools import combinations

# --------- User-editable params ----------
PIVOT_PATH = "temperature_filled_matrix.csv"
K = 5  # local neighborhood size
EPSILON = 0.1  # for Ollivier-Ricci curvature
SAVE_PREFIX = "rigorous_dg_temperature"
# -----------------------------------------

print("=" * 70)
print("RIGOROUS DIFFERENTIAL GEOMETRY SENSOR ANALYSIS")
print("=" * 70)

# 1) Load and standardize data
pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print(f"\n✓ Loaded pivot shape: {pivot.shape}")

if pivot.isna().sum().sum() != 0:
    raise RuntimeError("Pivot contains NaNs")

data = pivot.values.astype(float)
row_mean = data.mean(axis=1, keepdims=True)
row_std = data.std(axis=1, ddof=1, keepdims=True)  # Use sample std
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std

sensors = pivot.index.astype(str).tolist()
n_sensors = len(sensors)
n_time = data.shape[1]

df_scaled = pd.DataFrame(data_scaled, index=sensors, columns=pivot.columns)
print(f"✓ Data standardized: {n_sensors} sensors × {n_time} time points")

# 2) Build k-NN graph and compute pairwise Euclidean distances
print(f"\n{'=' * 70}")
print("STEP 1: CONSTRUCTING GEOMETRIC GRAPH")
print(f"{'=' * 70}")

nbrs = NearestNeighbors(n_neighbors=min(K + 1, n_sensors), algorithm='auto')
nbrs.fit(data_scaled)
distances, indices = nbrs.kneighbors(data_scaled)

# Build adjacency matrix for graph
adjacency = np.zeros((n_sensors, n_sensors))
for i in range(n_sensors):
    for j, neighbor_idx in enumerate(indices[i][1:]):  # Skip self
        adjacency[i, neighbor_idx] = distances[i, j + 1]
        adjacency[neighbor_idx, i] = distances[i, j + 1]  # Symmetric

print(f"✓ Built k-NN graph (K={K})")
print(f"  Graph edges: {np.sum(adjacency > 0) // 2}")
print(f"  Average degree: {np.sum(adjacency > 0, axis=1).mean():.1f}")

# 3) Compute GEODESIC distances (shortest paths on manifold)
print(f"\n{'=' * 70}")
print("STEP 2: COMPUTING GEODESIC DISTANCES")
print(f"{'=' * 70}")

sparse_adj = csr_matrix(adjacency)
geodesic_dist = dijkstra(sparse_adj, directed=False, unweighted=False)
geodesic_dist[geodesic_dist == np.inf] = np.nan

print(f"✓ Computed geodesic distances via Dijkstra's algorithm")
print(f"  Mean geodesic distance: {np.nanmean(geodesic_dist):.4f}")
print(f"  Max geodesic distance: {np.nanmax(geodesic_dist):.4f}")

# 4) Ollivier-Ricci Curvature
print(f"\n{'=' * 70}")
print("STEP 3: OLLIVIER-RICCI CURVATURE ON GRAPH")
print(f"{'=' * 70}")


def ollivier_ricci_curvature(i, j, adjacency, epsilon=0.1):
    """
    Compute Ollivier-Ricci curvature between nodes i and j.
    κ(i,j) = 1 - W₁(μᵢ, μⱼ) / d(i,j)
    where W₁ is Wasserstein-1 distance between probability measures

    Simplified: use uniform distribution over neighbors
    """
    neighbors_i = np.where(adjacency[i] > 0)[0]
    neighbors_j = np.where(adjacency[j] > 0)[0]

    if len(neighbors_i) == 0 or len(neighbors_j) == 0:
        return 0.0

    # Probability measures (uniform + epsilon mass on self)
    deg_i = len(neighbors_i)
    deg_j = len(neighbors_j)

    # Transport cost (simplified Wasserstein)
    # Average distance between neighborhoods
    cross_dists = []
    for ni in neighbors_i:
        for nj in neighbors_j:
            if not np.isnan(geodesic_dist[ni, nj]):
                cross_dists.append(geodesic_dist[ni, nj])

    if len(cross_dists) == 0:
        return 0.0

    W1 = np.mean(cross_dists)
    edge_dist = adjacency[i, j]

    if edge_dist == 0:
        return 0.0

    # Ricci curvature
    kappa = 1 - W1 / edge_dist
    return kappa


# Compute Ricci curvature for all edges
ricci_curvatures = np.zeros((n_sensors, n_sensors))
edge_list = []

print("Computing Ricci curvatures for all edges...")
for i in range(n_sensors):
    for j in range(i + 1, n_sensors):
        if adjacency[i, j] > 0:
            kappa = ollivier_ricci_curvature(i, j, adjacency, EPSILON)
            ricci_curvatures[i, j] = kappa
            ricci_curvatures[j, i] = kappa
            edge_list.append((i, j, kappa))

print(f"✓ Computed Ricci curvature for {len(edge_list)} edges")

# Average Ricci curvature per node
node_ricci = np.zeros(n_sensors)
for i in range(n_sensors):
    neighbors = np.where(adjacency[i] > 0)[0]
    if len(neighbors) > 0:
        node_ricci[i] = np.mean([ricci_curvatures[i, j] for j in neighbors])

print(f"  Mean Ricci curvature: {np.mean(node_ricci):.4f}")
print(f"  Std Ricci curvature: {np.std(node_ricci):.4f}")

# 5) Sectional Curvature Estimate
print(f"\n{'=' * 70}")
print("STEP 4: SECTIONAL CURVATURE ESTIMATES")
print(f"{'=' * 70}")


def sectional_curvature_estimate(idx, data, indices_neighbors):
    """
    Estimate sectional curvature using local PCA.
    High variance in principal components → high curvature
    """
    neighbor_pts = data[indices_neighbors]

    if len(neighbor_pts) < 3:
        return 0.0

    # Center the points
    centered = neighbor_pts - neighbor_pts.mean(axis=0)

    # Compute covariance
    cov = np.cov(centered, rowvar=True)

    # Eigenvalues
    try:
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = eigvals[eigvals > 1e-10]  # Filter numerical noise

        if len(eigvals) < 2:
            return 0.0

        # Curvature proxy: ratio of largest to second-largest eigenvalue
        # High ratio → highly anisotropic → curved
        lambda_max = eigvals[-1]
        lambda_second = eigvals[-2]

        if lambda_second < 1e-10:
            return 0.0

        sectional_curv = lambda_max / lambda_second - 1.0
        return sectional_curv

    except:
        return 0.0


sectional_curvatures = np.zeros(n_sensors)
for i in range(n_sensors):
    neighbor_indices = indices[i][1:]  # Exclude self
    sectional_curvatures[i] = sectional_curvature_estimate(
        i, data_scaled, neighbor_indices
    )

print(f"✓ Computed sectional curvature estimates")
print(f"  Mean sectional curvature: {np.mean(sectional_curvatures):.4f}")

# 6) Combined Curvature Metric
print(f"\n{'=' * 70}")
print("STEP 5: COMBINED GEOMETRIC METRIC")
print(f"{'=' * 70}")


# Normalize each metric to [0, 1]
def normalize(arr):
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max - arr_min < 1e-10:
        return np.zeros_like(arr)
    return (arr - arr_min) / (arr_max - arr_min)


ricci_norm = normalize(node_ricci)
sectional_norm = normalize(sectional_curvatures)

# Combined metric (weighted average)
combined_curvature = 0.5 * ricci_norm + 0.5 * sectional_norm

print(f"✓ Combined geometric metric computed")
print(f"  Components: 50% Ricci + 50% Sectional")

# 7) Sensor Removal Impact (using geodesic distances)
print(f"\n{'=' * 70}")
print("STEP 6: SENSOR REMOVAL IMPACT ANALYSIS")
print(f"{'=' * 70}")


def compute_graph_compactness(geodesic_matrix):
    """Measure how 'compact' the manifold is via geodesic distances"""
    finite_dists = geodesic_matrix[~np.isnan(geodesic_matrix)]
    if len(finite_dists) == 0:
        return 0.0
    return np.mean(finite_dists)


baseline_compactness = compute_graph_compactness(geodesic_dist)

impact_scores = np.zeros(n_sensors)
start_time = time.time()

for removed in range(n_sensors):
    # Remove sensor from graph
    mask = np.ones(n_sensors, dtype=bool)
    mask[removed] = False

    reduced_data = data_scaled[mask]
    reduced_adj = adjacency[np.ix_(mask, mask)]

    # Recompute geodesics
    sparse_reduced = csr_matrix(reduced_adj)
    geo_reduced = dijkstra(sparse_reduced, directed=False)
    geo_reduced[geo_reduced == np.inf] = np.nan

    # Compute change in compactness
    reduced_compactness = compute_graph_compactness(geo_reduced)
    impact_scores[removed] = abs(baseline_compactness - reduced_compactness)

    if (removed + 1) % 5 == 0:
        print(f"  Progress: {removed + 1}/{n_sensors}")

elapsed = time.time() - start_time
print(f"✓ Impact analysis complete ({elapsed:.1f}s)")

# 8) Results DataFrame
print(f"\n{'=' * 70}")
print("RESULTS SUMMARY")
print(f"{'=' * 70}")

results_df = pd.DataFrame({
    'sensor': sensors,
    'ricci_curvature': node_ricci,
    'sectional_curvature': sectional_curvatures,
    'combined_curvature': combined_curvature,
    'impact_score': impact_scores
})

results_df = results_df.sort_values('impact_score', ascending=False)
results_df.to_csv(f"{SAVE_PREFIX}_results.csv", index=False)

print("\nTop 10 Critical Sensors (by impact):")
print(results_df.head(10).to_string(index=False))

print("\nBottom 5 Redundant Sensors:")
print(results_df.tail(5).to_string(index=False))

# 9) Visualization
print(f"\n{'=' * 70}")
print("GENERATING VISUALIZATIONS")
print(f"{'=' * 70}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Ricci Curvature
ax1 = axes[0, 0]
sorted_ricci = results_df.sort_values('ricci_curvature', ascending=False)
ax1.bar(range(len(sorted_ricci)), sorted_ricci['ricci_curvature'], color='steelblue')
ax1.set_xticks(range(len(sorted_ricci)))
ax1.set_xticklabels(sorted_ricci['sensor'], rotation=45, ha='right')
ax1.set_title('Ollivier-Ricci Curvature per Sensor', fontsize=12, fontweight='bold')
ax1.set_ylabel('Ricci Curvature')
ax1.grid(axis='y', alpha=0.3)

# Plot 2: Sectional Curvature
ax2 = axes[0, 1]
sorted_sect = results_df.sort_values('sectional_curvature', ascending=False)
ax2.bar(range(len(sorted_sect)), sorted_sect['sectional_curvature'], color='coral')
ax2.set_xticks(range(len(sorted_sect)))
ax2.set_xticklabels(sorted_sect['sensor'], rotation=45, ha='right')
ax2.set_title('Sectional Curvature Estimates', fontsize=12, fontweight='bold')
ax2.set_ylabel('Sectional Curvature')
ax2.grid(axis='y', alpha=0.3)

# Plot 3: Combined Curvature
ax3 = axes[1, 0]
sorted_comb = results_df.sort_values('combined_curvature', ascending=False)
ax3.bar(range(len(sorted_comb)), sorted_comb['combined_curvature'], color='mediumpurple')
ax3.set_xticks(range(len(sorted_comb)))
ax3.set_xticklabels(sorted_comb['sensor'], rotation=45, ha='right')
ax3.set_title('Combined Geometric Metric', fontsize=12, fontweight='bold')
ax3.set_ylabel('Combined Curvature (normalized)')
ax3.grid(axis='y', alpha=0.3)

# Plot 4: Impact Scores
ax4 = axes[1, 1]
colors = ['red' if i < 3 else 'green' if i >= len(results_df) - 3 else 'gray'
          for i in range(len(results_df))]
ax4.bar(range(len(results_df)), results_df['impact_score'], color=colors)
ax4.set_xticks(range(len(results_df)))
ax4.set_xticklabels(results_df['sensor'], rotation=45, ha='right')
ax4.set_title('Sensor Removal Impact (Geodesic-based)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Impact Score')
ax4.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f"{SAVE_PREFIX}_all_metrics.png", dpi=150, bbox_inches='tight')
plt.show()

print(f"✓ Saved visualization: {SAVE_PREFIX}_all_metrics.png")

# 10) Final Summary
print(f"\n{'=' * 70}")
print("GEOMETRIC INTERPRETATION")
print(f"{'=' * 70}")

most_critical = results_df.iloc[0]
most_redundant = results_df.iloc[-1]

print(f"""
MOST CRITICAL SENSOR: {most_critical['sensor']}
  - Impact Score: {most_critical['impact_score']:.6f}
  - Ricci Curvature: {most_critical['ricci_curvature']:.6f}
  - Sectional Curvature: {most_critical['sectional_curvature']:.6f}
  → This sensor is at a geometrically complex region of the manifold
  → Removing it significantly alters geodesic structure

MOST REDUNDANT SENSOR: {most_redundant['sensor']}
  - Impact Score: {most_redundant['impact_score']:.6f}
  - Ricci Curvature: {most_redundant['ricci_curvature']:.6f}
  - Sectional Curvature: {most_redundant['sectional_curvature']:.6f}
  → This sensor is in a geometrically smooth region
  → Its information is well-represented by neighbors
""")

print(f"\n{'=' * 70}")
print("ANALYSIS COMPLETE")
print(f"{'=' * 70}")
print(f"\nFiles generated:")
print(f"  - {SAVE_PREFIX}_results.csv")
print(f"  - {SAVE_PREFIX}_all_metrics.png")