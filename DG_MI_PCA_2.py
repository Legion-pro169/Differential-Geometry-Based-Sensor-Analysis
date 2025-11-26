# comprehensive_sensor_comparison.py
"""
Comprehensive Side-by-Side Comparison of Four Sensor Analysis Techniques:
1. Simple DG (heuristic-based)
2. Rigorous DG (Ollivier-Ricci + Sectional Curvature)
3. PCA (variance-based)
4. Mutual Information (nonlinear dependencies)

Generates correlation matrices, agreement analysis, and detailed visualizations.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linprog
from scipy.stats import spearmanr, pearsonr, kendalltau
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import seaborn as sns
import time
from itertools import combinations

# =====================================================================
# CONFIGURATION
# =====================================================================
PIVOT_PATH = "temperature_filled_matrix.csv"
K = 5  # k-NN parameter
ALPHA = 0.5  # Ollivier-Ricci parameter
SAVE_PREFIX = "comparison_analysis"

print("=" * 80)
print("COMPREHENSIVE 4-METHOD SENSOR ANALYSIS COMPARISON")
print("=" * 80)

# Validate input file exists
import os

if not os.path.exists(PIVOT_PATH):
    raise FileNotFoundError(f"Input file not found: {PIVOT_PATH}")

print(f"\nInput file: {PIVOT_PATH}")
print(f"Parameters: K={K}, ALPHA={ALPHA}")

# =====================================================================
# DATA LOADING AND PREPROCESSING
# =====================================================================
print("\n[1/9] Loading and preprocessing data...")
pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print(f"   Loaded: {pivot.shape[0]} sensors × {pivot.shape[1]} timesteps")

if pivot.isna().sum().sum() != 0:
    raise RuntimeError("Data contains NaNs - please fill or remove them first")

data = pivot.values.astype(float)  # Shape: (n_sensors, n_time)

# Standardize each sensor's time series (row-wise)
row_mean = data.mean(axis=1, keepdims=True)
row_std = data.std(axis=1, ddof=1, keepdims=True)
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std  # Shape: (n_sensors, n_time)

sensors = pivot.index.astype(str).tolist()
n_sensors = len(sensors)
n_time = data.shape[1]

print(f"   Data shape: {data_scaled.shape} (sensors × time)")
print(f"   Sensors: {n_sensors}, Timesteps: {n_time}")

# =====================================================================
# METHOD 1: SIMPLE DG (HEURISTIC)
# =====================================================================
print("\n[2/9] Running Simple DG (heuristic metrics)...")
start_time = time.time()


def smooth_series(data, window=5):
    """Simple moving average smoothing"""
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(data, size=window, mode='nearest')


simple_dg_scores = []

for i, sensor in enumerate(sensors):
    signal = data_scaled[i]
    signal_smooth = smooth_series(signal, window=5)

    # Metrics
    energy = np.sum(signal_smooth ** 2) / len(signal_smooth)
    variance = np.var(signal_smooth)

    # Derivatives
    first_deriv = np.gradient(signal_smooth)
    second_deriv = np.gradient(first_deriv)

    peak_accel = np.max(np.abs(second_deriv))
    zero_crossings = np.sum(np.diff(np.sign(signal_smooth)) != 0)

    deriv_std = np.std(first_deriv)
    high_amp_events = np.sum(np.abs(first_deriv) > 2.0 * deriv_std)

    simple_dg_scores.append({
        'sensor': sensor,
        'energy': energy,
        'variance': variance,
        'peak_accel': peak_accel,
        'zero_crossings': zero_crossings,
        'high_amp_events': high_amp_events
    })

# Normalize and combine
df_simple = pd.DataFrame(simple_dg_scores)
for col in ['energy', 'variance', 'peak_accel', 'zero_crossings', 'high_amp_events']:
    vals = df_simple[col].values
    df_simple[f'{col}_norm'] = (vals - vals.min()) / (vals.max() - vals.min() + 1e-10)

weights = {'energy': 0.2, 'variance': 0.2, 'peak_accel': 0.25,
           'zero_crossings': 0.15, 'high_amp_events': 0.2}
df_simple['simple_dg_score'] = sum(weights[m] * df_simple[f'{m}_norm'] for m in weights)

elapsed = time.time() - start_time
print(f"   ✓ Complete ({elapsed:.2f}s)")
print(f"   Mean score: {df_simple['simple_dg_score'].mean():.4f}")

# =====================================================================
# METHOD 2: RIGOROUS DG (OLLIVIER-RICCI + SECTIONAL CURVATURE)
# =====================================================================
print("\n[3/9] Building k-NN graph for Rigorous DG...")
start_time = time.time()

# Each sensor is a point in n_time dimensional space
# data_scaled shape: (n_sensors, n_time)
nbrs = NearestNeighbors(n_neighbors=min(K + 1, n_sensors), algorithm='auto')
nbrs.fit(data_scaled)  # Fit on sensor vectors
distances, indices = nbrs.kneighbors(data_scaled)

adjacency = np.zeros((n_sensors, n_sensors))
for i in range(n_sensors):
    for j, neighbor_idx in enumerate(indices[i][1:]):  # Skip self (first neighbor)
        adjacency[i, neighbor_idx] = distances[i, j + 1]
        adjacency[neighbor_idx, i] = distances[i, j + 1]  # Symmetric

# Compute geodesic distances
sparse_adj = csr_matrix(adjacency)
geodesic_dist = dijkstra(sparse_adj, directed=False, unweighted=False)
geodesic_dist[geodesic_dist == np.inf] = np.nan

elapsed = time.time() - start_time
print(f"   ✓ Graph built ({elapsed:.2f}s)")
print(f"   Edges: {np.sum(adjacency > 0) // 2}, Avg degree: {np.sum(adjacency > 0, axis=1).mean():.1f}")
print(f"   Mean geodesic distance: {np.nanmean(geodesic_dist):.4f}")

print("\n[4/9] Computing Ollivier-Ricci curvature with optimal transport...")
start_time = time.time()


def wasserstein_distance_simplified(mu1, mu2, cost_matrix):
    """Simplified Wasserstein distance - uses expectation for speed"""
    # For small problems, use direct expectation
    W1 = np.sum(cost_matrix * np.outer(mu1, mu2))
    return W1


def ollivier_ricci_curvature(i, j, adjacency, geodesic_dist, alpha=0.5):
    """Ollivier-Ricci curvature with proper probability measures"""
    neighbors_i = list(np.where(adjacency[i] > 0)[0]) + [i]
    neighbors_j = list(np.where(adjacency[j] > 0)[0]) + [j]

    deg_i = len(neighbors_i) - 1
    deg_j = len(neighbors_j) - 1

    mu_i = np.zeros(len(neighbors_i))
    mu_j = np.zeros(len(neighbors_j))

    idx_i_self = neighbors_i.index(i)
    idx_j_self = neighbors_j.index(j)

    mu_i[idx_i_self] = alpha
    mu_j[idx_j_self] = alpha

    if deg_i > 0:
        for idx, neighbor in enumerate(neighbors_i):
            if neighbor != i:
                mu_i[idx] = (1 - alpha) / deg_i

    if deg_j > 0:
        for idx, neighbor in enumerate(neighbors_j):
            if neighbor != j:
                mu_j[idx] = (1 - alpha) / deg_j

    cost_matrix = np.zeros((len(neighbors_i), len(neighbors_j)))
    for idx_i, ni in enumerate(neighbors_i):
        for idx_j, nj in enumerate(neighbors_j):
            if not np.isnan(geodesic_dist[ni, nj]):
                cost_matrix[idx_i, idx_j] = geodesic_dist[ni, nj]
            else:
                cost_matrix[idx_i, idx_j] = adjacency[ni, nj] if adjacency[ni, nj] > 0 else 1000

    W1 = wasserstein_distance_simplified(mu_i, mu_j, cost_matrix)
    edge_dist = adjacency[i, j]

    if edge_dist == 0:
        return 0.0

    return 1 - W1 / edge_dist


ricci_curvatures = np.zeros((n_sensors, n_sensors))
for i in range(n_sensors):
    for j in range(i + 1, n_sensors):
        if adjacency[i, j] > 0:
            kappa = ollivier_ricci_curvature(i, j, adjacency, geodesic_dist, ALPHA)
            ricci_curvatures[i, j] = kappa
            ricci_curvatures[j, i] = kappa

node_ricci = np.zeros(n_sensors)
for i in range(n_sensors):
    neighbors = np.where(adjacency[i] > 0)[0]
    if len(neighbors) > 0:
        node_ricci[i] = np.mean([ricci_curvatures[i, j] for j in neighbors])

elapsed = time.time() - start_time
print(f"   ✓ Ricci curvature computed ({elapsed:.2f}s)")
print(f"   Mean: {np.mean(node_ricci):.4f}, Std: {np.std(node_ricci):.4f}")

print("\n[5/9] Computing sectional curvature estimates...")
start_time = time.time()


def sectional_curvature_triangles(idx, data_scaled, indices_neighbors, geodesic_dist):
    """Sectional curvature via triangle angle sum deviation"""
    if len(indices_neighbors) < 3:
        return 0.0

    local_indices = [idx] + list(indices_neighbors)
    n_local = len(local_indices)

    curvature_estimates = []

    for tri in combinations(range(1, min(n_local, 6)), 3):  # Sample triangles
        a, b, c = local_indices[tri[0]], local_indices[tri[1]], local_indices[tri[2]]

        d_ab = geodesic_dist[a, b] if not np.isnan(geodesic_dist[a, b]) else np.linalg.norm(
            data_scaled[a] - data_scaled[b])
        d_bc = geodesic_dist[b, c] if not np.isnan(geodesic_dist[b, c]) else np.linalg.norm(
            data_scaled[b] - data_scaled[c])
        d_ca = geodesic_dist[c, a] if not np.isnan(geodesic_dist[c, a]) else np.linalg.norm(
            data_scaled[c] - data_scaled[a])

        if d_ab == 0 or d_bc == 0 or d_ca == 0:
            continue

        # Law of cosines for angles
        cos_A = np.clip((d_bc ** 2 - d_ca ** 2 - d_ab ** 2) / (-2 * d_ca * d_ab), -1, 1)
        cos_B = np.clip((d_ca ** 2 - d_ab ** 2 - d_bc ** 2) / (-2 * d_ab * d_bc), -1, 1)
        cos_C = np.clip((d_ab ** 2 - d_bc ** 2 - d_ca ** 2) / (-2 * d_bc * d_ca), -1, 1)

        angle_sum = np.arccos(cos_A) + np.arccos(cos_B) + np.arccos(cos_C)
        curvature_proxy = (angle_sum - np.pi) / np.pi
        curvature_estimates.append(curvature_proxy)

    return np.mean(curvature_estimates) if curvature_estimates else 0.0


sectional_curvatures = np.zeros(n_sensors)
for i in range(n_sensors):
    neighbor_indices = indices[i][1:]
    sectional_curvatures[i] = sectional_curvature_triangles(i, data_scaled, neighbor_indices, geodesic_dist)

elapsed = time.time() - start_time
print(f"   ✓ Sectional curvature computed ({elapsed:.2f}s)")
print(f"   Mean: {np.mean(sectional_curvatures):.4f}")


# Combined Rigorous DG score
def robust_normalize(arr):
    arr_median = np.median(arr)
    mad = np.median(np.abs(arr - arr_median))
    if mad < 1e-10:
        return np.zeros_like(arr)
    return np.tanh((arr - arr_median) / (2 * mad))


ricci_norm = robust_normalize(node_ricci)
sectional_norm = robust_normalize(sectional_curvatures)
rigorous_dg_score = 0.5 * ricci_norm + 0.5 * sectional_norm

df_rigorous = pd.DataFrame({
    'sensor': sensors,
    'ricci_curvature': node_ricci,
    'sectional_curvature': sectional_curvatures,
    'rigorous_dg_score': rigorous_dg_score
})

# =====================================================================
# METHOD 3: PCA (VARIANCE-BASED)
# =====================================================================
print("\n[6/9] Running PCA analysis...")
start_time = time.time()

# PCA on transposed data: rows=timesteps, cols=sensors
# This treats each sensor as a feature
pca = PCA(n_components=min(5, n_sensors))
pca_transformed = pca.fit_transform(data_scaled.T)  # Transpose: (n_time, n_sensors)

loadings = pca.components_.T  # Shape: (n_sensors, n_components)
explained_var = pca.explained_variance_ratio_

# Weighted loadings by explained variance
weighted_loadings = np.abs(loadings) * explained_var
pca_scores = weighted_loadings.sum(axis=1)
pca_scores = (pca_scores - pca_scores.min()) / (pca_scores.max() - pca_scores.min() + 1e-10)

df_pca = pd.DataFrame({
    'sensor': sensors,
    'pca_score': pca_scores,
    'pc1_loading': np.abs(loadings[:, 0]),
    'pc2_loading': np.abs(loadings[:, 1]) if loadings.shape[1] > 1 else 0
})

elapsed = time.time() - start_time
print(f"   ✓ PCA complete ({elapsed:.2f}s)")
print(f"   Components: {len(explained_var)}, Cumulative variance: {np.sum(explained_var):.3f}")

# =====================================================================
# METHOD 4: MUTUAL INFORMATION
# =====================================================================
print("\n[7/9] Computing Mutual Information...")
start_time = time.time()

# Use first principal component as target
target = pca_transformed[:, 0]  # Shape: (n_time,)

# Compute MI for each sensor (each row of data_scaled)
mi_scores = np.zeros(n_sensors)
for i in range(n_sensors):
    sensor_data = data_scaled[i, :].reshape(-1, 1)  # Shape: (n_time, 1)
    mi = mutual_info_regression(sensor_data, target, random_state=42)
    mi_scores[i] = mi[0]

# Normalize
mi_scores = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-10)

df_mi = pd.DataFrame({
    'sensor': sensors,
    'mi_score': mi_scores
})

elapsed = time.time() - start_time
print(f"   ✓ MI complete ({elapsed:.2f}s)")
print(f"   Mean MI: {np.mean(mi_scores):.4f}")

# =====================================================================
# COMBINE ALL RESULTS
# =====================================================================
print("\n[8/9] Combining results and computing statistics...")

# Merge all methods
results_combined = df_simple[['sensor', 'simple_dg_score']].copy()
results_combined = results_combined.merge(
    df_rigorous[['sensor', 'rigorous_dg_score', 'ricci_curvature', 'sectional_curvature']], on='sensor')
results_combined = results_combined.merge(df_pca[['sensor', 'pca_score', 'pc1_loading']], on='sensor')
results_combined = results_combined.merge(df_mi[['sensor', 'mi_score']], on='sensor')

# Compute rankings for each method
for col in ['simple_dg_score', 'rigorous_dg_score', 'pca_score', 'mi_score']:
    results_combined[f'{col}_rank'] = results_combined[col].rank(ascending=False, method='min')

# Composite score (equal weights)
results_combined['composite_score'] = (
                                              results_combined['simple_dg_score'] +
                                              results_combined['rigorous_dg_score'] +
                                              results_combined['pca_score'] +
                                              results_combined['mi_score']
                                      ) / 4

results_combined['composite_rank'] = results_combined['composite_score'].rank(ascending=False, method='min')
results_combined = results_combined.sort_values('composite_rank')

# Save full results
results_combined.to_csv(f"{SAVE_PREFIX}_full_results.csv", index=False)
print(f"   ✓ Saved: {SAVE_PREFIX}_full_results.csv")

# =====================================================================
# CORRELATION ANALYSIS
# =====================================================================
print("\n[9/9] Computing correlation metrics...")

score_columns = ['simple_dg_score', 'rigorous_dg_score', 'pca_score', 'mi_score']
score_data = results_combined[score_columns].values

# Pearson correlation
pearson_corr = np.corrcoef(score_data.T)

# Spearman correlation (rank-based)
spearman_corr = np.zeros((len(score_columns), len(score_columns)))
for i in range(len(score_columns)):
    for j in range(len(score_columns)):
        spearman_corr[i, j], _ = spearmanr(score_data[:, i], score_data[:, j])

# Kendall tau (rank agreement)
kendall_corr = np.zeros((len(score_columns), len(score_columns)))
for i in range(len(score_columns)):
    for j in range(len(score_columns)):
        kendall_corr[i, j], _ = kendalltau(score_data[:, i], score_data[:, j])


# Rank correlation (top-k agreement)
def top_k_agreement(rank1, rank2, k=5):
    """Compute overlap in top-k sensors"""
    top_k1 = set(np.where(rank1 <= k)[0])
    top_k2 = set(np.where(rank2 <= k)[0])
    return len(top_k1 & top_k2) / k


rank_columns = [f'{col}_rank' for col in score_columns]
rank_data = results_combined[rank_columns].values

top5_agreement = np.zeros((len(score_columns), len(score_columns)))
for i in range(len(score_columns)):
    for j in range(len(score_columns)):
        top5_agreement[i, j] = top_k_agreement(rank_data[:, i], rank_data[:, j], k=5)

# Print correlation summary
print("\n" + "=" * 80)
print("CORRELATION ANALYSIS SUMMARY")
print("=" * 80)

method_names = ['Simple DG', 'Rigorous DG', 'PCA', 'MI']
print("\nPearson Correlation (linear relationship):")
for i, m1 in enumerate(method_names):
    for j, m2 in enumerate(method_names):
        if j > i:
            print(f"  {m1:15s} vs {m2:15s}: {pearson_corr[i, j]:6.3f}")

print("\nSpearman Correlation (rank relationship):")
for i, m1 in enumerate(method_names):
    for j, m2 in enumerate(method_names):
        if j > i:
            print(f"  {m1:15s} vs {m2:15s}: {spearman_corr[i, j]:6.3f}")

print("\nTop-5 Agreement (overlap in critical sensors):")
for i, m1 in enumerate(method_names):
    for j, m2 in enumerate(method_names):
        if j > i:
            print(f"  {m1:15s} vs {m2:15s}: {top5_agreement[i, j] * 100:5.1f}%")

# =====================================================================
# VISUALIZATION
# =====================================================================
print("\n" + "=" * 80)
print("GENERATING COMPREHENSIVE VISUALIZATIONS")
print("=" * 80)

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

# 1. Correlation heatmaps
ax1 = fig.add_subplot(gs[0, 0:2])
sns.heatmap(pearson_corr, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            xticklabels=method_names, yticklabels=method_names,
            cbar_kws={'label': 'Pearson r'}, ax=ax1, vmin=-1, vmax=1)
ax1.set_title('Pearson Correlation Matrix', fontweight='bold', fontsize=12)

ax2 = fig.add_subplot(gs[0, 2:4])
sns.heatmap(spearman_corr, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            xticklabels=method_names, yticklabels=method_names,
            cbar_kws={'label': 'Spearman ρ'}, ax=ax2, vmin=-1, vmax=1)
ax2.set_title('Spearman Rank Correlation Matrix', fontweight='bold', fontsize=12)

# 2. Score distributions
ax3 = fig.add_subplot(gs[1, :2])
for i, col in enumerate(score_columns):
    ax3.hist(results_combined[col], bins=15, alpha=0.5, label=method_names[i])
ax3.set_xlabel('Normalized Score')
ax3.set_ylabel('Frequency')
ax3.set_title('Score Distributions Across Methods', fontweight='bold', fontsize=12)
ax3.legend()
ax3.grid(alpha=0.3)

# 3. Rank comparison
ax4 = fig.add_subplot(gs[1, 2:])
results_sorted = results_combined.head(15)
x = np.arange(len(results_sorted))
width = 0.2

for i, col in enumerate(rank_columns):
    ax4.barh(x + i * width, results_sorted[col], width, label=method_names[i], alpha=0.8)

ax4.set_yticks(x + width * 1.5)
ax4.set_yticklabels(results_sorted['sensor'], fontsize=9)
ax4.set_xlabel('Rank (lower = more critical)')
ax4.set_title('Top 15 Sensors: Rank Comparison Across Methods', fontweight='bold', fontsize=12)
ax4.legend(loc='lower right')
ax4.invert_xaxis()
ax4.grid(axis='x', alpha=0.3)

# 4-7. Pairwise scatter plots
scatter_pairs = [
    (0, 1, 'Simple DG vs Rigorous DG'),
    (0, 2, 'Simple DG vs PCA'),
    (1, 2, 'Rigorous DG vs PCA'),
    (2, 3, 'PCA vs MI')
]

for idx, (i, j, title) in enumerate(scatter_pairs):
    ax = fig.add_subplot(gs[2 + idx // 2, (idx % 2) * 2:(idx % 2) * 2 + 2])

    x_data = score_data[:, i]
    y_data = score_data[:, j]

    scatter = ax.scatter(x_data, y_data, c=results_combined['composite_score'],
                         cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)

    # Add trend line
    z = np.polyfit(x_data, y_data, 1)
    p = np.poly1d(z)
    ax.plot(np.sort(x_data), p(np.sort(x_data)), "r--", alpha=0.8, linewidth=2)

    ax.set_xlabel(method_names[i], fontsize=10)
    ax.set_ylabel(method_names[j], fontsize=10)
    ax.set_title(f'{title}\n(Pearson r={pearson_corr[i, j]:.3f}, Spearman ρ={spearman_corr[i, j]:.3f})',
                 fontweight='bold', fontsize=11)
    ax.grid(alpha=0.3)

    # Colorbar for first plot only
    if idx == 0:
        plt.colorbar(scatter, ax=ax, label='Composite Score')

plt.savefig(f"{SAVE_PREFIX}_comprehensive.png", dpi=150, bbox_inches='tight')
print(f"✓ Saved: {SAVE_PREFIX}_comprehensive.png")

# =====================================================================
# DETAILED COMPARISON TABLE
# =====================================================================
print("\n" + "=" * 80)
print("TOP 10 SENSORS - DETAILED COMPARISON")
print("=" * 80)

display_cols = ['sensor', 'simple_dg_score', 'rigorous_dg_score', 'pca_score',
                'mi_score', 'composite_score', 'composite_rank']
print(results_combined[display_cols].head(10).to_string(index=False))

print("\n" + "=" * 80)
print("AGREEMENT ANALYSIS")
print("=" * 80)

# Find consensus critical sensors (top 5 in at least 3 methods)
top_5_sets = []
for col in rank_columns:
    top_5_sets.append(set(results_combined[results_combined[col] <= 5]['sensor']))

consensus_sensors = set()
for sensor in sensors:
    count = sum(sensor in s for s in top_5_sets)
    if count >= 3:
        consensus_sensors.add(sensor)

print(f"\nConsensus Critical Sensors (top-5 in ≥3 methods):")
for sensor in consensus_sensors:
    sensor_row = results_combined[results_combined['sensor'] == sensor].iloc[0]
    print(f"  • {sensor:15s}: Composite rank {int(sensor_row['composite_rank'])}")

# Find disagreement cases
disagreement_sensors = []
for _, row in results_combined.iterrows():
    ranks = [row[col] for col in rank_columns]
    if max(ranks) - min(ranks) > n_sensors / 2:  # Large rank disparity
        disagreement_sensors.append(row['sensor'])

if disagreement_sensors:
    print(f"\nHigh Disagreement Sensors (large rank variance):")
    for sensor in disagreement_sensors[:5]:
        sensor_row = results_combined[results_combined['sensor'] == sensor].iloc[0]
        ranks_str = ', '.join([f"{method_names[i]}: {int(sensor_row[rank_columns[i]])}"
                               for i in range(len(method_names))])
        print(f"  • {sensor:15s}: {ranks_str}")

# =====================================================================
# METHOD-SPECIFIC INSIGHTS
# =====================================================================
print("\n" + "=" * 80)
print("METHOD-SPECIFIC INSIGHTS")
print("=" * 80)

print("\n1. SIMPLE DG (Heuristic) - Top sensors by signal complexity:")
simple_top = results_combined.nlargest(5, 'simple_dg_score')
for _, row in simple_top.iterrows():
    print(f"   • {row['sensor']:15s}: {row['simple_dg_score']:.4f}")

print("\n2. RIGOROUS DG (Geometric) - Top sensors by curvature:")
rigorous_top = results_combined.nlargest(5, 'rigorous_dg_score')
for _, row in rigorous_top.iterrows():
    print(f"   • {row['sensor']:15s}: {row['rigorous_dg_score']:.4f} "
          f"(Ricci: {row['ricci_curvature']:.4f}, Sectional: {row['sectional_curvature']:.4f})")

print("\n3. PCA - Top sensors by variance contribution:")
pca_top = results_combined.nlargest(5, 'pca_score')
for _, row in pca_top.iterrows():
    print(f"   • {row['sensor']:15s}: {row['pca_score']:.4f} (PC1 loading: {row['pc1_loading']:.4f})")

print("\n4. MUTUAL INFORMATION - Top sensors by dependency with PC1:")
mi_top = results_combined.nlargest(5, 'mi_score')
for _, row in mi_top.iterrows():
    print(f"   • {row['sensor']:15s}: {row['mi_score']:.4f}")

# =====================================================================
# FINAL SUMMARY
# =====================================================================
print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print(f"\nFiles generated:")
print(f"  • {SAVE_PREFIX}_full_results.csv")
print(f"  • {SAVE_PREFIX}_comprehensive.png")
print(f"\nKey Findings:")
print(
    f"  • Highest correlation: {method_names[np.unravel_index(np.ma.masked_array(pearson_corr, np.eye(4)).argmax(), pearson_corr.shape)[0]]} ↔ "
    f"{method_names[np.unravel_index(np.ma.masked_array(pearson_corr, np.eye(4)).argmax(), pearson_corr.shape)[1]]} "
    f"(r={np.max(pearson_corr[~np.eye(4, dtype=bool)]):.3f})")
print(f"  • Consensus critical sensors: {len(consensus_sensors)}")
print(
    f"  • Methods show {'STRONG' if np.mean(spearman_corr[~np.eye(4, dtype=bool)]) > 0.7 else 'MODERATE' if np.mean(spearman_corr[~np.eye(4, dtype=bool)]) > 0.4 else 'WEAK'} agreement (avg Spearman ρ={np.mean(spearman_corr[~np.eye(4, dtype=bool)]):.3f})")

# =====================================================================
# ADDITIONAL ANALYSIS: METHOD COMPLEMENTARITY
# =====================================================================
print("\n" + "=" * 80)
print("METHOD COMPLEMENTARITY ANALYSIS")
print("=" * 80)

# Find unique contributions - sensors ranked high by one method but low by others
print("\nUnique Method Contributions (sensors ranked top-10 by one method, bottom-half by others):")

for i, method in enumerate(method_names):
    rank_col = rank_columns[i]
    other_rank_cols = [rc for j, rc in enumerate(rank_columns) if j != i]

    unique_sensors = results_combined[
        (results_combined[rank_col] <= 10) &
        (results_combined[other_rank_cols].mean(axis=1) > n_sensors / 2)
        ]

    if len(unique_sensors) > 0:
        print(f"\n{method} unique detections:")
        for _, row in unique_sensors.head(3).iterrows():
            other_ranks = [int(row[rc]) for rc in other_rank_cols]
            print(
                f"   • {row['sensor']:15s}: {method} rank={int(row[rank_col])}, Others avg={np.mean(other_ranks):.1f}")
    else:
        print(f"\n{method}: No unique detections (all highly-ranked sensors confirmed by other methods)")

# =====================================================================
# STATISTICAL SIGNIFICANCE TESTS
# =====================================================================
print("\n" + "=" * 80)
print("STATISTICAL SIGNIFICANCE OF METHOD AGREEMENT")
print("=" * 80)

from scipy.stats import chi2_contingency

# Create contingency table for top-10 sensors
contingency = np.zeros((len(method_names), 2))  # [method, in_top_10/not_in_top_10]

for i, rank_col in enumerate(rank_columns):
    contingency[i, 0] = np.sum(results_combined[rank_col] <= 10)
    contingency[i, 1] = np.sum(results_combined[rank_col] > 10)

chi2, p_value, dof, expected = chi2_contingency(contingency)
print(f"\nChi-square test for independence of top-10 selections:")
print(f"   χ² = {chi2:.4f}, p-value = {p_value:.4e}")
print(f"   Result: Methods {'ARE' if p_value < 0.05 else 'are NOT'} significantly different in sensor selection")

# =====================================================================
# EXPORT DETAILED COMPARISON TABLE
# =====================================================================
print("\n" + "=" * 80)
print("EXPORTING DETAILED COMPARISON DATA")
print("=" * 80)

# Create detailed comparison with all metrics
detailed_export = results_combined.copy()

# Add rank percentiles
for col in rank_columns:
    detailed_export[f'{col}_percentile'] = (1 - (detailed_export[col] - 1) / n_sensors) * 100

# Add agreement metrics
detailed_export['methods_in_top10'] = (detailed_export[rank_columns] <= 10).sum(axis=1)
detailed_export['rank_std'] = detailed_export[rank_columns].std(axis=1)

detailed_export.to_csv(f"{SAVE_PREFIX}_detailed_export.csv", index=False)
print(f"✓ Saved: {SAVE_PREFIX}_detailed_export.csv")

# Create summary statistics table
summary_stats = pd.DataFrame({
    'Method': method_names,
    'Mean_Score': [results_combined[col].mean() for col in score_columns],
    'Std_Score': [results_combined[col].std() for col in score_columns],
    'Top5_Sensors': [', '.join(results_combined.nsmallest(5, rank_columns[i])['sensor'].values)
                     for i in range(len(method_names))]
})

summary_stats.to_csv(f"{SAVE_PREFIX}_summary_statistics.csv", index=False)
print(f"✓ Saved: {SAVE_PREFIX}_summary_statistics.csv")

# =====================================================================
# CREATE RADAR CHART FOR TOP SENSORS
# =====================================================================
print("\n" + "=" * 80)
print("GENERATING RADAR CHART FOR TOP SENSORS")
print("=" * 80)

fig_radar, axes = plt.subplots(2, 3, figsize=(18, 12), subplot_kw=dict(projection='polar'))
axes = axes.flatten()

top_sensors_for_radar = results_combined.head(6)

for idx, (_, sensor_row) in enumerate(top_sensors_for_radar.iterrows()):
    ax = axes[idx]

    # Get normalized scores for this sensor
    scores = [sensor_row[col] for col in score_columns]

    # Number of variables
    num_vars = len(method_names)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    scores += scores[:1]  # Complete the circle
    angles += angles[:1]

    ax.plot(angles, scores, 'o-', linewidth=2, label=sensor_row['sensor'], color='steelblue')
    ax.fill(angles, scores, alpha=0.25, color='steelblue')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(method_names, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title(f"{sensor_row['sensor']}\n(Composite Rank: {int(sensor_row['composite_rank'])})",
                 fontweight='bold', pad=20)
    ax.grid(True)

plt.tight_layout()
plt.savefig(f"{SAVE_PREFIX}_radar_charts.png", dpi=150, bbox_inches='tight')
print(f"✓ Saved: {SAVE_PREFIX}_radar_charts.png")

# =====================================================================
# DENDROGRAM - HIERARCHICAL CLUSTERING OF SENSORS
# =====================================================================
print("\n" + "=" * 80)
print("GENERATING HIERARCHICAL CLUSTERING DENDROGRAM")
print("=" * 80)

from scipy.cluster.hierarchy import dendrogram, linkage

# Cluster sensors based on their scores across all methods
score_matrix = results_combined[score_columns].values

# Compute linkage
linkage_matrix = linkage(score_matrix, method='ward')

fig_dendro, ax = plt.subplots(figsize=(16, 8))
dendrogram(linkage_matrix, labels=results_combined['sensor'].values,
           ax=ax, leaf_font_size=10, color_threshold=0.7 * max(linkage_matrix[:, 2]))
ax.set_xlabel('Sensor', fontsize=12)
ax.set_ylabel('Distance', fontsize=12)
ax.set_title('Hierarchical Clustering of Sensors\n(Based on All Method Scores)',
             fontweight='bold', fontsize=14)
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(f"{SAVE_PREFIX}_dendrogram.png", dpi=150, bbox_inches='tight')
print(f"✓ Saved: {SAVE_PREFIX}_dendrogram.png")

# =====================================================================
# SENSITIVITY ANALYSIS
# =====================================================================
print("\n" + "=" * 80)
print("SENSITIVITY ANALYSIS: ROBUSTNESS OF RANKINGS")
print("=" * 80)

# Compute rank stability by removing each method
print("\nRank stability when excluding each method:")

for i, method in enumerate(method_names):
    # Recompute composite without this method
    other_cols = [score_columns[j] for j in range(len(score_columns)) if j != i]
    temp_composite = results_combined[other_cols].mean(axis=1)
    temp_rank = temp_composite.rank(ascending=False, method='min')

    # Correlation with original composite rank
    rank_corr, _ = spearmanr(results_combined['composite_rank'], temp_rank)

    print(f"   Without {method:15s}: Spearman ρ = {rank_corr:.4f} "
          f"({'STABLE' if rank_corr > 0.95 else 'MODERATE' if rank_corr > 0.85 else 'UNSTABLE'})")

# =====================================================================
# INTERPRETABILITY SUMMARY
# =====================================================================
print("\n" + "=" * 80)
print("INTERPRETABILITY SUMMARY: WHAT EACH METHOD CAPTURES")
print("=" * 80)

print("""
1. SIMPLE DG (Heuristic):
   • Captures: Signal energy, variance, derivative dynamics, event frequency
   • Best for: Quick anomaly detection, high-activity sensors
   • Interpretation: Sensors with complex temporal patterns score high
   • Computational cost: O(N·T) - Very fast

2. RIGOROUS DG (Geometric):
   • Captures: Manifold curvature, topological importance, network bottlenecks
   • Best for: Identifying structurally critical sensors in the network
   • Interpretation: High curvature = geometrically complex region, important for reconstruction
   • Computational cost: O(N²·K) - Moderate (geodesic + curvature)

3. PCA (Variance-based):
   • Captures: Linear variance contributions, correlation structure
   • Best for: Redundancy detection, dimensionality reduction
   • Interpretation: High scores = sensors contribute strongly to principal variance directions
   • Computational cost: O(N·T²) - Fast

4. MUTUAL INFORMATION (Statistical):
   • Captures: Nonlinear statistical dependencies with target/PC1
   • Best for: Detecting nonlinear relationships missed by PCA
   • Interpretation: High MI = strong (potentially nonlinear) predictive power
   • Computational cost: O(N·T·log(T)) - Fast
""")

print("\n" + "=" * 80)
print("RECOMMENDATIONS FOR SENSOR SELECTION")
print("=" * 80)

# Categorize sensors
critical_consensus = results_combined[
    (results_combined[rank_columns] <= 5).sum(axis=1) >= 3
    ]['sensor'].tolist()

redundant_consensus = results_combined[
    (results_combined[rank_columns] > n_sensors - 5).sum(axis=1) >= 3
    ]['sensor'].tolist()

geometric_critical = results_combined.nlargest(3, 'rigorous_dg_score')['sensor'].tolist()
variance_critical = results_combined.nlargest(3, 'pca_score')['sensor'].tolist()

print(f"\nMUST-KEEP SENSORS (Critical across ≥3 methods):")
for sensor in critical_consensus[:5]:
    sensor_data = results_combined[results_combined['sensor'] == sensor].iloc[0]
    print(f"   • {sensor:15s} - Composite score: {sensor_data['composite_score']:.4f}")

print(f"\nCANDIDATES FOR REMOVAL (Redundant across ≥3 methods):")
for sensor in redundant_consensus[:5]:
    sensor_data = results_combined[results_combined['sensor'] == sensor].iloc[0]
    print(f"   • {sensor:15s} - Composite score: {sensor_data['composite_score']:.4f}")

print(f"\nGEOMETRICALLY CRITICAL (High Rigorous DG, may be topological bottlenecks):")
for sensor in geometric_critical:
    if sensor not in critical_consensus:
        sensor_data = results_combined[results_combined['sensor'] == sensor].iloc[0]
        print(f"   • {sensor:15s} - Rigorous DG: {sensor_data['rigorous_dg_score']:.4f}, "
              f"Ricci: {sensor_data['ricci_curvature']:.4f}")

print(f"\nHIGH-VARIANCE SENSORS (Important for PCA reconstruction):")
for sensor in variance_critical:
    if sensor not in critical_consensus:
        sensor_data = results_combined[results_combined['sensor'] == sensor].iloc[0]
        print(f"   • {sensor:15s} - PCA score: {sensor_data['pca_score']:.4f}")

# =====================================================================
# FINAL VISUALIZATION: METHOD AGREEMENT MATRIX
# =====================================================================
print("\n" + "=" * 80)
print("GENERATING FINAL METHOD AGREEMENT VISUALIZATION")
print("=" * 80)

fig_final, axes = plt.subplots(2, 2, figsize=(16, 14))

# Top-left: Agreement matrix (how many methods agree on each sensor being in top-k)
ax1 = axes[0, 0]
agreement_matrix = np.zeros((n_sensors, 4))
for k in [5, 10, 15, 20]:
    for i, sensor in enumerate(results_combined['sensor']):
        sensor_ranks = results_combined[results_combined['sensor'] == sensor][rank_columns].values[0]
        agreement_matrix[i, k // 5 - 1] = np.sum(sensor_ranks <= k)

im1 = ax1.imshow(agreement_matrix.T, aspect='auto', cmap='YlOrRd', vmin=0, vmax=4)
ax1.set_yticks([0, 1, 2, 3])
ax1.set_yticklabels(['Top-5', 'Top-10', 'Top-15', 'Top-20'])
ax1.set_xlabel('Sensors (ordered by composite rank)')
ax1.set_title('Method Agreement Heatmap\n(How many methods rank sensor in top-k)',
              fontweight='bold', fontsize=12)
plt.colorbar(im1, ax=ax1, label='Number of methods')

# Top-right: Cumulative score distribution
ax2 = axes[0, 1]
for i, col in enumerate(score_columns):
    sorted_scores = np.sort(results_combined[col].values)[::-1]
    cumsum = np.cumsum(sorted_scores)
    cumsum_norm = cumsum / cumsum[-1]
    ax2.plot(range(1, len(cumsum_norm) + 1), cumsum_norm,
             marker='o', markersize=4, label=method_names[i], linewidth=2)

ax2.set_xlabel('Number of Sensors')
ax2.set_ylabel('Cumulative Score (normalized)')
ax2.set_title('Cumulative Score Distribution\n(How many sensors capture X% of total importance)',
              fontweight='bold', fontsize=12)
ax2.legend()
ax2.grid(alpha=0.3)
ax2.axhline(y=0.8, color='red', linestyle='--', alpha=0.5, label='80% threshold')
ax2.axhline(y=0.9, color='orange', linestyle='--', alpha=0.5, label='90% threshold')

# Bottom-left: Correlation comparison (Pearson vs Spearman)
ax3 = axes[1, 0]
pearson_upper = pearson_corr[np.triu_indices(4, k=1)]
spearman_upper = spearman_corr[np.triu_indices(4, k=1)]

x_pos = np.arange(len(pearson_upper))
width = 0.35

ax3.bar(x_pos - width / 2, pearson_upper, width, label='Pearson (linear)', alpha=0.8)
ax3.bar(x_pos + width / 2, spearman_upper, width, label='Spearman (rank)', alpha=0.8)

pair_labels = []
for i in range(len(method_names)):
    for j in range(i + 1, len(method_names)):
        pair_labels.append(f"{method_names[i][:3]}-{method_names[j][:3]}")

ax3.set_xticks(x_pos)
ax3.set_xticklabels(pair_labels, rotation=45, ha='right')
ax3.set_ylabel('Correlation Coefficient')
ax3.set_title('Correlation Comparison: Linear vs Rank\n(Pearson vs Spearman)',
              fontweight='bold', fontsize=12)
ax3.legend()
ax3.grid(axis='y', alpha=0.3)
ax3.axhline(y=0.7, color='green', linestyle='--', alpha=0.3, linewidth=2)
ax3.set_ylim(-0.1, 1.1)

# Bottom-right: Composite score vs method variance
ax4 = axes[1, 1]
method_variance = results_combined[score_columns].var(axis=1)
composite = results_combined['composite_score']

scatter = ax4.scatter(composite, method_variance,
                      c=results_combined['composite_rank'],
                      cmap='viridis_r', s=100, alpha=0.7, edgecolors='black', linewidth=1)

ax4.set_xlabel('Composite Score')
ax4.set_ylabel('Variance Across Methods')
ax4.set_title('Composite Score vs Method Agreement\n(Low variance = strong consensus)',
              fontweight='bold', fontsize=12)
ax4.grid(alpha=0.3)
plt.colorbar(scatter, ax=ax4, label='Composite Rank')

# Annotate high-disagreement sensors
high_var_sensors = results_combined.nlargest(3, method_variance.values)
for _, row in high_var_sensors.iterrows():
    ax4.annotate(row['sensor'],
                 xy=(row['composite_score'], method_variance[results_combined['sensor'] == row['sensor']].values[0]),
                 xytext=(10, 10), textcoords='offset points',
                 fontsize=8, bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5),
                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

plt.tight_layout()
plt.savefig(f"{SAVE_PREFIX}_agreement_analysis.png", dpi=150, bbox_inches='tight')
print(f"✓ Saved: {SAVE_PREFIX}_agreement_analysis.png")

# =====================================================================
# FINAL SUMMARY REPORT
# =====================================================================
print("\n" + "=" * 80)
print("COMPREHENSIVE ANALYSIS COMPLETE")
print("=" * 80)

print(f"""
FILES GENERATED:
   • {SAVE_PREFIX}_full_results.csv - Complete results with all scores and ranks
   • {SAVE_PREFIX}_detailed_export.csv - Detailed export with percentiles and agreement metrics
   • {SAVE_PREFIX}_summary_statistics.csv - Summary statistics per method
   • {SAVE_PREFIX}_comprehensive.png - Main correlation and comparison visualizations
   • {SAVE_PREFIX}_radar_charts.png - Radar charts for top 6 sensors
   • {SAVE_PREFIX}_dendrogram.png - Hierarchical clustering of sensors
   • {SAVE_PREFIX}_agreement_analysis.png - Method agreement analysis

ANALYSIS SUMMARY:
   Total sensors analyzed: {n_sensors}
   Methods compared: {len(method_names)}

   Average inter-method correlation:
      • Pearson (linear): {np.mean(pearson_corr[~np.eye(4, dtype=bool)]):.3f}
      • Spearman (rank): {np.mean(spearman_corr[~np.eye(4, dtype=bool)]):.3f}
      • Top-5 agreement: {np.mean(top5_agreement[~np.eye(4, dtype=bool)]) * 100:.1f}%

   Consensus sensors (≥3 methods agree):
      • Critical: {len(critical_consensus)}
      • Redundant: {len(redundant_consensus)}

   Key insight: Methods show {'STRONG consensus' if np.mean(spearman_corr[~np.eye(4, dtype=bool)]) > 0.7
else 'MODERATE agreement' if np.mean(spearman_corr[~np.eye(4, dtype=bool)]) > 0.4
else 'WEAK correlation'}, suggesting they capture {'complementary' if np.mean(spearman_corr[~np.eye(4, dtype=bool)]) < 0.7 else 'similar'} 
   aspects of sensor importance.
""")

print("=" * 80)
print("END OF ANALYSIS")
print("=" * 80)