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
from scipy.stats import spearmanr, pearsonr, kendalltau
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

# =====================================================================
# DATA LOADING AND PREPROCESSING
# =====================================================================
print("\n[1/9] Loading and preprocessing data...")
pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print(f"   Loaded: {pivot.shape[0]} sensors × {pivot.shape[1]} timesteps")

if pivot.isna().sum().sum() != 0:
    raise RuntimeError("Data contains NaNs - please fill or remove them first")

data = pivot.values.astype(float)
row_mean = data.mean(axis=1, keepdims=True)
row_std = data.std(axis=1, ddof=1, keepdims=True)
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std

sensors = pivot.index.astype(str).tolist()
n_sensors = len(sensors)
n_time = data.shape[1]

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

nbrs = NearestNeighbors(n_neighbors=min(K + 1, n_sensors), algorithm='auto')
nbrs.fit(data_scaled)
distances, indices = nbrs.kneighbors(data_scaled)

adjacency = np.zeros((n_sensors, n_sensors))
for i in range(n_sensors):
    for j, neighbor_idx in enumerate(indices[i][1:]):
        adjacency[i, neighbor_idx] = distances[i, j + 1]
        adjacency[neighbor_idx, i] = distances[i, j + 1]

sparse_adj = csr_matrix(adjacency)
geodesic_dist = dijkstra(sparse_adj, directed=False, unweighted=False)
geodesic_dist[geodesic_dist == np.inf] = np.nan

elapsed = time.time() - start_time
print(f"   ✓ Graph built ({elapsed:.2f}s)")
print(f"   Edges: {np.sum(adjacency > 0) // 2}, Avg degree: {np.sum(adjacency > 0, axis=1).mean():.1f}")

print("\n[4/9] Computing Ollivier-Ricci curvature...")
start_time = time.time()


def ollivier_ricci_curvature(i, j, adjacency, geodesic_dist, alpha=0.5):
    """Ollivier-Ricci curvature with proper probability measures"""
    neighbors_i = np.where(adjacency[i] > 0)[0]
    neighbors_j = np.where(adjacency[j] > 0)[0]

    if len(neighbors_i) == 0 or len(neighbors_j) == 0:
        return 0.0

    # Simplified Wasserstein: average geodesic distance between neighborhoods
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


def sectional_curvature_estimate(idx, data, indices_neighbors):
    """Sectional curvature using eigenvalue ratio"""
    neighbor_pts = data[indices_neighbors]

    if len(neighbor_pts) < 3:
        return 0.0

    centered = neighbor_pts - neighbor_pts.mean(axis=0)
    cov = np.cov(centered, rowvar=True)

    try:
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = eigvals[eigvals > 1e-10]

        if len(eigvals) < 2:
            return 0.0

        lambda_max = eigvals[-1]
        lambda_second = eigvals[-2]

        if lambda_second < 1e-10:
            return 0.0

        return lambda_max / lambda_second - 1.0
    except:
        return 0.0


sectional_curvatures = np.zeros(n_sensors)
for i in range(n_sensors):
    neighbor_indices = indices[i][1:]
    sectional_curvatures[i] = sectional_curvature_estimate(i, data_scaled, neighbor_indices)

elapsed = time.time() - start_time
print(f"   ✓ Sectional curvature computed ({elapsed:.2f}s)")
print(f"   Mean: {np.mean(sectional_curvatures):.4f}")


# Combined Rigorous DG score
def robust_normalize(arr):
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max - arr_min < 1e-10:
        return np.zeros_like(arr)
    return (arr - arr_min) / (arr_max - arr_min)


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

# Transpose data for PCA (samples should be rows)
pca = PCA(n_components=min(5, n_sensors))
pca.fit(data_scaled.T)  # Transpose: time points as samples, sensors as features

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
    'pc2_loading': np.abs(loadings[:, 1]) if loadings.shape[1] > 1 else np.zeros(n_sensors)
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
pca_transformed = pca.transform(data_scaled.T)  # Transpose to get proper shape
target = pca_transformed[:, 0]

# MI expects (n_samples, n_features) - transpose data
mi_scores = mutual_info_regression(data_scaled.T, target, random_state=42)

# Check if we got the right number of scores
if len(mi_scores) != n_sensors:
    print(f"   Warning: MI returned {len(mi_scores)} scores, expected {n_sensors}")
    # Pad or truncate as needed
    if len(mi_scores) < n_sensors:
        mi_scores = np.pad(mi_scores, (0, n_sensors - len(mi_scores)), mode='constant')
    else:
        mi_scores = mi_scores[:n_sensors]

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

# Ensure all dataframes have the same sensors in the same order
df_simple = df_simple.sort_values('sensor').reset_index(drop=True)
df_rigorous = df_rigorous.sort_values('sensor').reset_index(drop=True)
df_pca = df_pca.sort_values('sensor').reset_index(drop=True)
df_mi = df_mi.sort_values('sensor').reset_index(drop=True)

# Verify all have same sensors
assert all(df_simple['sensor'] == df_rigorous['sensor']), "Sensor mismatch!"
assert all(df_simple['sensor'] == df_pca['sensor']), "Sensor mismatch!"
assert all(df_simple['sensor'] == df_mi['sensor']), "Sensor mismatch!"

print(f"   ✓ All dataframes have {len(df_simple)} sensors")

# Merge all methods
results_combined = df_simple[['sensor', 'simple_dg_score']].copy()
results_combined = results_combined.merge(
    df_rigorous[['sensor', 'rigorous_dg_score', 'ricci_curvature', 'sectional_curvature']],
    on='sensor', how='inner')
results_combined = results_combined.merge(
    df_pca[['sensor', 'pca_score', 'pc1_loading']],
    on='sensor', how='inner')
results_combined = results_combined.merge(
    df_mi[['sensor', 'mi_score']],
    on='sensor', how='inner')

print(f"   ✓ Merged results: {len(results_combined)} sensors")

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
if consensus_sensors:
    for sensor in consensus_sensors:
        sensor_row = results_combined[results_combined['sensor'] == sensor].iloc[0]
        print(f"  • {sensor:15s}: Composite rank {int(sensor_row['composite_rank'])}")
else:
    print("  No consensus sensors found (low agreement between methods)")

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

# Find highest correlation
off_diag_mask = ~np.eye(4, dtype=bool)
max_corr_idx = np.unravel_index(np.argmax(pearson_corr * off_diag_mask), pearson_corr.shape)
max_corr_val = pearson_corr[max_corr_idx]

print(f"\nKey Findings:")
print(
    f"  • Highest correlation: {method_names[max_corr_idx[0]]} ↔ {method_names[max_corr_idx[1]]} (r={max_corr_val:.3f})")
print(f"  • Consensus critical sensors: {len(consensus_sensors)}")

avg_spearman = np.mean(spearman_corr[off_diag_mask])
if avg_spearman > 0.7:
    agreement = "STRONG"
elif avg_spearman > 0.5:
    agreement = "MODERATE"
else:
    agreement = "WEAK"

print(f"  • Methods show {agreement} agreement (avg Spearman ρ={avg_spearman:.3f})")

plt.show()
print("\nDone!")