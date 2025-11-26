# DG_Sample_Size_Consistency_Test.py
"""
Test differential geometry pipeline robustness across different sample sizes.
Compare results for 100, 150, and 178 time samples to check if rankings
and curvature measures are stable.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
import seaborn as sns

print("=" * 80)
print("DIFFERENTIAL GEOMETRY PIPELINE: SAMPLE SIZE CONSISTENCY TEST")
print("=" * 80)

# ==================== LOAD DATA ====================
PIVOT_PATH = "temperature_filled_matrix.csv"
K = 5

pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print(f"\n✓ Loaded data: {pivot.shape}")

data = pivot.values.astype(float)
sensors = pivot.index.astype(str).tolist()
n_sensors = len(sensors)
n_time_full = data.shape[1]

print(f"  Sensors: {n_sensors}")
print(f"  Full time samples: {n_time_full}")


# ==================== DG PIPELINE FUNCTION ====================
def run_dg_pipeline(data, sensors, K=5, verbose=True):
    """
    Complete DG pipeline that returns all metrics.
    """
    n_sensors, n_time = data.shape

    if verbose:
        print(f"\n  Running DG analysis on {n_sensors} sensors × {n_time} samples...")

    # Standardize
    row_mean = data.mean(axis=1, keepdims=True)
    row_std = data.std(axis=1, ddof=1, keepdims=True)
    row_std[row_std == 0] = 1.0
    data_scaled = (data - row_mean) / row_std

    # k-NN graph
    nbrs = NearestNeighbors(n_neighbors=min(K + 1, n_sensors), algorithm='auto')
    nbrs.fit(data_scaled)
    distances, indices = nbrs.kneighbors(data_scaled)

    # Adjacency matrix
    adjacency = np.zeros((n_sensors, n_sensors))
    for i in range(n_sensors):
        for j, neighbor_idx in enumerate(indices[i][1:]):
            adjacency[i, neighbor_idx] = distances[i, j + 1]
            adjacency[neighbor_idx, i] = distances[i, j + 1]

    # Geodesic distances
    sparse_adj = csr_matrix(adjacency)
    geodesic_dist = dijkstra(sparse_adj, directed=False)
    geodesic_dist[geodesic_dist == np.inf] = np.nan

    # Ollivier-Ricci curvature
    def ollivier_ricci_curvature(i, j, adjacency, geodesic_dist):
        neighbors_i = np.where(adjacency[i] > 0)[0]
        neighbors_j = np.where(adjacency[j] > 0)[0]

        if len(neighbors_i) == 0 or len(neighbors_j) == 0:
            return 0.0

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
                kappa = ollivier_ricci_curvature(i, j, adjacency, geodesic_dist)
                ricci_curvatures[i, j] = kappa
                ricci_curvatures[j, i] = kappa

    node_ricci = np.zeros(n_sensors)
    for i in range(n_sensors):
        neighbors = np.where(adjacency[i] > 0)[0]
        if len(neighbors) > 0:
            node_ricci[i] = np.mean([ricci_curvatures[i, j] for j in neighbors])

    # Sectional curvature
    def sectional_curvature_estimate(idx, data, indices_neighbors):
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

            return eigvals[-1] / eigvals[-2] - 1.0
        except:
            return 0.0

    sectional_curvatures = np.zeros(n_sensors)
    for i in range(n_sensors):
        neighbor_indices = indices[i][1:]
        sectional_curvatures[i] = sectional_curvature_estimate(i, data_scaled, neighbor_indices)

    # Combined metric
    def normalize(arr):
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max - arr_min < 1e-10:
            return np.zeros_like(arr)
        return (arr - arr_min) / (arr_max - arr_min)

    dg_combined = 0.5 * normalize(node_ricci) + 0.5 * normalize(sectional_curvatures)

    # Impact scores
    def compute_graph_compactness(geodesic_matrix):
        finite_dists = geodesic_matrix[~np.isnan(geodesic_matrix)]
        return np.mean(finite_dists) if len(finite_dists) > 0 else 0.0

    baseline_compactness = compute_graph_compactness(geodesic_dist)
    impact_scores = np.zeros(n_sensors)

    for removed in range(n_sensors):
        mask = np.ones(n_sensors, dtype=bool)
        mask[removed] = False

        reduced_adj = adjacency[np.ix_(mask, mask)]
        sparse_reduced = csr_matrix(reduced_adj)
        geo_reduced = dijkstra(sparse_reduced, directed=False)
        geo_reduced[geo_reduced == np.inf] = np.nan

        reduced_compactness = compute_graph_compactness(geo_reduced)
        impact_scores[removed] = abs(baseline_compactness - reduced_compactness)

    if verbose:
        print(f"  ✓ Ricci curvature: mean={node_ricci.mean():.6f}, std={node_ricci.std():.6f}")
        print(f"  ✓ Sectional curvature: mean={sectional_curvatures.mean():.6f}, std={sectional_curvatures.std():.6f}")
        print(f"  ✓ Impact scores: mean={impact_scores.mean():.6f}, std={impact_scores.std():.6f}")

    return {
        'ricci': node_ricci,
        'sectional': sectional_curvatures,
        'combined': dg_combined,
        'impact': impact_scores,
        'geodesic_dist': geodesic_dist,
        'n_time': n_time
    }


# ==================== RUN FOR DIFFERENT SAMPLE SIZES ====================
print(f"\n{'=' * 80}")
print("RUNNING DG PIPELINE FOR DIFFERENT SAMPLE SIZES")
print(f"{'=' * 80}")

sample_sizes = [100, 150, 178]
results_dict = {}

for n_samples in sample_sizes:
    print(f"\n[Sample Size: {n_samples}]")
    print("-" * 80)

    # Subsample data
    if n_samples < n_time_full:
        # Use evenly spaced samples to avoid bias
        indices_sample = np.linspace(0, n_time_full - 1, n_samples, dtype=int)
        data_subset = data[:, indices_sample]
    else:
        data_subset = data

    # Run pipeline
    results = run_dg_pipeline(data_subset, sensors, K=K, verbose=True)
    results_dict[n_samples] = results

# ==================== CONSISTENCY ANALYSIS ====================
print(f"\n{'=' * 80}")
print("CONSISTENCY ANALYSIS")
print(f"{'=' * 80}")

# Create comparison DataFrame
comparison_data = []
for n_samples in sample_sizes:
    res = results_dict[n_samples]
    for i, sensor in enumerate(sensors):
        comparison_data.append({
            'n_samples': n_samples,
            'sensor': sensor,
            'ricci': res['ricci'][i],
            'sectional': res['sectional'][i],
            'combined': res['combined'][i],
            'impact': res['impact'][i]
        })

df_comparison = pd.DataFrame(comparison_data)

# Compute rankings for each sample size
for n_samples in sample_sizes:
    mask = df_comparison['n_samples'] == n_samples
    df_comparison.loc[mask, 'impact_rank'] = df_comparison.loc[mask, 'impact'].rank(ascending=False)
    df_comparison.loc[mask, 'ricci_rank'] = df_comparison.loc[mask, 'ricci'].rank(ascending=False)
    df_comparison.loc[mask, 'sectional_rank'] = df_comparison.loc[mask, 'sectional'].rank(ascending=False)

# Pivot for easier comparison
pivot_impact = df_comparison.pivot(index='sensor', columns='n_samples', values='impact')
pivot_rank = df_comparison.pivot(index='sensor', columns='n_samples', values='impact_rank')
pivot_ricci = df_comparison.pivot(index='sensor', columns='n_samples', values='ricci')
pivot_sectional = df_comparison.pivot(index='sensor', columns='n_samples', values='sectional')

# Rank correlation analysis
print("\n📊 RANK CORRELATION ANALYSIS (Impact Scores):")
print("-" * 80)

correlations = {}
for i, n1 in enumerate(sample_sizes):
    for n2 in sample_sizes[i + 1:]:
        rank1 = pivot_rank[n1].values
        rank2 = pivot_rank[n2].values

        spearman_corr, spearman_p = spearmanr(rank1, rank2)
        kendall_corr, kendall_p = kendalltau(rank1, rank2)

        print(f"\n{n1} vs {n2} samples:")
        print(f"  Spearman ρ = {spearman_corr:.4f} (p={spearman_p:.4e})")
        print(f"  Kendall τ = {kendall_corr:.4f} (p={kendall_p:.4e})")

        correlations[f'{n1}_vs_{n2}'] = {
            'spearman': spearman_corr,
            'kendall': kendall_corr
        }

# Value correlation analysis
print("\n\n📈 VALUE CORRELATION ANALYSIS:")
print("-" * 80)

for metric_name, pivot_data in [('Impact', pivot_impact), ('Ricci', pivot_ricci), ('Sectional', pivot_sectional)]:
    print(f"\n{metric_name} Scores:")
    for i, n1 in enumerate(sample_sizes):
        for n2 in sample_sizes[i + 1:]:
            val1 = pivot_data[n1].values
            val2 = pivot_data[n2].values

            pearson_corr = np.corrcoef(val1, val2)[0, 1]
            print(f"  {n1} vs {n2}: Pearson r = {pearson_corr:.4f}")

# Top-K agreement
print("\n\n🎯 TOP-5 AGREEMENT ANALYSIS:")
print("-" * 80)

top_k = 5
for i, n1 in enumerate(sample_sizes):
    for n2 in sample_sizes[i + 1:]:
        top_k_n1 = set(pivot_rank.nlargest(top_k, n1).index)
        top_k_n2 = set(pivot_rank.nlargest(top_k, n2).index)

        agreement = len(top_k_n1 & top_k_n2)

        print(f"\n{n1} vs {n2} samples:")
        print(f"  Top-{top_k} from {n1}: {sorted(top_k_n1)}")
        print(f"  Top-{top_k} from {n2}: {sorted(top_k_n2)}")
        print(f"  Agreement: {agreement}/{top_k} ({agreement / top_k * 100:.0f}%)")

# Stability score per sensor
print("\n\n🔍 SENSOR STABILITY SCORES:")
print("-" * 80)

stability_scores = {}
for sensor in sensors:
    ranks = pivot_rank.loc[sensor].values
    rank_std = ranks.std()
    rank_range = ranks.max() - ranks.min()

    # Lower is more stable
    stability_score = rank_std + 0.5 * rank_range
    stability_scores[sensor] = stability_score

stability_df = pd.DataFrame.from_dict(stability_scores, orient='index', columns=['stability_score'])
stability_df = stability_df.sort_values('stability_score')

print("\nMost Stable Rankings (consistent across sample sizes):")
print(stability_df.head(10))

print("\nLeast Stable Rankings (vary across sample sizes):")
print(stability_df.tail(5))

# ==================== VISUALIZATION ====================
print(f"\n{'=' * 80}")
print("GENERATING VISUALIZATIONS")
print(f"{'=' * 80}")

fig = plt.figure(figsize=(18, 12))

# 1. Impact scores comparison
ax1 = fig.add_subplot(3, 3, 1)
width = 0.25
x_pos = np.arange(len(sensors))
for i, n_samples in enumerate(sample_sizes):
    values = pivot_impact[n_samples].values
    ax1.bar(x_pos + i * width, values, width, label=f'{n_samples} samples', alpha=0.8)
ax1.set_xticks(x_pos + width)
ax1.set_xticklabels(sensors, rotation=45, ha='right', fontsize=8)
ax1.set_ylabel('Impact Score')
ax1.set_title('Impact Scores Across Sample Sizes', fontweight='bold')
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# 2. Rankings comparison
ax2 = fig.add_subplot(3, 3, 2)
for i, n_samples in enumerate(sample_sizes):
    values = pivot_rank[n_samples].values
    ax2.bar(x_pos + i * width, values, width, label=f'{n_samples} samples', alpha=0.8)
ax2.set_xticks(x_pos + width)
ax2.set_xticklabels(sensors, rotation=45, ha='right', fontsize=8)
ax2.set_ylabel('Rank (1=most critical)')
ax2.set_title('Rankings Across Sample Sizes', fontweight='bold')
ax2.legend()
ax2.grid(axis='y', alpha=0.3)
ax2.invert_yaxis()  # Lower rank number = better

# 3. Rank correlation heatmap
ax3 = fig.add_subplot(3, 3, 3)
corr_matrix = np.zeros((len(sample_sizes), len(sample_sizes)))
for i, n1 in enumerate(sample_sizes):
    for j, n2 in enumerate(sample_sizes):
        if i == j:
            corr_matrix[i, j] = 1.0
        else:
            corr_matrix[i, j] = spearmanr(pivot_rank[n1], pivot_rank[n2])[0]

im = ax3.imshow(corr_matrix, cmap='RdYlGn', vmin=0, vmax=1)
ax3.set_xticks(range(len(sample_sizes)))
ax3.set_yticks(range(len(sample_sizes)))
ax3.set_xticklabels([f'{n}' for n in sample_sizes])
ax3.set_yticklabels([f'{n}' for n in sample_sizes])
ax3.set_title('Spearman Rank Correlation', fontweight='bold')

for i in range(len(sample_sizes)):
    for j in range(len(sample_sizes)):
        text = ax3.text(j, i, f'{corr_matrix[i, j]:.2f}',
                        ha="center", va="center", color="black", fontsize=10)
plt.colorbar(im, ax=ax3)

# 4. 100 vs 178 scatter
ax4 = fig.add_subplot(3, 3, 4)
ax4.scatter(pivot_rank[100], pivot_rank[178], s=100, alpha=0.6)
for sensor in sensors:
    ax4.annotate(sensor, (pivot_rank.loc[sensor, 100], pivot_rank.loc[sensor, 178]),
                 fontsize=8, alpha=0.7)
ax4.plot([1, n_sensors], [1, n_sensors], 'r--', alpha=0.5, label='Perfect agreement')
ax4.set_xlabel('Rank (100 samples)')
ax4.set_ylabel('Rank (178 samples)')
ax4.set_title('100 vs 178 Samples: Rank Comparison', fontweight='bold')
ax4.legend()
ax4.grid(alpha=0.3)

# 5. 150 vs 178 scatter
ax5 = fig.add_subplot(3, 3, 5)
ax5.scatter(pivot_rank[150], pivot_rank[178], s=100, alpha=0.6, c='coral')
for sensor in sensors:
    ax5.annotate(sensor, (pivot_rank.loc[sensor, 150], pivot_rank.loc[sensor, 178]),
                 fontsize=8, alpha=0.7)
ax5.plot([1, n_sensors], [1, n_sensors], 'r--', alpha=0.5, label='Perfect agreement')
ax5.set_xlabel('Rank (150 samples)')
ax5.set_ylabel('Rank (178 samples)')
ax5.set_title('150 vs 178 Samples: Rank Comparison', fontweight='bold')
ax5.legend()
ax5.grid(alpha=0.3)

# 6. Ricci curvature stability
ax6 = fig.add_subplot(3, 3, 6)
for i, n_samples in enumerate(sample_sizes):
    values = pivot_ricci[n_samples].values
    ax6.bar(x_pos + i * width, values, width, label=f'{n_samples} samples', alpha=0.8)
ax6.set_xticks(x_pos + width)
ax6.set_xticklabels(sensors, rotation=45, ha='right', fontsize=8)
ax6.set_ylabel('Ricci Curvature')
ax6.set_title('Ricci Curvature Stability', fontweight='bold')
ax6.legend()
ax6.grid(axis='y', alpha=0.3)

# 7. Sectional curvature stability
ax7 = fig.add_subplot(3, 3, 7)
for i, n_samples in enumerate(sample_sizes):
    values = pivot_sectional[n_samples].values
    ax7.bar(x_pos + i * width, values, width, label=f'{n_samples} samples', alpha=0.8)
ax7.set_xticks(x_pos + width)
ax7.set_xticklabels(sensors, rotation=45, ha='right', fontsize=8)
ax7.set_ylabel('Sectional Curvature')
ax7.set_title('Sectional Curvature Stability', fontweight='bold')
ax7.legend()
ax7.grid(axis='y', alpha=0.3)

# 8. Stability scores
ax8 = fig.add_subplot(3, 3, 8)
stability_sorted = stability_df.sort_values('stability_score')
colors_stab = ['green' if s < stability_df['stability_score'].median() else 'red'
               for s in stability_sorted['stability_score']]
ax8.barh(range(len(stability_sorted)), stability_sorted['stability_score'], color=colors_stab)
ax8.set_yticks(range(len(stability_sorted)))
ax8.set_yticklabels(stability_sorted.index, fontsize=8)
ax8.set_xlabel('Stability Score (lower = more stable)')
ax8.set_title('Sensor Ranking Stability', fontweight='bold')
ax8.axvline(x=stability_df['stability_score'].median(), color='gray',
            linestyle='--', alpha=0.5, label='Median')
ax8.legend()
ax8.grid(axis='x', alpha=0.3)

# 9. Value correlation across sample sizes
ax9 = fig.add_subplot(3, 3, 9)
ax9.scatter(pivot_impact[100], pivot_impact[178], s=100, alpha=0.6, label='100 vs 178')
ax9.scatter(pivot_impact[150], pivot_impact[178], s=100, alpha=0.6, label='150 vs 178')
for sensor in sensors:
    ax9.annotate(sensor, (pivot_impact.loc[sensor, 150], pivot_impact.loc[sensor, 178]),
                 fontsize=7, alpha=0.6)
ax9.set_xlabel('Impact Score (100/150 samples)')
ax9.set_ylabel('Impact Score (178 samples)')
ax9.set_title('Impact Score Value Correlation', fontweight='bold')
ax9.legend()
ax9.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('dg_sample_consistency.png', dpi=150, bbox_inches='tight')
print("✓ Saved: dg_sample_consistency.png")
plt.show()

# ==================== FINAL REPORT ====================
print(f"\n{'=' * 80}")
print("CONSISTENCY SUMMARY REPORT")
print(f"{'=' * 80}")

avg_spearman = np.mean([v['spearman'] for v in correlations.values()])
avg_kendall = np.mean([v['kendall'] for v in correlations.values()])

print(f"""
📊 OVERALL CONSISTENCY METRICS:

  Average Spearman Correlation: {avg_spearman:.4f}
  Average Kendall Correlation: {avg_kendall:.4f}

  Interpretation:
  {'  ✅ EXCELLENT consistency (ρ > 0.9)' if avg_spearman > 0.9 else ''}
  {'  ✓ GOOD consistency (0.7 < ρ < 0.9)' if 0.7 < avg_spearman <= 0.9 else ''}
  {'  ⚠️  MODERATE consistency (0.5 < ρ < 0.7)' if 0.5 < avg_spearman <= 0.7 else ''}
  {'  ❌ POOR consistency (ρ < 0.5)' if avg_spearman <= 0.5 else ''}

🎯 KEY FINDINGS:

1. RANKING STABILITY:
   - Most stable sensors: {', '.join(stability_df.head(3).index.tolist())}
   - Least stable sensors: {', '.join(stability_df.tail(3).index.tolist())}

2. SAMPLE SIZE RECOMMENDATION:
   {'   ✓ 100 samples appear sufficient (high correlation with 178)' if correlations.get('100_vs_178', {}).get('spearman', 0) > 0.85 else ''}
   {'   ⚠️  Consider using 150+ samples for better stability' if correlations.get('100_vs_178', {}).get('spearman', 0) <= 0.85 else ''}

3. CRITICAL SENSORS (consistent across all sample sizes):
""")

# Find sensors in top-5 for ALL sample sizes
top_5_sets = [set(pivot_rank.nlargest(5, n).index) for n in sample_sizes]
always_critical = set.intersection(*top_5_sets)

if always_critical:
    print(f"   Sensors ALWAYS in top-5: {sorted(always_critical)}")
else:
    print("   No sensors consistently in top-5 across all sample sizes")

print(f"\n{'=' * 80}")
print("Analysis Complete!")
print(f"{'=' * 80}")