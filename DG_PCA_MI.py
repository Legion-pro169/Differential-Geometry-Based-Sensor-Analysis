# COMPARISON_ANALYSIS.py
"""
Compare DG Pipeline results with PCA and Mutual Information analysis
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr

# Load DG pipeline results
dg_results = pd.read_csv("improved_dg_temperature_results.csv")

# Load original data
pivot = pd.read_csv("temperature_filled_matrix.csv", index_col=0)
data = pivot.values.astype(float)

# Standardize data (same as DG pipeline)
row_mean = data.mean(axis=1, keepdims=True)
row_std = data.std(axis=1, ddof=1, keepdims=True)
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std

sensors = pivot.index.astype(str).tolist()

print("=" * 70)
print("COMPARISON: DG PIPELINE vs PCA vs MUTUAL INFORMATION")
print("=" * 70)

# 1) PCA ANALYSIS
print("\n1) PRINCIPAL COMPONENT ANALYSIS")
print("-" * 40)

pca = PCA()
pca_features = pca.fit_transform(data_scaled)

# Sensor importance via PCA reconstruction error
pca_importance = np.zeros(len(sensors))
for i, sensor_data in enumerate(data_scaled):
    # Reconstruction error when excluding this sensor
    mask = np.ones(len(sensors), dtype=bool)
    mask[i] = False
    reduced_data = data_scaled[mask]

    # Fit PCA on reduced data
    pca_reduced = PCA(n_components=min(5, reduced_data.shape[1]))
    pca_reduced.fit(reduced_data)

    # Reconstruct original sensor from reduced PCA
    sensor_reconstructed = pca_reduced.inverse_transform(
        pca_reduced.transform([sensor_data])
    )

    # Reconstruction error
    pca_importance[i] = np.sqrt(np.mean((sensor_data - sensor_reconstructed[0]) ** 2))

print(f"✓ PCA importance computed")
print(f"  Mean reconstruction error: {np.mean(pca_importance):.4f}")

# 2) MUTUAL INFORMATION ANALYSIS
print("\n2) MUTUAL INFORMATION ANALYSIS")
print("-" * 40)

# Compute MI between each sensor and all others
mi_scores = np.zeros(len(sensors))

for i in range(len(sensors)):
    target_sensor = data_scaled[i]

    # MI with all other sensors
    mi_values = []
    for j in range(len(sensors)):
        if i != j:
            mi = mutual_info_regression(
                data_scaled[j].reshape(-1, 1),
                target_sensor,
                random_state=42
            )[0]
            mi_values.append(mi)

    mi_scores[i] = np.mean(mi_values) if mi_values else 0

print(f"✓ Mutual information scores computed")
print(f"  Average MI: {np.mean(mi_scores):.4f}")

# 3) CREATE COMPARISON DATAFRAME
comparison_df = pd.DataFrame({
    'sensor': sensors,
    'dg_impact': dg_results['impact_score'],
    'dg_combined_curvature': dg_results['combined_curvature'],
    'dg_ricci': dg_results['ricci_curvature'],
    'pca_importance': pca_importance,
    'mutual_info': mi_scores
})

# Rank correlations
correlation_dg_pca = spearmanr(comparison_df['dg_impact'], comparison_df['pca_importance'])[0]
correlation_dg_mi = spearmanr(comparison_df['dg_impact'], comparison_df['mutual_info'])[0]
correlation_pca_mi = spearmanr(comparison_df['pca_importance'], comparison_df['mutual_info'])[0]

print(f"\n3) RANK CORRELATIONS (Spearman)")
print("-" * 40)
print(f"DG Impact vs PCA Importance: {correlation_dg_pca:.3f}")
print(f"DG Impact vs Mutual Info:    {correlation_dg_mi:.3f}")
print(f"PCA Importance vs Mutual Info: {correlation_pca_mi:.3f}")

# 4) CONSISTENCY ANALYSIS
print(f"\n4) CONSISTENCY ANALYSIS")
print("-" * 40)

# Top 10 sensors by each method
top10_dg = set(comparison_df.nlargest(10, 'dg_impact')['sensor'])
top10_pca = set(comparison_df.nlargest(10, 'pca_importance')['sensor'])
top10_mi = set(comparison_df.nlargest(10, 'mutual_info')['sensor'])

overlap_dg_pca = len(top10_dg.intersection(top10_pca))
overlap_dg_mi = len(top10_dg.intersection(top10_mi))
overlap_all = len(top10_dg.intersection(top10_pca).intersection(top10_mi))

print(f"Overlap DG-PCA (top 10): {overlap_dg_pca}/10 sensors")
print(f"Overlap DG-MI (top 10):  {overlap_dg_mi}/10 sensors")
print(f"Overlap ALL (top 10):    {overlap_all}/10 sensors")

# 5) VISUALIZE COMPARISONS
print(f"\n5) GENERATING COMPARISON VISUALIZATIONS")
print("-" * 40)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Plot 1: DG Impact vs PCA Importance
ax1 = axes[0, 0]
scatter = ax1.scatter(comparison_df['dg_impact'], comparison_df['pca_importance'],
                      alpha=0.6, s=60, c=comparison_df['dg_combined_curvature'], cmap='viridis')
ax1.set_xlabel('DG Impact Score')
ax1.set_ylabel('PCA Importance')
ax1.set_title(f'DG vs PCA\n(Spearman ρ = {correlation_dg_pca:.3f})', fontweight='bold')
plt.colorbar(scatter, ax=ax1, label='DG Combined Curvature')
ax1.grid(alpha=0.3)

# Plot 2: DG Impact vs Mutual Information
ax2 = axes[0, 1]
scatter = ax2.scatter(comparison_df['dg_impact'], comparison_df['mutual_info'],
                      alpha=0.6, s=60, c=comparison_df['dg_combined_curvature'], cmap='viridis')
ax2.set_xlabel('DG Impact Score')
ax2.set_ylabel('Mutual Information')
ax2.set_title(f'DG vs Mutual Info\n(Spearman ρ = {correlation_dg_mi:.3f})', fontweight='bold')
plt.colorbar(scatter, ax=ax2, label='DG Combined Curvature')
ax2.grid(alpha=0.3)

# Plot 3: PCA vs Mutual Information
ax3 = axes[0, 2]
scatter = ax3.scatter(comparison_df['pca_importance'], comparison_df['mutual_info'],
                      alpha=0.6, s=60, c=comparison_df['dg_impact'], cmap='plasma')
ax3.set_xlabel('PCA Importance')
ax3.set_ylabel('Mutual Information')
ax3.set_title(f'PCA vs Mutual Info\n(Spearman ρ = {correlation_pca_mi:.3f})', fontweight='bold')
plt.colorbar(scatter, ax=ax3, label='DG Impact Score')
ax3.grid(alpha=0.3)

# Plot 4: Top 20 Sensors Comparison
ax4 = axes[1, 0]
top_20_dg = comparison_df.nlargest(20, 'dg_impact')
x_pos = np.arange(len(top_20_dg))
width = 0.25

ax4.bar(x_pos - width, top_20_dg['dg_impact'], width, label='DG Impact', alpha=0.8)
ax4.bar(x_pos, top_20_dg['pca_importance'], width, label='PCA Importance', alpha=0.8)
ax4.bar(x_pos + width, top_20_dg['mutual_info'], width, label='Mutual Info', alpha=0.8)

ax4.set_xlabel('Sensor Rank (by DG Impact)')
ax4.set_ylabel('Normalized Scores')
ax4.set_title('Top 20 Sensors: Method Comparison', fontweight='bold')
ax4.legend()
ax4.set_xticks(x_pos[::2])
ax4.set_xticklabels(top_20_dg['sensor'].iloc[::2], rotation=45, ha='right')
ax4.grid(alpha=0.3)

# Plot 5: Rank Correlation Heatmap
ax5 = axes[1, 1]
methods = ['dg_impact', 'pca_importance', 'mutual_info']
corr_matrix = comparison_df[methods].corr(method='spearman')

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, ax=ax5, cbar_kws={'label': 'Spearman Correlation'})
ax5.set_title('Rank Correlation Matrix', fontweight='bold')

# Plot 6: Consistency Venn-like diagram
ax6 = axes[1, 2]
consistency_data = [overlap_dg_pca, overlap_dg_mi, overlap_all]
labels = ['DG-PCA\nOverlap', 'DG-MI\nOverlap', 'All Three\nOverlap']
colors = ['lightblue', 'lightcoral', 'gold']

bars = ax6.bar(labels, consistency_data, color=colors, alpha=0.7, edgecolor='black')
ax6.set_ylabel('Number of Sensors (Top 10)')
ax6.set_title('Method Consistency in Top 10', fontweight='bold')
ax6.grid(alpha=0.3, axis='y')

# Add value labels on bars
for bar, value in zip(bars, consistency_data):
    ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
             f'{value}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig("dg_pca_mi_comparison.png", dpi=150, bbox_inches='tight')
plt.show()

# 6) INTERPRETATION GUIDE
print(f"\n6) INTERPRETATION GUIDE")
print("-" * 40)

print(f"""
CORRELATION INTERPRETATION:
• ρ > 0.7: Strong agreement between methods
• 0.5 < ρ < 0.7: Moderate agreement  
• 0.3 < ρ < 0.5: Weak agreement
• ρ < 0.3: Little to no agreement

YOUR RESULTS:
• DG vs PCA:     {correlation_dg_pca:.3f} → {'STRONG' if correlation_dg_pca > 0.7 else 'MODERATE' if correlation_dg_pca > 0.5 else 'WEAK' if correlation_dg_pca > 0.3 else 'LITTLE'} agreement
• DG vs MI:      {correlation_dg_mi:.3f} → {'STRONG' if correlation_dg_mi > 0.7 else 'MODERATE' if correlation_dg_mi > 0.5 else 'WEAK' if correlation_dg_mi > 0.3 else 'LITTLE'} agreement
• PCA vs MI:     {correlation_pca_mi:.3f} → {'STRONG' if correlation_pca_mi > 0.7 else 'MODERATE' if correlation_pca_mi > 0.5 else 'WEAK' if correlation_pca_mi > 0.3 else 'LITTLE'} agreement

CONSISTENCY INTERPRETATION:
• High overlap (>7/10): Methods largely agree on critical sensors
• Medium overlap (4-6/10): Partial agreement with some differences
• Low overlap (<4/10): Methods identify different sensors as critical

WHAT THIS MEANS:
• If DG agrees with PCA/MI: Your geometric analysis captures real structural importance
• If DG disagrees: Geometric complexity ≠ information importance
• High DG + Low PCA/MI: Geometrically complex but informationally redundant
• Low DG + High PCA/MI: Topologically important but geometrically simple
""")

# Save comparison results
comparison_df.to_csv("dg_pca_mi_comparison_results.csv", index=False)
print(f"\n✓ Saved comparison results: dg_pca_mi_comparison_results.csv")
print(f"✓ Saved visualization: dg_pca_mi_comparison.png")