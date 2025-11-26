# DG_pipeline_temperature.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from numpy.linalg import eigvals
import matplotlib.pyplot as plt
import time

# --------- User-editable params ----------
PIVOT_PATH = "temperature_filled_matrix.csv"   # path to your filled pivot (sensors x time)
K = 5               # local neighborhood size (4-8 reasonable for ~18 sensors)
IMPACT_NJOBS = 1    # keep 1 for deterministic small datasets; increase for larger sets
SAVE_PREFIX = "dg_temperature"
# -----------------------------------------

# 1) Load pivot (index=moteid, columns=time)
pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print("Loaded pivot shape (sensors x time):", pivot.shape)  # expect (18, 178) or similar

# Quick sanity
if pivot.isna().sum().sum() != 0:
    raise RuntimeError("Pivot still contains NaNs - fill or remove them first.")

# 2) Standardize EACH sensor vector (z-score across time for each sensor)
scaler = StandardScaler()
# Standardize across columns -> treat each row as a sample: need to transform rows, so fit_transform on values
data = pivot.values.astype(float)  # shape: (n_sensors, n_time)
data_scaled = scaler.fit_transform(data)  # scales each column normally; we want to scale rows:
# Correct scaling: subtract row mean and divide by row std
row_mean = data.mean(axis=1, keepdims=True)
row_std  = data.std(axis=1, ddof=0, keepdims=True)
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std

# Put into DataFrame for convenience
sensors = pivot.index.astype(str).tolist()
times = pivot.columns
df_scaled = pd.DataFrame(data_scaled, index=sensors, columns=times)
print("Data scaled. shape:", df_scaled.shape)

# 3) Build k-NN graph among sensors (each sensor is a point in time-dim)
nbrs = NearestNeighbors(n_neighbors=min(K, len(df_scaled)-1), algorithm='auto', n_jobs=IMPACT_NJOBS)
nbrs.fit(df_scaled.values)
distances, indices = nbrs.kneighbors(df_scaled.values)  # indices: for each sensor, indices of its neighbors
print("Computed neighbors. Example (first 3):")
for i in range(min(3, len(sensors))):
    neigh = [sensors[j] for j in indices[i]]
    print(f"Sensor {sensors[i]} -> neighbors: {neigh}")

# 4) Local covariance and curvature proxy function
def local_curvature_for_indices(data_array, neighbor_indices):
    """
    data_array: (n_sensors, n_time)
    neighbor_indices: array shape (n_sensors, K) containing neighbor indices for each sensor
    returns: curvatures list length n_sensors
    """
    curv = []
    for nbr_idx in neighbor_indices:
        pts = data_array[nbr_idx]          # shape: (K, n_time)
        if pts.shape[0] < 2:
            curv.append(0.0)
            continue
        cov = np.cov(pts, rowvar=False)   # covariance across time-dimension => shape (n_time, n_time)
        # compute eigenvalues of the covariance (smallest numerical cost: compute on covariance)
        # we want a scalar proxy: variance of eigenvalues or ratio of top to rest
        ev = eigvals(cov)
        ev = np.real(ev)
        # guard
        if np.all(np.isclose(ev, 0)):
            curv.append(0.0)
        else:
            proxy = float(np.var(ev))
            curv.append(proxy)
    return np.array(curv)

# 5) Compute baseline curvature per sensor
baseline_curvatures = local_curvature_for_indices(df_scaled.values, indices)
mean_baseline_curvature = baseline_curvatures.mean()
print(f"Baseline mean curvature: {mean_baseline_curvature:.6g}")

# Save baseline per-sensor
baseline_df = pd.DataFrame({
    'sensor': sensors,
    'curvature': baseline_curvatures
}).set_index('sensor').sort_values('curvature', ascending=False)
baseline_df.to_csv(f"{SAVE_PREFIX}_baseline_curvature.csv")
print("Saved baseline curvature to", f"{SAVE_PREFIX}_baseline_curvature.csv")

# Plot baseline curvature
plt.figure(figsize=(10,4))
plt.bar(range(len(baseline_df)), baseline_df['curvature'].values)
plt.xticks(range(len(baseline_df)), baseline_df.index, rotation=45, ha='right')
plt.title("Baseline curvature proxy per sensor (temperature manifold)")
plt.tight_layout()
plt.savefig(f"{SAVE_PREFIX}_baseline_curvature.png", dpi=150)
plt.show()

# 6) Sensor-removal impact test (leave-one-out)
n_sensors = len(sensors)
impact_scores = np.zeros(n_sensors)
recomputed_means = np.zeros(n_sensors)

start_time = time.time()
for i in range(n_sensors):
    # build reduced dataset: remove sensor i
    mask = np.ones(n_sensors, dtype=bool)
    mask[i] = False
    reduced_data = df_scaled.values[mask]   # shape: (n_sensors-1, n_time)

    # recompute neighbors on reduced set
    # use K but ensure K <= n-1
    k_local = min(K, reduced_data.shape[0]-1)
    nbrs_r = NearestNeighbors(n_neighbors=max(1,k_local), algorithm='auto', n_jobs=IMPACT_NJOBS)
    nbrs_r.fit(reduced_data)
    _, inds_r = nbrs_r.kneighbors(reduced_data)

    # compute curvatures on reduced set
    curv_r = local_curvature_for_indices(reduced_data, inds_r)
    mean_curv_r = curv_r.mean()
    recomputed_means[i] = mean_curv_r

    # impact = absolute change in mean curvature
    impact_scores[i] = abs(mean_baseline_curvature - mean_curv_r)

    if (i+1) % 5 == 0 or i == n_sensors-1:
        elapsed = time.time() - start_time
        print(f"Processed {i+1}/{n_sensors} sensors; elapsed {elapsed:.1f}s")

# 7) Results table & ranking
result_df = pd.DataFrame({
    'sensor': sensors,
    'baseline_curvature': baseline_curvatures,
    'recomputed_mean_curvature_if_removed': recomputed_means,
    'impact_score': impact_scores
}).set_index('sensor').sort_values('impact_score', ascending=False)

result_df.to_csv(f"{SAVE_PREFIX}_sensor_impact_ranking.csv")
print("Saved sensor impact ranking to", f"{SAVE_PREFIX}_sensor_impact_ranking.csv")
print(result_df.head(20))

# 8) Plot impact scores
plt.figure(figsize=(10,4))
plt.bar(range(len(result_df)), result_df['impact_score'].values)
plt.xticks(range(len(result_df)), result_df.index, rotation=45, ha='right')
plt.title("Sensor removal impact (absolute change in mean curvature)")
plt.tight_layout()
plt.savefig(f"{SAVE_PREFIX}_impact_scores.png", dpi=150)
plt.show()

# 9) Quick interpretation printout
most_critical = result_df.index[0]
most_redundant = result_df.index[-1]
print(f"\nMost critical sensor (highest impact): {most_critical} with impact {result_df.iloc[0].impact_score:.6g}")
print(f"Most redundant sensor (lowest impact): {most_redundant} with impact {result_df.iloc[-1].impact_score:.6g}")

# Done
print("\nDG pipeline complete. Files produced:")
print(f" - {SAVE_PREFIX}_baseline_curvature.csv")
print(f" - {SAVE_PREFIX}_baseline_curvature.png")
print(f" - {SAVE_PREFIX}_sensor_impact_ranking.csv")
print(f" - {SAVE_PREFIX}_impact_scores.png")
