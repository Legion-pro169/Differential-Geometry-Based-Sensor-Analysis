# dg_removal_validation.py
# Run after you have: temperature_filled_matrix.csv  and dg result CSV (optional)
# Requires: numpy, pandas, sklearn, scipy (optional), matplotlib (optional)

import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.manifold import Isomap
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist, squareform

# ---------- USER PARAMETERS ----------
PIVOT_PATH = "temperature_filled_matrix.csv"   # sensors x time (index=moteid)
REMOVE_LISTS = [ ['15'], ['11'], ['26'], ['15','11','26'] ]  # tests to run (sensor ids as strings)
TOP_PCS = 5           # number of PCs to use for reconstruction / PCA checks
ISOMAP_NEIGHBORS = 6  # neighbors for Isomap embedding
RANDOM_STATE = 0
OUT_DIR = "removal_validation_outputs"
# --------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# 1) Load data
pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print("Loaded pivot shape (sensors x time):", pivot.shape)
sensors = pivot.index.astype(str).tolist()
data = pivot.values.astype(float)  # shape (n_sensors, n_time)

# Standardize rows (sensor-wise) as we used before in DG pipeline
row_mean = data.mean(axis=1, keepdims=True)
row_std = data.std(axis=1, ddof=0, keepdims=True)
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std
df_scaled = pd.DataFrame(data_scaled, index=sensors, columns=pivot.columns)

# Helper functions
def pca_explained_and_recon(data_mat, top_k):
    """Return explained variance sum and reconstruction MSE using top_k PCs (PCA fitted on sensors)."""
    # data_mat: (n_sensors, n_time)
    pca = PCA(n_components=min(top_k, min(data_mat.shape)))
    scores = pca.fit_transform(data_mat)
    explained_sum = pca.explained_variance_ratio_.sum()
    # reconstruction
    recon = pca.inverse_transform(scores)
    mse = mean_squared_error(data_mat, recon)
    return explained_sum, mse

def pairwise_distance_change(matA, matB):
    """Compute Frobenius norm of difference of pairwise distance matrices, normalized by baseline Frobenius."""
    D1 = squareform(pdist(matA, metric='euclidean'))
    D2 = squareform(pdist(matB, metric='euclidean'))
    diff = D1 - D2
    frob = np.linalg.norm(diff, ord='fro')
    baseline = np.linalg.norm(D1, ord='fro')
    rel = frob / (baseline + 1e-12)
    return frob, rel

def embedding_procrustes_diff(matA, matB, n_components=2, n_neighbors=6):
    """
    Compute 2D embeddings (Isomap) for matA, matB and return Procrustes disparity.
    Falls back to PCA 2D if Isomap fails.
    """
    try:
        isoA = Isomap(n_components=n_components, n_neighbors=min(n_neighbors, max(2, matA.shape[0]-1)))
        embA = isoA.fit_transform(matA)
        isoB = Isomap(n_components=n_components, n_neighbors=min(n_neighbors, max(2, matB.shape[0]-1)))
        embB = isoB.fit_transform(matB)
    except Exception:
        # fallback to PCA
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components)
        embA = pca.fit_transform(matA)
        embB = pca.fit_transform(matB)
    # procrustes expects same number of points in same order. We'll align by remaining sensors order.
    # If matB is missing removed sensors, we embed both datasets independently (same ordering) so shapes match by number of rows.
    # Use scipy.spatial.procrustes
    try:
        mtx1, mtx2, disparity = procrustes(embA, embB)
    except Exception:
        # fallback: compute normalized squared difference
        disparity = np.mean((embA - embB)**2)
    return disparity

def predictability_r2(target_sensor, data_df, cv=5, alpha_list=(0.1,1.0,10.0)):
    """
    Train a RidgeCV model to predict target_sensor's timeseries from other sensors' timeseries (across sensors as samples).
    We transpose: predictors are sensors? careful:
    Our data layout: rows = sensors, cols = time samples.
    We want to predict one sensor's vector from remaining sensors: do regression across sensors or across time?
    We'll predict the target sensor's time-series using remaining sensors' time-series as features (fit over time points).
    So X shape = (n_time, n_features), y shape = (n_time,)
    """
    # prepare data: predictors = remaining sensors, shape (n_time, n_features)
    sensors_list = list(data_df.index.astype(str))
    if str(target_sensor) not in sensors_list:
        raise ValueError("target not in sensors")
    X_df = data_df.drop(index=str(target_sensor)).T  # now rows = time, cols = sensors_except_target
    y = data_df.loc[str(target_sensor)].values       # length = n_time
    # standardize features (by time)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_df)
    # RidgeCV across alphas, use cv
    model = RidgeCV(alphas=alpha_list, scoring='r2', cv=KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE))
    model.fit(Xs, y)
    y_pred = model.predict(Xs)
    r2 = r2_score(y, y_pred)
    return r2, model.alpha_

# Baseline metrics (full dataset)
base_explained, base_mse = pca_explained_and_recon(data_scaled, TOP_PCS)
print(f"BASELINE: Top-{TOP_PCS} PCA explained sum = {base_explained:.4f}, recon MSE = {base_mse:.6f}")

# baseline pairwise distances and embedding (we'll use for relative comparison)
base_pairwise = squareform(pdist(data_scaled, metric='euclidean'))
# baseline embedding for procrustes: use Isomap or PCA 2D
try:
    iso = Isomap(n_components=2, n_neighbors=min(ISOMAP_NEIGHBORS, max(2, data_scaled.shape[0]-1)))
    base_emb = iso.fit_transform(data_scaled)
except Exception:
    from sklearn.decomposition import PCA
    base_emb = PCA(n_components=2).fit_transform(data_scaled)

# Results container
results = []

for remove_group in REMOVE_LISTS:
    remove_group = [str(x) for x in remove_group]
    print("\n--- Testing removal:", remove_group)
    # check sensors exist
    missing = [s for s in remove_group if s not in sensors]
    if missing:
        print(" WARNING: sensors not found and will be skipped:", missing)
    keep = [s for s in sensors if s not in remove_group]
    mat_keep = df_scaled.loc[keep].values  # rows = remaining sensors

    # 1) PCA explained & recon on reduced set (fit PCA on reduced sensor set)
    explained_red, mse_red = pca_explained_and_recon(mat_keep, TOP_PCS)

    # 2) Pairwise distance change (compare distances among remaining sensors)
    frob, rel = pairwise_distance_change(mat_keep, df_scaled.loc[keep].values)  # here identical, but for completeness
    # To compute relative change vs baseline for remaining sensors, build full baseline matrix restricted to keep set
    baseline_keep = df_scaled.loc[keep].values
    frob2 = np.linalg.norm(squareform(pdist(baseline_keep)) - squareform(pdist(mat_keep)), ord='fro')
    rel2 = frob2 / (np.linalg.norm(squareform(pdist(baseline_keep)), ord='fro') + 1e-12)

    # 3) embedding procrustes disparity between baseline_keep embedding and reduced embedding
    try:
        # compute baseline embedding on baseline_keep, and reduced embedding on mat_keep (should equal but kept for method)
        # Here baseline_keep == mat_keep (we did not recompute baseline with removed sensors), but to check global effect we'd recompute baseline embedding without removed sensors:
        baseline_emb_keep = base_emb[[sensors.index(s) for s in keep], :]  # embedding coordinates of the kept sensors in baseline embedding
        # recompute embedding on mat_keep
        try:
            iso2 = Isomap(n_components=2, n_neighbors=min(ISOMAP_NEIGHBORS, max(2, mat_keep.shape[0]-1)))
            emb_keep = iso2.fit_transform(mat_keep)
        except Exception:
            from sklearn.decomposition import PCA
            emb_keep = PCA(n_components=2).fit_transform(mat_keep)
        disparity = embedding_procrustes_diff(baseline_emb_keep, emb_keep, n_components=2, n_neighbors=ISOMAP_NEIGHBORS)
    except Exception as e:
        disparity = np.nan

    # 4) Predictability: for each removed sensor, attempt to predict it from remaining sensors (R^2)
    predict_results = {}
    for s in remove_group:
        if s not in sensors:
            predict_results[s] = np.nan
            continue
        try:
            r2, alpha = predictability_r2(s, df_scaled, cv=4)
            predict_results[s] = float(r2)
        except Exception as e:
            predict_results[s] = np.nan

    # 5) Aggregate result metrics
    res = {
        'removed': ",".join(remove_group),
        'n_removed': len(remove_group),
        'explained_full': float(base_explained),
        'explained_reduced': float(explained_red),
        'explained_drop': float(base_explained - explained_red),
        'recon_mse_full': float(base_mse),
        'recon_mse_reduced': float(mse_red),
        'recon_mse_change': float((mse_red - base_mse) / (base_mse + 1e-12)),
        'pairwise_frob_diff': float(frob2),
        'pairwise_relative': float(rel2),
        'embedding_procrustes_disparity': float(disparity),
        'predict_r2s': predict_results
    }
    results.append(res)
    print("Explained drop:", res['explained_drop'])
    print("Recon MSE relative change:", res['recon_mse_change'])
    print("Pairwise relative change:", res['pairwise_relative'])
    print("Embedding Procrustes disparity:", res['embedding_procrustes_disparity'])
    print("Predict R2 per removed sensor:", predict_results)

# Save results
out_df = pd.DataFrame(results)
out_csv = os.path.join(OUT_DIR, "removal_validation_summary.csv")
out_df.to_csv(out_csv, index=False)
print("\nSaved summary to", out_csv)
