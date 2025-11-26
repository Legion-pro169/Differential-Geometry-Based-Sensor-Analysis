# dg_removal_validation_test_14_16.py
# Validates information loss when removing sensors 16, 14, and both [16,14].
# Run where temperature_filled_matrix.csv is available.

import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.manifold import Isomap
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist, squareform

# ---------- USER PARAMETERS ----------
PIVOT_PATH = "temperature_filled_matrix.csv"   # sensors x time (index=moteid)
# Tests: sensor 16, sensor 14, and pair (16,14)
REMOVE_LISTS = [ ['16'], ['14'], ['16','14'] ]
TOP_PCS = 5
ISOMAP_NEIGHBORS = 6
RANDOM_STATE = 0
OUT_DIR = "removal_validation_outputs"
# --------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# 1) Load data
pivot = pd.read_csv(PIVOT_PATH, index_col=0)
print("Loaded pivot shape (sensors x time):", pivot.shape)
sensors = pivot.index.astype(str).tolist()
data = pivot.values.astype(float)  # shape (n_sensors, n_time)

# Standardize rows (sensor-wise) as in DG pipeline
row_mean = data.mean(axis=1, keepdims=True)
row_std = data.std(axis=1, ddof=0, keepdims=True)
row_std[row_std == 0] = 1.0
data_scaled = (data - row_mean) / row_std
df_scaled = pd.DataFrame(data_scaled, index=sensors, columns=pivot.columns)

# Helper functions (same as before)
def pca_explained_and_recon(data_mat, top_k):
    pca = PCA(n_components=min(top_k, min(data_mat.shape)))
    scores = pca.fit_transform(data_mat)
    explained_sum = pca.explained_variance_ratio_.sum()
    recon = pca.inverse_transform(scores)
    mse = mean_squared_error(data_mat, recon)
    return explained_sum, mse

def pairwise_distance_change(matA, matB):
    D1 = squareform(pdist(matA, metric='euclidean'))
    D2 = squareform(pdist(matB, metric='euclidean'))
    diff = D1 - D2
    frob = np.linalg.norm(diff, ord='fro')
    baseline = np.linalg.norm(D1, ord='fro')
    rel = frob / (baseline + 1e-12)
    return frob, rel

def embedding_procrustes_diff(matA, matB, n_components=2, n_neighbors=6):
    try:
        isoA = Isomap(n_components=n_components, n_neighbors=min(n_neighbors, max(2, matA.shape[0]-1)))
        embA = isoA.fit_transform(matA)
        isoB = Isomap(n_components=n_components, n_neighbors=min(n_neighbors, max(2, matB.shape[0]-1)))
        embB = isoB.fit_transform(matB)
    except Exception:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components)
        embA = pca.fit_transform(matA)
        embB = pca.fit_transform(matB)
    try:
        mtx1, mtx2, disparity = procrustes(embA, embB)
    except Exception:
        disparity = np.mean((embA - embB)**2)
    return disparity

def predictability_r2(target_sensor, data_df, cv=5, alpha_list=(0.1,1.0,10.0)):
    sensors_list = list(data_df.index.astype(str))
    if str(target_sensor) not in sensors_list:
        raise ValueError("target not in sensors")
    X_df = data_df.drop(index=str(target_sensor)).T
    y = data_df.loc[str(target_sensor)].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_df)
    model = RidgeCV(alphas=alpha_list, scoring='r2', cv=KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE))
    model.fit(Xs, y)
    y_pred = model.predict(Xs)
    r2 = r2_score(y, y_pred)
    return r2, model.alpha_

# Baseline metrics
base_explained, base_mse = pca_explained_and_recon(data_scaled, TOP_PCS)
print(f"BASELINE: Top-{TOP_PCS} PCA explained sum = {base_explained:.6f}, recon MSE = {base_mse:.6f}")

# baseline embedding for kept-sensor reference
try:
    iso = Isomap(n_components=2, n_neighbors=min(ISOMAP_NEIGHBORS, max(2, data_scaled.shape[0]-1)))
    base_emb = iso.fit_transform(data_scaled)
except Exception:
    from sklearn.decomposition import PCA
    base_emb = PCA(n_components=2).fit_transform(data_scaled)

results = []

for remove_group in REMOVE_LISTS:
    remove_group = [str(x) for x in remove_group]
    print("\n--- Testing removal:", remove_group)
    missing = [s for s in remove_group if s not in sensors]
    if missing:
        print(" WARNING: sensors not found and will be skipped:", missing)
    keep = [s for s in sensors if s not in remove_group]
    mat_keep = df_scaled.loc[keep].values

    explained_red, mse_red = pca_explained_and_recon(mat_keep, TOP_PCS)

    # relative pairwise change vs baseline restricted to keep sensors
    baseline_keep = df_scaled.loc[keep].values
    frob2 = np.linalg.norm(squareform(pdist(baseline_keep)) - squareform(pdist(mat_keep)), ord='fro')
    rel2 = frob2 / (np.linalg.norm(squareform(pdist(baseline_keep)), ord='fro') + 1e-12)

    # embedding disparity between baseline keep-embedding and recomputed embedding
    try:
        baseline_emb_keep = base_emb[[sensors.index(s) for s in keep], :]
        try:
            iso2 = Isomap(n_components=2, n_neighbors=min(ISOMAP_NEIGHBORS, max(2, mat_keep.shape[0]-1)))
            emb_keep = iso2.fit_transform(mat_keep)
        except Exception:
            from sklearn.decomposition import PCA
            emb_keep = PCA(n_components=2).fit_transform(mat_keep)
        disparity = embedding_procrustes_diff(baseline_emb_keep, emb_keep, n_components=2, n_neighbors=ISOMAP_NEIGHBORS)
    except Exception:
        disparity = np.nan

    # predict removed sensors from remaining sensors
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
out_csv = os.path.join(OUT_DIR, "removal_validation_summary_14_16.csv")
out_df.to_csv(out_csv, index=False)
print("\nSaved summary to", out_csv)
