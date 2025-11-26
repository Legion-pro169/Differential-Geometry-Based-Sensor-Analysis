#!/usr/bin/env python3
"""
combine_mi_dg.py

Combine Mutual Information (MI) and Differential Geometry (DG) pipelines into
a single consensus ranking. Outputs multiple combined rankings and a constrained selection.

Usage:
    python combine_mi_dg.py --csv temperature_filled_matrix.csv --K 6 --nbins 16 --alpha 0.5 --top_k 6
"""
import argparse, os, math
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import shortest_path
import matplotlib.pyplot as plt

# ----------------- Utilities -----------------
def row_standardize(X, ddof=1, eps=1e-12):
    means = X.mean(axis=1, keepdims=True)
    stds = X.std(axis=1, ddof=ddof, keepdims=True)
    stds = np.where(stds < eps, 1.0, stds)
    return (X - means) / stds, means.ravel(), stds.ravel()

def compute_kNN_numpy(Z, K):
    n = Z.shape[0]
    dmat = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2))
    idx = np.argsort(dmat, axis=1)[:, :K+1]  # include self
    d_sorted = np.take_along_axis(dmat, idx, axis=1)
    return idx, d_sorted, dmat

def build_adjacency_from_knn(Z, K):
    idx, dists, _ = compute_kNN_numpy(Z, K)
    n = Z.shape[0]
    rows, cols, vals = [], [], []
    for i in range(n):
        for jpos,j in enumerate(idx[i]):
            if j==i: continue
            rows.append(i); cols.append(j); vals.append(float(dists[i,jpos]))
    A = csr_matrix((vals,(rows,cols)), shape=(n,n))
    A = 0.5*(A + A.T)
    return A, idx, dists

def classical_mds(D, dim=2):
    D = np.array(D, float)
    if np.isinf(D).any():
        finite_max = np.nanmax(D[np.isfinite(D)])
        D = np.where(np.isfinite(D), D, finite_max * 10.0)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n,n))/n
    B = -0.5 * J.dot(D**2).dot(J)
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    vals = vals[order]; vecs = vecs[:,order]
    pos = np.maximum(vals[:dim], 0)
    Y = vecs[:,:dim] * np.sqrt(pos)
    return Y

def laplacian_unnormalized(A):
    W = A.tocsr(); d = np.array(W.sum(axis=1)).ravel()
    return diags(d) - W

def curvature_proxy(Y, L):
    LY = L.dot(Y); return np.linalg.norm(LY, axis=1)

# ---------- Mutual Information (histogram-based) ----------
def mutual_information_hist(x, y, nbins=16):
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]; y = y[mask]
    if len(x) == 0:
        return 0.0
    try:
        edges_x = np.percentile(x, np.linspace(0,100,nbins+1))
        edges_y = np.percentile(y, np.linspace(0,100,nbins+1))
    except Exception:
        edges_x = np.linspace(np.min(x), np.max(x), nbins+1)
        edges_y = np.linspace(np.min(y), np.max(y), nbins+1)
    ix = np.digitize(x, edges_x, right=False) - 1
    iy = np.digitize(y, edges_y, right=False) - 1
    ix = np.clip(ix, 0, nbins-1); iy = np.clip(iy, 0, nbins-1)
    joint = np.zeros((nbins, nbins), dtype=float)
    for a,b in zip(ix, iy): joint[a,b] += 1.0
    Pxy = joint / np.sum(joint)
    Px = Pxy.sum(axis=1); Py = Pxy.sum(axis=0)
    mi = 0.0
    nz = Pxy > 0
    for i in range(nbins):
        for j in range(nbins):
            if not nz[i,j]: continue
            pxy = Pxy[i,j]; px = Px[i]; py = Py[j]
            if px <= 0 or py <= 0: continue
            mi += pxy * math.log(pxy / (px * py) + 1e-30)
    return mi

# ---------- Core combined pipeline ----------
def compute_mi_scores(X, labels, nbins=16):
    n = X.shape[0]
    MI = np.zeros((n,n))
    for i in range(n):
        for j in range(i, n):
            m = mutual_information_hist(X[i], X[j], nbins=nbins)
            MI[i,j] = m; MI[j,i] = m
    avg_MI = np.array([np.mean([MI[i,j] for j in range(n) if j!=i]) for i in range(n)])
    return avg_MI, MI

def compute_dg_scores(X, labels, K=6, ddof=1, embed_dim=2):
    Z,_,_ = row_standardize(X, ddof=ddof)
    A, _, _ = build_adjacency_from_knn(Z, K)
    D_geo = shortest_path(A, directed=False)
    Y = classical_mds(D_geo, dim=embed_dim)
    L = laplacian_unnormalized(A)
    # baseline curvature proxy per node
    curv = curvature_proxy(Y, L)
    mean_base = float(curv.mean())
    # leave-one-out impact
    n = X.shape[0]; mean_after=np.zeros(n); impact=np.zeros(n)
    for rem in range(n):
        mask = np.ones(n, bool); mask[rem]=False
        Xr = X[mask]; nr = Xr.shape[0]
        if nr < 2:
            mean_after[rem]=0; impact[rem]=abs(mean_base-0); continue
        Zr,_ ,_ = row_standardize(Xr, ddof=ddof)
        Ar, _, _ = build_adjacency_from_knn(Zr, K)
        Dgr = shortest_path(Ar, directed=False)
        Yr = classical_mds(Dgr, dim=embed_dim)
        Lr = laplacian_unnormalized(Ar)
        kr = curvature_proxy(Yr, Lr)
        mean_after[rem] = float(kr.mean()); impact[rem] = abs(mean_base - mean_after[rem])
    return impact, curv

# ---------- Aggregation helpers ----------
def zscore(arr):
    a = np.array(arr, float)
    mu = a.mean(); sd = a.std()
    if sd == 0: return np.zeros_like(a)
    return (a - mu)/sd

def minmax(arr):
    a = np.array(arr, float)
    mn = a.min(); mx = a.max()
    if mx - mn < 1e-12: return np.zeros_like(a)
    return (a - mn)/(mx - mn)

def borda_rank(scores_list):
    # scores_list: list of (lower is better) score arrays; produce aggregated rank (lower sum -> better)
    import scipy.stats as st
    n = len(scores_list[0])
    ranks = np.zeros((len(scores_list), n))
    for i, s in enumerate(scores_list):
        ranks[i] = st.rankdata(s, method='min')  # ranks start at 1 (1=smallest)
    sum_ranks = ranks.sum(axis=0)
    combined_rank = st.rankdata(sum_ranks, method='min')
    return combined_rank.astype(int), sum_ranks

def pareto_frontier(x_scores, y_scores):
    # returns indices that are non-dominated (higher better for both)
    idxs = list(range(len(x_scores)))
    front = []
    for i in idxs:
        dominated = False
        for j in idxs:
            if (x_scores[j] >= x_scores[i] and y_scores[j] >= y_scores[i]) and (x_scores[j] > x_scores[i] or y_scores[j] > y_scores[i]):
                dominated = True; break
        if not dominated: front.append(i)
    return front

def greedy_connectivity_preserve(labels, X, initial_list, K=6):
    # Greedy: start with initial_list (e.g. top-M MI), then ensure graph remains connected
    # Build adjacency on all sensors, then ensure chosen set forms a connected subgraph; if not add sensors greedily by DG impact
    Z,_,_ = row_standardize(X)
    A, idxs, _ = build_adjacency_from_knn(Z, K)
    # function to check connectivity of subgraph induced by chosen indices
    def is_connected(sub_idx):
        if len(sub_idx) == 0: return False
        sub = A[sub_idx,:][:,sub_idx]
        D = shortest_path(sub, directed=False)
        return np.isfinite(D).all()
    chosen = list(initial_list)
    all_idx = list(range(X.shape[0]))
    # if chosen already connected ok, else add highest-degree neighbors until connected
    if is_connected(chosen): return chosen
    # candidate pool: sorted by degree descending
    degrees = np.array(A.sum(axis=1)).ravel()
    candidates = list(np.argsort(-degrees))
    for c in candidates:
        if c in chosen: continue
        chosen.append(c)
        if is_connected(chosen): break
    return chosen

# ---------- Main runner ----------
def main(args):
    df = pd.read_csv(args.csv, index_col=0)
    X = df.values.astype(float); labels = list(df.index)
    n, T = X.shape
    out_dir = args.out; os.makedirs(out_dir, exist_ok=True)

    print(f"Data: {n} sensors x {T} timepoints. K={args.K}, nbins={args.nbins}")

    # MI
    avg_MI, MI_mat = compute_mi_scores(X, labels, nbins=args.nbins)
    # interpret avg_MI: higher = more redundant. Convert to "information uniqueness" = -avg_MI (higher = more unique)
    info_score = -avg_MI

    # DG
    dg_impact, dg_curv = compute_dg_scores(X, labels, K=args.K, ddof=args.ddof, embed_dim=args.embed_dim)
    # dg_impact: higher = more structurally important

    # Normalize
    info_z = zscore(info_score); dg_z = zscore(dg_impact)
    info_mm = minmax(info_score); dg_mm = minmax(dg_impact)

    # Weighted sum (alpha weight for DG)
    alpha = args.alpha
    combined_z = alpha * dg_z + (1-alpha) * info_z
    combined_mm = alpha * dg_mm + (1-alpha) * info_mm

    # Borda: use ranks (lower rank = better), so invert scores so higher better -> lower ranks
    import scipy.stats as st
    # For rank consistency, we want "better" sensors to get smaller rank number. We define score arrays where higher=better:
    info_for_rank = info_score  # higher = better
    dg_for_rank = dg_impact     # higher = better
    # convert to ranks where 1 is best
    r_info = st.rankdata(-info_for_rank, method='min')  # negative because rankdata gives 1 to smallest
    r_dg = st.rankdata(-dg_for_rank, method='min')
    borda_sum = r_info + r_dg
    borda_rank = st.rankdata(borda_sum, method='min')

    # Pareto (we want high info and high dg)
    pareto_idx = pareto_frontier(info_mm, dg_mm)

    # Greedy constrained selection: start with top-M info sensors, ensure connectivity
    topM = args.top_k
    initial_info_top = list(np.argsort(-info_score)[:topM])
    chosen_greedy = greedy_connectivity_preserve(labels, X, initial_info_top, K=args.K)

    # Save CSVs
    summary = pd.DataFrame({
        'sensor': labels,
        'avg_MI': avg_MI,
        'info_score': info_score,
        'dg_impact': dg_impact,
        'dg_curv': dg_curv,
        'info_z': info_z,
        'dg_z': dg_z,
        'combined_z': combined_z,
        'info_mm': info_mm,
        'dg_mm': dg_mm,
        'combined_mm': combined_mm,
        'borda_sum': borda_sum,
        'borda_rank': borda_rank
    })
    summary['pareto'] = False
    summary.loc[pareto_idx, 'pareto'] = True
    summary = summary.sort_values('combined_z', ascending=False).reset_index(drop=True)
    summary.to_csv(os.path.join(out_dir, 'combined_summary.csv'), index=False)
    np.save(os.path.join(out_dir, 'MI_matrix.npy'), MI_mat)

    # Print top lists
    def toplist_by(col, k=10):
        ords = np.argsort(-summary[col].values)[:k]
        return [(summary['sensor'].iloc[i], float(summary[col].iloc[i])) for i in ords]

    print("\nTop sensors by info_score (most unique):")
    for s,v in toplist_by('info_score',10): print(f"  {s}: {v:.6g}")
    print("\nTop sensors by dg_impact (most structural):")
    for s,v in toplist_by('dg_impact',10): print(f"  {s}: {v:.6g}")
    print(f"\nTop sensors by combined_z (alpha={alpha}, DG weight):")
    for s,v in toplist_by('combined_z',10): print(f"  {s}: {v:.6g}")
    print("\nBorda top sensors (aggregated ranks):")
    for i,row in summary.nsmallest(10, 'borda_sum')[['sensor','borda_sum']].iterrows():
        pass
    print(summary.nsmallest(10, 'borda_sum')[['sensor','borda_sum']].to_string(index=False))

    print("\nPareto frontier sensors (non-dominated):", [summary['sensor'].iloc[i] for i in pareto_idx])
    print("\nGreedy connectivity-preserving chosen set (start top-M info):", [labels[i] for i in chosen_greedy])

    # Save plots
    try:
        plt.figure(figsize=(6,5))
        plt.scatter(info_mm, dg_mm, c='gray')
        plt.scatter(info_mm[pareto_idx], dg_mm[pareto_idx], c='red', label='Pareto')
        for i,lab in enumerate(labels):
            if i in pareto_idx: plt.text(info_mm[i], dg_mm[i], lab)
        plt.xlabel('info_score (minmax)')
        plt.ylabel('dg_impact (minmax)')
        plt.title('Info vs DG scatter; Pareto in red')
        plt.savefig(os.path.join(out_dir, 'info_vs_dg_pareto.png'), dpi=150)
        plt.close()
    except Exception:
        pass

    print(f"\nSaved combined outputs in {out_dir}")

# ----------------- CLI -----------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='CSV with rows=sensors')
    p.add_argument('--K', type=int, default=6, help='k for k-NN (default 6)')
    p.add_argument('--nbins', type=int, default=16, help='nbins for histogram MI')
    p.add_argument('--alpha', type=float, default=0.5, help='weight on DG in combined score (0..1)')
    p.add_argument('--top_k', type=int, default=6, help='top-M for initial connectivity set')
    p.add_argument('--out', default='combined_outputs', help='output folder')
    p.add_argument('--embed_dim', type=int, default=2)
    p.add_argument('--ddof', type=int, default=1)
    args = p.parse_args()
    main(args)
