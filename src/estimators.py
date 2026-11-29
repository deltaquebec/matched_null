"""geometric statistics of point cloud and estimators
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform

K_MLE = 20            # Levina-Bickel neighbors
K_GRAPH = 8           # knn graph whose shortest paths give dim_graph
K_KNN = 15            # knn graph of the Ollivier, Forman, and degree statistics
ALPHA = 0.5           # Ollivier lazy-walk mass kept at the vertex
N_EDGES = 3000        # Ollivier edges sampled
N_QUADRUPLES = 50_000
N_CENTERS = 200       # volume growth ball centers
N_RADII = 30

STAT_NAMES = (
    "dim_mle", "dim_mle_std", "dim_correlation", "dim_graph", "dim_pca95", "dim_participation",
    "delta_relative", "diameter", "vol_growth_exponent", "vol_r2_poly", "vol_r2_exp",
    "kappa_mean", "kappa_std", "kappa_frac_pos", "forman_mean", "forman_std", "forman_frac_neg",
    "knn_max_degree", "knn_deg_gini",
)
AUX_NAMES = ("mean_degree", "forman_degree_term", "forman_triangle_term")
ALL_NAMES = STAT_NAMES + AUX_NAMES


def dimension_mle(D, k):
    """Levina-Bickel dimension: mean and standard deviation of the local estimates."""
    k = min(k, len(D) - 2)
    local = []
    for row in D:
        d = np.sort(row)[1:k + 1]
        d = d[d > 1e-10]
        if len(d) < 3:
            continue
        r = np.log(d[-1] / d[:-1])
        r = r[np.isfinite(r) & (r > 0)]
        if len(r) > 0:
            m = len(r) / np.sum(r)
            if np.isfinite(m) and m > 0:
                local.append(m)
    if not local:
        return float("nan"), float("nan")
    return float(np.mean(local)), float(np.std(local))


def dimension_correlation(D, n_radii=30):
    """slope of log C(r) on log r over the radii with 0.01 < C(r) < 0.9."""
    dists = D[np.triu_indices(len(D), k=1)]
    radii = np.exp(np.linspace(np.log(np.percentile(dists, 2)), np.log(np.percentile(dists, 50)), n_radii))
    C = np.array([np.sum(dists < r) / len(dists) for r in radii])
    valid = (C > 0.01) & (C < 0.9)
    if valid.sum() < 5:
        return float("nan")
    return float(np.polyfit(np.log(radii[valid]), np.log(C[valid]), 1)[0])


def knn(D, k):
    """(n, k) neighbor indices, nearest first, and the symmetrized knn graph weighted by distance."""
    n = len(D)
    k = min(k, n - 1)
    nbr = np.argsort(D, axis=1)[:, 1:k + 1]
    rows, cols = np.repeat(np.arange(n), k), nbr.ravel()
    A = np.zeros((n, n))
    A[rows, cols] = D[rows, cols]
    A[cols, rows] = D[rows, cols]
    return nbr, A


def dimension_graph(D, k):
    """Levina-Bickel dimension on the shortest-path distances of the knn graph."""
    nbr, A = knn(D, k)
    return dimension_mle(shortest_path(csr_matrix(A), directed=False), min(nbr.shape[1], 15))[0]


def pca_dimensions(X):
    """components holding 95% of the variance, and the participation ratio."""
    var = np.linalg.svd(X - X.mean(axis=0), full_matrices=False, compute_uv=False) ** 2
    pca95 = int(np.searchsorted(np.cumsum(var / var.sum()), 0.95) + 1)
    return pca95, float((var.sum() ** 2) / (var ** 2).sum())


def _four_point(D, w, x, y, z):
    s = sorted([D[w, x] + D[y, z], D[w, y] + D[x, z], D[w, z] + D[x, y]])
    return (s[2] - s[1]) / 2


def gromov_delta(D, n_samples, seed=42):
    """four-point delta over the diameter, maximal over sampled quadruples (all of them when
      they number at most n_samples and n <= 100), and the diameter."""
    n = len(D)
    diameter = D.max()
    rng = np.random.default_rng(seed)
    delta = 0.0
    if n_samples >= n * (n - 1) * (n - 2) * (n - 3) // 24 and n <= 100:
        for q in itertools.combinations(range(n), 4):
            delta = max(delta, _four_point(D, *q))
    else:
        for _ in range(n_samples):
            delta = max(delta, _four_point(D, *rng.choice(n, size=4, replace=False)))
    return float(delta / diameter if diameter > 0 else 0.0), float(diameter)


def volume_growth(D, n_centers, n_radii, seed=42):
    """log ball volume fitted on log radius and on radius over intermediate scales.

    returns power-law exponent and R^2 of the power-law and exponential fits.
    """
    n = len(D)
    rng = np.random.default_rng(seed)
    r_min = np.percentile(np.sort(D, axis=1)[:, min(20, n - 1)], 10) * 0.5
    r_max = np.percentile(D[np.triu_indices(n, k=1)], 30)
    r_min = max(r_min, np.percentile(D[D > 0], 1))
    radii = np.exp(np.linspace(np.log(r_min), np.log(r_max), n_radii))
    centers = rng.choice(n, size=min(n_centers, n), replace=False)
    volumes = (D[centers][:, :, None] <= radii[None, None, :]).sum(axis=1).astype(float).mean(axis=0)
    valid = (volumes > 1) & (volumes < 0.5 * n)
    if valid.sum() < 5:
        valid = volumes > 1
    if valid.sum() < 3:
        return float("nan"), 0.0, 0.0
    r, log_v = radii[valid], np.log(volumes[valid])
    ss_tot = np.sum((log_v - log_v.mean()) ** 2)
    fits = []
    for x in (np.log(r), r):
        c = np.polyfit(x, log_v, 1)
        fits.append((c[0], 1 - np.sum((log_v - (c[0] * x + c[1])) ** 2) / ss_tot if ss_tot > 0 else 0.0))
    return float(fits[0][0]), float(fits[0][1]), float(fits[1][1])


def _w1(p, cost):
    """W1 between two measures with weights p by linear programming (HiGHS)."""
    m = len(p)
    A = np.zeros((2 * m, m * m))
    for i in range(m):
        A[i, i * m:(i + 1) * m] = 1
        A[m + i, i::m] = 1
    res = linprog(cost.flatten(), A_eq=A, b_eq=np.concatenate([p, p]), bounds=[(0, None)] * (m * m), method="highs")
    return res.fun if res.success else np.inf


def ollivier(D, nbr, A, n_edges, alpha, seed=42):
    """Ollivier curvature 1 - W1(m_x, m_y) / d(x, y) on sampled edges of the knn graph.

    m_x keeps mass alpha at x and spreads 1 - alpha evenly over the k nearest neighbors of x.
    """
    rng = np.random.default_rng(seed)
    edges = np.column_stack(np.where(np.triu(A > 0)))
    if n_edges < len(edges):
        edges = edges[rng.choice(len(edges), size=n_edges, replace=False)]
    k = nbr.shape[1]
    p = np.concatenate([[alpha], np.full(k, (1 - alpha) / k)])
    kappa = np.zeros(len(edges))
    for e, (x, y) in enumerate(edges):
        if D[x, y] < 1e-10:
            kappa[e] = 1.0
            continue
        cost = D[np.ix_(np.concatenate([[x], nbr[x]]), np.concatenate([[y], nbr[y]]))]
        kappa[e] = 1 - _w1(p, cost) / D[x, y]
    return kappa


def forman(nbr):
    """Forman curvature 4 - deg(u) - deg(v) + 3 t(uv) of each edge of the unweighted knn graph,
      t counting the triangles on the edge, and the edges."""
    n, k = nbr.shape
    B = np.zeros((n, n), dtype=bool)
    rows, cols = np.repeat(np.arange(n), k), nbr.ravel()
    B[rows, cols] = True
    B[cols, rows] = True
    edges = np.column_stack(np.where(np.triu(B)))
    index = {e: i for i, e in enumerate(map(tuple, edges.tolist()))}
    tri = np.zeros(len(edges), dtype=int)
    for i, j in edges.tolist():
        for c in np.where(B[i] & B[j])[0].tolist():
            if c > j:
                for e in ((i, j), (i, c), (j, c)):
                    e = (min(e), max(e))
                    if e in index:
                        tri[index[e]] += 1
    deg = B.sum(axis=1)
    return (4 - deg[edges[:, 0]] - deg[edges[:, 1]] + 3 * tri).astype(float), edges


def gini(x):
    """Gini coefficient of a nonnegative array: 0 for equal values, near 1 for one nonzero value."""
    x = np.asarray(x, dtype=float)
    if x.sum() == 0 or len(x) < 2:
        return 0.0
    x = np.sort(x)
    n = len(x)
    return float((2.0 * np.arange(1, n + 1) - n - 1).dot(x) / (n * np.cumsum(x)[-1]))


def suite(X, seed=42):
    """every statistic of ALL_NAMES on the rows of X; seed drives the sampled estimators."""
    if len(X) > 6000:
        warnings.warn(f"n={len(X)}: the distance matrix takes {8 * len(X) ** 2 / 1e9:.1f} GB")
    D = squareform(pdist(X.astype(np.float64)))
    out = {}
    out["dim_mle"], out["dim_mle_std"] = dimension_mle(D, K_MLE)
    out["dim_correlation"] = dimension_correlation(D)
    out["dim_graph"] = dimension_graph(D, K_GRAPH)
    out["dim_pca95"], out["dim_participation"] = pca_dimensions(X)
    out["delta_relative"], out["diameter"] = gromov_delta(D, N_QUADRUPLES, seed)
    out["vol_growth_exponent"], out["vol_r2_poly"], out["vol_r2_exp"] = volume_growth(D, N_CENTERS, N_RADII, seed)
    nbr, A = knn(D, K_KNN)
    kappa = ollivier(D, nbr, A, N_EDGES, ALPHA, seed)
    out["kappa_mean"], out["kappa_std"] = float(np.mean(kappa)), float(np.std(kappa))
    out["kappa_frac_pos"] = float((kappa > 0.1).mean())
    F, edges = forman(nbr)
    out["forman_mean"], out["forman_std"] = float(np.mean(F)), float(np.std(F))
    out["forman_frac_neg"] = float((F < -10).mean())
    # degrees of the weighted graph, whose zero-distance pairs carry no edge
    deg = (A > 0).sum(axis=1)
    out["knn_max_degree"], out["knn_deg_gini"] = float(deg.max()), gini(deg)
    deg_sum = deg[edges[:, 0]] + deg[edges[:, 1]]
    out["mean_degree"] = float(deg.mean())
    out["forman_degree_term"] = float(deg_sum.mean())
    out["forman_triangle_term"] = float(((F - 4.0 + deg_sum) / 3.0).mean())
    return {s: out[s] for s in ALL_NAMES}
