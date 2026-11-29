"""matched nulls
"""

from __future__ import annotations

import logging

import numpy as np
from tqdm import tqdm

from embeddings import normalize_rows
from estimators import ALL_NAMES, suite

log = logging.getLogger(__name__)
NULLS = ("iso", "cov", "perm")


def z_iso(n, d, seed, dtype=np.float32):
    return np.random.default_rng(seed).standard_normal((n, d)).astype(dtype)


def z_cov(X, seed, ridge=1e-6):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / (n - 1)
    cov = cov + ridge * np.trace(cov) / d * np.eye(d)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(0.5 * (cov + cov.T))
        L = V * np.sqrt(np.maximum(w, 0.0))
    return (rng.standard_normal((n, d)).astype(np.float64) @ L.T + mu).astype(X.dtype)


def z_perm(X, seed):
    rng = np.random.default_rng(seed)
    Z = np.empty_like(X)
    for j in range(X.shape[1]):
        Z[:, j] = X[rng.permutation(len(X)), j]
    return Z


def z_cov_shrunk(X, seed):
    """Ledoit-Wolf covariance null, re-projected to the unit sphere."""
    from sklearn.covariance import LedoitWolf

    rng = np.random.default_rng(seed)
    lw = LedoitWolf().fit(X.astype(np.float64))
    try:
        L = np.linalg.cholesky(lw.covariance_)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(0.5 * (lw.covariance_ + lw.covariance_.T))
        L = V * np.sqrt(np.maximum(w, 0.0))
    Z = rng.standard_normal(X.shape) @ L.T + lw.location_
    return normalize_rows(Z.astype(X.dtype))


def draw(null, X, seed, sphere):
    """one draw of null ("iso", "cov", "perm") matched to X."""
    Z = {"iso": lambda: z_iso(len(X), X.shape[1], seed, X.dtype),
         "cov": lambda: z_cov(X, seed), "perm": lambda: z_perm(X, seed)}[null]()
    return normalize_rows(Z) if sphere else Z


def cov_kind(n, d, ratio=2.0):
    """empirical covariance null when n >= ratio * d, else shrunk."""
    return "empirical" if n >= ratio * d else "shrunk"


def draw_cov(X, kind, seed):
    """sphere covariance null of the given kind."""
    return draw("cov", X, seed, sphere=True) if kind == "empirical" else z_cov_shrunk(X, seed)


def summarize(runs, names=ALL_NAMES):
    """mean, sample standard deviation, and count of each statistic over the finite draws."""
    out = {}
    for s in names:
        v = np.array([r[s] for r in runs if s in r and np.isfinite(r[s])], dtype=float)
        out[s] = {"mean": float(v.mean()) if len(v) else float("nan"),
                  "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "n": int(len(v))}
    return out


def excess_rows(observed, summaries, names=ALL_NAMES):
    """per statistic: observed, and per null the mean, std, n, excess, ratio, and sigma.

    sigma = excess / std is nan where the null standard deviation is zero or
      undefined, which marks a statistic the null cannot test.
    """
    rows = []
    for s in names:
        o = float(observed.get(s, float("nan")))
        row = {"stat": s, "observed": o}
        for null, summ in summaries.items():
            m, sd, n = summ[s]["mean"], summ[s]["std"], summ[s]["n"]
            excess = o - m if np.isfinite(o) and np.isfinite(m) else float("nan")
            row.update({f"{null}_mean": m, f"{null}_std": sd, f"{null}_n": n, f"{null}_excess": excess,
                        f"{null}_ratio": o / m if np.isfinite(o) and np.isfinite(m) and m != 0 else float("nan"),
                        f"{null}_sigma": excess / sd if np.isfinite(excess) and np.isfinite(sd) and sd > 0 else float("nan")})
        rows.append(row)
    return rows


def log_rows(title, rows, nulls, stats=("dim_mle", "delta_relative", "kappa_mean", "kappa_frac_pos",
                                        "forman_mean", "knn_max_degree", "dim_participation")):
    """observed value, then null mean, excess, and sigma for selected statistics."""
    log.info("excess table: %s", title)
    log.info("\t%-20s%10s%s", "stat", "observed",
             "".join(f"{n + '_mean':>12}{n + '_excess':>12}{n + '_sigma':>11}" for n in nulls))
    by = {r["stat"]: r for r in rows}
    for s in (s for s in stats if s in by):
        r = by[s]
        log.info("\t%-20s%10.4f%s", s, r["observed"],
                 "".join(f"{r[n + '_mean']:>12.4f}{r[n + '_excess']:>12.4f}{r[n + '_sigma']:>11.2f}" for n in nulls))
    pr = by.get("dim_participation", {})
    for n in (n for n in nulls if n.startswith("cov")):
        if np.isfinite(pr.get(f"{n}_sigma", np.nan)) and abs(pr[f"{n}_sigma"]) > 3:
            log.warning("\tparticipation ratio sigma %+.1f against %s: second moments unmatched", pr[f"{n}_sigma"], n)


def excess_analysis(X, sphere, null_seeds, seed=42, name=""):
    """suite on X and on null_seeds draws of each null with seeds seed + 1, seed + 2, and so on."""
    observed = suite(X, seed)
    runs = {null: [] for null in NULLS}
    for k in tqdm(range(null_seeds), desc=f"{name}: null draws" if name else "null draws", unit="seed"):
        for null in NULLS:
            runs[null].append(suite(draw(null, X, seed + 1 + k, sphere), seed))
    summaries = {null: summarize(r) for null, r in runs.items()}
    return {"observed": observed, "null_runs": runs, "summaries": summaries,
            "rows": excess_rows(observed, summaries), "n": int(len(X)), "d": int(X.shape[1])}


def centroid_excess(C, null_seeds, seed=42, ratio=2.0, verbose=True):
    """suite on unit-norm centroids against the sphere covariance null of its kind and z_iso on the sphere."""
    n = len(C)
    if n < 10:
        return {"n_centroids": int(n), "d": int(C.shape[1]) if n else 0, "null_kind": "", "observed": None,
                "rows": [], "note": "too few centroids for stable estimators"}
    d = int(C.shape[1])
    kind = cov_kind(n, d, ratio)
    if verbose:
        log.info("\tcentroid statistics on n=%d (d=%d), covariance null %s", n, d, kind)
    observed = suite(C, seed)
    cov_runs, iso_runs = [], []
    for k in tqdm(range(null_seeds), desc="centroid nulls", unit="seed", disable=not verbose):
        cov_runs.append(suite(draw_cov(C, kind, seed + 1 + k), seed))
        iso_runs.append(suite(draw("iso", C, seed + 1 + k, sphere=True), seed))
    rows = excess_rows(observed, {"cov": summarize(cov_runs), "iso": summarize(iso_runs)})
    pr = {r["stat"]: r for r in rows}["dim_participation"]["cov_sigma"]
    if np.isfinite(pr) and abs(pr) > 3:
        log.warning("\tcentroids (%s null, n=%d): participation ratio sigma %+.1f; second moments unmatched", kind, n, pr)
    return {"n_centroids": int(n), "d": d, "null_kind": kind, "observed": observed, "cov_runs": cov_runs,
            "iso_runs": iso_runs, "rows": rows, "participation_ratio_cov_sigma": float(pr) if np.isfinite(pr) else None}
