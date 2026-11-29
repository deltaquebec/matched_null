"""cluster-level analyses

usage:
  python clusters.py embeddings/dolma_300_2024_1.2M.100_combined.txt --condition glove
  python clusters.py embeddings/dolma_300_2024_1.2M.100_combined.txt --condition glove --kmeans none --hdbscan 50 --analyses removal --remove 0,2
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from embeddings import load, normalize_rows, stratified_draw_from, stratified_subset
from estimators import ALL_NAMES, STAT_NAMES, suite
from nulls import NULLS, centroid_excess, cov_kind, draw_cov, excess_analysis, log_rows, summarize
from runs import add_run_arguments, run, write_csv, write_json

log = logging.getLogger(__name__)
ANALYSES = ("within", "centroids", "listings", "removal", "sweep")
SWEEP_MCS = (5, 10, 15, 20, 30, 50, 75, 100, 150, 200)
SWEEP_MIN_SAMPLES = (None, 10)
WITHIN_MIN_MEAN_SIZE = 100
WITHIN_MIN_SIZE = 50
MAX_CLUSTERS = 20
MAX_PER_CLUSTER = 2000
CLUSTER_NULL_SEEDS = 5
CLUSTER_NULL_FOR = ("kmeans_k100", "hdbscan_mcs50", "hdbscan_mcs100")
EMPIRICAL_MIN_RATIO = 2.0
TOP, RANDOM = 50, 20
N_BANDS = 10
COMPANIONS = ("null_mean", "null_std", "null_sigma", "control_mean", "control_std")


@dataclass
class Clustering:
    labels: np.ndarray          # -1 marks HDBSCAN noise
    centroids: np.ndarray       # unit norm, one row per cluster
    sizes: np.ndarray
    method: str
    params: dict = field(default_factory=dict)

    @property
    def n_clusters(self):
        return len(self.centroids)

    @property
    def noise_fraction(self):
        return float((self.labels == -1).mean())


def cluster_kmeans(X, k, seed=42):
    """Euclidean k-means on unit rows with renormalized centroids, approximating spherical k-means."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X).astype(np.int64)
    return Clustering(labels, normalize_rows(km.cluster_centers_).astype(X.dtype),
                      np.array([(labels == i).sum() for i in range(k)], dtype=np.int64), "kmeans",
                      {"k": int(k), "random_state": int(seed), "n_init": 10,
                       "algorithm": "euclidean k-means, centroids renormalized"})


def cluster_hdbscan(X, mcs, min_samples=None):
    """HDBSCAN on Euclidean distances of unit rows; min_samples None ties it to min_cluster_size."""
    # copy matters only for precomputed metrics; set to silence the scikit-learn 1.9 FutureWarning
    raw = HDBSCAN(min_cluster_size=int(mcs), min_samples=min_samples, copy=True).fit_predict(X).astype(np.int64)
    labels, centroids, sizes = np.full_like(raw, -1), [], []
    for new, old in enumerate(sorted(set(raw.tolist()) - {-1})):
        mask = raw == old
        m = X[mask].mean(axis=0)
        centroids.append(m / max(np.linalg.norm(m), 1e-12))
        sizes.append(int(mask.sum()))
        labels[mask] = new
    return Clustering(labels, np.asarray(centroids, dtype=X.dtype).reshape(-1, X.shape[1]),
                      np.asarray(sizes, dtype=np.int64), "hdbscan",
                      {"min_cluster_size": int(mcs), "min_samples": int(mcs if min_samples is None else min_samples),
                       "min_samples_tied": min_samples is None})


def centroid_min_size(method, k):
    """smallest cluster whose centroid enters the centroid test (paper section 7.1)."""
    return 10 if method == "kmeans" and k >= 400 else 50


def within_cluster(X, labels, null_seeds, seed=42):
    """suite per cluster with its random-subset control and, when null_seeds > 0, its covariance null."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(set(labels.tolist()) - {-1}), dtype=np.int64)
    sizes = np.array([(labels == c).sum() for c in ids], dtype=np.int64)
    ids, sizes = ids[sizes >= WITHIN_MIN_SIZE], sizes[sizes >= WITHIN_MIN_SIZE]
    results = []
    for c in tqdm(ids[np.argsort(sizes)[::-1]][:MAX_CLUSTERS], desc="within-cluster", unit="cluster"):
        Xc = X[labels == c]
        n_full = len(Xc)
        if n_full > MAX_PER_CLUSTER:
            Xc = Xc[rng.choice(n_full, size=MAX_PER_CLUSTER, replace=False)]
        stats = suite(Xc, seed)
        stats.update(cluster_id=int(c), cluster_size_total=int(n_full), cluster_size_used=int(len(Xc)))
        kind = cov_kind(len(Xc), Xc.shape[1], EMPIRICAL_MIN_RATIO)
        stats["null_kind"] = kind if null_seeds > 0 else ""
        if null_seeds > 0:
            summ = summarize([suite(draw_cov(Xc, kind, seed + 1 + k), seed) for k in range(null_seeds)])
            for s in ALL_NAMES:
                m, sd = summ[s]["mean"], summ[s]["std"]
                stats[f"{s}_null_mean"], stats[f"{s}_null_std"] = m, sd
                stats[f"{s}_null_sigma"] = ((stats[s] - m) / sd if np.isfinite(sd) and sd > 0 and np.isfinite(stats[s])
                                            else float("nan"))
            pr = stats["dim_participation_null_sigma"]
            if np.isfinite(pr) and abs(pr) > 3:
                log.warning("\tcluster %d (%s null, n=%d): participation ratio sigma %+.1f; second moments unmatched",
                            int(c), kind, len(Xc), pr)
        summ = summarize([suite(X[rng.choice(len(X), size=min(len(Xc), len(X)), replace=False)], seed)])
        for s in ALL_NAMES:
            stats[f"{s}_control_mean"], stats[f"{s}_control_std"] = summ[s]["mean"], summ[s]["std"]
        log.info("\tcluster %d: n=%d used=%d kappa=%.3f dim_mle=%.2f control kappa=%.3f%s", int(c), n_full, len(Xc),
                 stats["kappa_mean"], stats["dim_mle"], stats["kappa_mean_control_mean"],
                 f" null kappa={stats['kappa_mean_null_mean']:.3f} ({kind})" if null_seeds > 0 else "")
        results.append(stats)
    return results


def summarize_within(per_cluster):
    """median, quartiles, extremes, and count over clusters of each statistic and its companions."""
    summary = {}
    for s in [*STAT_NAMES, *(f"{s}_{c}" for s in STAT_NAMES for c in ("null_mean", "null_sigma", "control_mean"))]:
        v = np.array([r[s] for r in per_cluster if s in r and np.isfinite(r[s])], dtype=float)
        if len(v):
            summary[s] = {"median": float(np.median(v)), "iqr_low": float(np.percentile(v, 25)),
                          "iqr_high": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max()),
                          "n": int(len(v))}
    return summary


def within_rows(per_cluster):
    """one row per cluster: identity and size, then each statistic followed by its null and control values."""
    rows = []
    for r in per_cluster:
        row = {k: r[k] for k in ("cluster_id", "cluster_size_total", "cluster_size_used", "null_kind")}
        for s in ALL_NAMES:
            row[s] = r[s]
            row.update({f"{s}_{c}": r[f"{s}_{c}"] for c in COMPANIONS if f"{s}_{c}" in r})
        rows.append(row)
    return rows


def analyze(ctx, cond, name, cr, Xs, analyses, null_seeds, seed):
    """within-cluster and centroid analyses of one clustering."""
    prefix = f"{cond}_{name}"
    write_csv(ctx.path("tab", f"cluster_sizes_{prefix}", "csv"),
              [{"cluster_id": i, "size": int(s)} for i, s in enumerate(cr.sizes)])
    per_cluster, summary = [], {}
    if "within" in analyses:
        if cr.sizes.mean() >= WITHIN_MIN_MEAN_SIZE:
            seeds = CLUSTER_NULL_SEEDS if name in CLUSTER_NULL_FOR else 0
            log.info("%s: within-cluster suite (per-cluster null draws %d)", prefix, seeds)
            per_cluster = within_cluster(Xs, cr.labels, seeds, seed)
            summary = summarize_within(per_cluster)
            write_csv(ctx.path("tab", f"within_cluster_{prefix}", "csv"), within_rows(per_cluster))
        else:
            log.info("%s: mean cluster size %.0f below %d; within-cluster suite skipped",
                     prefix, cr.sizes.mean(), WITHIN_MIN_MEAN_SIZE)
    excess = None
    if "centroids" in analyses:
        min_size = centroid_min_size(cr.method, cr.params.get("k", 0))
        C = cr.centroids[cr.sizes >= min_size]
        log.info("%s: %d centroids of clusters with at least %d members, of %d", prefix, len(C), min_size, cr.n_clusters)
        excess = centroid_excess(C, null_seeds, seed, EMPIRICAL_MIN_RATIO)
        if excess["rows"]:
            write_csv(ctx.path("tab", f"centroid_gap_{prefix}", "csv"), excess["rows"])
            log_rows(f"{prefix} centroids", excess["rows"], ("cov", "iso"),
                     ("delta_relative", "kappa_mean", "dim_mle", "dim_participation"))
    s = cr.sizes
    write_json(ctx.path("data", prefix, "json"), {
        "embedding": cond, "method_name": name,
        "clustering": {"method": cr.method, "params": cr.params, "n_clusters": int(cr.n_clusters),
                       "noise_fraction": cr.noise_fraction,
                       "cluster_sizes": {"min": int(s.min()), "max": int(s.max()), "median": float(np.median(s)),
                                         "n_ge_50": int((s >= 50).sum()), "n_ge_100": int((s >= 100).sum())}},
        "within_cluster_per_cluster": per_cluster, "within_cluster_summary": summary, "centroid_gap": excess})


def write_listing(ctx, name, cr, words, idx, seed):
    """words of each cluster by frequency rank (the row index), then a random sample; noise at random."""
    rng = np.random.default_rng(seed)
    sub_words, ranks = [words[i] for i in idx], np.asarray(idx)
    n_noise, n_total = int((cr.labels == -1).sum()), len(cr.labels)
    log.info("\t%s: %d clusters (min_samples %d), noise %d of %d (%.1f%%)", name, cr.n_clusters,
             cr.params["min_samples"], n_noise, n_total, 100 * n_noise / n_total)
    with open(ctx.path("data", f"cluster_contents_{name}", "txt"), "w", encoding="utf-8") as f:
        f.write(f"# {name}\n# min_cluster_size {cr.params['min_cluster_size']}, min_samples {cr.params['min_samples']}\n")
        f.write(f"# clusters: {cr.n_clusters}, noise: {n_noise}/{n_total} ({100 * n_noise / n_total:.1f}%)\n\n")
        for cid in range(cr.n_clusters):
            mask = cr.labels == cid
            cw, rk = [sub_words[i] for i in np.where(mask)[0]], ranks[mask]
            ranked = [(cw[i], int(rk[i])) for i in np.argsort(rk)]
            f.write(f"cluster {cid} (size {len(cw)})\nfrequency rank range: {ranked[0][1]} .. {ranked[-1][1]}\n")
            f.write(f"median frequency rank: {int(np.median(rk))}\n\ntop {min(TOP, len(ranked))} by frequency:\n")
            f.writelines(f"\t[{r:>6d}]  {w}\n" for w, r in ranked[:TOP])
            if len(cw) > TOP:
                f.write(f"\nrandom sample of {min(RANDOM, len(cw))}:\n")
                f.writelines(f"\t[{int(rk[i]):>6d}]  {cw[i]}\n"
                             for i in rng.choice(len(cw), size=min(RANDOM, len(cw)), replace=False))
            f.write("\n")
        noise = cr.labels == -1
        if noise.any():
            nw, nr = [sub_words[i] for i in np.where(noise)[0]], ranks[noise]
            f.write(f"noise (size {len(nw)})\nrandom sample of {min(RANDOM, len(nw))}:\n")
            f.writelines(f"\t[{int(nr[i]):>6d}]  {nw[i]}\n" for i in rng.choice(len(nw), size=min(RANDOM, len(nw)), replace=False))
    with open(ctx.path("data", f"word_labels_{name}", "csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word", "cluster_id", "frequency_rank"])
        w.writerows([word, int(lab), int(rank)] for word, lab, rank in zip(sub_words, cr.labels, ranks))


def removal(ctx, cond, mcs, cr, idx, Xs, n_source, remove, n_draw, null_seeds, seed):
    """three-null analysis on a stratified draw from the subset without the removed clusters."""
    if remove is None:
        ids, tag = list(range(cr.n_clusters)), ""
    else:
        if [c for c in remove if c >= cr.n_clusters]:
            raise SystemExit(f"cluster ids {remove} exceed the {cr.n_clusters} clusters at min_cluster_size {mcs}")
        ids, tag = remove, "_rm" + "-".join(map(str, remove))
    keep = ~np.isin(cr.labels, ids)
    removed = {int(c): int((cr.labels == c).sum()) for c in ids}
    log.info("%s min_cluster_size %d: removing clusters %s (sizes %s); %d points remain", cond, mcs, ids,
             list(removed.values()), int(keep.sum()))
    if keep.sum() < n_draw:
        log.warning("\tonly %d points remain; condition skipped", int(keep.sum()))
        return
    kept = np.asarray(idx)[keep]
    pos = stratified_draw_from(kept, n_source=n_source, n=n_draw, n_bands=N_BANDS, seed=seed)
    bands = np.bincount(kept[pos] * N_BANDS // n_source, minlength=N_BANDS)
    log.info("\tstratified draw of %d points; band counts %s", len(pos), bands.tolist())
    name = f"{cond}_diffuse_mcs{mcs}{tag}"
    res = excess_analysis(Xs[keep][pos], True, null_seeds, seed, name)
    write_csv(ctx.path("tab", f"gap_{name}", "csv"), res["rows"])
    write_json(ctx.path("data", f"raw_{name}", "json"), {
        "condition": name, "embedding": cond, "mcs": int(mcs), "min_samples": int(cr.params["min_samples"]),
        "n_cluster_subset": int(len(Xs)), "n_clusters_found": int(cr.n_clusters),
        "cluster_sizes": cr.sizes, "removed_cluster_ids": ids, "removed_sizes": removed,
        "n_remaining": int(keep.sum()), "noise_fraction": cr.noise_fraction, "n_gap": int(n_draw),
        "draw_band_counts": bands, "draw_source_indices": kept[pos], "null_seeds": int(null_seeds),
        "seed": int(seed), "result": res})
    log_rows(name, res["rows"], NULLS)


def main(ctx, args):
    words, X = load(args.embedding, args.max_words)
    idx, Xs = stratified_subset(normalize_rows(X), n=args.n, seed=args.seed)
    log.info("%s: clustering a stratified subset of %d rows", args.condition, len(Xs))
    fits = {}

    def hdbscan(mcs, min_samples):
        key = (mcs, mcs if min_samples is None else min_samples)
        if key not in fits:
            t0 = time.time()
            fits[key] = (cluster_hdbscan(Xs, mcs, min_samples), time.time() - t0)
        return fits[key]

    a = args.analyses
    with logging_redirect_tqdm():
        if {"within", "centroids"} & set(a):
            for k in args.kmeans:
                cr = cluster_kmeans(Xs, k, args.seed)
                log.info("%s k-means k=%d: sizes from %d to %d, median %.0f", args.condition, k, cr.sizes.min(),
                         cr.sizes.max(), np.median(cr.sizes))
                analyze(ctx, args.condition, f"kmeans_k{k}", cr, Xs, a, args.null_seeds, args.seed)
        for mcs in args.hdbscan:
            cr, _ = hdbscan(mcs, args.min_samples)
            log.info("%s HDBSCAN min_cluster_size %d: %d clusters, noise %.2f%%", args.condition, mcs, cr.n_clusters,
                     100 * cr.noise_fraction)
            if {"within", "centroids"} & set(a):
                if cr.n_clusters:
                    analyze(ctx, args.condition, f"hdbscan_mcs{mcs}", cr, Xs, a, args.null_seeds, args.seed)
                else:
                    log.info("\tno clusters at min_cluster_size %d; within-cluster and centroid analyses skipped", mcs)
            if "listings" in a:
                write_listing(ctx, f"{args.condition}_hdbscan_mcs{mcs}", cr, words, idx, args.seed)
            if "removal" in a:
                removal(ctx, args.condition, mcs, cr, idx, Xs, len(X), args.remove, args.n_draw, args.null_seeds,
                        args.seed)
        if "sweep" in a:
            rows = []
            for ms in SWEEP_MIN_SAMPLES:
                for mcs in tqdm(SWEEP_MCS, desc=f"sweep, min_samples {ms or 'tied'}", unit="mcs"):
                    cr, seconds = hdbscan(mcs, ms)
                    s, n_noise = cr.sizes, int((cr.labels == -1).sum())
                    rows.append({"min_samples_setting": "tied" if ms is None else str(ms),
                                 "min_samples": cr.params["min_samples"], "mcs": mcs, "n_total": len(cr.labels),
                                 "n_clusters": cr.n_clusters, "n_noise": n_noise,
                                 "noise_fraction": n_noise / len(cr.labels),
                                 "fraction_in_clusters": 1 - n_noise / len(cr.labels),
                                 "max_cluster_size": int(s.max()) if len(s) else 0,
                                 "median_cluster_size": float(np.median(s)) if len(s) else 0.0,
                                 "min_cluster_size_found": int(s.min()) if len(s) else 0,
                                 "n_clusters_ge_50": int((s >= 50).sum()), "n_clusters_ge_100": int((s >= 100).sum()),
                                 "sizes": " ".join(str(int(v)) for v in sorted(s, reverse=True)), "seconds": seconds})
                    log.info("\tmin_samples %s, min_cluster_size %4d: %4d clusters, noise fraction %.3f",
                             rows[-1]["min_samples_setting"], mcs, cr.n_clusters, rows[-1]["noise_fraction"])
            write_csv(ctx.path("tab", f"mcs_sweep_{args.condition}", "csv"), rows)


def _ints(text):
    return [int(x) for x in text.split(",") if x.strip() and x.strip().lower() != "none"]


def prepare(args):
    args.kmeans, args.hdbscan = _ints(args.kmeans), _ints(args.hdbscan)
    args.analyses = [x for x in args.analyses.split(",") if x]
    if set(args.analyses) - set(ANALYSES):
        raise SystemExit(f"--analyses takes {', '.join(ANALYSES)}")
    args.min_samples = None if args.min_samples == "tied" else int(args.min_samples)
    args.remove = None if args.remove == "all" else sorted(set(_ints(args.remove)))
    if args.condition is None:
        args.condition = args.embedding.stem.removeprefix("model_").lower()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("embedding", type=Path, help="GloVe text file, or Word2Vec binary (.bin)")
    ap.add_argument("--condition", default=None, help="name in the output files; default: file stem without model_")
    ap.add_argument("--analyses", default=",".join(ANALYSES), help="comma-separated subset of " + ", ".join(ANALYSES))
    ap.add_argument("--kmeans", default="50,100,200,400,800,1000", help="k values, or none")
    ap.add_argument("--hdbscan", default="50,100", help="min_cluster_size values, or none")
    ap.add_argument("--min-samples", default="tied", help="HDBSCAN min_samples: tied (to min_cluster_size) or a number")
    ap.add_argument("--remove", default="all", help="clusters removed: all, or comma-separated ids")
    ap.add_argument("--max-words", type=int, default=100_000)
    ap.add_argument("--n", type=int, default=20_000, help="subset size for clustering")
    ap.add_argument("--n-draw", type=int, default=2000, help="points drawn from the remainder after removal")
    ap.add_argument("--null-seeds", type=int, default=10, help="draws per null for the centroid and removal analyses")
    ap.add_argument("--seed", type=int, default=42)
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__, prepare)
