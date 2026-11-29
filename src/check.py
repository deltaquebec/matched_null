"""checks before any analysis

usage:
  python check.py
  python check.py --glove-bin ~/GloVe/build
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from tqdm.contrib.logging import logging_redirect_tqdm

import estimators as est
from clusters import cluster_hdbscan, cluster_kmeans, within_cluster
from corpus import bigram_repeat_rate, encode, shuffle_ids, text_files, write_lines
from embeddings import load, metric_diagnostics, normalize_rows, stratified_draw_from, stratified_subset
from nulls import centroid_excess, draw, excess_analysis, z_cov, z_cov_shrunk, z_perm
from runs import add_run_arguments, run, write_csv

log = logging.getLogger(__name__)
RESULTS = []


def check(name, ok, value):
    RESULTS.append({"check": name, "passed": bool(ok), "value": value})
    log.info("\t%s\t%s: %s", "pass" if ok else "fail", name, value)


def dist(X):
    return squareform(pdist(np.asarray(X, dtype=np.float64)))


def mixture(k, per, d, sep, sd, seed):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, d)) * sep
    return np.vstack([c + rng.standard_normal((per, d)) * sd for c in centers]).astype(np.float32)


def tree(n, depth=5, branching=3, seed=42):
    """branches along successive coordinate planes of R^(2 depth), with Gaussian noise of standard deviation 0.02."""
    rng = np.random.default_rng(seed)
    d, points = 2 * depth, [np.zeros(2 * depth)]

    def grow(parent, level, per_branch):
        if level >= depth or len(points) >= n:
            return
        for b in range(branching):
            if len(points) >= n:
                break
            direction = np.zeros(d)
            direction[2 * level], direction[2 * level + 1] = np.cos(2 * np.pi * b / branching), np.sin(2 * np.pi * b / branching)
            for t in np.linspace(0.1, 1.0, per_branch):
                if len(points) >= n:
                    break
                points.append(parent + t * direction / (level + 1))
            grow(parent + direction / (level + 1), level + 1, max(2, per_branch - 1))

    grow(np.zeros(d), 0, max(3, n // (branching ** depth)))
    points = np.array(points[:n])
    return points + 0.02 * rng.standard_normal(points.shape)


def estimators_on_manifolds():
    log.info("[estimators on manifolds of known geometry]")
    rng = np.random.default_rng(42)
    sphere = rng.standard_normal((1000, 10))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    rng = np.random.default_rng(42)
    flat = np.zeros((1000, 20))
    flat[:, :5] = rng.uniform(-1, 1, (1000, 5))
    flat = flat @ np.linalg.qr(rng.standard_normal((20, 20)))[0].T
    tr = tree(800)
    rng = np.random.default_rng(42)
    theta, phi = 2 * np.pi * rng.random(500), 2 * np.pi * rng.random(500)
    torus = np.column_stack([(2 + 0.5 * np.cos(phi)) * np.cos(theta), (2 + 0.5 * np.cos(phi)) * np.sin(theta),
                             0.5 * np.sin(phi)])
    rng = np.random.default_rng(42)
    centers = rng.standard_normal((5, 10)) * 3
    blobs = np.vstack([c + rng.standard_normal((100, 10)) * 0.3 for c in centers])
    D = {name: dist(X) for name, X in (("sphere", sphere), ("flat", flat), ("tree", tr), ("torus", torus), ("blobs", blobs))}
    v = est.dimension_mle(D["sphere"], 20)[0]
    check("9-sphere: Levina-Bickel dimension within 2 of 9", abs(v - 9) < 2, f"{v:.2f}")
    v = est.dimension_mle(D["flat"], 20)[0]
    check("5-flat in R^20: Levina-Bickel dimension within 1.5 of 5", abs(v - 5) < 1.5, f"{v:.2f}")
    v = est.dimension_graph(D["tree"], 8)
    check("tree: graph dimension below 4", v < 4, f"{v:.2f}")
    v = est.dimension_mle(D["torus"], 15)[0]
    check("2-torus: Levina-Bickel dimension within 1 of 2", abs(v - 2) < 1, f"{v:.2f}")
    v = est.gromov_delta(dist(tr[:500]), 5000)[0]
    check("tree: delta / diameter below 0.2", v < 0.2, f"{v:.3f}")
    v = est.volume_growth(D["tree"], 100, 50)[2]
    check("tree: exponential volume growth R^2 above 0.85", v > 0.85, f"{v:.3f}")
    for name, k, test, text in (("sphere", 15, lambda x: x > 0, "9-sphere: Ollivier kappa above 0"),
                                ("flat", 15, lambda x: abs(x) < 0.15, "5-flat: Ollivier |kappa| below 0.15"),
                                ("blobs", 10, lambda x: x > 0.1, "Gaussian clusters: Ollivier kappa above 0.1")):
        nbr, A = est.knn(D[name], k)
        v = float(np.mean(est.ollivier(D[name], nbr, A, 2000, 0.5)))
        check(text, test(v), f"{v:.3f}")
    rng = np.random.default_rng(42)
    v = est.pca_dimensions(rng.standard_normal((500, 20)))[1]
    check("isotropic Gaussian in R^20: participation ratio above 16", v > 16, f"{v:.1f}")
    rng = np.random.default_rng(42)
    v = est.pca_dimensions(rng.standard_normal((500, 20)) * np.r_[10, 5, 3, np.ones(17)])[1]
    check("anisotropic Gaussian in R^20: participation ratio below 3", v < 3, f"{v:.2f}")


def loaders_nulls_suite(tmp):
    log.info("[loaders, nulls, suite]")
    rng = np.random.default_rng(0)
    words, V = [f"w{i}" for i in range(50)], rng.standard_normal((50, 10)).astype(np.float32)
    with open(tmp / "tiny.txt", "w", encoding="utf-8") as f:
        f.writelines(w + " " + " ".join(f"{x:.6f}" for x in v) + "\n" for w, v in zip(words, V))
    with open(tmp / "tiny.bin", "wb") as f:
        f.write(b"50 10\n" + b"".join(w.encode() + b" " + v.tobytes() + b"\n" for w, v in zip(words, V)))
    (gw, gv), (bw, bv) = load(tmp / "tiny.txt"), load(tmp / "tiny.bin")
    check("loaders: text and binary round trip", gw == words == bw and np.allclose(gv, V, atol=1e-5)
          and np.array_equal(bv, V), "50 x 10")
    rng = np.random.default_rng(1)
    X = (rng.standard_normal((1000, 20)) @ rng.standard_normal((20, 20))).astype(np.float32)
    cx = np.cov(X.T)
    err = np.linalg.norm(cx - np.cov(z_cov(X, 0).T)) / np.linalg.norm(cx)
    check("z_cov: covariance relative error below 0.25", err < 0.25, f"{err:.3f}")
    Zp = z_perm(X, 0)
    off = lambda C: np.linalg.norm(C - np.diag(np.diag(C)))
    ratio = off(np.cov(Zp.T)) / off(cx)
    check("z_perm: marginals kept, off-diagonal covariance ratio below 0.25",
          all(np.array_equal(np.sort(Zp[:, j]), np.sort(X[:, j])) for j in range(20)) and ratio < 0.25, f"{ratio:.3f}")
    U = normalize_rows(X)
    norms = [np.abs(np.linalg.norm(draw(n, U, 0, True), axis=1) - 1).max() for n in ("iso", "cov", "perm")]
    norms.append(np.abs(np.linalg.norm(z_cov_shrunk(U[:15], 0), axis=1) - 1).max())
    check("sphere draws and the shrunk null lie on the unit sphere", max(norms) < 1e-4, f"{max(norms):.1e}")
    out = est.suite(np.random.default_rng(2).standard_normal((300, 30)).astype(np.float32))
    recon = 4.0 - out["forman_degree_term"] + 3.0 * out["forman_triangle_term"]
    check("suite: every statistic finite, Forman decomposition holds",
          all(np.isfinite(out[s]) for s in est.ALL_NAMES) and abs(recon - out["forman_mean"]) < 1e-6,
          f"{len(out)} statistics")
    rng = np.random.default_rng(4)
    X = rng.standard_normal((2000, 30)).astype(np.float32)
    d1 = metric_diagnostics(normalize_rows(X), n_pairs=5000)
    d2 = metric_diagnostics(X * rng.uniform(0.5, 1.5, size=(2000, 1)).astype(np.float32), n_pairs=5000)
    check("diagnostics: unit rows keep the cosine order, scaled rows break it",
          d1["norm_cv"] < 1e-5 and d1["spearman_euclidean_cosine"] > 0.999 and d2["norm_cv"] > 0.1
          and d2["spearman_euclidean_cosine"] < 0.999, f"{d2['spearman_euclidean_cosine']:.3f}")
    idx, _ = stratified_subset(np.zeros((10_000, 1), dtype=np.float32), n=2000, seed=0)
    keep = np.ones(len(idx), dtype=bool)
    keep[idx < 1000] = rng.random((idx < 1000).sum()) < 0.5
    sub = idx[keep]
    pos = stratified_draw_from(sub, n_source=10_000, n=500, seed=1)
    counts = np.bincount(sub[pos] // 1000, minlength=10)
    check("stratified draw from a depleted subset: bands balanced",
          len(np.unique(pos)) == 500 and counts.min() >= 45 and counts.max() <= 55, counts.tolist())


def excess_sensitivity():
    log.info("[excess on planted structure]")
    for geometry, mix, iso in (("raw", mixture(6, 50, 30, 4, 0.4, 3), np.random.default_rng(3).standard_normal((300, 30))),
                               ("sphere", mixture(5, 100, 50, 4, 0.3, 4), np.random.default_rng(3).standard_normal((500, 50)))):
        sphere = geometry == "sphere"
        mix, iso = (normalize_rows(mix), normalize_rows(iso.astype(np.float32))) if sphere else (mix, iso.astype(np.float32))
        s_mix = {r["stat"]: r for r in excess_analysis(mix, sphere, 3)["rows"]}["kappa_mean"]["cov_sigma"]
        s_iso = {r["stat"]: r for r in excess_analysis(iso, sphere, 3)["rows"]}["kappa_mean"]["cov_sigma"]
        check(f"{geometry}: kappa sigma above 5 on a mixture, below 5 in magnitude on an isotropic cloud",
              s_mix > 5 and abs(s_iso) < 5, f"{s_mix:+.1f}, {s_iso:+.1f}")


def cluster_tests():
    log.info("[clustering, within-cluster and centroid tests, sweep, removal]")
    X = normalize_rows(mixture(5, 100, 30, 5.0, 0.3, 0))
    km, hd, hd5 = cluster_kmeans(X, 5), cluster_hdbscan(X, 20), cluster_hdbscan(X, 20, 5)
    check("k-means and HDBSCAN recover 5 planted clusters",
          km.n_clusters == 5 and sorted(km.sizes.tolist()) == [100] * 5 and hd.n_clusters == 5
          and np.allclose(np.linalg.norm(km.centroids, axis=1), 1, atol=1e-5)
          and hd.params["min_samples"] == 20 and hd5.params["min_samples"] == 5, sorted(hd.sizes.tolist()))
    X = normalize_rows(mixture(3, 150, 30, 5.0, 0.3, 1))
    per = within_cluster(X, np.repeat(np.arange(3), 150), null_seeds=5)
    sig = [r["kappa_mean_null_sigma"] for r in per]
    inside, control = np.median([r["kappa_mean"] for r in per]), np.median([r["kappa_mean_control_mean"] for r in per])
    check("blob against its covariance null: |kappa sigma| below 4", max(map(abs, sig)) < 4, [f"{s:+.1f}" for s in sig])
    check("random subset of the mixture above a single blob", control > inside, f"{control:.3f} > {inside:.3f}")
    for n, d in ((100, 30), (100, 300)):
        U = normalize_rows(np.random.default_rng(2).standard_normal((n, d)).astype(np.float32))
        r = {x["stat"]: x for x in centroid_excess(U, 10, verbose=False)["rows"]}
        check(f"iid unit vectors (n={n}, d={d}): |kappa sigma| and |delta sigma| below 3.5",
              abs(r["kappa_mean"]["cov_sigma"]) < 3.5 and abs(r["delta_relative"]["cov_sigma"]) < 3.5,
              f"{r['kappa_mean']['cov_sigma']:+.2f}, {r['delta_relative']['cov_sigma']:+.2f}")
    C = normalize_rows((np.random.default_rng(5).standard_normal((100, 300)) * np.sqrt(np.arange(1, 301) ** -1.0)).astype(np.float32))
    pr = centroid_excess(C, 10, verbose=False)["participation_ratio_cov_sigma"]
    check("anisotropic unit vectors, shrunk null: participation ratio sigma below -3", pr is not None and pr < -3, f"{pr:+.2f}")
    rng = np.random.default_rng(4)
    modes = normalize_rows(rng.standard_normal((5, 30)))
    C = normalize_rows(np.asarray([m + 0.1 * rng.standard_normal(30) for m in modes for _ in range(30)], dtype=np.float32))
    r = {x["stat"]: x for x in centroid_excess(C, 10, verbose=False)["rows"]}["kappa_mean"]
    check("clustered points on the sphere: kappa sigma against z_iso above 10", r["iso_sigma"] > 10, f"{r['iso_sigma']:+.1f}")
    X = normalize_rows(mixture(8, 80, 30, 4.0, 0.25, 1))
    counts = [cluster_hdbscan(X, m, 10).n_clusters for m in (10, 20, 40, 60, 100)]
    check("sweep, min_samples 10: 8 planted clusters at small min_cluster_size, fewer past their size",
          counts[0] == 8 and counts[-1] < counts[0], counts)
    X = normalize_rows(mixture(4, 1000, 30, 4.0, 0.25, 2))
    X = X[np.random.default_rng(2).permutation(4000)]
    idx, Xs = stratified_subset(X, n=2000, seed=42)
    cr = cluster_hdbscan(Xs, 50)
    keep = ~np.isin(cr.labels, [0, 2])
    pos = stratified_draw_from(np.asarray(idx)[keep], n_source=4000, n=500, seed=1)
    bands = np.bincount(np.asarray(idx)[keep][pos] * 10 // 4000, minlength=10)
    check("removal of clusters 0 and 2: the others stay, the draw is balanced",
          cr.n_clusters == 4 and keep.sum() == (np.isin(cr.labels, [1, 3]) | (cr.labels == -1)).sum()
          and bands.min() >= 45, bands.tolist())


def topic_corpus(path, n_tokens=300_000, vocab=1500, topics=6, seed=0):
    """Zipf vocabulary in topics; each line draws 90% of its tokens from one topic."""
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(vocab)]
    topic = {w: i % topics for i, w in enumerate(words)}
    groups = [[w for w in words if topic[w] == t] for t in range(topics)]
    weights = [1.0 / np.array([int(w[1:]) + 1 for w in g]) for g in groups]
    weights = [w / w.sum() for w in weights]
    written = 0
    with open(path, "w", encoding="utf-8") as f:
        while written < n_tokens:
            t, n = int(rng.integers(topics)), int(rng.integers(8, 25))
            line = []
            for _ in range(n):
                tt = t if rng.random() < 0.9 else int(rng.integers(topics))
                line.append(str(rng.choice(groups[tt], p=weights[tt])))
            f.write(" ".join(line) + "\n")
            written += n
    return topic


def coherence(model, topic, k=10, n_query=300):
    """fraction of the k cosine neighbors sharing the topic of each of the n_query most frequent words."""
    words, X = load(model, n_query + k + 1)
    X = normalize_rows(X)
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    hits = [topic.get(words[j], -1) == topic.get(words[i], -2) for i in range(min(n_query, len(words)))
            for j in np.argsort(-S[i])[:k]]
    return float(np.mean(hits))


def corpus_and_training(tmp, glove_bin, wsl):
    log.info("[corpus shuffle and training]")
    topic = topic_corpus(tmp / "corpus.txt")
    ids, lengths, tokens, _ = encode(text_files([tmp / "corpus.txt"]), 10 ** 9, tmp / "original.txt")
    shuffled, kind = shuffle_ids(ids, 1, block=100_000, full_max=50_000)
    write_lines(shuffled, lengths, tokens, tmp / "shuffled.txt")
    same_lines = [len(x.split()) for x in open(tmp / "original.txt")] == [len(x.split()) for x in open(tmp / "shuffled.txt")]
    r0, r1 = bigram_repeat_rate(ids), bigram_repeat_rate(shuffled)
    check("shuffle: unigram counts and line lengths kept, bigram repeat rate lowered",
          kind.startswith("block") and shuffle_ids(ids[:40_000], 2, 100_000, 50_000)[1] == "full" and same_lines
          and np.array_equal(np.bincount(ids), np.bincount(shuffled)) and r1 < r0, f"{r0:.3f} -> {r1:.3f}")
    from gensim.models import Word2Vec

    logging.getLogger("gensim").setLevel(logging.WARNING)
    c = []
    for name in ("original", "shuffled"):
        m = Word2Vec(corpus_file=str(tmp / f"{name}.txt"), sg=1, vector_size=20, window=5, min_count=1, negative=5,
                     sample=0, workers=2, epochs=3, seed=1)
        with open(tmp / f"sgns_{name}.txt", "w", encoding="utf-8") as f:
            f.writelines(w + " " + " ".join(f"{x:.5f}" for x in m.wv[w]) + "\n" for w in m.wv.index_to_key)
        c.append(coherence(tmp / f"sgns_{name}.txt", topic))
    check("skip-gram topic coherence: above 0.5 trained on the corpus, below 0.3 shuffled",
          c[0] > 0.5 and c[1] < 0.3, f"{c[0]:.3f}, {c[1]:.3f}")
    if glove_bin:
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "train.py"), str(tmp / "original.txt"), "--algo",
               "glove", "--glove-bin", glove_bin, "--dim", "20", "--epochs", "3", "--min-count", "1", "--glove-memory",
               "1.0", "--workers", "2", "--root", str(tmp), "--label", "check"] + (["--wsl"] if wsl else [])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        ok = proc.returncode == 0
        if not ok:
            log.warning("train.py failed:\n%s", "\n".join(proc.stderr.splitlines()[-10:]))
        models = sorted((tmp / "outputs" / "train").glob("*_check/model_glove_*.txt"))
        v = coherence(models[-1], topic) if ok and models else float("nan")
        check("GloVe toolkit: trains, topic coherence above 0.4", ok and v > 0.4, f"{v:.3f}")


def main(ctx, args):
    tmp = ctx.tmp()
    with logging_redirect_tqdm():
        estimators_on_manifolds()
        loaders_nulls_suite(tmp)
        excess_sensitivity()
        cluster_tests()
        corpus_and_training(tmp, args.glove_bin, args.wsl)
    write_csv(ctx.path("tab", "checks", "csv"), RESULTS)
    failed = [r["check"] for r in RESULTS if not r["passed"]]
    log.info("%d of %d checks passed", len(RESULTS) - len(failed), len(RESULTS))
    if failed:
        raise SystemExit("failed: " + "; ".join(failed))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glove-bin", default=None, help="GloVe toolkit build directory, to check the GloVe branch")
    ap.add_argument("--wsl", action="store_true", help="the toolkit is built inside WSL (Windows)")
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__)
