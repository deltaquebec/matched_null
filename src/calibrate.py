"""calibrations of the suite on structureless clouds

usage:
  python calibrate.py
  python calibrate.py --analyses sample_size
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from embeddings import normalize_rows
from estimators import ALL_NAMES, suite
from nulls import centroid_excess
from runs import add_run_arguments, run, write_csv

log = logging.getLogger(__name__)
D = 300
SAMPLE_N = (2000, 500, 250, 100, 50)
SAMPLE_EXPONENTS = (0.6, 0.7)
SAMPLE_SEED = 3
SHRUNK_N = (50, 100, 200)
SHRUNK_EXPONENTS = (0.6, 0.8, 1.0)
SHRUNK_SEEDS = (1, 2, 3)
NULL_SEEDS = 10
REPORT = ("kappa_mean", "dim_mle", "delta_relative", "dim_participation", "forman_mean")


def sample_size(exponents=SAMPLE_EXPONENTS, n_values=SAMPLE_N, d=D, seed=SAMPLE_SEED):
    """suite on random subsets of one cloud per exponent, drawn in the order of n_values."""
    rows = []
    for p in exponents:
        lam = np.arange(1, d + 1) ** (-p)
        pr = float(lam.sum() ** 2 / (lam ** 2).sum())
        rng = np.random.default_rng(seed)
        X = normalize_rows((rng.standard_normal((max(n_values), d)) * np.sqrt(lam)).astype(np.float32))
        log.info("spectrum i^-%g (participation ratio %.0f), one draw of n=%d", p, pr, max(n_values))
        for n in tqdm(n_values, desc=f"spectrum i^-{p}", unit="n"):
            t0 = time.time()
            stats = suite(X[rng.choice(max(n_values), size=n, replace=False)], 42)
            rows.append({"exponent": p, "participation_ratio_population": pr, "n": n, "d": d,
                         "seconds": time.time() - t0, **stats})
            log.info("\tn=%5d  kappa=%.4f  dim_mle=%6.2f  dim_pca95=%4.0f  delta=%.4f", n, stats["kappa_mean"],
                     stats["dim_mle"], stats["dim_pca95"], stats["delta_relative"])
    return rows


def unit_cloud(n, d, exponent, seed):
    X = np.random.default_rng(seed).standard_normal((n, d))
    if exponent is not None:
        X *= np.sqrt(np.arange(1, d + 1, dtype=float) ** (-exponent))[None, :]
    return normalize_rows(X.astype(np.float32))


def shrunk_null(exponents=SHRUNK_EXPONENTS, n_values=SHRUNK_N, d=D, data_seeds=SHRUNK_SEEDS, null_seeds=NULL_SEEDS):
    """centroid-test rows per generator, n, and data seed, and the sigma range of each generator."""
    rows, summary = [], []
    generators = [("isotropic", None)] + [(f"anisotropic_p{p:g}", p) for p in exponents]
    for gen, p in generators:
        for n in n_values:
            for s in data_seeds:
                res = centroid_excess(unit_cloud(n, d, p, s), null_seeds, 42, verbose=False)
                by = {r["stat"]: r for r in res["rows"]}
                rows.append({"generator": gen, "exponent": "" if p is None else p, "n": n, "d": d, "data_seed": s,
                             "null_kind": res["null_kind"],
                             **{f"{st}_{c}": by[st][c] for st in REPORT
                                for c in ("observed", "cov_mean", "cov_excess", "cov_sigma", "iso_sigma")}})
                log.info("%s n=%d seed=%d (%s null): kappa %+.2f  dim_mle %+.2f  delta %+.2f  participation %+.2f",
                         gen, n, s, res["null_kind"], *(by[st]["cov_sigma"] for st in REPORT[:4]))
        sub = [r for r in rows if r["generator"] == gen]
        entry = {"generator": gen, "n_values": ",".join(map(str, n_values)), "d": d, "n_rows": len(sub)}
        for st in REPORT:
            v = np.array([r[f"{st}_cov_sigma"] for r in sub], dtype=float)
            v = v[np.isfinite(v)]
            entry[f"{st}_sigma_min"] = float(v.min()) if len(v) else float("nan")
            entry[f"{st}_sigma_max"] = float(v.max()) if len(v) else float("nan")
        summary.append(entry)
        log.info("%s sigma ranges: %s", gen, "  ".join(
            f"{st} [{entry[f'{st}_sigma_min']:+.1f}, {entry[f'{st}_sigma_max']:+.1f}]" for st in REPORT))
    return rows, summary


def main(ctx, args):
    with logging_redirect_tqdm():
        if "sample_size" in args.analyses:
            write_csv(ctx.path("tab", "n_dependence", "csv"), sample_size())
        if "shrunk_null" in args.analyses:
            rows, summary = shrunk_null()
            write_csv(ctx.path("tab", "shrunk_calibration", "csv"), rows)
            write_csv(ctx.path("tab", "shrunk_calibration_summary", "csv"), summary)


def prepare(args):
    args.analyses = [a for a in args.analyses.split(",") if a]
    if set(args.analyses) - {"sample_size", "shrunk_null"}:
        raise SystemExit("--analyses takes sample_size, shrunk_null, or both")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyses", default="sample_size,shrunk_null", help="sample_size, shrunk_null, or both")
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__, prepare)
