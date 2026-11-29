"""point-level analysis

usage:
  python point.py embeddings/dolma_300_2024_1.2M.100_combined.txt --condition glove --geometry raw,sphere
  python point.py embeddings/GoogleNews-vectors-negative300.bin --condition word2vec --geometry sphere
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from tqdm.contrib.logging import logging_redirect_tqdm

from embeddings import load, metric_diagnostics, normalize_rows, stratified_subset
from nulls import NULLS, excess_analysis, log_rows
from runs import add_run_arguments, run, write_csv, write_json

log = logging.getLogger(__name__)


def shrinkage(X):
    """Ledoit-Wolf shrinkage weight of the subset, recorded as a diagnostic."""
    from sklearn.covariance import LedoitWolf
    return float(LedoitWolf().fit(X.astype(np.float64)).shrinkage_)


def main(ctx, args):
    _, X = load(args.embedding, args.max_words)
    _, Xs = stratified_subset(X, n=args.n, seed=args.seed)
    diag = {"embedding": args.condition, "n": int(len(Xs)), **metric_diagnostics(Xs, seed=args.seed),
            "ledoit_wolf_alpha": shrinkage(Xs)}
    log.info("%s raw rows: norm coefficient of variation %.3f, Spearman of Euclidean and cosine distance %.3f, "
             "Ledoit-Wolf weight %.4f",
             args.condition, diag["norm_cv"], diag["spearman_euclidean_cosine"], diag["ledoit_wolf_alpha"])
    write_csv(ctx.path("tab", "diagnostics_raw_rows", "csv"), [diag])
    with logging_redirect_tqdm():
        for geometry in args.geometry:
            name = f"{args.condition}_{geometry}"
            idx, Xs = stratified_subset(normalize_rows(X) if geometry == "sphere" else X, n=args.n, seed=args.seed)
            diagnostics = {**metric_diagnostics(Xs, seed=args.seed), "ledoit_wolf_alpha": shrinkage(Xs)}
            log.info("%s: suite on n=%d, d=%d and %d draws per null", name, len(Xs), Xs.shape[1], args.null_seeds)
            res = excess_analysis(Xs, geometry == "sphere", args.null_seeds, args.seed, name)
            write_csv(ctx.path("tab", f"gap_{name}", "csv"), res["rows"])
            write_json(ctx.path("data", f"raw_{name}", "json"), {
                "condition": name, "null_kind": geometry, "n": res["n"], "d": res["d"], "null_seeds": args.null_seeds,
                "seed": args.seed, "subset_indices": idx, "diagnostics": diagnostics, "observed": res["observed"],
                "null_runs": res["null_runs"], "summaries": res["summaries"]})
            log_rows(name, res["rows"], NULLS)


def prepare(args):
    args.geometry = [g for g in args.geometry.split(",") if g]
    if set(args.geometry) - {"raw", "sphere"}:
        raise SystemExit("--geometry takes raw, sphere, or both")
    if args.condition is None:
        args.condition = args.embedding.stem.removeprefix("model_").lower()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("embedding", type=Path, help="GloVe text file, or Word2Vec binary (.bin)")
    ap.add_argument("--condition", default=None, help="name in the output files; default: file stem without model_")
    ap.add_argument("--geometry", default="raw,sphere", help="raw, sphere, or both")
    ap.add_argument("--max-words", type=int, default=100_000)
    ap.add_argument("--n", type=int, default=2000, help="subset size")
    ap.add_argument("--null-seeds", type=int, default=10, help="draws per null")
    ap.add_argument("--seed", type=int, default=42)
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__, prepare)
