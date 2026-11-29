"""embedding files, row normalization, frequency-stratified subsets, metric diagnostics
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def load(path, max_words=None):
    """words and float32 vectors of the first max_words rows."""
    path = Path(path)
    if path.suffix == ".bin":
        return _load_bin(path, max_words)
    words, vecs, bad, dim = [], [], 0, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if max_words is not None and len(words) >= max_words:
                break
            parts = line.rstrip("\n").split(" ")
            if dim is None:
                if len(parts) == 2 and all(p.isdigit() for p in parts):
                    # header of the word2vec text format: vocabulary size and dimension
                    dim = int(parts[1])
                    continue
                dim = len(parts) - 1
            if len(parts) != dim + 1:
                bad += 1
                continue
            try:
                vecs.append(np.asarray(parts[1:], dtype=np.float32))
            except ValueError:
                bad += 1
                continue
            words.append(parts[0])
    log.info("%s: %d words of dimension %s; %d malformed lines skipped", path.name, len(words), dim, bad)
    if not words:
        raise SystemExit(f"no rows read from {path}")
    return words, np.asarray(vecs, dtype=np.float32)


def _load_bin(path, max_words):
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").split()
        vocab, dim = int(header[0]), int(header[1])
        n = vocab if max_words is None else min(max_words, vocab)
        words, vecs = [], np.zeros((n, dim), dtype=np.float32)
        for i in range(n):
            w = bytearray()
            while True:
                c = f.read(1)
                if c in (b" ", b""):
                    break
                if c != b"\n":
                    w += c
            words.append(w.decode("utf-8", errors="replace"))
            buf = f.read(4 * dim)
            if len(buf) != 4 * dim:
                raise SystemExit(f"{path}: truncated vector at row {i}")
            vecs[i] = np.frombuffer(buf, dtype=np.float32)
    log.info("%s: %d words of dimension %d", path.name, n, dim)
    return words, vecs


def normalize_rows(X, eps=1e-12):
    """rows scaled to unit norm; Euclidean distance between them is then the chord distance."""
    return (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), eps)).astype(X.dtype)


def stratified_subset(X, n, n_bands=10, seed=0):
    """indices and rows of n // n_bands draws from each of n_bands equal rank bands."""
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, len(X), n_bands + 1, dtype=int)
    idx = np.concatenate([rng.choice(np.arange(lo, hi), size=min(n // n_bands, hi - lo), replace=False)
                          for lo, hi in zip(edges[:-1], edges[1:])])
    rng.shuffle(idx)
    return idx, X[idx]


def stratified_draw_from(source, n_source, n, n_bands=10, seed=0):
    """positions into source (row indices into a file of n_source rows) of a stratified draw of n.

    the bands are those of stratified_subset; a band short of rows gives all it
      has, and a uniform draw from the unchosen rows makes up the shortfall.
    """
    rng = np.random.default_rng(seed)
    source = np.asarray(source)
    band = np.searchsorted(np.linspace(0, n_source, n_bands + 1, dtype=int), source, side="right") - 1
    per = n // n_bands
    shortfall = n - per * n_bands
    chosen = []
    for b in range(n_bands):
        pos = np.where(band == b)[0]
        take = min(per, len(pos))
        shortfall += per - take
        chosen.append(rng.choice(pos, size=take, replace=False))
    chosen = np.concatenate(chosen)
    if shortfall > 0:
        rest = np.setdiff1d(np.arange(len(source)), chosen)
        chosen = np.concatenate([chosen, rng.choice(rest, size=min(shortfall, len(rest)), replace=False)])
    rng.shuffle(chosen)
    return chosen


def metric_diagnostics(X, n_pairs=20_000, seed=0):
    """norm mean, spread, and coefficient of variation; Spearman correlation of Euclidean with cosine distance."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(X, axis=1)
    i = rng.integers(0, len(X), size=n_pairs)
    j = rng.integers(0, len(X), size=n_pairs)
    i, j = i[i != j], j[i != j]
    cos = np.einsum("ij,ij->i", X[i], X[j]) / np.maximum(norms[i] * norms[j], 1e-12)
    rho = spearmanr(np.linalg.norm(X[i] - X[j], axis=1), 1.0 - cos).correlation
    return {"norm_mean": float(norms.mean()), "norm_std": float(norms.std()),
            "norm_cv": float(norms.std() / norms.mean()), "spearman_euclidean_cosine": float(rho),
            "n_pairs": int(len(i))}
