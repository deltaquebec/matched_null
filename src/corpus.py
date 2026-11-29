"""Wikipedia corpus and token-shuffled twins
usage:
  python corpus.py
  python corpus.py --input my_corpus.txt
"""

from __future__ import annotations

import argparse
import gzip
import logging
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from runs import add_run_arguments, run, write_csv

log = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
MIN_WORDS = 5
BLOCK_TOKENS = 100_000_000
FULL_SHUFFLE_MAX = 200_000_000


def wikipedia(config, titles):
    """(article index, line) in stream order; titles receives (id, title) per article."""
    from datasets import load_dataset

    for i, row in enumerate(load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)):
        titles.append((row["id"], row["title"]))
        for para in row["text"].split("\n"):
            para = para.strip()
            if len(para.split()) >= MIN_WORDS:
                # "\r" ends a line, as under universal newlines when paragraphs pass through a text file
                yield from ((i, line) for line in para.split("\r"))


def text_files(paths):
    for path in paths:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            yield from ((str(path), line) for line in f)


def encode(items, n_tokens, out_path):
    """token ids (int32), line lengths, vocabulary, and lines and tokens per source; writes the tokenized lines."""
    vocab, tokens, chunks, buf, lengths, per_source, total = {}, [], [], [], [], {}, 0
    with open(out_path, "w", encoding="utf-8") as fo:
        for source, line in tqdm(items, desc="tokenizing", unit=" lines", mininterval=2.0):
            toks = TOKEN_RE.findall(line.lower())[:n_tokens - total]
            if not toks:
                continue
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(tokens)
                    tokens.append(t)
                buf.append(vocab[t])
            lengths.append(len(toks))
            total += len(toks)
            counts = per_source.setdefault(source, [0, 0])
            counts[0] += 1
            counts[1] += len(toks)
            fo.write(" ".join(toks) + "\n")
            if len(buf) >= 5_000_000:
                chunks.append(np.asarray(buf, dtype=np.int32))
                buf = []
            if total >= n_tokens:
                break
    chunks.append(np.asarray(buf, dtype=np.int32))
    return np.concatenate(chunks), np.asarray(lengths, dtype=np.int32), tokens, per_source


def shuffle_ids(ids, seed, block=BLOCK_TOKENS, full_max=FULL_SHUFFLE_MAX):
    """uniform permutation of the whole stream, or within consecutive blocks, and its kind."""
    rng = np.random.default_rng(seed)
    if len(ids) <= full_max:
        return ids[rng.permutation(len(ids))], "full"
    out = np.empty_like(ids)
    for start in range(0, len(ids), block):
        stop = min(start + block, len(ids))
        out[start:stop] = ids[start:stop][rng.permutation(stop - start)]
    return out, f"block_{block}"


def write_lines(ids, lengths, tokens, path):
    vocab = np.asarray(tokens, dtype=object)
    with open(path, "w", encoding="utf-8") as f:
        pos = 0
        for n in tqdm(lengths, desc=f"writing {path.name}", unit=" lines", mininterval=2.0):
            f.write(" ".join(vocab[ids[pos:pos + n]]) + "\n")
            pos += n


def bigram_repeat_rate(ids, n_sample=5_000_000):
    """fraction of adjacent pairs among the first n_sample tokens whose pair recurs there."""
    x = ids[:n_sample].astype(np.int64)
    if len(x) < 3:
        return float("nan")
    _, counts = np.unique(x[:-1] * (int(ids.max()) + 1) + x[1:], return_counts=True)
    return float(counts[counts > 1].sum() / (len(x) - 1))


def main(ctx, args):
    titles = []
    items = text_files(args.input) if args.input else wikipedia(args.config, titles)
    with logging_redirect_tqdm():
        original = ctx.path("data", "corpus_original", "txt")
        ids, lengths, tokens, per_source = encode(items, args.n_tokens, original)
        if len(ids) == 0:
            raise SystemExit("no tokens read")
        if titles:
            write_csv(ctx.path("data", "articles", "csv"),
                      [{"id": a, "title": t, "lines": per_source[i][0], "tokens": per_source[i][1]}
                       for i, (a, t) in enumerate(titles) if i in per_source])
        counts = np.bincount(ids, minlength=len(tokens))
        top = " ".join(tokens[i] for i in np.argsort(counts)[::-1][:20])
        rows = [{"file": original.name, "shuffle": "none", "n_tokens": len(ids), "n_lines": len(lengths),
                 "vocab_size": len(tokens), "top_words": top, "bigram_repeat_rate": bigram_repeat_rate(ids)}]
        log.info("corpus: %d tokens, %d lines, %d types, %d sources; adjacent-bigram repeat rate %.4f",
                 len(ids), len(lengths), len(tokens), len(per_source), rows[0]["bigram_repeat_rate"])
        for s in args.seeds:
            shuffled, kind = shuffle_ids(ids, s)
            assert np.array_equal(np.bincount(shuffled, minlength=len(tokens)), counts), "unigram counts changed"
            path = ctx.path("data", f"corpus_shuffled_seed{s}", "txt")
            write_lines(shuffled, lengths, tokens, path)
            rows.append({**rows[0], "file": path.name, "shuffle": kind, "bigram_repeat_rate": bigram_repeat_rate(shuffled)})
            log.info("seed %d: %s shuffle; adjacent-bigram repeat rate %.4f", s, kind, rows[-1]["bigram_repeat_rate"])
        write_csv(ctx.path("tab", "corpus_stats", "csv"), rows)


def prepare(args):
    args.seeds = [int(s) for s in args.seeds.split(",") if s]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, nargs="+", default=None, help="text or .gz files in place of Wikipedia")
    ap.add_argument("--config", default="20231101.en", help="wikimedia/wikipedia configuration")
    ap.add_argument("--n-tokens", type=int, default=500_000_000)
    ap.add_argument("--seeds", default="1,2,3", help="one shuffled twin per seed")
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__, prepare)
