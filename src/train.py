"""skip-gram or GloVe trained
usage:
  python train.py outputs/corpus/<run>/data_corpus_original.txt --algo sgns
  python train.py outputs/corpus/<run>/data_corpus_original.txt --algo glove --glove-bin ~/GloVe/build
  python train.py C:\\work\\outputs\\corpus\\<run>\\data_corpus_original.txt --algo glove --glove-bin /home/me/GloVe/build --wsl
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from runs import add_run_arguments, run, write_csv

log = logging.getLogger(__name__)
STAGES = ("vocab_count", "cooccur", "shuffle", "glove")
ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def train_sgns(args, out):
    from gensim.models import Word2Vec

    model = Word2Vec(corpus_file=str(args.corpus), sg=1, vector_size=args.dim, window=args.window,
                     min_count=args.min_count, negative=args.negative, sample=args.sample, workers=args.workers,
                     epochs=args.epochs, seed=args.seed, max_final_vocab=args.max_vocab, sorted_vocab=1)
    with open(out, "w", encoding="utf-8") as f:
        for word in model.wv.index_to_key:
            f.write(word + " " + " ".join(f"{x:.5f}" for x in model.wv[word]) + "\n")
    return len(model.wv.index_to_key), int(model.corpus_total_words)


def wsl_path(p):
    """C:\\Users\\x as /mnt/c/Users/x; other paths with forward slashes."""
    s = str(p)
    if len(s) > 2 and s[1] == ":" and s[0].isalpha():
        return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")
    return s.replace("\\", "/")


def _quote(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


def stage(cmd, cwd, wsl, stdin=None, stdout=None):
    """one toolkit stage run in cwd, each line of its progress logged as it completes.

    under WSL the redirections happen on the Linux side. a line the toolkit
      rewrites in place with escape sequences is logged in its last state.
    """
    handles = []
    if wsl:
        line = f"cd {_quote(wsl_path(cwd))} && " + " ".join(_quote(c) for c in cmd)
        line += (f" < {_quote(wsl_path(stdin))}" if stdin else "") + (f" > {_quote(wsl_path(stdout))}" if stdout else "")
        log.info("running in WSL: %s", line)
        argv, kw = ["wsl", "-e", "bash", "-lc", line], {}
    else:
        log.info("running in %s: %s", cwd, " ".join(map(str, cmd)))
        handles = [open(stdin, "rb") if stdin else subprocess.DEVNULL, open(stdout, "wb") if stdout else subprocess.DEVNULL]
        argv, kw = [str(c) for c in cmd], {"stdin": handles[0], "stdout": handles[1], "cwd": cwd}
    try:
        with subprocess.Popen(argv, stderr=subprocess.PIPE, **kw) as proc:
            for raw in proc.stderr:
                text = ESCAPE.split(raw.decode("utf-8", errors="replace").rstrip("\r\n"))[-1].strip()
                if text:
                    log.info("\t%s", text)
    finally:
        for h in handles:
            if h is not subprocess.DEVNULL:
                h.close()
    if proc.returncode != 0:
        raise SystemExit(f"{Path(str(cmd[0])).name} failed with code {proc.returncode}")


def check_toolkit(bin_dir, wsl):
    """fail before training when a toolkit binary is absent."""
    if not wsl:
        missing = [e for e in STAGES if not (Path(bin_dir) / e).exists() and not (Path(bin_dir) / (e + ".exe")).exists()]
    else:
        probe = " ".join(f"test -x {_quote(bin_dir.rstrip('/') + '/' + e)} || echo missing {e};" for e in STAGES)
        try:
            proc = subprocess.run(["wsl", "-e", "bash", "-lc", probe + " echo probed"], capture_output=True, text=True,
                                  timeout=120)
        except FileNotFoundError as e:
            raise SystemExit("wsl.exe not found; install WSL or train natively") from e
        if proc.returncode != 0 or "probed" not in proc.stdout:
            raise SystemExit(f"could not probe WSL: {(proc.stdout + proc.stderr).strip()[:300]}")
        missing = [line.split()[-1] for line in proc.stdout.splitlines() if line.startswith("missing")]
    if missing:
        raise SystemExit(f"{', '.join(missing)} not found in {bin_dir}; build the toolkit with "
                         "git clone https://github.com/stanfordnlp/GloVe && cd GloVe && make")


def train_glove(args, out, tmp):
    """the four stages in tmp with relative scratch names (cooccur and shuffle abort on long paths)."""
    check_toolkit(args.glove_bin, args.wsl)
    exe = (lambda e: args.glove_bin.rstrip("/") + "/" + e) if args.wsl else (lambda e: str(Path(args.glove_bin).resolve() / e))
    corpus, mem = args.corpus.resolve(), str(args.glove_memory)
    stage([exe("vocab_count"), "-min-count", args.min_count, "-max-vocab", args.max_vocab, "-verbose", 2], tmp, args.wsl,
          corpus, tmp / "vocab.txt")
    stage([exe("cooccur"), "-memory", mem, "-vocab-file", "vocab.txt", "-verbose", 2, "-window-size", args.window,
           "-overflow-file", "overflow"], tmp, args.wsl, corpus, tmp / "cooccurrence.bin")
    stage([exe("shuffle"), "-memory", mem, "-verbose", 2, "-temp-file", "temp_shuffle", "-seed", args.seed], tmp,
          args.wsl, tmp / "cooccurrence.bin", tmp / "cooccurrence.shuf.bin")
    stage([exe("glove"), "-save-file", "vectors", "-threads", args.workers, "-input-file", "cooccurrence.shuf.bin",
           "-x-max", args.x_max, "-alpha", args.alpha, "-eta", args.eta, "-iter", args.epochs, "-vector-size", args.dim,
           "-binary", 0, "-vocab-file", "vocab.txt", "-verbose", 2, "-seed", args.seed, "-model", 2], tmp, args.wsl)
    n = 0
    with open(tmp / "vectors.txt", encoding="utf-8", errors="replace") as fi, open(out, "w", encoding="utf-8") as fo:
        for line in fi:
            parts = line.rstrip("\n").split(" ")
            # the toolkit appends a vector for <unk>
            if len(parts) == args.dim + 1 and parts[0] != "<unk>":
                fo.write(line if line.endswith("\n") else line + "\n")
                n += 1
    shutil.copy(tmp / "vocab.txt", out.parent / f"data_vocab_glove_{args.tag}.txt")
    return n, -1


def main(ctx, args):
    out = ctx.path("model", f"{args.algo}_{args.tag}", "txt")
    log.info("training %s on %s (dimension %d, window %d, epochs %d, minimum count %d, seed %d, workers %d)", args.algo,
             args.corpus.name, args.dim, args.window, args.epochs, args.min_count, args.seed, args.workers)
    t0 = time.time()
    rows, tokens = train_sgns(args, out) if args.algo == "sgns" else train_glove(args, out, ctx.tmp())
    log.info("wrote %s: %d rows in %.0f s", out.name, rows, time.time() - t0)
    write_csv(ctx.path("tab", "train_summary", "csv"), [{
        "algo": args.algo, "tag": args.tag, "corpus": str(args.corpus), "dim": args.dim, "window": args.window,
        "epochs": args.epochs, "min_count": args.min_count, "negative": args.negative if args.algo == "sgns" else "",
        "sample": args.sample if args.algo == "sgns" else "", "x_max": args.x_max if args.algo == "glove" else "",
        "seed": args.seed, "workers": args.workers, "model_file": out.name, "vocab_size": rows,
        "seconds": time.time() - t0, "corpus_tokens": tokens}])


def prepare(args):
    if not args.corpus.exists():
        raise SystemExit(f"corpus not found: {args.corpus}")
    if args.algo == "glove" and not args.glove_bin:
        raise SystemExit("--algo glove requires --glove-bin")
    args.tag = args.tag or args.corpus.stem.removeprefix("data_corpus_")
    args.window = args.window or (5 if args.algo == "sgns" else 15)
    args.epochs = args.epochs or (5 if args.algo == "sgns" else 15)
    args.workers = args.workers or max(1, (os.cpu_count() or 2) - 1)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", type=Path, help="tokenized corpus, one sentence per line")
    ap.add_argument("--algo", choices=("sgns", "glove"), required=True)
    ap.add_argument("--tag", default=None, help="model name suffix; default: from the corpus file name")
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--window", type=int, default=None, help="default 5 for sgns, 15 for glove")
    ap.add_argument("--epochs", type=int, default=None, help="default 5 for sgns, 15 for glove")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--max-vocab", type=int, default=400_000)
    ap.add_argument("--negative", type=int, default=5, help="sgns negative samples")
    ap.add_argument("--sample", type=float, default=1e-5, help="sgns subsampling threshold")
    ap.add_argument("--x-max", type=int, default=100, help="glove weighting cutoff")
    ap.add_argument("--alpha", type=float, default=0.75, help="glove weighting exponent")
    ap.add_argument("--eta", type=float, default=0.05, help="glove learning rate")
    ap.add_argument("--glove-bin", default=None, help="toolkit build directory; a Linux path with --wsl")
    ap.add_argument("--wsl", action="store_true", help="run the toolkit inside WSL from Windows")
    ap.add_argument("--glove-memory", type=float, default=8.0, help="GB for cooccur and shuffle")
    ap.add_argument("--workers", type=int, default=None, help="default: cores minus one")
    ap.add_argument("--seed", type=int, default=1)
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__, prepare)
