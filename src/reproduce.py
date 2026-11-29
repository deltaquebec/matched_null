"""

usage:
  python reproduce.py --glove embeddings/dolma_300_2024_1.2M.100_combined.txt --word2vec embeddings/GoogleNews-vectors-negative300.bin
  python reproduce.py --stages corpus,train,shuffled,paper --glove-bin ~/GloVe/build
  python reproduce.py --stages train,shuffled,paper --glove-bin /home/me/GloVe/build --wsl
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path

from runs import add_run_arguments, run

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
STAGES = ("check", "point", "clusters", "calibrate", "corpus", "train", "shuffled", "paper")
TAGS = ("original", "shuffled_seed1", "shuffled_seed2", "shuffled_seed3")


def main(ctx, args):
    outputs = ctx.root / "outputs"
    toolkit = ["--glove-bin", args.glove_bin] + (["--wsl"] if args.wsl else []) if args.glove_bin else []
    algos = ["sgns"] + (["glove"] if args.glove_bin else [])

    def py(script, *a):
        cmd = [sys.executable, str(HERE / script), *map(str, a), "--root", str(ctx.root)]
        log.info("running %s", " ".join(cmd))
        subprocess.run(cmd, check=True)

    def find(family, label, required=True):
        pattern = re.compile(rf"^\d{{4}}-\d{{2}}-\d{{2}}_\d{{2}}-\d{{2}}-\d{{2}}_{re.escape(label)}(_\d+)?$")
        hits = sorted(d for d in (outputs / family).glob("2*") if pattern.match(d.name))
        if not hits and required:
            raise SystemExit(f"no run of {family} labeled {label}; run its stage first")
        return hits[-1] if hits else None

    for stage in args.stages:
        log.info("stage %s", stage)
        if stage == "check":
            py("check.py", *toolkit, "--label", "check")
        elif stage == "point":
            py("point.py", args.glove, "--condition", "glove", "--geometry", "raw,sphere", "--label", "glove")
            py("point.py", args.word2vec, "--condition", "word2vec", "--geometry", "sphere", "--label", "word2vec")
        elif stage == "clusters":
            py("clusters.py", args.glove, "--condition", "glove", "--label", "glove")
            py("clusters.py", args.word2vec, "--condition", "word2vec", "--label", "word2vec")
            py("clusters.py", args.glove, "--condition", "glove", "--kmeans", "none", "--hdbscan", "50",
               "--analyses", "removal", "--remove", "0,2", "--label", "glove-numeric")
        elif stage == "calibrate":
            py("calibrate.py", "--label", "paper")
        elif stage == "corpus":
            py("corpus.py", "--label", "wikipedia")
        elif stage == "train":
            corpus = find("corpus", "wikipedia")
            for algo in algos:
                for tag in TAGS:
                    py("train.py", corpus / f"data_corpus_{tag}.txt", "--algo", algo,
                       *(toolkit if algo == "glove" else []), "--label", f"{algo}-{tag}".replace("_", "-"))
        elif stage == "shuffled":
            for algo in algos:
                for tag in TAGS:
                    label = f"{algo}-{tag}".replace("_", "-")
                    model = find("train", label) / f"model_{algo}_{tag}.txt"
                    py("point.py", model, "--condition", f"{algo}_{tag}", "--geometry", "raw,sphere", "--label", label)
                    if tag in TAGS[:2]:
                        py("clusters.py", model, "--condition", f"{algo}_{tag}", "--kmeans", "none", "--hdbscan", "50",
                           "--analyses", "listings", "--label", label)
        elif stage == "paper":
            labels = ["glove", "word2vec"] + [f"{a}-{t}".replace("_", "-") for a in ("sgns", "glove") for t in TAGS]
            runs = [find("point", lab, required=False) for lab in labels]
            runs += [find("clusters", lab, required=False) for lab in ("glove", "word2vec", "glove-numeric")]
            py("paper.py", *[r for r in runs if r], "--label", "paper")


def prepare(args):
    args.stages = [s for s in args.stages.split(",") if s]
    if set(args.stages) - set(STAGES):
        raise SystemExit("--stages takes " + ", ".join(STAGES))
    if {"point", "clusters"} & set(args.stages) and not (args.glove and args.word2vec):
        raise SystemExit("stages point and clusters need --glove and --word2vec")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glove", type=Path, help="GloVe embedding in text format (stages point and clusters)")
    ap.add_argument("--word2vec", type=Path, help="Word2Vec embedding in binary format (stages point and clusters)")
    ap.add_argument("--stages", default=",".join(STAGES), help="comma-separated subset of " + ", ".join(STAGES))
    ap.add_argument("--glove-bin", default=None, help="GloVe toolkit build directory; adds the GloVe branch")
    ap.add_argument("--wsl", action="store_true", help="the toolkit is built inside WSL (Windows)")
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__, prepare)
