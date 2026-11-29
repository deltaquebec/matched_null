"""run folders, logging
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PREFIXES = ("fig", "tab", "log", "data", "model", "meta")
RUN_ARGS = ("root", "name", "label")
log = logging.getLogger(__name__)


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("run folder")
    g.add_argument("--root", type=Path, default=None, help="project root; default: first ancestor with pyproject.toml or .git")
    g.add_argument("--name", type=str, default=None, help="run family; default: script stem")
    g.add_argument("--label", type=str, default=None, help="run label; default: derived from the command line")


def find_root(script: Path) -> Path:
    here = Path(script).resolve().parent
    for cand in (here, *here.parents):
        if (cand / "pyproject.toml").exists() or (cand / ".git").exists():
            return cand
    return here


def sanitize(text: str) -> str:
    """lowercase; characters outside letters, digits, hyphen, and period become hyphens."""
    return re.sub(r"[^a-z0-9.-]+", "-", str(text).lower()).strip("-") or "x"


def _token(value: str, is_path: bool) -> str:
    return sanitize(Path(value).stem if is_path or "/" in value or "\\" in value else value)


def derive_label(argv, parser: argparse.ArgumentParser) -> str:
    """label from the arguments in the order passed.

    a positional contributes its value (the stem of a path), a flag key-value,
      a boolean flag its key, a path-valued flag the path stem; --root,
      --name, and --label stay out.
    """
    options = {o: a for a in parser._actions for o in a.option_strings}
    positionals = [a for a in parser._actions if not a.option_strings]
    tokens, parts, i, p = list(argv), [], 0, 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("-") and len(tok) > 1:
            key, _, inline = tok.partition("=")
            action = options.get(key)
            if action is None or action.dest in RUN_ARGS or action.dest == "help":
                i += 1 if (action is None or inline or action.nargs == 0) else 2
                continue
            k = sanitize(key.lstrip("-"))
            if action.nargs == 0:
                parts.append(k)
                i += 1
                continue
            values = [inline] if inline else []
            i += 1
            while not inline and i < len(tokens) and not (tokens[i].startswith("-") and len(tokens[i]) > 1):
                values.append(tokens[i])
                i += 1
                if action.nargs in (None, 1):
                    break
            if action.type is Path:
                parts.extend(_token(v, True) for v in values)
            else:
                parts.append(k + "".join("-" + _token(v, False) for v in values))
        else:
            action = positionals[p] if p < len(positionals) else None
            parts.append(_token(tok, action is not None and action.type is Path))
            if action is None or action.nargs in (None, 1):
                p += 1
            i += 1
    return "_".join(parts)


def _git_state(root: Path) -> dict:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        if head.returncode != 0:
            return {"commit": None, "dirty": None}
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=10)
        return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _versions() -> dict:
    from importlib import metadata

    out = {}
    for dist in ("numpy", "scipy", "scikit-learn", "matplotlib", "tqdm", "gensim", "datasets"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    return out


def jsonable(x):
    """numpy arrays and scalars, paths, and tuples as json types."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, indent=2)


def write_csv(path: Path, rows) -> None:
    """rows with the union of their keys as columns, the first row's order first."""
    if not rows:
        return
    fields = list(rows[0])
    for r in rows[1:]:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _link(link: Path, target: Path) -> None:
    """relative directory symlink, else a junction on Windows (any account may create one)."""
    try:
        os.symlink(os.path.relpath(target, link.parent), link, target_is_directory=True)
    except (OSError, NotImplementedError):
        if os.name != "nt":
            raise
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def _is_junction(path: Path) -> bool:
    if os.name != "nt":
        return False
    try:
        import stat
        return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, OSError):
        return False


def _unlink(path: Path) -> None:
    if path.is_symlink() or path.is_dir():
        try:
            os.unlink(path)
        except OSError:
            os.rmdir(path)


def update_latest(family: Path, run_dir: Path) -> None:
    """latest link of a run family pointed at run_dir, through a temporary link replaced onto it.

    a real directory named latest, as an archive ships it, moves to latest.packaged.
    """
    latest = family / "latest"
    if latest.is_dir() and not latest.is_symlink() and not _is_junction(latest):
        aside = family / "latest.packaged"
        shutil.rmtree(aside, ignore_errors=True)
        latest.rename(aside)
        log.warning("moved a real directory %s to %s", latest, aside)
    tmp = family / f".latest_tmp_{os.getpid()}"
    if tmp.exists() or tmp.is_symlink():
        _unlink(tmp)
    _link(tmp, run_dir)
    try:
        os.replace(tmp, latest)
    except OSError:
        # os.replace raises on Windows when latest exists: remove and recreate
        _unlink(latest)
        _unlink(tmp)
        _link(latest, run_dir)


class RunContext:
    """one run folder with its logger and records."""

    def __init__(self, parser, args, script, argv=None):
        argv = list(sys.argv[1:] if argv is None else argv)
        script = Path(script).resolve()
        self.root = args.root.resolve() if args.root else find_root(script)
        self.name = args.name or script.stem
        self.stamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        self.label = sanitize(args.label) if args.label else (derive_label(argv, parser) or f"output_{script.stem}")
        self.family = self.root / "outputs" / self.name
        self.family.mkdir(parents=True, exist_ok=True)
        base, k = f"{self.stamp}_{self.label}", 1
        self.run_dir = self.family / base
        while True:
            try:
                self.run_dir.mkdir(exist_ok=False)
                break
            except FileExistsError:
                k += 1
                self.run_dir = self.family / f"{base}_{k:0{max(2, len(str(k)))}d}"
        self.tmp_dir = self.run_dir / "tmp"
        self.t0 = time.time()
        write_json(self.run_dir / "meta_config.json", {
            "script": str(script), "name": self.name, "stamp": self.stamp, "label": self.label,
            "root": str(self.root), "run_dir": str(self.run_dir), "command_line": [sys.executable, str(script), *argv],
            "args": vars(args), "git": _git_state(self.root), "python": platform.python_version(),
            "platform": platform.platform(), "packages": _versions(),
            "started": datetime.datetime.now().isoformat(timespec="seconds")})
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
        fmt = logging.Formatter("%(asctime)s\t%(levelname)s\t%(message)s", "%H:%M:%S")
        for h in (logging.StreamHandler(sys.stderr), logging.FileHandler(self.run_dir / "log_run.txt", encoding="utf-8")):
            h.setFormatter(fmt)
            root_logger.addHandler(h)
        log.info("run folder\t%s", self.run_dir)

    def path(self, prefix: str, description: str, ext: str) -> Path:
        """run-folder path PREFIX_description.ext."""
        if prefix not in PREFIXES:
            raise ValueError(f"prefix must be one of {PREFIXES}, got {prefix!r}")
        desc = re.sub(r"[^a-z0-9._-]+", "-", str(description).lower()).strip("-_")
        return self.run_dir / f"{prefix}_{desc}.{ext.lstrip('.').lower()}"

    def tmp(self) -> Path:
        self.tmp_dir.mkdir(exist_ok=True)
        return self.tmp_dir

    def finish(self, status: str) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        if status == "completed":
            try:
                update_latest(self.family, self.run_dir)
            except Exception as e:
                log.warning("latest link not updated: %s", e)
        log.info("elapsed\t%.1fs", time.time() - self.t0)
        log.info("status\t%s", status)


def run(main, parser, script, prepare=None, argv=None) -> None:
    """parse, resolve effective arguments with prepare, open the run folder, call main(ctx, args)."""
    args = parser.parse_args(argv)
    if prepare:
        prepare(args)
    ctx = RunContext(parser, args, script, argv)
    try:
        main(ctx, args)
    except BaseException as e:
        log.exception("uncaught exception")
        ctx.finish(f"failed: {type(e).__name__}: {e}")
        raise
    ctx.finish("completed")
