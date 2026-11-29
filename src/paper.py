"""every table body and figure of the paper

usage:
  python paper.py
  python paper.py outputs/point outputs/clusters/<run> ...
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from runs import add_run_arguments, find_root, read_csv, run, write_csv

log = logging.getLogger(__name__)
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.5, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "grid.linewidth": 0.4,
    "grid.alpha": 0.35, "hatch.linewidth": 0.6,
})
DARK, MID = "#222222", "#8a8a8a"
EMB = {"glove": "GloVe", "word2vec": "Word2Vec"}
CONDITIONS = {"glove_sphere": "GloVe, sphere", "word2vec_sphere": "Word2Vec, sphere", "glove_raw": "GloVe, raw"}
LABELS = {
    "dim_mle": r"$\hat d_{\mathrm{MLE}}$", "dim_mle_std": r"$\hat d_{\mathrm{MLE}}$ local std",
    "dim_correlation": r"$\hat d_{\mathrm{corr}}$", "dim_graph": r"$\hat d_{\mathrm{graph}}$",
    "dim_pca95": r"$\mathrm{dim}_{\mathrm{PCA95}}$", "dim_participation": r"participation ratio",
    "delta_relative": r"$\delta/\mathrm{diameter}$", "diameter": r"diameter",
    "vol_growth_exponent": r"volume growth exponent", "vol_r2_poly": r"volume growth $R^2$, power law",
    "vol_r2_exp": r"volume growth $R^2$, exponential", "kappa_mean": r"$\bar\kappa$ (Ollivier)",
    "kappa_std": r"$\kappa$ std", "kappa_frac_pos": r"fraction $\kappa > 0.1$", "forman_mean": r"$\bar F$ (Forman)",
    "forman_std": r"$F$ std", "forman_frac_neg": r"fraction $F < -10$", "knn_max_degree": r"$k$NN max degree",
    "knn_deg_gini": r"$k$NN degree Gini", "mean_degree": r"mean degree (auxiliary)",
    "forman_degree_term": r"Forman degree term (auxiliary)", "forman_triangle_term": r"Forman triangle term (auxiliary)",
}
SUITE = list(LABELS)[:19]
AUX = list(LABELS)[19:]
MAIN_STATS = ["dim_mle", "dim_correlation", "dim_graph", "vol_growth_exponent", "kappa_mean", "kappa_frac_pos",
              "forman_mean", "delta_relative", "knn_max_degree", "knn_deg_gini"]
SUMMARY_STATS = ["dim_mle", "dim_graph", "vol_growth_exponent", "kappa_mean", "kappa_frac_pos", "delta_relative",
                 "forman_mean", "knn_max_degree", "knn_deg_gini"]
SUMMARY_LABELS = {**LABELS, "delta_relative": r"$\delta/\mathrm{diam}$"}
CONTRAST_STATS = ["dim_mle", "dim_correlation", "dim_graph", "vol_growth_exponent", "kappa_mean", "kappa_frac_pos",
                  "forman_mean", "forman_triangle_term", "forman_degree_term", "delta_relative", "knn_max_degree",
                  "knn_deg_gini", "dim_participation"]
CONTRAST_FIG = [("kappa_mean", r"$\bar\kappa$"), ("dim_mle", r"$\hat d_{\mathrm{MLE}}$"),
                ("forman_triangle_term", "Forman triangle term"), ("delta_relative", r"$\delta/\mathrm{diam}$"),
                ("knn_max_degree", r"$k$NN max degree")]
STAMPED = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_")
ORIGINAL = re.compile(r"^(?P<algo>[a-z0-9]+)_original_(?P<geom>sphere|raw)$")
SHUFFLED = re.compile(r"^(?P<algo>[a-z0-9]+)_shuffled_seed(?P<seed>\d+)_(?P<geom>sphere|raw)$")


def as_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def excess_table(path):
    """statistic -> float columns of an excess table."""
    out = {}
    for r in read_csv(path):
        d = {k: as_float(v) for k, v in r.items() if k != "stat"}
        d.setdefault("cov_excess", d.get("observed", np.nan) - d.get("cov_mean", np.nan))
        if "cov_ratio" not in d:
            d["cov_ratio"] = d.get("observed", np.nan) / d["cov_mean"] if d.get("cov_mean") else np.nan
        out[r["stat"]] = d
    return out


def load(folders):
    """tables and sidecar facts of the run folders, later folders superseding earlier ones."""
    t = {"excess": {}, "within": {}, "centroid": {}, "sweep": {}, "n": {}, "removal": {}}
    for d in map(Path, folders):
        for p in sorted(d.glob("tab_gap_*.csv")):
            t["excess"][p.stem[len("tab_gap_"):]] = excess_table(p)
        for p in sorted(d.glob("tab_within_cluster_*.csv")):
            t["within"][p.stem[len("tab_within_cluster_"):]] = [
                {k: (v if k == "null_kind" else as_float(v)) for k, v in r.items()} for r in read_csv(p)]
        for p in sorted(d.glob("tab_centroid_gap_*.csv")):
            name = p.stem[len("tab_centroid_gap_"):]
            meta, j = {}, d / f"data_{name}.json"
            if j.exists():
                cg = json.loads(j.read_text(encoding="utf-8")).get("centroid_gap") or {}
                meta = {"n": cg.get("n_centroids"), "kind": cg.get("null_kind")}
            t["centroid"][name] = (meta, excess_table(p))
        for p in sorted(d.glob("tab_mcs_sweep_*.csv")):
            t["sweep"][p.stem[len("tab_mcs_sweep_"):]] = [
                {"setting": r.get("min_samples_setting", "tied"), "mcs": int(float(r["mcs"])),
                 "n_clusters": int(float(r["n_clusters"])), "noise_fraction": as_float(r["noise_fraction"])}
                for r in read_csv(p)]
        for p in sorted(d.glob("data_raw_*.json")):
            j = json.loads(p.read_text(encoding="utf-8"))
            name = p.stem[len("data_raw_"):]
            n = j.get("n") or j.get("n_gap") or (j.get("result") or {}).get("n")
            if n:
                t["n"][name] = int(n)
            if "removed_sizes" in j:
                t["removal"][name] = {"n_clusters": int(j.get("n_clusters_found", 0)),
                                      "n_removed": int(sum(j["removed_sizes"].values()))}
    t["diffuse"] = {k: v for k, v in t["excess"].items() if "_diffuse_" in k}
    t["point"] = {k: v for k, v in t["excess"].items() if "_diffuse_" not in k}
    return t


def num(v, sig=3):
    """LaTeX number: integers as integers, else three significant figures."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if float(v).is_integer() and abs(v) < 1e6:
        return f"${int(v)}$"
    a = abs(v)
    if a >= 100:
        s = f"{v:.0f}"
    elif a >= 10:
        s = f"{v:.1f}"
    elif a >= 1:
        s = f"{v:.2f}"
    else:
        s = f"{v:#.{sig}g}"
        s = (f"{v:.4f}" if "e" in s else s).rstrip(".")
    return f"${s}$"


def sig(v):
    """signed sigma, one decimal below 10; nan (zero null variance) as undefined, None as a dash."""
    if v is None:
        return "--"
    if isinstance(v, float) and math.isnan(v):
        return r"\textit{undef.}"
    return f"${v:+.1f}$" if abs(v) < 10 else f"${v:+.0f}$"


def write_tex(ctx, stem, lines):
    ctx.path("tab", stem, "tex").write_text("% generated by paper.py; do not edit by hand\n" + "\n".join(lines) + "\n",
                                            encoding="utf-8")
    log.info("wrote tab_%s.tex", stem)


def save(ctx, fig, stem):
    fig.savefig(ctx.path("fig", stem, "pdf"))
    fig.savefig(ctx.path("fig", stem, "png"))
    plt.close(fig)
    log.info("wrote fig_%s (pdf, png)", stem)


def table_main(ctx, p):
    conds = [c for c in ("glove_sphere", "word2vec_sphere") if c in p]
    if not conds:
        return
    lines = [r"\begin{tabular}{l" + "rrrr" * len(conds) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{\textbf{{{CONDITIONS[c]}}}}}" for c in conds) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(conds))),
             r"\textbf{Statistic} & " + " & ".join(
                 r"\textbf{Observed} & \textbf{Null mean} & \textbf{Excess} & $\boldsymbol{\sigma}$" for _ in conds) + r" \\",
             r"\midrule"]
    for s in MAIN_STATS:
        cells = [LABELS[s]]
        for c in conds:
            r = p[c].get(s)
            cells += ["--"] * 4 if r is None else [num(r["observed"]), num(r["cov_mean"]), num(r["cov_excess"]),
                                                    sig(r["cov_sigma"])]
        lines.append(" & ".join(cells) + r" \\")
    write_tex(ctx, "phase1_main", lines + [r"\bottomrule", r"\end{tabular}"])


def table_appendix(ctx, p):
    conds = [c for c in ("glove_sphere", "word2vec_sphere", "glove_raw") if c in p]
    if not conds:
        return
    lines = [r"\begin{tabular}{l" + "rrrr" * len(conds) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{\textbf{{{CONDITIONS[c]}}}}}" for c in conds) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(conds))),
             r"\textbf{Statistic} & " + " & ".join(
                 r"\textbf{Obs.} & $\boldsymbol{\sigma_{\mathrm{iso}}}$ & $\boldsymbol{\sigma_{\mathrm{cov}}}$ & $\boldsymbol{\sigma_{\mathrm{perm}}}$"
                 for _ in conds) + r" \\",
             r"\midrule"]
    for s in SUITE + AUX:
        if s == AUX[0]:
            lines.append(r"\midrule")
        cells = [LABELS[s]]
        for c in conds:
            r = p[c].get(s)
            cells += ["--"] * 4 if r is None else [num(r["observed"]), sig(r.get("iso_sigma", float("nan"))),
                                                    sig(r["cov_sigma"]), sig(r.get("perm_sigma", float("nan")))]
        lines.append(" & ".join(cells) + r" \\")
    write_tex(ctx, "appendix_full", lines + [r"\bottomrule", r"\end{tabular}"])


def _removal_key(name):
    m = re.search(r"mcs(\d+)(?:_rm([\d-]+))?", name)
    return (int(m.group(1)) if m else 0, 1 if (m and m.group(2)) else 0)


def table_diffuse(ctx, t):
    if not t["diffuse"]:
        return
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"\textbf{Condition} & $\boldsymbol{\bar\kappa}$ & \textbf{Null mean} & \textbf{Excess} & \textbf{Ratio} & $\boldsymbol{\sigma}$ \\",
             r"\midrule"]
    for emb, label in EMB.items():
        rows = [(f"{label}, full subset", t["point"][f"{emb}_sphere"])] if f"{emb}_sphere" in t["point"] else []
        for name in sorted((c for c in t["diffuse"] if c.startswith(emb)), key=_removal_key):
            mcs, rm = re.search(r"mcs(\d+)(?:_rm([\d-]+))?", name).groups()
            info = t["removal"].get(name, {})
            if info.get("n_removed") == 0:
                what = "no clusters (replicate draw)"
            elif rm:
                what = f"clusters {rm.replace('-', ', ')} removed"
            elif info:
                what = f"{info['n_clusters']} clusters removed ({info['n_removed']} points)"
            else:
                what = "all clusters removed"
            rows.append((f"{label}, $\\mathrm{{mcs}}={mcs}$, {what}", t["diffuse"][name]))
        for text, tab in rows:
            k = tab["kappa_mean"]
            lines.append(f"{text} & {num(k['observed'])} & {num(k['cov_mean'])} & {num(k['cov_excess'])} & "
                         f"{num(k['cov_ratio'])} & {sig(k['cov_sigma'])} \\\\")
        lines.append(r"\midrule")
    write_tex(ctx, "diffuse", lines[:-1] + [r"\bottomrule", r"\end{tabular}"])


def table_centroid(ctx, t):
    def key(name):
        return (0 if name.startswith("glove") else 1, int(re.search(r"k(\d+)", name).group(1)))

    names = sorted((n for n in t["centroid"] if "kmeans" in n), key=key)
    if not names:
        return
    lines = [r"\begin{tabular}{lrlrrrrrrr}", r"\toprule",
             r"\textbf{Clustering} & $\boldsymbol{n_{\mathrm{cent}}}$ & \textbf{Null} & $\boldsymbol{\delta_{\mathrm{rel}}}$ & $\boldsymbol{\sigma_{\delta}}$ & $\boldsymbol{\bar\kappa}$ & $\boldsymbol{\bar\kappa}$ \textbf{null} & $\boldsymbol{\sigma_{\bar\kappa}}$ & $\boldsymbol{\sigma_{\hat d}}$ & $\boldsymbol{\sigma_{\mathrm{PR}}}$ \\",
             r"\midrule"]
    for name in names:
        meta, tab = t["centroid"][name]
        d, kp, dm, pr = (tab.get(s, {}) for s in ("delta_relative", "kappa_mean", "dim_mle", "dim_participation"))
        lines.append(f"{'GloVe' if name.startswith('glove') else 'Word2Vec'} $k$-means $k={key(name)[1]}$ & "
                     f"{meta.get('n', '--')} & {meta.get('kind', '--')} & {num(d.get('observed'))} & "
                     f"{sig(d.get('cov_sigma'))} & {num(kp.get('observed'))} & {num(kp.get('cov_mean'))} & "
                     f"{sig(kp.get('cov_sigma'))} & {sig(dm.get('cov_sigma'))} & {sig(pr.get('cov_sigma'))} \\\\")
    write_tex(ctx, "centroid", lines + [r"\bottomrule", r"\end{tabular}"])


def _median(vals):
    vals = sorted(v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v)))
    if not vals:
        return None
    m = len(vals) // 2
    return vals[m] if len(vals) % 2 else 0.5 * (vals[m - 1] + vals[m])


def table_within(ctx, t):
    """medians over clusters of observed values and random-subset controls; per-cluster sigmas stay in
      the figure, since the shrunk per-cluster nulls fail the participation-ratio diagnostic."""
    w = t["within"]
    if not w:
        return
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{$k$-means $k=100$}} & \multicolumn{2}{c}{\textbf{HDBSCAN cores}} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r"\textbf{Statistic} & \textbf{Cluster} & \textbf{Control} & \textbf{Cluster} & \textbf{Control} \\",
             r"\midrule"]
    for emb, km, hd in (("glove", "glove_kmeans_k100", "glove_hdbscan_mcs50"),
                        ("word2vec", "word2vec_kmeans_k100", "word2vec_hdbscan_mcs100")):
        if km not in w and hd not in w:
            continue
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{EMB[emb]}}}}} \\")
        for s, label in (("kappa_mean", r"$\bar\kappa$"), ("dim_mle", r"$\hat d_{\mathrm{MLE}}$"),
                         ("delta_relative", r"$\delta/\mathrm{diam}$"), ("dim_pca95", r"$\mathrm{dim}_{\mathrm{PCA95}}$")):
            cells = [label]
            for name in (km, hd):
                cells += [num(_median([r.get(s) for r in w.get(name, [])])),
                          num(_median([r.get(f"{s}_control_mean") for r in w.get(name, [])]))]
            lines.append(" & ".join(cells) + r" \\")
    write_tex(ctx, "within", lines + [r"\bottomrule", r"\end{tabular}"])


def table_sweep(ctx, t):
    sw = t["sweep"]
    embs = [e for e in EMB if e in sw]
    if not embs:
        return
    settings = sorted({r["setting"] for e in embs for r in sw[e]}, key=lambda x: (x != "tied", x))
    ns, ne = len(settings), len(embs)
    lines = [r"\begin{tabular}{l" + "r" * (2 * ne * ns) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{2 * ns}}}{{c}}{{\textbf{{{EMB[e]}}}}}" for e in embs) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * ns * i}-{1 + 2 * ns * (i + 1)}}}" for i in range(ne)),
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{min\_samples {st}}}}}" for e in embs for st in settings) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(ne * ns)),
             r"$\boldsymbol{\mathrm{mcs}}$ & " + " & ".join(r"\textbf{Clusters} & \textbf{Noise}" for _ in range(ne * ns)) + r" \\",
             r"\midrule"]
    for m in sorted({r["mcs"] for e in embs for r in sw[e]}):
        cells = [f"${m}$"]
        for e in embs:
            for st in settings:
                hit = [r for r in sw[e] if r["mcs"] == m and r["setting"] == st]
                cells += [f"${hit[0]['n_clusters']}$", f"${hit[0]['noise_fraction']:.2f}$"] if hit else ["--", "--"]
        lines.append(" & ".join(cells) + r" \\")
    write_tex(ctx, "sweep", lines + [r"\bottomrule", r"\end{tabular}"])


def _mean_std(vals):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    if not len(v):
        return float("nan"), float("nan")
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def contrast(ctx, t):
    """excess of each original model over the covariance null beside that of its shuffled twins.

    share is the shuffled excess over the original excess; sigma_shuffle is
      (original - shuffled mean) / shuffled std, coarse at three seeds.
    """
    for algo in sorted({m["algo"] for m in map(ORIGINAL.match, t["point"]) if m}):
        for geom in ("sphere", "raw"):
            orig = [t["point"][f"{algo}_original_{geom}"]] if f"{algo}_original_{geom}" in t["point"] else []
            twins = sorted((int(m["seed"]), n) for n in t["point"]
                           if (m := SHUFFLED.match(n)) and m["algo"] == algo and m["geom"] == geom)
            shuf = [t["point"][n] for _, n in twins]
            if not orig or not shuf:
                continue
            rows = []
            for s in CONTRAST_STATS:
                o, o_null = (_mean_std([x[s][c] for x in orig if s in x])[0] for c in ("observed", "cov_mean"))
                sh, sh_std = _mean_std([x[s]["observed"] for x in shuf if s in x])
                sh_null = _mean_std([x[s]["cov_mean"] for x in shuf if s in x])[0]
                o_exc, s_exc = o - o_null, sh - sh_null
                rows.append({"stat": s, "original": o, "original_null": o_null, "original_excess": o_exc,
                             "shuffled": sh, "shuffled_std": sh_std, "shuffled_null": sh_null, "shuffled_excess": s_exc,
                             "shuffled_share_of_excess": s_exc / o_exc if np.isfinite(o_exc) and o_exc != 0 else float("nan"),
                             "sigma_shuffle": (o - sh) / sh_std if np.isfinite(sh_std) and sh_std > 0 else float("nan"),
                             "n_original": len(orig), "n_shuffled": len(shuf)})
            write_csv(ctx.path("tab", f"shuffled_contrast_{algo}_{geom}", "csv"), rows)
            lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
                     r"\textbf{Statistic} & \textbf{Original} & \textbf{Excess} & \textbf{Shuffled} & \textbf{Std} & \textbf{Excess} & \textbf{Share} & $\boldsymbol{\sigma_{\mathrm{shuffle}}}$ \\",
                     r"\midrule"]
            for r in rows:
                share = "--" if not np.isfinite(r["shuffled_share_of_excess"]) else f"${r['shuffled_share_of_excess']:.2f}$"
                lines.append(f"{LABELS[r['stat']]} & {num(r['original'])} & {num(r['original_excess'])} & "
                             f"{num(r['shuffled'])} & {num(r['shuffled_std'])} & {num(r['shuffled_excess'])} & {share} & "
                             f"{sig(r['sigma_shuffle'] if np.isfinite(r['sigma_shuffle']) else None)} \\\\")
            write_tex(ctx, f"shuffled_contrast_{algo}_{geom}", lines + [r"\bottomrule", r"\end{tabular}"])
            log.info("%s %s: %d original, %d shuffled; kappa share %.2f", algo, geom, len(orig), len(shuf),
                     rows[CONTRAST_STATS.index("kappa_mean")]["shuffled_share_of_excess"])
            if geom == "sphere":
                figure_contrast(ctx, algo, orig, shuf)


def figure_contrast(ctx, algo, orig, shuf):
    fig, axes = plt.subplots(1, len(CONTRAST_FIG), figsize=(2.1 * len(CONTRAST_FIG) + 0.5, 2.9))
    for ax, (s, label) in zip(axes, CONTRAST_FIG):
        o, o_null = (_mean_std([x[s][c] for x in orig if s in x])[0] for c in ("observed", "cov_mean"))
        sh, sh_std = _mean_std([x[s]["observed"] for x in shuf if s in x])
        sh_null = _mean_std([x[s]["cov_mean"] for x in shuf if s in x])[0]
        x, w = np.arange(2), 0.36
        ax.bar(x - w / 2, [o, sh], w, color=[DARK, MID], edgecolor=DARK, yerr=[0, sh_std if np.isfinite(sh_std) else 0],
               ecolor=DARK, capsize=2, error_kw=dict(lw=0.7))
        ax.bar(x + w / 2, [o_null, sh_null], w, color="white", edgecolor=DARK, hatch="////")
        ax.set_xticks(x)
        ax.set_xticklabels(["original", "shuffled"], fontsize=7.5)
        ax.set_title(label, fontsize=9)
        ax.grid(True, axis="y")
    fig.legend(handles=[Patch(facecolor=DARK, edgecolor=DARK, label="observed, original corpus"),
                        Patch(facecolor=MID, edgecolor=DARK, label="observed, shuffled corpus (mean over seeds)"),
                        Patch(facecolor="white", edgecolor=DARK, hatch="////", label="covariance null of each")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(ctx, fig, f"shuffled_contrast_{algo}")


def figure_gap_summary(ctx, p):
    conds = [c for c in CONDITIONS if c in p]
    if not conds:
        return
    fig, axes = plt.subplots(1, len(conds), figsize=(3.0 * len(conds) + 0.8, 4.4), sharey=True)
    y = np.arange(len(SUMMARY_STATS))[::-1]
    for ax, cond in zip(np.atleast_1d(axes), conds):
        for yi, v in zip(y, [p[cond].get(s, {}).get("cov_sigma", np.nan) for s in SUMMARY_STATS]):
            if not np.isfinite(v):
                ax.text(0, yi, "undefined", va="center", ha="center", fontsize=7, color=MID)
                continue
            if v >= 0:
                ax.barh(yi, v, color=DARK, edgecolor=DARK, height=0.62)
            else:
                ax.barh(yi, v, color="white", edgecolor=DARK, hatch="////", height=0.62)
            ax.text(v * 1.15 if abs(v) > 1 else (1.6 if v >= 0 else -1.6), yi, f"{v:+.0f}" if abs(v) >= 10 else f"{v:+.1f}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
        ax.set_xscale("symlog", linthresh=1.0, linscale=0.6)
        ax.set_xlim(-800, 800)
        ax.axvline(0, color=DARK, lw=0.8)
        for thr in (-3, 3):
            ax.axvline(thr, color=MID, lw=0.6, ls=":")
        ax.set_yticks(y)
        ax.set_yticklabels([SUMMARY_LABELS[s] for s in SUMMARY_STATS])
        ax.set_title(CONDITIONS[cond])
        ax.set_xlabel(r"$\sigma$ against the covariance null")
        ax.grid(True, axis="x")
    fig.tight_layout()
    save(ctx, fig, "gap_summary")


def figure_stat_vs_n(ctx, t):
    p, w = t["point"], t["within"]
    embs = [e for e in EMB if f"{e}_sphere" in p or any(k.startswith(e) for k in w)]
    if not embs:
        return
    stats = [("kappa_mean", r"$\bar\kappa$ (Ollivier)"), ("dim_mle", r"$\hat d_{\mathrm{MLE}}$")]
    fig, axes = plt.subplots(len(stats), len(embs), figsize=(3.6 * len(embs) + 0.6, 2.25 * len(stats) + 0.9),
                             sharex=True, squeeze=False)
    legend = []
    for j, emb in enumerate(embs):
        km = [r for name, rows in w.items() if name.startswith(f"{emb}_kmeans") for r in rows]
        hd = [r for name, rows in w.items() if name.startswith(f"{emb}_hdbscan") for r in rows]
        for i, (stat, label) in enumerate(stats):
            ax, handles = axes[i, j], []
            if km:
                n = [r["cluster_size_used"] for r in km]
                handles.append(ax.scatter(n, [r[stat] for r in km], s=14, facecolors="none", edgecolors=DARK, lw=0.7,
                                          marker="o", label="within cluster, k-means"))
                if any(np.isfinite(r.get(f"{stat}_control_mean", np.nan)) for r in km):
                    handles.append(ax.scatter(n, [r.get(f"{stat}_control_mean", np.nan) for r in km], s=16, color=MID,
                                              marker="x", lw=0.7, label="random subset, same n"))
                if any(np.isfinite(r.get(f"{stat}_null_mean", np.nan)) for r in km):
                    handles.append(ax.scatter(n, [r.get(f"{stat}_null_mean", np.nan) for r in km], s=8, color=DARK,
                                              marker=".", label="per-cluster covariance null"))
            if hd:
                n = [r["cluster_size_used"] for r in hd]
                handles.append(ax.scatter(n, [r[stat] for r in hd], s=22, facecolors="none", edgecolors=DARK, lw=0.9,
                                          marker="^", label="HDBSCAN core"))
                if any(np.isfinite(r.get(f"{stat}_control_mean", np.nan)) for r in hd):
                    ax.scatter(n, [r.get(f"{stat}_control_mean", np.nan) for r in hd], s=16, color=MID, marker="x", lw=0.7)
                if any(np.isfinite(r.get(f"{stat}_null_mean", np.nan)) for r in hd):
                    ax.scatter(n, [r.get(f"{stat}_null_mean", np.nan) for r in hd], s=8, color=DARK, marker=".")
            full = p.get(f"{emb}_sphere")
            if full and stat in full:
                n_full = t["n"].get(f"{emb}_sphere", 2000)
                handles.append(ax.scatter([n_full], [full[stat]["observed"]], s=60, color=DARK, marker="D",
                                          label="full subset"))
                handles.append(ax.scatter([n_full], [full[stat]["cov_mean"]], s=60, color=DARK, marker="+", lw=1.2,
                                          label="covariance null of the full subset"))
            removed = sorted(((k, v) for k, v in t["diffuse"].items() if k.startswith(emb)), key=lambda kv: _removal_key(kv[0]))
            for ci, (cname, tab) in enumerate(removed):
                if stat not in tab:
                    continue
                # the removal conditions share n; spread them for legibility
                x_pos = t["n"].get(cname, 2000) * (1.12 ** (ci + 1))
                h = ax.scatter([x_pos], [tab[stat]["observed"]], s=36, facecolors="white", edgecolors=DARK, lw=0.9,
                               marker="s", label="cluster-removed draw" if ci == 0 else None)
                if ci == 0:
                    handles.append(h)
                ax.scatter([x_pos], [tab[stat]["cov_mean"]], s=36, color=DARK, marker="+", lw=1.0)
            ax.set_xscale("log")
            ax.grid(True, which="both")
            if i == len(stats) - 1:
                ax.set_xlabel("points in the subset, n")
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(EMB[emb])
            if i == 0 and j == 0 and handles:
                legend = handles
    if legend:
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(ctx, fig, "stat_vs_n")


def figure_mcs_sweep(ctx, t):
    if not t["sweep"]:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    styles = {"glove": dict(ls="-", marker="o"), "word2vec": dict(ls="--", marker="s")}
    for emb, rows in sorted(t["sweep"].items()):
        st = styles.get(emb, dict(ls="-.", marker="^"))
        for setting in sorted({r["setting"] for r in rows}, key=lambda s: (s != "tied", s)):
            sub = sorted([r for r in rows if r["setting"] == setting], key=lambda r: r["mcs"])
            tied = setting == "tied"
            kw = dict(color=DARK if tied else MID, lw=1.0, ls=st["ls"], marker=st["marker"], ms=4,
                      markerfacecolor=DARK if tied else "white", markeredgecolor=DARK if tied else MID,
                      label=f"{EMB.get(emb, emb)}, min_samples {'tied' if tied else setting}")
            axes[0].plot([r["mcs"] for r in sub], [r["n_clusters"] for r in sub], **kw)
            axes[1].plot([r["mcs"] for r in sub], [r["noise_fraction"] for r in sub], **kw)
    for ax, ylabel in zip(axes, ("number of clusters", "noise fraction")):
        ax.set_xscale("log")
        ax.set_xlabel("HDBSCAN min_cluster_size")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both")
        for m in (50, 100):
            ax.axvline(m, color=MID, lw=0.6, ls=":")
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(ctx, fig, "mcs_sweep")


def figure_diffuse_preservation(ctx, t):
    embs = [e for e in EMB if f"{e}_sphere" in t["point"]]
    if not embs or not t["diffuse"]:
        return
    fig, axes = plt.subplots(1, len(embs), figsize=(4.6 * len(embs) + 0.5, 3.9), squeeze=False)
    for ax, emb in zip(axes[0], embs):
        conds = [("full subset", t["point"][f"{emb}_sphere"])]
        for name in sorted((k for k in t["diffuse"] if k.startswith(emb)), key=_removal_key):
            mcs, rm = re.match(r"mcs(\d+)(?:_rm([\d-]+))?", name[len(emb) + 1:].replace("diffuse_", "")).groups()
            info = t["removal"].get(name)
            removed = None if info is None else info.get("n_removed")
            if removed == 0:
                lab = f"mcs={mcs}\nno clusters\n(replicate draw)"
            elif rm:
                lab = f"mcs={mcs}\nclusters {rm.replace('-', ', ')}\nremoved"
            elif removed is not None:
                lab = f"mcs={mcs}\n{info['n_clusters']} clusters removed\n({removed} points)"
            else:
                lab = f"mcs={mcs}\nall clusters\nremoved"
            conds.append((lab, t["diffuse"][name]))
        x, w = np.arange(len(conds)), 0.36
        for xi, (lab, tab) in zip(x, conds):
            k = tab["kappa_mean"]
            ax.bar(xi - w / 2, k["observed"], w, color=DARK, edgecolor=DARK)
            ax.bar(xi + w / 2, k["cov_mean"], w, color="white", edgecolor=DARK, hatch="////",
                   yerr=k.get("cov_std", np.nan), ecolor=DARK, capsize=2, error_kw=dict(lw=0.7))
            s = k.get("cov_sigma", np.nan)
            s_txt = (r"$\sigma\!\gg\!100$" if np.isfinite(s) and s > 150
                     else (rf"$\sigma\!=\!{s:+.0f}$" if np.isfinite(s) else r"$\sigma$ undefined"))
            ax.text(xi, k["observed"] + 0.006, f"excess {k['cov_excess']:.3f}\nratio {k['cov_ratio']:.2f}\n{s_txt}",
                    ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for lab, _ in conds], fontsize=6.8)
        ax.set_ylabel(r"$\bar\kappa$ (Ollivier)")
        ax.set_ylim(0, max(tab["kappa_mean"]["observed"] for _, tab in conds) * 1.45)
        ax.set_title(EMB[emb])
        ax.grid(True, axis="y")
    axes[0, 0].legend(handles=[Patch(facecolor=DARK, edgecolor=DARK, label=r"observed $\bar\kappa$"),
                               Patch(facecolor="white", edgecolor=DARK, hatch="////", label=r"covariance null, $\pm 1$ std")],
                      frameon=False, loc="upper left")
    fig.tight_layout()
    save(ctx, fig, "diffuse_preservation")


def main(ctx, args):
    t = load(args.runs)
    log.info("point conditions %s; within %s; centroid %s; sweeps %s; removal %s", sorted(t["point"]), sorted(t["within"]),
             sorted(t["centroid"]), sorted(t["sweep"]), sorted(t["diffuse"]))
    if not any(t[k] for k in ("point", "within", "centroid", "sweep")):
        raise SystemExit(f"no tables in the {len(args.runs)} run folders read; pass run folders or run families")
    table_main(ctx, t["point"])
    table_appendix(ctx, t["point"])
    table_diffuse(ctx, t)
    table_centroid(ctx, t)
    table_within(ctx, t)
    table_sweep(ctx, t)
    contrast(ctx, t)
    figure_gap_summary(ctx, t["point"])
    figure_stat_vs_n(ctx, t)
    figure_mcs_sweep(ctx, t)
    figure_diffuse_preservation(ctx, t)


def run_folders(paths):
    """run folders of the paths, a family folder giving its run folders in stamp order."""
    out = []
    for p in map(Path, paths):
        if not p.is_dir():
            raise SystemExit(f"not a folder: {p}")
        runs = sorted((d for d in p.iterdir() if d.is_dir() and STAMPED.match(d.name)), key=lambda d: d.name)
        out += runs if runs and not any(p.glob("tab_*")) else [p]
    return out


def prepare(args):
    if not args.runs:
        out = (args.root or find_root(Path(__file__))) / "outputs"
        args.runs = [out / fam for fam in ("point", "clusters") if (out / fam).is_dir()]
    args.runs = run_folders(args.runs)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="*",
                    help="run folders or run families; default: outputs/point and outputs/clusters")
    add_run_arguments(ap)
    return ap


if __name__ == "__main__":
    run(main, build_parser(), __file__, prepare)
