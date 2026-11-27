"""
aft/final.py -- final tables and figures for the revised paper (no training).

  * main table with and without record 202               -> from stored per-record confusions
  * reliability diagrams                                  -> from stored calibration bins
  * convergence curves                                    -> from stored validation history
  * aggregation-weight dynamics ||alpha^t - alpha^{t-1}|| (check of Lemma 1)
  * learned fuzzy twin rules as IF-THEN text             -> from a saved AFT-core model
  * model size, FLOPs, communication and wall-clock cost
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .analysis import load_runs, method_of

AAMI = ["N", "S", "V", "F", "Q"]


def metrics_from_confusion(cm):
    cm = np.asarray(cm, float)
    tp = np.diag(cm); f1 = []
    for c in range(4):
        p = tp[c] / max(cm[:, c].sum(), 1e-12); r = tp[c] / max(cm[c].sum(), 1e-12)
        f1.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return dict(acc=100 * tp.sum() / cm.sum(), macro_f1=float(np.mean(f1)),
                **{f"F1_{AAMI[c]}": f1[c] for c in range(4)})


def table_excluding(runs, exclude=(202,)):
    rows = []
    for r in runs:
        cms = [np.array(v) for k, v in r["result"]["per_record_confusion"].items() if int(k) not in exclude]
        rows.append(dict(method=method_of(r["tag"]), seed=r["seed"], **metrics_from_confusion(sum(cms))))
    df = pd.DataFrame(rows)
    return df.groupby("method").agg(["mean", "std"]).drop(columns="seed", level=0)


def reliability_figure(runs, methods, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], "--", color="#888", lw=1, label="perfect calibration")
    for m in methods:
        rs = [r for r in runs if method_of(r["tag"]) == m]
        if not rs:
            continue
        nb = len(rs[0]["result"]["reliability_bins"])
        conf = np.zeros(nb); acc = np.zeros(nb); cnt = np.zeros(nb)
        for r in rs:
            for i, (lo, hi, n, c, a) in enumerate(r["result"]["reliability_bins"]):
                if n:
                    conf[i] += c * n; acc[i] += a * n; cnt[i] += n
        k = cnt > 0
        ece = np.mean([r["result"]["ece"] for r in rs])
        ax.plot(conf[k] / cnt[k], acc[k] / cnt[k], "o-", ms=3, lw=1.5, label=f"{m} (ECE {ece:.3f})")
    ax.set_xlabel("mean predicted confidence"); ax.set_ylabel("observed accuracy")
    ax.set_xlim(0.3, 1); ax.set_ylim(0.3, 1); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    return path


def convergence_figure(runs, methods, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for m in methods:
        rs = [r for r in runs if method_of(r["tag"]) == m and r["history"] and r["history"]["round"]]
        if not rs:
            continue
        rounds = rs[0]["history"]["round"]
        vals = np.array([r["history"]["val_macro_f1"][:len(rounds)] for r in rs])
        mu, sd = vals.mean(0), vals.std(0)
        ax.plot(rounds, mu, lw=1.5, label=m); ax.fill_between(rounds, mu - sd, mu + sd, alpha=0.15)
    ax.set_xlabel("communication round"); ax.set_ylabel("validation macro-F1 (DS1 hold-out)")
    ax.legend(fontsize=7, frameon=False, ncol=2); fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    return path


def weight_dynamics(runs, method="AFT-core"):
    """Empirical check of the bounded-weight-drift lemma: per-round change of the
    aggregation weights, and distance to the final weights."""
    out = []
    for r in runs:
        if method_of(r["tag"]) != method:
            continue
        A = np.array(r["history"]["alpha"])
        d_step = np.sum(np.diff(A, axis=0) ** 2, 1)
        d_final = np.sum((A - A[-1]) ** 2, 1)
        out.append(dict(seed=r["seed"], max_step_sq=float(d_step.max()), mean_step_sq=float(d_step.mean()),
                        max_dist_to_final_sq=float(d_final.max()), simplex_bound=2.0))
    return pd.DataFrame(out)


def cost_table(runs, R, spec_cfg):
    """Parameters, FLOPs per beat, bytes per round, wall-clock per run (T4)."""
    import torch
    from .model import Classifier, count_params, count_flops
    rows = []
    for name, (spec, cfg) in spec_cfg.items():
        tw = spec.get("twin", False)
        m = Classifier(cfg.get("head", "softmax"), cfg.get("M", 16), True, "htsk", "gn",
                       in_ch=2 if tw else 1, twin_head=cfg.get("twin_head"), M_twin=cfg.get("M_twin", 8))
        n_par = count_params(m)
        fl = count_flops(m.backbone, (torch.randn(1, 2 if tw else 1, 180),))
        mins = [r["wall_s"] / 60 for r in runs if method_of(r["tag"]) == name]
        rows.append(dict(method=name, parameters=n_par, backbone_MFLOPs_per_beat=fl / 1e6,
                         MB_per_client_per_round=2 * n_par * 4 / 1e6,
                         GB_total_22clients_150rounds=2 * n_par * 4 * 22 * 150 / 1e9,
                         minutes_per_run_T4=float(np.mean(mins)) if mins else None))
    return pd.DataFrame(rows).set_index("method")


def reliability_curve(runs, method):
    """Pooled reliability-diagram points over seeds: (confidence, accuracy, mean ECE)."""
    rs = [r for r in runs if method_of(r["tag"]) == method]
    if not rs:
        return None
    nb = len(rs[0]["result"]["reliability_bins"])
    conf = np.zeros(nb); acc = np.zeros(nb); cnt = np.zeros(nb)
    for r in rs:
        for i, (lo, hi, n, c, a) in enumerate(r["result"]["reliability_bins"]):
            if n:
                conf[i] += c * n; acc[i] += a * n; cnt[i] += n
    k = cnt > 0
    return conf[k] / cnt[k], acc[k] / cnt[k], float(np.mean([r["result"]["ece"] for r in rs]))


def convergence_curve(runs, method):
    """(rounds, mean, std) of the validation macro-F1 over seeds."""
    rs = [r for r in runs if method_of(r["tag"]) == method and r.get("history") and r["history"]["round"]]
    if not rs:
        return None
    rounds = rs[0]["history"]["round"]
    v = np.array([r["history"]["val_macro_f1"][:len(rounds)] for r in rs])
    return np.array(rounds), v.mean(0), v.std(0)
