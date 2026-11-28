"""
aft/metrics.py -- evaluation metrics and statistics.

Classification : accuracy, per-class F1 / sensitivity / precision, macro-F1 over the
                 classes that are reliably present (default N,S,V,F -- the DS2 test set
                 has only 7 Q beats, so Q is reported but not averaged).
Calibration    : ECE (15 equal-width bins), MCE, Brier score, NLL, and the AUROC of
                 (1 - max prob) for detecting misclassified beats.
Statistics     : paired Wilcoxon signed-rank with Holm correction, paired effect size
                 d_z, bootstrap 95% CI, Friedman test across methods.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

AAMI = ["N", "S", "V", "F", "Q"]


def classification(y, p, macro_classes=(0, 1, 2, 3)):
    labels = list(range(5))
    f1 = f1_score(y, p, average=None, labels=labels, zero_division=0)
    se = recall_score(y, p, average=None, labels=labels, zero_division=0)
    pp = precision_score(y, p, average=None, labels=labels, zero_division=0)
    return {
        "acc": float((y == p).mean() * 100),
        "macro_f1": float(np.mean([f1[c] for c in macro_classes])),
        "f1": {AAMI[c]: float(f1[c]) for c in labels},
        "sens": {AAMI[c]: float(se[c]) for c in labels},
        "ppv": {AAMI[c]: float(pp[c]) for c in labels},
        "n_test": {AAMI[c]: int((y == c).sum()) for c in labels},
    }


def calibration(y, prob, n_bins=15):
    prob = np.clip(prob, 1e-12, 1.0)
    conf, pred = prob.max(1), prob.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, mce, bins = 0.0, 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            bins.append((float(lo), float(hi), 0, None, None)); continue
        gap = abs(correct[m].mean() - conf[m].mean())
        ece += m.mean() * gap
        mce = max(mce, gap)
        bins.append((float(lo), float(hi), int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
    onehot = np.eye(prob.shape[1])[y]
    brier = float(((prob - onehot) ** 2).sum(1).mean())
    nll = float(-np.log(prob[np.arange(len(y)), y]).mean())
    try:
        auroc = float(roc_auc_score(1 - correct, 1 - conf)) if 0 < correct.mean() < 1 else float("nan")
    except ValueError:
        auroc = float("nan")
    return {"ece": float(ece), "mce": float(mce), "brier": brier, "nll": nll,
            "misclf_auroc": auroc, "reliability_bins": bins}


def evaluate_probs(y, prob, macro_classes=(0, 1, 2, 3)):
    out = classification(y, prob.argmax(1), macro_classes)
    out.update(calibration(y, prob))
    return out


# ------------------------------------------------------------------ statistics
def paired_test(a, b):
    """Paired comparison across seeds: Wilcoxon signed-rank p (two-sided), d_z =
    mean(diff)/sd(diff), and bootstrap 95% CI of the mean difference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return dict(p=1.0, dz=0.0, diff=0.0, ci=(0.0, 0.0))
    p = float(stats.wilcoxon(a, b).pvalue)
    dz = float(d.mean() / (d.std(ddof=1) + 1e-12))
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return dict(p=p, dz=dz, diff=float(d.mean()),
                ci=(float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def friedman(table):
    """table: dict method -> list of scores over the same seeds."""
    names = list(table)
    st = stats.friedmanchisquare(*[table[n] for n in names])
    ranks = np.mean([stats.rankdata(-np.array(r)) for r in zip(*[table[n] for n in names])], 0)
    return dict(stat=float(st.statistic), p=float(st.pvalue),
                mean_rank={n: float(r) for n, r in zip(names, ranks)})
