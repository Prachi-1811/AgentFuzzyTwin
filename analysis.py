"""
aft/analysis.py -- tables and statistics for the paper from saved run JSONs.

Primary statistical test (pre-declared): for each test patient, a per-patient score
averaged over the 5 seeds; methods compared with a paired two-sided Wilcoxon test
over the test patients, Holm-corrected across comparisons. Per-patient score =
balanced sensitivity = mean recall over the classes that patient has with >= 5
beats (patients differ in which arrhythmias they have, so a per-patient macro-F1
over all classes is undefined for most of them). Seed-level mean +- std is
reported for every metric.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import metrics as MET

AAMI = ["N", "S", "V", "F", "Q"]


def load_runs(out, tag_filter=None):
    runs = []
    for f in sorted(os.listdir(out)):
        if f.endswith(".json"):
            r = json.load(open(os.path.join(out, f)))
            if r["status"] == "ok" and (tag_filter is None or tag_filter(r["tag"])):
                runs.append(r)
    return runs


def method_of(tag):
    return tag.split("|")[0]


def seed_table(runs):
    rows = []
    for r in runs:
        res = r["result"]
        rows.append(dict(method=method_of(r["tag"]), seed=r["seed"], acc=res["acc"],
                         macro_f1=res["macro_f1"], **{f"F1_{c}": res["f1"][c] for c in "NSVF"},
                         **{f"Se_{c}": res["sens"][c] for c in "SV"},
                         **{f"PPV_{c}": res["ppv"][c] for c in "SV"},
                         ece=res["ece"], brier=res["brier"], nll=res["nll"],
                         misclf_auroc=res["misclf_auroc"], minutes=r["wall_s"] / 60))
    df = pd.DataFrame(rows)
    agg = df.groupby("method").agg(["mean", "std"]).drop(columns=["seed"], level=0)
    n = df.groupby("method").seed.count().rename("n_seeds")
    return df, agg, n


def per_patient_scores(runs, min_beats=5):
    """method -> {record: balanced sensitivity averaged over seeds}"""
    acc = {}
    for r in runs:
        m = method_of(r["tag"])
        for rec, cm in r["result"]["per_record_confusion"].items():
            cm = np.array(cm)
            present = [c for c in range(4) if cm[c].sum() >= min_beats]
            if not present:
                continue
            bs = np.mean([cm[c, c] / cm[c].sum() for c in present])
            acc.setdefault(m, {}).setdefault(rec, []).append(bs)
    return {m: {rec: float(np.mean(v)) for rec, v in d.items()} for m, d in acc.items()}


def compare_to(runs, reference):
    """Paired Wilcoxon over test patients: reference vs every other method (Holm)."""
    pp = per_patient_scores(runs)
    ref = pp[reference]
    rows = []
    for m, d in pp.items():
        if m == reference:
            continue
        recs = sorted(set(ref) & set(d))
        a = [ref[x] for x in recs]; b = [d[x] for x in recs]
        t = MET.paired_test(a, b)
        rows.append(dict(method=m, n_patients=len(recs), ref_mean=np.mean(a), other_mean=np.mean(b),
                         diff=t["diff"], ci_low=t["ci"][0], ci_high=t["ci"][1], dz=t["dz"], p=t["p"]))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = MET.holm(df.p.tolist())
    return df.sort_values("p") if len(df) else df


# ---------------------------------------------------------------- grouped tables
def collect(R, entries, seeds):
    """entries: {name: (spec, cfg)} -> {name: [run records found for these seeds]}.
    Runs are located by run_id, so identical configurations run in another notebook
    (e.g. AFT-core in the main experiment) are reused, never recomputed."""
    out = {}
    for name, (spec, cfg) in entries.items():
        recs = []
        for s in seeds:
            p = os.path.join(R.out, R.run_id(spec, cfg, s) + ".json")
            if os.path.exists(p):
                r = json.load(open(p))
                if r["status"] == "ok":
                    recs.append(r)
        out[name] = recs
    return out


def block_table(found, reference=None, cols=("acc", "macro_f1", "F1_N", "F1_S", "F1_V", "F1_F", "ece", "misclf_auroc")):
    """Mean ± std per entry and (optionally) patient-level Wilcoxon vs `reference`."""
    rows = []
    for name, recs in found.items():
        if not recs:
            rows.append(dict(method=name, n_seeds=0)); continue
        vals = {}
        for r in recs:
            res = r["result"]
            d = dict(acc=res["acc"], macro_f1=res["macro_f1"], ece=res["ece"],
                     misclf_auroc=res["misclf_auroc"], **{f"F1_{c}": res["f1"][c] for c in "NSVF"})
            for k in cols:
                vals.setdefault(k, []).append(d[k])
        row = dict(method=name, n_seeds=len(recs))
        for k in cols:
            v = np.array(vals[k]); row[k] = f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"
        rows.append(row)
    table = pd.DataFrame(rows).set_index("method")
    stats = None
    if reference and found.get(reference):
        relabel = []
        for name, recs in found.items():
            for r in recs:
                rr = dict(r); rr["tag"] = name + "|x"; relabel.append(rr)
        stats = compare_to(relabel, reference)
    return table, stats
