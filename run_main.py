"""
run_main.py -- main experiment (Table I of the paper) without Colab.

MIT-BIH inter-patient protocol (de Chazal DS1 -> DS2), 10 methods x 5 seeds = 50 runs.

Setup
  pip install -r requirements.txt
  (install a CUDA build of torch that matches your driver, see pytorch.org)

Run
  python run_main.py                     # downloads MIT-BIH to ./data/mitdb on first use
  python run_main.py --seeds 0 1 2       # a subset of seeds, e.g. one process per GPU
  python run_main.py --report            # only print the table from finished runs

Each finished run is written as one JSON file to ./results/main_ds2; runs that are
already there are skipped, so an interrupted job can simply be started again.
Without internet access, copy the beat cache _beats_v2_mitdb_90_90.npz into ./data/mitdb/.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import aft  # noqa: F401  (sets deterministic cuBLAS env before CUDA starts)

STD = dict(protocol="inter_patient")
TW = dict(protocol="inter_patient", twin=True)
BASE = dict(rounds=150, local_steps=50, eval_every=25)
METHODS = {
    "FedAvg":       (STD, dict(method="fedavg", agg="size")),
    "FedProx":      (STD, dict(method="fedprox", agg="size", prox_mu=0.01)),
    "SCAFFOLD":     (STD, dict(method="scaffold", agg="size")),
    "FedDyn":       (STD, dict(method="feddyn", agg="uniform", dyn_alpha=0.01)),
    "MOON":         (STD, dict(method="moon", agg="size")),
    "FedFNN-style": (STD, dict(method="fedavg", agg="fedfnn", head="tsk")),
    "FedAvg+Twin":  (TW, dict(method="fedavg", agg="size")),
    "FedProx+Twin": (TW, dict(method="fedprox", agg="size", prox_mu=0.01)),
    "FedDyn+Twin":  (TW, dict(method="feddyn", agg="uniform", dyn_alpha=0.01)),
    "AFT-core":     (TW, dict(method="fedavg", agg="fuzzy", rule_aware=True, twin_conf=True, twin_head="tsk")),
}


def ensure_mitdb(data_root):
    d = os.path.join(data_root, "mitdb")
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "_beats_v2_mitdb_90_90.npz")):
        print("MIT-BIH: using existing beat cache"); return
    if not any(f.endswith(".hea") for f in os.listdir(d)):
        import wfdb
        print("MIT-BIH: downloading from PhysioNet ...")
        wfdb.dl_database("mitdb", d)
    from aft.data import load_database
    bs = load_database(d, "mitdb")
    print("MIT-BIH beats:", len(bs), bs.class_counts())


def report(out):
    import pandas as pd
    pd.set_option("display.width", 250)
    from aft.analysis import load_runs, seed_table, compare_to
    if not os.path.isdir(out):
        print("no results folder yet:", out); return
    runs = load_runs(out, lambda t: t.endswith("|main"))
    print("\nfinished runs:", len(runs), "of", len(METHODS) * 5)
    if not runs:
        return
    df, agg, n = seed_table(runs)
    print(n.to_string(), "\n")
    cols = ["acc", "macro_f1", "F1_N", "F1_S", "F1_V", "F1_F", "ece", "misclf_auroc"]
    print((agg[cols].xs("mean", axis=1, level=1).round(3).astype(str) + " ± " +
           agg[cols].xs("std", axis=1, level=1).round(3).fillna(0).astype(str)).to_string())
    if n.get("AFT-core", 0) >= 2:
        print("\nPatient-level paired Wilcoxon (balanced sensitivity, 22 DS2 patients), AFT-core vs others:")
        print(compare_to(runs, "AFT-core").round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "main_ds2"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(a.out); return
    import torch
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (will be very slow)")
    ensure_mitdb(a.data)
    from aft.runner import Runner
    R = Runner(a.data, a.out, save_models=True)
    for seed in a.seeds:
        for name, (spec, cfg) in METHODS.items():
            R.run(spec, dict(BASE, **cfg), seed=seed, tag=f"{name}|main")
    report(a.out)


if __name__ == "__main__":
    main()
