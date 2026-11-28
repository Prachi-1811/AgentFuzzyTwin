"""
Random beat split vs. inter-patient split on MIT-BIH.

The backbone of the first version of the paper (legacy/aft_all.py, no fuzzy layer, waveform
input only) is trained centrally with Adam for a few epochs and tested on
  (a) the 70/15/15 random beat split of that version, where beats of the same patient end up
      in both training and test data, and
  (b) the inter-patient split of de Chazal et al. (DS1 -> DS2), where they cannot.

With the default 3 epochs on CPU this gives 98.93% vs 85.47% accuracy (about 2 min), the
numbers quoted in the experimental setup of the paper.

    python scripts/split_leakage.py                 # MIT-BIH in ./data/mitdb (downloaded if missing)
    python scripts/split_leakage.py --epochs 3 --data /path/to/mitdb
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aft.data import concat, inter_patient, intra_patient_random, load_database  # noqa: E402


def legacy_model():
    """make_model() of the first version, taken from legacy/aft_all.py (data and model part only)."""
    src = open(os.path.join(ROOT, "legacy", "aft_all.py")).read()
    ns = {}
    exec(src.split("# ===== metrics.py =====")[0], ns)
    return ns["make_model"](fuzzy=False)


def train_eval(train, test, epochs, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = legacy_model()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    X, y = torch.tensor(train.X), torch.tensor(train.y)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 128):
            j = perm[i:i + 128]
            opt.zero_grad()
            F.cross_entropy(m(X[j]), y[j]).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        p = np.concatenate([m(torch.tensor(test.X[i:i + 2048])).argmax(1).numpy()
                            for i in range(0, len(test), 2048)])
    per = f1_score(test.y, p, average=None, labels=range(5), zero_division=0)
    return 100 * accuracy_score(test.y, p), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "mitdb"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if not os.path.isdir(a.data) or not any(f.endswith(".hea") or f.endswith(".npz") for f in os.listdir(a.data)):
        import wfdb
        print("downloading MIT-BIH to", a.data)
        wfdb.dl_database("mitdb", a.data)
    bs = load_database(a.data, "mitdb")

    for name, fd in [("random beat split 70/15/15", intra_patient_random(bs, seed=0)),
                     ("inter-patient DS1 -> DS2", inter_patient(bs))]:
        t0 = time.time()
        acc, per = train_eval(concat(fd.clients), fd.test, a.epochs)
        print(f"{name:28s} acc {acc:.2f}  macro-F1 (N,S,V,F) {per[:4].mean():.3f}  "
              f"F1 N/S/V/F/Q " + "/".join(f"{v:.3f}" for v in per) + f"  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
