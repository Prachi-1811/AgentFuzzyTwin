"""
aft/interpret.py -- read the learned twin rule base as IF-THEN rules.

For every rule m of the twin TSK head:
  * centre and width of each Gaussian membership, mapped back to the original
    feature scale (undo standardisation and log1p),
  * a linguistic label per feature (LOW / NORMAL / HIGH) from where the centre lies
    relative to the 20th / 80th percentiles of that feature in the training data,
  * the class the rule votes for at its centre (argmax of A_m c_m + b_m),
  * its coverage: mean normalised firing on training beats of each class.
"""
from __future__ import annotations

import numpy as np
import torch

from .twin import SEMANTIC_NAMES

AAMI = ["N", "S", "V", "F", "Q"]


@torch.no_grad()
def extract_rules(model, w, Z_train, y_train, max_feats=3):
    """model: Classifier with twin_head='tsk'; w: parameter dict (global model);
    Z_train: (n,6) twin features (log1p scale, i.e. rr[:,4:10]); y_train: labels."""
    mu, sd = model.z_mu.cpu().numpy(), model.z_sd.cpu().numpy()
    C = w["twin_head.centers"].cpu().numpy()                    # standardised
    S = w["twin_head.log_sigma"].exp().clamp_min(0.05).cpu().numpy()
    A = w["twin_head.A"].cpu().numpy(); b = w["twin_head.b"].cpu().numpy()
    Zs = (Z_train - mu) / sd
    lm = -((Zs[:, None, :] - C[None]) ** 2) / (2 * S[None] ** 2)
    fire = np.exp(lm.mean(-1)); fire = fire / fire.sum(1, keepdims=True)
    q20, q80 = np.percentile(Z_train, 20, 0), np.percentile(Z_train, 80, 0)
    rules = []
    for m in range(C.shape[0]):
        c_orig = np.expm1(C[m] * sd + mu)
        c_log = C[m] * sd + mu
        labels = ["LOW" if c_log[i] < q20[i] else "HIGH" if c_log[i] > q80[i] else "NORMAL"
                  for i in range(len(c_log))]
        vote = int(np.argmax(A[m] @ C[m] + b[m]))
        cover = {AAMI[k]: float(fire[y_train == k, m].mean()) if (y_train == k).any() else 0.0
                 for k in range(5)}
        # most distinctive features: centre farthest from the population mean, relative to width
        dist = np.abs(C[m]) / S[m]
        top = np.argsort(-dist)[:max_feats]
        text = "IF " + " AND ".join(f"{SEMANTIC_NAMES[i]} is {labels[i]}" for i in top) + f" THEN {AAMI[vote]}"
        rules.append(dict(rule=m, text=text, vote=AAMI[vote], coverage=cover,
                          centre={SEMANTIC_NAMES[i]: float(c_orig[i]) for i in range(len(c_orig))},
                          width_std_units={SEMANTIC_NAMES[i]: float(S[m, i]) for i in range(len(c_orig))}))
    return rules
