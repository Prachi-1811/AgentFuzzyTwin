"""
aft/privacy.py -- differential-privacy accounting and membership-inference attack.

DP mechanism used in training (see fed.py, cfg.dp_z):
  * Unit of privacy: one training example = one beat window together with its RR /
    twin context features (the standard per-example notion of DP-SGD; note that a
    raw beat also enters the RR/twin context of the following beats -- stated as a
    limitation in the paper).
  * Each client runs DP-SGD locally: Poisson subsampling with rate q_k = B / n_k
    (B = 64 expected batch), per-example gradient clipping to L2 norm C, Gaussian
    noise N(0, (z C)^2 I) added to the summed clipped gradient, division by B.
    Steps per client T = rounds x local_steps.
  * One-shot release of noisy feature sums for the twin-feature standardisation
    (Gaussian mechanism, noise multiplier z_aux).
  * Everything else the server receives is post-processing of these, or public
    (dataset size n_k). Rule-aware firing statistics, reliability R_k and twin
    confidence T_k are NOT released in DP mode (size weights are used).

Accounting: Renyi DP of the Poisson-subsampled Gaussian mechanism (Mironov, Talwar,
Zhang 2019, integer orders, exact binomial expansion), composed over T steps, plus
the auxiliary Gaussian release, converted to (eps, delta) with the tighter
conversion of Balle et al. (2020). Reported per client; the paper reports the
worst (largest) epsilon over clients.
"""
from __future__ import annotations

import math

import numpy as np

ORDERS = list(range(2, 257))


def _log_add(a, b):
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def rdp_subsampled_gaussian(q, z, alpha):
    """RDP epsilon at integer order alpha of one Poisson-subsampled Gaussian step."""
    if q == 0:
        return 0.0
    if q >= 1.0:
        return alpha / (2 * z ** 2)
    log_a = -math.inf
    for k in range(alpha + 1):
        term = (math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
                + k * math.log(q) + (alpha - k) * math.log(1 - q) + (k * k - k) / (2 * z ** 2))
        log_a = _log_add(log_a, term)
    return log_a / (alpha - 1)


def epsilon(q, z, steps, delta=1e-5, aux_z=None):
    """(eps, best order) for `steps` compositions of the subsampled Gaussian
    (+ one Gaussian release with noise multiplier aux_z)."""
    best = (math.inf, None)
    for a in ORDERS:
        r = steps * rdp_subsampled_gaussian(q, z, a)
        if aux_z:
            r += a / (2 * aux_z ** 2)
        # Balle et al. 2020 conversion
        eps = r + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
        if eps < best[0]:
            best = (eps, a)
    return best


def client_epsilons(n_list, batch, z, steps, delta=1e-5, aux_z=None):
    out = []
    for n in n_list:
        q = min(1.0, batch / max(n, 1))
        out.append(epsilon(q, z, steps, delta, aux_z)[0])
    return out


# ---------------------------------------------------------------- membership inference
def mia_loss_attack(loss_members, loss_nonmembers):
    """Loss-threshold membership inference (Yeom et al., 2018): lower loss => member.
    Returns ROC-AUC, balanced attack accuracy at the best threshold, and TPR at
    1% and 0.1% FPR (the low-FPR regime recommended by Carlini et al., 2022)."""
    from sklearn.metrics import roc_auc_score, roc_curve
    s = np.concatenate([-np.asarray(loss_members), -np.asarray(loss_nonmembers)])
    lab = np.concatenate([np.ones(len(loss_members)), np.zeros(len(loss_nonmembers))])
    auc = float(roc_auc_score(lab, s))
    fpr, tpr, _ = roc_curve(lab, s)
    acc = float(np.max(0.5 * (tpr + (1 - fpr))))
    def tpr_at(f):
        return float(np.interp(f, fpr, tpr))
    return dict(auc=auc, best_balanced_acc=acc, tpr_at_1pct_fpr=tpr_at(0.01),
                tpr_at_0p1pct_fpr=tpr_at(0.001), n_members=len(loss_members),
                n_nonmembers=len(loss_nonmembers))


def mia_from_saved(R, spec, cfg, seed, n_members=5000):
    """Loss-threshold MIA on a finished run whose weights were saved (save_models=True).
    Members = beats the clients trained on; non-members = the same patients' held-out
    (later-in-time) validation beats, so the attack cannot exploit patient identity."""
    import os
    import torch
    import torch.nn.functional as F
    from torch.func import functional_call
    from .fed import FedConfig, FedTrainer
    from .data import concat
    rid = R.run_id(spec, cfg, seed)
    wpath = os.path.join(R.out, rid + ".pt")
    if not os.path.exists(wpath):
        return None
    tr, fd = R.make_trainer(spec, cfg, seed)
    tr.w = {k: v.to(tr.cfg.device) for k, v in torch.load(wpath, map_location="cpu").items()}
    mem, non = concat(fd.clients), concat(fd.client_val)
    rng = np.random.default_rng(seed)
    mem = mem.subset(rng.choice(len(mem), min(n_members, len(mem)), replace=False))

    @torch.no_grad()
    def losses(bs):
        out = []
        for i in range(0, len(bs), 4096):
            x = torch.from_numpy(bs.X[i:i + 4096]).to(tr.cfg.device)
            r = torch.from_numpy(bs.rr[i:i + 4096]).to(tr.cfg.device)
            y = torch.from_numpy(bs.y[i:i + 4096]).to(tr.cfg.device)
            out.append(F.cross_entropy(functional_call(tr.model, tr.w, (x, r)), y, reduction="none").cpu().numpy())
        return np.concatenate(out)
    return mia_loss_attack(losses(mem), losses(non))
