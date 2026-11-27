"""
aft/fuzzyagg.py -- client weighting rules for server aggregation.

FuzzyFedAgg (revised Eq. 7-8)
    alpha_k = mu_Q(R_k) * mu_S(s_k) * mu_T(T_k) / sum_j (...)
    mu_X(x)  = max( mu_min , exp( -(1 - x)^2 / (2 sigma_X^2) ) ),  x in [0, 1]
  where
    R_k  data reliability, computed ON the client from its own beats (Eq. R below)
    s_k  = n_k / max_j n_j                            (relative data volume)
    T_k  twin confidence (Eq. 18), neutral (mu_T = 1) when no twin is used
    mu_min floor keeps every client's weight > 0 (no hard exclusion).
  The memberships are centred at 1 (the ideal value of each input); widths sigma are
  hyper-parameters chosen on DS1 patient folds (they are NOT learned -- the paper's
  "learnable centre/width" wording is replaced by this).

Reliability R_k (template-matching signal-quality index, computed locally):
    for every class with >= 5 local beats, build the median beat template;
    q_i = max(0, Pearson corr(beat_i, template of its class));
    R_k = mean_i q_i.
  Noisy recordings (baseline wander, EMG, electrode motion) lower q_i, so R_k drops.
  Only the scalar R_k leaves the client.

Rule-aware aggregation (fuzzy head only)
    alpha_{k,m} = alpha_k * pi_{k,m} / sum_j alpha_j * pi_{j,m}
  pi_{k,m} = mean normalised firing of rule m on client k's data. Rule m of the
  global head is therefore built mostly from the clients whose data actually fire
  it (graded, unlike FedFNN's binary rule activation).

Crisp comparators (same inputs, no fuzzy membership):
    crisp_linear    alpha_k ~ R_k * s_k * T_k
    crisp_threshold alpha_k ~ n_k * 1[R_k >= q20(R)]           (hard include/exclude)
    softmax_rel     alpha_k ~ n_k * exp((R_k - max R) / 0.05)
Literature comparators: FedAdp (Wu & Wang, 2021) and IDA (Yeganeh et al., 2020).
"""
from __future__ import annotations

import math

import numpy as np
import torch


def client_reliability(X, y, min_beats=5):
    """Template-matching SQI in [0,1] for one client's beats X (n,1,W), labels y."""
    X = X.reshape(len(X), -1)
    q = np.zeros(len(X))
    used = np.zeros(len(X), bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) < min_beats:
            continue
        tmpl = np.median(X[idx], 0)
        a = X[idx] - X[idx].mean(1, keepdims=True)
        b = tmpl - tmpl.mean()
        r = (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-8)
        q[idx] = np.clip(r, 0, 1); used[idx] = True
    return float(q[used].mean()) if used.any() else 0.0


def gaussian_mu(x, sigma, floor):
    x = np.asarray(x, float)
    return np.maximum(floor, np.exp(-((1.0 - x) ** 2) / (2 * sigma ** 2)))


def static_weights(rule, n, R, T=None, sigma_q=0.15, sigma_s=0.5, sigma_t=0.3,
                   floor=0.05, thr_quantile=0.2):
    """Weights that depend only on client statistics (computed every round because
    T_k changes). Returns (alpha, memberships dict)."""
    n = np.asarray(n, float); R = np.asarray(R, float)
    s = n / n.max()
    T = np.ones_like(n) if T is None else np.clip(np.asarray(T, float), 0, 1)
    info = {}
    if rule == "size":
        w = n
    elif rule == "uniform":
        w = np.ones_like(n)
    elif rule == "fuzzy":
        mq, ms = gaussian_mu(R, sigma_q, floor), gaussian_mu(s, sigma_s, floor)
        mt = gaussian_mu(T, sigma_t, floor)
        w = mq * ms * mt
        info = dict(mu_q=mq.tolist(), mu_s=ms.tolist(), mu_t=mt.tolist())
    elif rule == "crisp_linear":
        w = np.clip(R, 1e-3, None) * s * np.clip(T, 1e-3, None)
    elif rule == "crisp_threshold":
        w = n * (R >= np.quantile(R, thr_quantile))
    elif rule == "softmax_rel":
        w = n * np.exp((R - R.max()) / 0.05)
    else:
        raise ValueError(rule)
    w = np.maximum(w, 0)
    return w / w.sum(), info


class FedAdpState:
    """FedAdp: weight ~ n_k * exp(f(theta_k)), theta_k = smoothed angle between the
    client update and the size-weighted global update; f = Gompertz, alpha=5."""
    def __init__(self, K, a=5.0):
        self.theta = np.zeros(K); self.cnt = np.zeros(K); self.a = a

    def weights(self, updates_flat, n, mask):
        n = np.asarray(n, float) * mask
        G = (torch.tensor(n / n.sum(), dtype=updates_flat.dtype,
                          device=updates_flat.device)[:, None] * updates_flat).sum(0)
        cos = torch.nn.functional.cosine_similarity(updates_flat, G[None], dim=1).clamp(-1, 1)
        th = torch.arccos(cos).cpu().numpy()
        for k in np.where(mask)[0]:
            self.cnt[k] += 1
            self.theta[k] += (th[k] - self.theta[k]) / self.cnt[k]
        f = self.a * (1 - np.exp(-np.exp(-self.a * (self.theta - 1))))
        w = n * np.exp(f) * mask
        return w / w.sum()


def ida_weights(updates_flat, mask):
    """Inverse-distance aggregation: weight ~ 1 / ||Delta_k - mean(Delta)||."""
    m = torch.tensor(mask, device=updates_flat.device, dtype=torch.bool)
    mean = updates_flat[m].mean(0, keepdim=True)
    d = (updates_flat - mean).norm(dim=1).cpu().numpy()
    w = mask / np.maximum(d, 1e-8)
    return w / w.sum()


def rule_aware(alpha, firing, eps=1e-8):
    """alpha (K,), firing (K, M) mean normalised firing per client -> (K, M)."""
    a = np.asarray(alpha, float)[:, None] * np.asarray(firing, float)
    s = a.sum(0, keepdims=True)
    out = np.where(s > eps, a / np.maximum(s, eps), np.asarray(alpha, float)[:, None])
    return out / out.sum(0, keepdims=True)
