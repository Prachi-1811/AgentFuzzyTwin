"""
aft/twin.py -- per-patient digital twin.

The twin of patient k is a causal, continuously updated state built ONLY from that
patient's own past signal (no labels, computable on the bedside/fog device):

  S_k(t) = { m_k(t) : morphology template  = median of the previous W beats
             rho_k(t): rhythm baseline      = causal RR statistics (local / 5-min)
             profile : age, sex from the record header }

It is updated beat by beat, so it follows slow physiological change (heart-rate
drift, morphology change with posture/ischaemia) -- a dynamic replica rather than a
static class-conditional generator.

Uses
  1. Twin-relative input: the classifier sees [x_t, x_t - m_k(t)] (deviation of the
     current beat from the patient's own normal) plus RR features normalised by
     rho_k(t). This removes patient-specific morphology (e.g. bundle-branch-block
     patients whose NORMAL beats look abnormal at population level).
  2. Twin confidence T_k (Eq. 18, revised): how well the twin predicts the patient's
     NEXT beats: T_k = mean_t max(0, corr(x_{t+1}, m_k(t))) over recent beats; low for
     noisy / unstable recordings. Feeds mu_T in FuzzyFedAgg.
  3. Generative augmentation (cVAE conditioned on class + twin state) -- separate.
"""
from __future__ import annotations

import numpy as np

from .data import BeatSet


def twin_templates(bs: BeatSet, W=50):
    """(n,1,L) causal template for every beat: median of the previous W beats of the
    same record (beats sorted by time). The first beat of a record uses itself."""
    X = bs.X[:, 0, :]
    T = np.empty_like(X)
    for r in np.unique(bs.rec):
        idx = np.where(bs.rec == r)[0]
        idx = idx[np.argsort(bs.t[idx])]
        xr = X[idx]
        for j in range(len(idx)):
            lo = max(0, j - W)
            T[idx[j]] = np.median(xr[lo:j], 0) if j > 0 else xr[0]
    return T[:, None, :]


SEMANTIC_NAMES = ["pre-RR", "post-RR", "pre/local-RR", "morph-deviation",
                  "deviation-energy", "amplitude-ratio"]


def twin_semantic(x, m, rr):
    """Six clinically readable twin features per beat (log1p-compressed):
       pre-RR / long-RR, post-RR / long-RR, pre/local-RR (low = premature beat),
       morph-deviation = 1 - corr(beat, twin template),
       deviation-energy = ||beat - template|| / ||template||,
       amplitude-ratio = max|beat| / max|template|."""
    xc = x - x.mean(1, keepdims=True); mc = m - m.mean(1, keepdims=True)
    corr = (xc * mc).sum(1) / (np.linalg.norm(xc, axis=1) * np.linalg.norm(mc, axis=1) + 1e-8)
    Z = np.stack([rr[:, 0], rr[:, 1], rr[:, 0] / np.maximum(rr[:, 2], 1e-3), 1 - corr,
                  np.linalg.norm(x - m, axis=1) / (np.linalg.norm(m, axis=1) + 1e-8),
                  np.abs(x).max(1) / (np.abs(m).max(1) + 1e-8)], 1)
    return np.log1p(np.clip(Z, 0, 20)).astype(np.float32)


def add_twin_channel(bs: BeatSet, W=50):
    """Copy with X = [beat, beat - twin template] (2 channels) and
    rr = [4 RR features, 6 twin semantic features] (10 columns)."""
    raw = bs.X[:, :1]
    T = twin_templates(BeatSet(raw, bs.rr, bs.y, bs.rec, bs.t, bs.db, bs.meta), W)
    X2 = np.concatenate([raw, raw - T], 1).astype(np.float32)
    rr4 = bs.rr[:, :4]
    Z = twin_semantic(raw[:, 0], T[:, 0], rr4)
    return BeatSet(X2, np.concatenate([rr4, Z], 1).astype(np.float32), bs.y, bs.rec, bs.t, bs.db, bs.meta)


def twin_confidence(bs: BeatSet, W=50, last=500):
    """T_k in [0,1] for one client: mean positive correlation between each of its last
    `last` beats and the twin template built from the beats before it."""
    T = twin_templates(bs, W)[:, 0, :]
    X = bs.X[:, 0, :]
    order = np.argsort(bs.t)[-last:]
    a = X[order] - X[order].mean(1, keepdims=True)
    b = T[order] - T[order].mean(1, keepdims=True)
    r = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
    return float(np.clip(r, 0, 1).mean())
