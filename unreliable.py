"""
aft/unreliable.py -- unreliable-client scenarios (tests the claim behind FuzzyFedAgg).

FuzzyFedAgg is motivated by hospitals/devices whose data are less reliable. This
module makes some training clients unreliable in two realistic ways:

  1. Recording noise: real noise from the MIT-BIH Noise Stress Test Database (NSTDB:
     'em' electrode motion, 'ma' muscle artefact, 'bw' baseline wander, 360 Hz) is
     added to the client's beats at a chosen SNR (dB). The noise is passed through
     the same 0.5-40 Hz band-pass as the ECG (the filter is linear, so this equals
     adding the noise to the raw signal before pre-processing).
  2. Label noise: a fraction of the client's beat labels is replaced by a random
     other class (annotation errors).

Only TRAINING clients (and their local validation split) are corrupted; the test
patients stay clean. The twin channel of a corrupted client is rebuilt from its
noisy beats (the twin only ever sees what the device records), so its twin
confidence and reliability R_k drop naturally -- nothing is told to the server.
"""
from __future__ import annotations

import os

import numpy as np

from .data import BeatSet, FedData, _bandpass, FS

NOISE_TYPES = ("em", "ma", "bw")


def load_noise_bank(root):
    """root = folder with NSTDB records em/ma/bw. Returns {type: 1-D float32 array}
    (both channels concatenated, band-passed, unit variance)."""
    import wfdb
    bank = {}
    for nt in NOISE_TYPES:
        rec = wfdb.rdrecord(os.path.join(root, nt))
        sig = np.concatenate([_bandpass(np.nan_to_num(rec.p_signal[:, c]), FS)
                              for c in range(rec.p_signal.shape[1])])
        bank[nt] = ((sig - sig.mean()) / (sig.std() + 1e-8)).astype(np.float32)
    return bank


def add_noise(X, bank, snr_db, types=("em", "ma"), rng=None):
    """X (n,1,L) clean beats -> noisy copy at the given SNR (per beat)."""
    rng = rng or np.random.default_rng(0)
    n, _, L = X.shape
    out = X.copy()
    for i in range(n):
        src = bank[types[rng.integers(len(types))]]
        s = rng.integers(0, len(src) - L)
        noise = src[s:s + L]
        p_sig = float((X[i, 0] ** 2).mean())
        p_noise = float((noise ** 2).mean()) + 1e-12
        out[i, 0] = X[i, 0] + noise * np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return out


def flip_labels(y, frac, rng, C=5):
    y = y.copy()
    idx = rng.choice(len(y), int(round(frac * len(y))), replace=False)
    y[idx] = (y[idx] + rng.integers(1, C, len(idx))) % C
    return y


def corrupt(fd: FedData, bank, frac=0.3, snr_db=0.0, label_flip=0.0, seed=0,
            types=("em", "ma"), twin=False):
    """Return (new FedData, list of corrupted client indices)."""
    rng = np.random.default_rng(10_000 + seed)
    K = len(fd.clients)
    bad = sorted(rng.choice(K, max(1, int(round(frac * K))), replace=False).tolist())

    def _corrupt_set(bs: BeatSet):
        raw = bs.X[:, :1]
        Xn = add_noise(raw, bank, snr_db, types, rng) if bank is not None and snr_db is not None else raw.copy()
        y = flip_labels(bs.y, label_flip, rng) if label_flip > 0 else bs.y
        nb = BeatSet(Xn.astype(np.float32), bs.rr, y, bs.rec, bs.t, bs.db, bs.meta)
        if twin:
            from .twin import add_twin_channel
            nb = add_twin_channel(nb)
        return nb

    clients = [(_corrupt_set(c) if k in bad else c) for k, c in enumerate(fd.clients)]
    vals = [(_corrupt_set(v) if k in bad and len(v) else v) for k, v in enumerate(fd.client_val)]
    info = dict(fd.info, corrupted=bad, snr_db=snr_db, label_flip=label_flip, frac=frac)
    return FedData(clients, vals, fd.test, name=fd.name + "_unreliable", info=info), bad
