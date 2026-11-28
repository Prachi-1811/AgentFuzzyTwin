"""
aft/augment.py -- client-side minority-class augmentation and synthetic-data privacy
tests.

All augmentation runs ON the client; synthetic beats are never sent to the server or
other clients (in the first version the twin registry was synchronised to the
cloud -- that channel is removed). Methods compared:
  oversample : random duplication of real minority beats
  smote      : SMOTE interpolation between a minority beat and one of its k=5 nearest
               same-class neighbours (all input features interpolated)
  cvae       : twin generator -- a conditional VAE trained on the client's own beats
               (condition = class); generated beats get the client's twin template
               channel and twin features recomputed, RR context copied from a random
               real beat of the same class
Target: every minority class (S, V, F) with >= 5 real beats is raised to 10% of the
client size, at most 5x its real count.

Privacy of synthetic beats (would matter only if they were ever shared):
  * DCR: distance from each synthetic beat to its closest REAL training beat, compared
    with the same distance for real held-out beats of the same patient. Synthetic
    beats much closer than held-out beats indicate memorisation.
  * Re-identification: a patient-ID classifier trained on real beats; accuracy of
    attributing synthetic beats to the patient (client) that generated them,
    compared with chance and with real held-out beats.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import BeatSet
from .twin import twin_semantic

MINORITY = (1, 2, 3)


def _targets(y, frac=0.10, cap=5.0, min_real=5):
    n = len(y)
    out = {}
    for c in MINORITY:
        k = int((y == c).sum())
        if k >= min_real:
            need = int(min(max(frac * n, k), cap * k)) - k
            if need > 0:
                out[c] = need
    return out


def _append(bs, X, rr, y):
    if len(y) == 0:
        return bs
    rec = np.full(len(y), bs.rec[0], dtype=bs.rec.dtype)
    t = np.full(len(y), -1.0, dtype=np.float32)          # synthetic: no time stamp
    return BeatSet(np.concatenate([bs.X, X.astype(np.float32)]), np.concatenate([bs.rr, rr.astype(np.float32)]),
                   np.concatenate([bs.y, np.asarray(y, dtype=bs.y.dtype)]), np.concatenate([bs.rec, rec]),
                   np.concatenate([bs.t, t]), bs.db, bs.meta)


def oversample(bs, rng):
    idx = []
    for c, need in _targets(bs.y).items():
        idx.extend(rng.choice(np.where(bs.y == c)[0], need, replace=True).tolist())
    idx = np.array(idx, dtype=int)
    return _append(bs, bs.X[idx], bs.rr[idx], bs.y[idx]) if len(idx) else bs


def smote(bs, rng, k=5):
    from sklearn.neighbors import NearestNeighbors
    Xs, Rs, Ys = [], [], []
    for c, need in _targets(bs.y).items():
        ci = np.where(bs.y == c)[0]
        feat = np.concatenate([bs.X[ci].reshape(len(ci), -1), bs.rr[ci]], 1)
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(ci))).fit(feat)
        _, nb = nn.kneighbors(feat)
        a = rng.integers(0, len(ci), need)
        b = nb[a, rng.integers(1, nb.shape[1], need)]
        lam = rng.random(need)[:, None]
        Xs.append(bs.X[ci[a]] + lam[:, :, None] * (bs.X[ci[b]] - bs.X[ci[a]]))
        Rs.append(bs.rr[ci[a]] + lam * (bs.rr[ci[b]] - bs.rr[ci[a]]))
        Ys.append(np.full(need, c))
    if not Ys:
        return bs
    return _append(bs, np.concatenate(Xs), np.concatenate(Rs), np.concatenate(Ys))


def train_cvae(x, y, seed, epochs=40, device=None):
    from .model import CVAE
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    m = CVAE(in_dim=x.shape[1]).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    X = torch.tensor(x, dtype=torch.float32, device=device)
    C = F.one_hot(torch.tensor(y, device=device), 5).float()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g).to(device)
        for i in range(0, len(X), 128):
            j = perm[i:i + 128]
            rec, mu, lv = m(X[j], C[j])
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean()
            loss = F.mse_loss(rec, X[j], reduction="none").sum(1).mean() + kl
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def cvae_generate(bs, seed, epochs=40):
    """Returns (augmented BeatSet, synthetic raw beats (n,180), their classes)."""
    tg = _targets(bs.y)
    if not tg:
        return bs, np.zeros((0, bs.X.shape[-1])), np.zeros(0, int)
    raw = bs.X[:, 0, :]
    m = train_cvae(raw, bs.y, seed, epochs)
    dev = next(m.parameters()).device
    tmpl = np.median(raw[bs.y == 0], 0) if (bs.y == 0).sum() >= 5 else np.median(raw, 0)
    rng = np.random.default_rng(seed)
    Xs, Rs, Ys, raws = [], [], [], []
    with torch.no_grad():
        for c, need in tg.items():
            cond = F.one_hot(torch.full((need,), c, device=dev), 5).float()
            xs = m.generate(cond).cpu().numpy()
            ci = rng.choice(np.where(bs.y == c)[0], need, replace=True)
            rr4 = bs.rr[ci, :4]
            parts = [xs[:, None, :]]
            if bs.X.shape[1] == 2:
                parts.append((xs - tmpl)[:, None, :])
            Xs.append(np.concatenate(parts, 1))
            rr = rr4 if bs.rr.shape[1] == 4 else np.concatenate(
                [rr4, twin_semantic(xs, np.tile(tmpl, (need, 1)), rr4)], 1)
            Rs.append(rr); Ys.append(np.full(need, c)); raws.append(xs)
    aug = _append(bs, np.concatenate(Xs), np.concatenate(Rs), np.concatenate(Ys))
    return aug, np.concatenate(raws), np.concatenate(Ys)


def augment_client(bs, method, seed):
    rng = np.random.default_rng(seed)
    if method in (None, "none"):
        return bs
    if method == "oversample":
        return oversample(bs, rng)
    if method == "smote":
        return smote(bs, rng)
    if method == "cvae":
        return cvae_generate(bs, seed)[0]
    raise ValueError(method)


# ------------------------------------------------------------- synthetic-data privacy
def dcr_test(synth, train, holdout):
    """Distance to closest record (Euclidean on the raw beat)."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(train)
    d_syn = nn.kneighbors(synth)[0][:, 0]
    d_hold = nn.kneighbors(holdout)[0][:, 0]
    p5 = np.percentile(d_hold, 5)
    return dict(median_dcr_synthetic=float(np.median(d_syn)), median_dcr_holdout=float(np.median(d_hold)),
                ratio=float(np.median(d_syn) / (np.median(d_hold) + 1e-12)),
                frac_synthetic_closer_than_5pct_holdout=float((d_syn < p5).mean()))


def synthetic_privacy(fd, seed, epochs=40, max_per_client=2000):
    """For every training client: generate cVAE beats, run DCR (vs that client's own
    real training / held-out beats) and a patient re-identification test."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    dcrs, Xtr, ytr, Xho, yho, Xsy, ysy = [], [], [], [], [], [], []
    for k, (c, v) in enumerate(zip(fd.clients, fd.client_val)):
        _, syn, _ = cvae_generate(c, seed + k, epochs)
        if len(syn) == 0 or len(v) == 0:
            continue
        tr_raw = c.X[:max_per_client, 0, :]; ho_raw = v.X[:, 0, :]
        dcrs.append(dcr_test(syn, tr_raw, ho_raw))
        Xtr.append(tr_raw); ytr += [k] * len(tr_raw)
        Xho.append(ho_raw); yho += [k] * len(ho_raw)
        Xsy.append(syn); ysy += [k] * len(syn)
    pca = PCA(30, random_state=0).fit(np.concatenate(Xtr))
    clf = LogisticRegression(max_iter=2000).fit(pca.transform(np.concatenate(Xtr)), ytr)
    acc_ho = float((clf.predict(pca.transform(np.concatenate(Xho))) == np.array(yho)).mean())
    acc_sy = float((clf.predict(pca.transform(np.concatenate(Xsy))) == np.array(ysy)).mean())
    agg = {k: float(np.mean([d[k] for d in dcrs])) for k in dcrs[0]}
    return dict(dcr=agg, n_clients=len(dcrs), reid_acc_synthetic=acc_sy, reid_acc_real_holdout=acc_ho,
                reid_chance=1.0 / len(dcrs))
