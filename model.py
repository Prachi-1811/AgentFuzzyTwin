"""
aft/model.py -- networks used by AgentFuzzyTwin.

Classifier = backbone (waveform) + RR branch  ->  feature h in R^d  ->  head
  * Backbone: the paper's residual 1D-CNN (unchanged, 241,488 parameters,
    8.83 MFLOPs per beat = 2 x multiply-accumulates; the paper's "15.2 MFLOPs" is
    corrected to this measured value).
  * RR branch: Linear(4 -> 16) + ReLU on the four causal RR features.
  * Feature dimension d = 128 + 16 = 144.

Heads
  * SoftmaxHead: linear layer (baselines, "w/o fuzzy" ablation).
  * TSKHead: first-order Takagi-Sugeno-Kang fuzzy inference layer. Exact spec:

      membership     mu_{m,i}(h_i) = exp( -(h_i - c_{m,i})^2 / (2 sigma_{m,i}^2) )
      firing (HTSK)  log w_m = (1/d) * sum_i log mu_{m,i}(h_i)
                     i.e. w_m = geometric mean of the d memberships
      normalised     wbar_m = exp(log w_m) / sum_r exp(log w_r)   (softmax over rules)
      consequent     f_m(h) = A_m h + b_m  in R^C             (first-order TSK)
      output         z(h) = sum_m wbar_m f_m(h)  -> class logits,  p = softmax(z)

    Why the 1/d ("HTSK"): with d = 144 Gaussian factors the plain product
    prod_i mu_{m,i} underflows and its softmax becomes one-hot (a crisp, single-rule
    decision). Averaging the log-memberships keeps the firing levels graded.
    `mode="product"` reproduces the layer of the first version for comparison.

    Learnable: centres c (M x d), log-widths (M x d), consequents A, b. All trained
    jointly with the backbone by back-propagation. Initialisation: centres by
    k-means++ on calibration features (federated version in `federated_kmeans`),
    widths = per-dimension std of those features (floored at 0.05).
    Regulariser R = (1/M) sum_m ||sigma_m||_2 discourages over-broad rules.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 5
WAVE_DIM = 128
RR_DIM = 16
FEAT_DIM = WAVE_DIM + RR_DIM


def _norm(kind, ch):
    """'gn' = GroupNorm(8 groups) [default], 'bn' = BatchNorm (first version).
    GroupNorm is used because (i) BatchNorm statistics are skewed under non-IID
    clients (Hsieh et al., ICML 2020) and (ii) per-sample DP-SGD gradients are not
    defined for BatchNorm (a sample's gradient depends on the whole batch)."""
    return nn.GroupNorm(8, ch) if kind == "gn" else nn.BatchNorm1d(ch)


class _ResBlock1D(nn.Module):
    def __init__(self, cin, cout, stride=1, norm="gn"):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3)
        self.b1 = _norm(norm, cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3)
        self.b2 = _norm(norm, cout)
        self.short = (nn.Sequential() if (stride == 1 and cin == cout)
                      else nn.Sequential(nn.Conv1d(cin, cout, 1, stride), _norm(norm, cout)))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.short(x))


class ResidualCNN1D(nn.Module):
    """Paper backbone: 180-sample beat -> 128-dim feature."""
    def __init__(self, feat_dim=WAVE_DIM, norm="gn", in_ch=1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 24, 7, 2, 3), _norm(norm, 24), nn.ReLU())
        self.b1 = _ResBlock1D(24, 48, 2, norm)
        self.b2 = _ResBlock1D(48, 80, 2, norm)
        self.b3 = _ResBlock1D(80, 96, 2, norm)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(96, feat_dim)

    def forward(self, x):
        h = self.b3(self.b2(self.b1(self.stem(x))))
        return F.relu(self.fc(self.pool(h).squeeze(-1)))


class SoftmaxHead(nn.Module):
    def __init__(self, d=FEAT_DIM, C=NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(d, C)

    def forward(self, h, return_firing=False):
        z = self.fc(h)
        return (z, None) if return_firing else z

    def reg(self):
        return torch.zeros((), device=self.fc.weight.device)


class TSKHead(nn.Module):
    def __init__(self, d=FEAT_DIM, C=NUM_CLASSES, M=16, mode="htsk", min_sigma=0.05):
        super().__init__()
        assert mode in ("htsk", "product")
        self.M, self.d, self.C, self.mode, self.min_sigma = M, d, C, mode, min_sigma
        self.centers = nn.Parameter(torch.randn(M, d) * 0.1)
        self.log_sigma = nn.Parameter(torch.zeros(M, d))
        self.A = nn.Parameter(torch.randn(M, C, d) * (1.0 / np.sqrt(d)))
        self.b = nn.Parameter(torch.zeros(M, C))

    def sigma(self):
        return self.log_sigma.exp().clamp_min(self.min_sigma)

    def log_firing(self, h):                                    # (B, M)
        s = self.sigma()
        lm = -((h.unsqueeze(1) - self.centers) ** 2) / (2 * s ** 2)   # (B, M, d)
        return lm.mean(-1) if self.mode == "htsk" else lm.sum(-1)

    def forward(self, h, return_firing=False):
        wbar = torch.softmax(self.log_firing(h), dim=1)        # (B, M) normalised firing
        f = torch.einsum("mcd,bd->bmc", self.A, h) + self.b     # (B, M, C) consequents
        z = (wbar.unsqueeze(-1) * f).sum(1)                     # (B, C)
        return (z, wbar) if return_firing else z

    def reg(self):
        return self.sigma().norm(dim=1).mean()

    @torch.no_grad()
    def init_from_features(self, feats, centers=None, seed=0):
        """centres: k-means++ on `feats` (or given `centers`); widths: per-dim std."""
        feats = np.asarray(feats, dtype=np.float32)
        if centers is None:
            centers = kmeans(feats, self.M, seed)
        std = np.maximum(feats.std(0), self.min_sigma)
        self.centers.copy_(torch.tensor(centers, dtype=torch.float32))
        self.log_sigma.copy_(torch.tensor(np.log(np.tile(std, (self.M, 1))), dtype=torch.float32))


def kmeans(X, k, seed=0, sample_weight=None):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=4, random_state=seed)
    km.fit(X, sample_weight=sample_weight)
    return km.cluster_centers_.astype(np.float32)


def federated_kmeans(client_feats, k, local_k=None, seed=0):
    """One-shot federated k-means: every client clusters its own features into
    `local_k` centroids and sends only centroids + counts; the server clusters the
    pooled centroids (weighted by counts) into k global rule centres."""
    local_k = local_k or k
    cents, wts = [], []
    for i, f in enumerate(client_feats):
        kk = min(local_k, len(f))
        if kk == 0:
            continue
        c = kmeans(f, kk, seed + i)
        lab = ((f[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        cents.append(c); wts.append(np.bincount(lab, minlength=kk))
    C, W = np.concatenate(cents), np.concatenate(wts).astype(float)
    keep = W > 0
    return kmeans(C[keep], k, seed, sample_weight=W[keep])


class Classifier(nn.Module):
    """logits = head(CNN(beat channels) || RR-branch(4 RR features))
              [+ twin_head(standardised twin semantic features)]

    twin_head = "tsk"   : interpretable first-order TSK rule base over the 6 twin
                          features (AgentFuzzyTwin), M_twin rules
              = "linear": linear layer on the same features (crisp comparator)
              = "mlp"   : 6-64-5 MLP on the same features (black-box comparator)
    """
    def __init__(self, head="tsk", M=16, use_rr=True, tsk_mode="htsk", norm="gn", in_ch=1,
                 twin_head=None, M_twin=8, n_sem=6):
        super().__init__()
        self.backbone = ResidualCNN1D(norm=norm, in_ch=in_ch)
        self.twin_head_type = twin_head
        self.register_buffer("z_mu", torch.zeros(n_sem))
        self.register_buffer("z_sd", torch.ones(n_sem))
        if twin_head == "tsk":
            self.twin_head = TSKHead(n_sem, M=M_twin, mode="htsk")
        elif twin_head == "linear":
            self.twin_head = SoftmaxHead(n_sem)
        elif twin_head == "mlp":
            self.twin_head = nn.Sequential(nn.Linear(n_sem, 64), nn.ReLU(), nn.Linear(64, NUM_CLASSES))
        else:
            self.twin_head = None
        self.use_rr = use_rr
        self.rr = nn.Sequential(nn.Linear(4, RR_DIM), nn.ReLU()) if use_rr else None
        d = FEAT_DIM if use_rr else WAVE_DIM
        self.head_type = head
        self.head = TSKHead(d, M=M, mode=tsk_mode) if head == "tsk" else SoftmaxHead(d)

    def features(self, x, rr=None):
        h = self.backbone(x)
        if self.use_rr:
            h = torch.cat([h, self.rr(rr[:, :4])], 1)
        return h

    def semantic(self, rr):
        return (rr[:, 4:] - self.z_mu) / self.z_sd

    def forward(self, x, rr=None, return_firing=False, return_features=False):
        h = self.features(x, rr)
        out, w = self.head(h, return_firing=True)
        if self.twin_head is not None:
            z = self.semantic(rr)
            if self.twin_head_type == "tsk":
                zt, w = self.twin_head(z, return_firing=True)     # firing of the twin rules
            elif self.twin_head_type == "linear":
                zt = self.twin_head(z)
            else:
                zt = self.twin_head(z)
            out = out + zt
        if return_features:
            return out, h
        return (out, w) if return_firing else out

    def reg(self):
        return self.head.reg()


class CVAE(nn.Module):
    """Conditional VAE (twin generator). Condition vector = one-hot class plus an
    optional patient-profile vector (set cond_extra > 0)."""
    def __init__(self, in_dim=180, C=NUM_CLASSES, cond_extra=0, zdim=32):
        super().__init__()
        self.zdim, self.C, self.ce = zdim, C, cond_extra
        cd = C + cond_extra
        self.enc = nn.Sequential(nn.Linear(in_dim + cd, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.mu, self.lv = nn.Linear(128, zdim), nn.Linear(128, zdim)
        self.dec = nn.Sequential(nn.Linear(zdim + cd, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(),
                                 nn.Linear(256, in_dim))

    def forward(self, x, c):
        h = self.enc(torch.cat([x, c], -1))
        mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.dec(torch.cat([z, c], -1)), mu, lv

    def generate(self, c):
        z = torch.randn(c.size(0), self.zdim, device=c.device)
        return self.dec(torch.cat([z, c], -1))


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def count_flops(module, example_inputs):
    """2 x multiply-accumulates of Conv1d and Linear layers for one forward pass."""
    macs = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv1d):
            macs[0] += out.numel() * mod.in_channels * mod.kernel_size[0] // mod.groups
        elif isinstance(mod, nn.Linear):
            macs[0] += out.numel() // out.shape[-1] * mod.in_features * mod.out_features
    hs = [m.register_forward_hook(hook) for m in module.modules()]
    module.eval()
    with torch.no_grad():
        module(*example_inputs)
    for h in hs:
        h.remove()
    return 2 * macs[0]
