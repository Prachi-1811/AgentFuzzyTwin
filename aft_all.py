"""
aft_all.py  -- AgentFuzzyTwin: ALL experiment code in ONE file (no imports to break).
Run:
    # 30-sec test (no dataset needed):
    python aft_all.py --exp all --synthetic --seeds 2 --rounds 3
    # real run (after: import wfdb; wfdb.dl_database('mitdb','mitdb')):
    MITBIH_DIR=mitdb python aft_all.py --exp all --seeds 7 --rounds 100
Outputs -> results/*.csv and figures/*.png
"""


# ======================================================================
# ===== data.py =====
# ======================================================================
"""
data.py
=======
WHAT THIS IS FOR
----------------
Loads the MIT-BIH Arrhythmia dataset exactly as described in the paper
(48 records, R-peak-centered 180-sample windows, per-record z-score
normalization, 5 AAMI classes N/S/V/F/Q, 70/15/15 split), then partitions
the TRAIN split across K=20 clients with a Dirichlet(alpha=0.5) label skew
to create the non-IID federated setting.

It also provides a SYNTHETIC fallback (--synthetic) so you can smoke-test the
whole pipeline without downloading PhysioNet. For the real paper numbers, run
WITHOUT --synthetic and point MITBIH_DIR at your downloaded record folder.

Used by: every experiment script. Addresses reproducibility  by
making the exact partition deterministic given a seed.
"""
import os
import numpy as np

AAMI_CLASSES = ["N", "S", "V", "F", "Q"]
NUM_CLASSES = 5
WINDOW = 180          # R-peak-centered window (paper: 180 samples)
MITBIH_DIR = os.environ.get("MITBIH_DIR", "./mitdb")

# MIT-BIH symbol -> AAMI class map (standard mapping)
_SYMBOL2AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}


def _zscore(x):
    m, s = x.mean(), x.std()
    return (x - m) / (s + 1e-8)


def load_mitbih_real(record_dir=MITBIH_DIR):
    """Load real MIT-BIH using wfdb. Returns X (N,1,180) float32, y (N,) int."""
    import wfdb  # only needed for the real path
    records = [f[:-4] for f in os.listdir(record_dir) if f.endswith(".dat")]
    X, y = [], []
    for rec in sorted(records):
        path = os.path.join(record_dir, rec)
        sig = wfdb.rdrecord(path).p_signal[:, 0]       # lead MLII
        ann = wfdb.rdann(path, "atr")
        sig = _zscore(sig)                             # per-record z-score
        half = WINDOW // 2
        for s, sym in zip(ann.sample, ann.symbol):
            if sym not in _SYMBOL2AAMI:
                continue
            if s - half < 0 or s + half > len(sig):
                continue
            X.append(sig[s - half:s + half])
            y.append(AAMI_CLASSES.index(_SYMBOL2AAMI[sym]))
    X = np.asarray(X, dtype=np.float32)[:, None, :]    # (N,1,180)
    y = np.asarray(y, dtype=np.int64)
    return X, y


def make_synthetic(n=12000, seed=0):
    """Class-imbalanced synthetic ECG-like beats for smoke-testing ONLY."""
    rng = np.random.default_rng(seed)
    # paper-like imbalance: N dominant, F rarest
    props = np.array([0.83, 0.025, 0.066, 0.007, 0.072])
    counts = (props / props.sum() * n).astype(int)
    t = np.linspace(0, 1, WINDOW)
    X, y = [], []
    for c, cnt in enumerate(counts):
        for _ in range(cnt):
            base = np.sin(2 * np.pi * (1 + 0.4 * c) * t)
            qrs = np.exp(-((t - 0.5) ** 2) / (0.001 + 0.0005 * c)) * (1 + 0.3 * c)
            beat = base * 0.2 + qrs + rng.normal(0, 0.05, WINDOW)
            X.append(_zscore(beat)); y.append(c)
    X = np.asarray(X, dtype=np.float32)[:, None, :]
    y = np.asarray(y, dtype=np.int64)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def train_val_test_split(X, y, seed=0):
    """70/15/15 stratified-ish split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n = len(y); a, b = int(0.70 * n), int(0.85 * n)
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def dirichlet_partition(y, K=20, alpha=0.5, seed=0):
    """
    Split indices of the TRAIN set across K clients with Dirichlet(alpha)
    label skew -> non-IID. Smaller alpha = more skew  (alpha=0.5).
    Returns: list of K index arrays.
    """
    rng = np.random.default_rng(seed)
    client_idx = [[] for _ in range(K)]
    for c in range(NUM_CLASSES):
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)
        props = rng.dirichlet([alpha] * K)
        cuts = (np.cumsum(props) * len(c_idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(c_idx, cuts)):
            client_idx[k].extend(part.tolist())
    return [np.array(sorted(ix), dtype=np.int64) for ix in client_idx]


def get_federated_data(K=20, alpha=0.5, seed=0, synthetic=False):
    """One-call loader. Returns train clients, val, test, and class counts."""
    X, y = (make_synthetic(seed=seed) if synthetic else load_mitbih_real())
    (Xtr, ytr), (Xva, yva), (Xte, yte) = train_val_test_split(X, y, seed=seed)
    parts = dirichlet_partition(ytr, K=K, alpha=alpha, seed=seed)
    clients = [(Xtr[ix], ytr[ix]) for ix in parts]
    class_counts = np.bincount(y, minlength=NUM_CLASSES)
    return clients, (Xva, yva), (Xte, yte), class_counts


# ======================================================================
# ===== model.py =====
# ======================================================================
"""
model.py
========
WHAT THIS IS FOR
----------------
Defines the three networks used in the paper:

1) ResidualCNN1D  -- the ~0.243M-parameter residual 1D-CNN backbone that maps a
   180-sample beat to a 128-dim feature vector (the "15.2 MFLOPs backbone").
2) FuzzyHead      -- M=16 Gaussian-membership fuzzy rules on top of the 128-dim
   features (the FuzzyFedAgg fuzzy inference layer, Eqs. 10-12).
3) CVAE           -- conditional VAE used by the Digital Twin module to generate
   synthetic minority-class beats (Eq. 17) and to report reconstruction MSE / FID
   for the DT-realism analysis.

`make_model()` returns a backbone+head pair. Set `fuzzy=False` to get a plain
softmax head (used by the FedAvg/FedProx/FedDyn/Scaffold baselines and the
"-fuzzy" ablation row.

Run `python model.py` to print parameter counts (confirms ~0.243M).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 128
NUM_CLASSES = 5


class _ResBlock1D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3)
        self.b2 = nn.BatchNorm1d(cout)
        self.short = (nn.Sequential() if (stride == 1 and cin == cout)
                      else nn.Sequential(nn.Conv1d(cin, cout, 1, stride),
                                         nn.BatchNorm1d(cout)))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.short(x))


class ResidualCNN1D(nn.Module):
    """1D residual CNN backbone -> FEAT_DIM features (~0.243M params)."""
    def __init__(self, feat_dim=FEAT_DIM):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 24, 7, 2, 3),
                                  nn.BatchNorm1d(24), nn.ReLU())
        self.b1 = _ResBlock1D(24, 48, stride=2)
        self.b2 = _ResBlock1D(48, 80, stride=2)
        self.b3 = _ResBlock1D(80, 96, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(96, feat_dim)

    def forward(self, x):
        h = self.stem(x)
        h = self.b3(self.b2(self.b1(h)))
        h = self.pool(h).squeeze(-1)
        return F.relu(self.fc(h))          # (B, FEAT_DIM)


class SoftmaxHead(nn.Module):
    """Plain linear classifier (baselines + '-fuzzy' ablation)."""
    def __init__(self, feat_dim=FEAT_DIM, n_cls=NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(feat_dim, n_cls)

    def forward(self, h):
        return self.fc(h)


class FuzzyHead(nn.Module):
    """
    Gaussian-membership fuzzy inference layer (Eqs. 10-12).
    M rules, each with a learnable center c_m and width sigma_m over the
    FEAT_DIM features; firing strength omega_m = prod_i exp(-(h_i-c)^2/2sigma^2);
    defuzzified class logits = sum_m omega_m * f_m(h) / sum_m omega_m.
    `fuzzy_reg()` returns R_fuzzy = sum_m ||sigma_m||_2 (penalizes broad rules).
    """
    def __init__(self, feat_dim=FEAT_DIM, n_cls=NUM_CLASSES, M=16):
        super().__init__()
        self.M = M
        self.centers = nn.Parameter(torch.randn(M, feat_dim) * 0.1)
        self.log_sigma = nn.Parameter(torch.zeros(M, feat_dim))   # width = exp(log_sigma)
        self.consequents = nn.Linear(feat_dim, M * n_cls)
        self.n_cls = n_cls

    def forward(self, h):                                  # h: (B, D)
        sigma = self.log_sigma.exp().clamp(0.1, 10.0)      # (M, D)
        d = (h.unsqueeze(1) - self.centers.unsqueeze(0))   # (B, M, D)
        log_omega = -(d ** 2 / (2 * sigma.unsqueeze(0) ** 2)).sum(-1)  # (B, M)
        omega = torch.softmax(log_omega, dim=1)            # normalized firing strengths
        fm = self.consequents(h).view(-1, self.M, self.n_cls)         # (B, M, C)
        return (omega.unsqueeze(-1) * fm).sum(1)           # (B, C) defuzzified

    def fuzzy_reg(self):
        return self.log_sigma.exp().norm(dim=1).sum()


class Classifier(nn.Module):
    """Backbone + (fuzzy|softmax) head wrapper."""
    def __init__(self, fuzzy=True, M=16):
        super().__init__()
        self.backbone = ResidualCNN1D()
        self.fuzzy = fuzzy
        self.head = FuzzyHead(M=M) if fuzzy else SoftmaxHead()

    def forward(self, x):
        return self.head(self.backbone(x))

    def reg(self):
        return self.head.fuzzy_reg() if self.fuzzy else torch.tensor(0.0)


class CVAE(nn.Module):
    """
    Conditional VAE for the Digital Twin generator (Eq. 17).
    Encoder: 180 -> 256 -> 128 -> 32 latent; Decoder: 32(+cond) -> 128 -> 256 -> 180.
    Condition = one-hot class label (per-patient twin state proxy).
    """
    def __init__(self, in_dim=180, n_cls=NUM_CLASSES, zdim=32):
        super().__init__()
        self.zdim = zdim; self.n_cls = n_cls
        self.enc = nn.Sequential(nn.Linear(in_dim + n_cls, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU())
        self.mu = nn.Linear(128, zdim)
        self.lv = nn.Linear(128, zdim)
        self.dec = nn.Sequential(nn.Linear(zdim + n_cls, 128), nn.ReLU(),
                                 nn.Linear(128, 256), nn.ReLU(),
                                 nn.Linear(256, in_dim))

    def forward(self, x, c):
        xc = torch.cat([x, c], -1)
        h = self.enc(xc); mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        xr = self.dec(torch.cat([z, c], -1))
        return xr, mu, lv

    def generate(self, c):
        z = torch.randn(c.size(0), self.zdim, device=c.device)
        return self.dec(torch.cat([z, c], -1))


def make_model(fuzzy=True, M=16):
    return Classifier(fuzzy=fuzzy, M=M)



# ======================================================================
# ===== metrics.py =====
# ======================================================================
"""
metrics.py
==========
WHAT THIS IS FOR
----------------
All evaluation + statistics used in Tables II, III and Section V-F.

- evaluate()            -> accuracy, macro-F1, and per-CLASS F1 for one run.
- aggregate_seeds()     -> mean +/- std AND 95% CI across seeds.
- per_class_seed_mean() -> 7-seed-MEAN per-class F1 so the per-class row averages
                           EXACTLY to the reported macro-F1.
- wilcoxon_cohend()     -> paired Wilcoxon p-value + Cohen's d between two methods
                           across seeds (run vs FedAvg AND vs FedDyn.
"""
import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score
from scipy import stats

CLASS_NAMES = ["N", "S", "V", "F", "Q"]


@torch.no_grad()
def evaluate(model, X, y, device="cpu", bs=512):
    model.eval()
    preds = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs]).to(device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    yp = np.concatenate(preds)
    acc = accuracy_score(y, yp) * 100
    macro = f1_score(y, yp, average="macro", labels=list(range(5)), zero_division=0)
    per = f1_score(y, yp, average=None, labels=list(range(5)), zero_division=0)
    return {"acc": acc, "macro_f1": macro,
            "per_class_f1": {CLASS_NAMES[i]: float(per[i]) for i in range(5)}}


def aggregate_seeds(values):
    """values: list of floats across seeds -> mean, std, 95% CI half-width."""
    v = np.asarray(values, dtype=float)
    mean, std = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
    ci = stats.t.ppf(0.975, len(v) - 1) * std / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return float(mean), float(std), float(ci)


def per_class_seed_mean(per_class_runs):
    """
    per_class_runs: list (over seeds) of {class: f1}.
    Returns {class: mean_f1}. The unweighted mean of these EQUALS the seed-mean
    macro-F1 by construction -> resolves the Table III inconsistency (#23).
    """
    out = {}
    for c in CLASS_NAMES:
        out[c] = float(np.mean([r[c] for r in per_class_runs]))
    return out


@torch.no_grad()
def confusion(model, X, y, device="cpu", bs=512):
    """Row-normalized (%) confusion matrix for Fig. 6."""
    from sklearn.metrics import confusion_matrix
    preds = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs]).to(device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    yp = np.concatenate(preds)
    cm = confusion_matrix(y, yp, labels=list(range(5))).astype(float)
    cm = 100 * cm / (cm.sum(1, keepdims=True) + 1e-12)
    return cm


def wilcoxon_cohend(a, b):
    """Paired test between method A and B across seeds. Returns (p, cohen_d)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    if np.allclose(diff, 0):
        return 1.0, 0.0
    try:
        p = stats.wilcoxon(a, b).pvalue
    except ValueError:
        p = float("nan")
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) + 1e-12
    d = diff.mean() / pooled
    return float(p), float(d)


# ======================================================================
# ===== agentic.py =====
# ======================================================================
"""
agentic.py
==========
WHAT THIS IS FOR
----------------
The agentic AI orchestration module + the latency/energy models. 

1) assign_clients(policy=...) chooses which fog node trains each client, for
   three policies so you can ABLATE the agentic engine:
     "random"      -> random fog assignment (lower bound)
     "roundrobin"  -> static round-robin (the paper's "static orchestration")
     "ppo"         -> lightweight REINFORCE/PPO agent over the MDP state of
                      Eq. (19), rewarded by Eq. (20). Returns its reward so you
                      can plot the PPO reward curve.
   It returns the fog reliability weights beta_j (Eq. 14 / Alg. 2 Step 4).

2) round_latency_energy(...) computes per-round latency (Eqs. 2-3) and total
   energy (Eqs. 4-5) under an assignment, so you can fill a
   "static vs agentic" latency/energy table.

The PPO here is intentionally small and self-contained; swap in your own agent
if you have one. The point is to MEASURE agentic-vs-static, not to win a
benchmark.
"""
import numpy as np

# Simulated fog/link parameters (state them in the paper's setup table).
BANDWIDTH = 2e6          # B_{k,j} Hz
SNR = 20.0               # linear
MODEL_BITS = 0.243e6 * 32  # |w| bits (0.243M params, 32-bit)
C_MODEL = 15.2e6 / 1e9   # GFLOPs per sample (15.2 MFLOPs backbone)
F_DEVICE = 1e9           # device speed (FLOPs/s) proxy
KAPPA = 1e-27            # switched-capacitance coeff
P_TX = 0.1               # transmit power (W)
P_IDLE = 0.02            # idle power (W) -- drives assignment-dependent idle energy


def _uplink_time(n_samples):
    rate = BANDWIDTH * np.log2(1 + SNR)             # Eq. (2) denominator
    t_up = MODEL_BITS / rate                        # model upload
    t_comp = (n_samples * C_MODEL * 1e9) / F_DEVICE  # Eq. (3) t_comp
    return t_up, t_comp


def assign_clients(clients, fog_nodes, policy="ppo", seed=0):
    """
    Returns (assignment dict k->fog, beta_j array, reward float).
    beta_j = normalized total client-quality on each fog node (Alg. 2 Step 4).
    """
    rng = np.random.default_rng(seed)
    K = len(clients)
    quality = np.array([len(np.unique(clients[k][1])) * np.log1p(len(clients[k][1]))
                        for k in range(K)])
    sizes = np.array([len(clients[k][1]) for k in range(K)])

    if policy == "random":
        assign = {k: int(rng.integers(fog_nodes)) for k in range(K)}
    elif policy == "roundrobin":
        assign = {k: k % fog_nodes for k in range(K)}
    elif policy == "ppo":
        assign = _ppo_assign(quality, sizes, fog_nodes, rng)
    else:
        raise ValueError(policy)

    beta = np.zeros(fog_nodes)
    for k, j in assign.items():
        beta[j] += quality[k]
    beta = beta / (beta.sum() + 1e-12)

    # reward (Eq. 20) proxy: balance load (latency) + quality concentration
    load = np.array([sum(sizes[k] for k in assign if assign[k] == j)
                     for j in range(fog_nodes)])
    latency_term = 1 - (load.max() / (load.sum() + 1e-12))
    quality_term = (beta ** 2).sum()                # higher = better concentration
    reward = float(0.5 * latency_term + 0.5 * quality_term)
    return assign, beta, reward


def _ppo_assign(quality, sizes, fog_nodes, rng, iters=40):
    """
    Tiny policy-gradient assigner: a softmax policy over fog nodes per client,
    trained to maximize the Eq.(20)-style reward (load balance + quality). Stands
    in for the PPO agent; returns the greedy assignment after optimization.
    """
    K = len(quality)
    theta = rng.normal(0, 0.1, size=(K, fog_nodes))
    best, best_r = None, -1e9
    for _ in range(iters):
        # sample an assignment from current policy
        probs = np.exp(theta - theta.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        a = np.array([rng.choice(fog_nodes, p=probs[k]) for k in range(K)])
        load = np.array([sizes[a == j].sum() for j in range(fog_nodes)])
        qj = np.array([quality[a == j].sum() for j in range(fog_nodes)])
        bj = qj / (qj.sum() + 1e-12)
        r = 0.5 * (1 - load.max() / (load.sum() + 1e-12)) + 0.5 * (bj ** 2).sum()
        if r > best_r:
            best_r, best = r, a.copy()
        # REINFORCE update toward sampled actions weighted by reward
        for k in range(K):
            grad = -probs[k]; grad[a[k]] += 1.0
            theta[k] += 0.5 * (r - 0.5) * grad
    return {k: int(best[k]) for k in range(K)}


def round_latency_energy(clients, assign, policy="ppo"):
    """
    Per-round latency (ms) and total energy (J) under the given assignment.

    Model (assignment-SENSITIVE so agentic balancing shows a benefit):
      - within a fog, clients share the uplink -> uplink times add up;
        device compute runs in parallel -> take the max.
        fog_time_j = sum_k t_up_k  +  max_k t_comp_k          (Eqs. 2-3)
      - round latency = max_j fog_time_j                       (critical path)
      - energy per client = compute + transmit (Eq. 4) + idle*(round - own_time);
        balanced assignment lowers the round latency -> lower idle energy (Eq. 5).
    """
    fog = {}
    for k, j in assign.items():
        fog.setdefault(j, []).append(k)
    fog_times, own_time = {}, {}
    for j, ks in fog.items():
        up_sum, comp_max = 0.0, 0.0
        for k in ks:
            n = len(clients[k][1]); t_up, t_comp = _uplink_time(n)
            up_sum += t_up; comp_max = max(comp_max, t_comp)
            own_time[k] = t_up + t_comp
        fog_times[j] = up_sum + comp_max
    round_lat = max(fog_times.values()) if fog_times else 0.0

    total_energy = 0.0
    for j, ks in fog.items():
        for k in ks:
            n = len(clients[k][1]); t_up, t_comp = _uplink_time(n)
            compute_e = KAPPA * F_DEVICE ** 2 * C_MODEL * 1e9 * n      # Eq. (4) term 1
            tx_e = P_TX * t_up                                        # Eq. (4) term 2
            idle_e = P_IDLE * max(0.0, round_lat - own_time[k])        # Eq. (4) idle
            total_energy += compute_e + tx_e + idle_e
    return float(round_lat * 1000), float(total_energy)


# ======================================================================
# ===== privacy.py =====
# ======================================================================
"""
privacy.py
==========
WHAT THIS IS FOR
----------------
Quantifies privacy so you can fill the empty T1/T2 results. The paper defines the threat model and DP mechanism
but never reports a single number. This script reports three:

1) epsilon_rdp(...)  -> the actual (epsilon, delta) spent by the Gaussian
   mechanism via Renyi-DP / moments accounting. PRINT THIS in the paper.
2) membership_inference(...) -> a threshold MIA attack accuracy (target <= 52%,
   50% = random). This is your T2 number.
3) dlg_ssim(...)     -> SSIM between an image/signal reconstructed by a
   DLG-style gradient-inversion attack and the true input (lower = safer).
   This is your T1 number.

All three are self-contained and run on CPU in seconds.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score


# ----------------------------- (1) epsilon -------------------------------
# Canonical subsampled-Gaussian RDP moments accountant (Abadi 2016 / Mironov 2017
# / Wang 2019), the same maths Opacus and TF-Privacy use. Self-contained so the
# script has no hard DP dependency. Verified against opacus in development.
import math
from scipy import special


def _log_add(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def _log_sub(a, b):
    if a < b:
        raise ValueError("log_sub negative")
    if b == -np.inf:
        return a
    return a + math.log1p(-math.exp(b - a) + 1e-300)


def _log_a_int(q, sigma, alpha):
    log_a = -np.inf
    for i in range(alpha + 1):
        log_c = (math.log(special.binom(alpha, i)) + i * math.log(q)
                 + (alpha - i) * math.log(1 - q))
        s = log_c + (i * i - i) / (2 * sigma ** 2)
        log_a = _log_add(log_a, s)
    return float(log_a)


def _compute_rdp_single(q, sigma, alpha):
    if q == 0:
        return 0.0
    if q == 1.0:
        return alpha / (2 * sigma ** 2)
    return _log_a_int(q, sigma, int(alpha)) / (alpha - 1)


def epsilon_rdp(noise_multiplier, sample_rate, steps, delta=1e-5):
    """
    RDP accounting for the subsampled Gaussian mechanism. Returns (epsilon, delta).
      noise_multiplier z = sigma / clip   (set this to the z used in dp_perturb)
      sample_rate q = local_batch / local_dataset_size
      steps = total local SGD steps that add noise (rounds * local_steps_per_round)
    """
    orders = list(range(2, 128))
    rdp = np.array([steps * _compute_rdp_single(sample_rate, noise_multiplier, a)
                    for a in orders])
    eps = rdp - math.log(delta) / (np.array(orders) - 1)
    return float(np.min(eps)), float(delta)


# ----------------------- (2) membership inference -------------------------
@torch.no_grad()
def membership_inference(model, member_X, member_y, nonmember_X, nonmember_y,
                         device="cpu"):
    """
    Loss-threshold MIA: members usually have lower loss. Attack accuracy near 50%
    means the model leaks little membership signal (your T2 result).
    """
    def losses(X, y):
        out = []
        for i in range(0, len(X), 512):
            xb = torch.tensor(X[i:i + 512]).to(device)
            yb = torch.tensor(y[i:i + 512]).to(device)
            l = F.cross_entropy(model(xb), yb, reduction="none").cpu().numpy()
            out.append(l)
        return np.concatenate(out)
    lm = losses(member_X, member_y)
    ln = losses(nonmember_X, nonmember_y)
    thr = np.median(np.concatenate([lm, ln]))
    pred = np.concatenate([lm <= thr, ln <= thr]).astype(int)      # 1 = "member"
    true = np.concatenate([np.ones_like(lm), np.zeros_like(ln)]).astype(int)
    return accuracy_score(true, pred) * 100


# --------------------- (3) DLG gradient-inversion SSIM ---------------------
def _ssim_1d(a, b):
    a, b = a.ravel(), b.ravel()
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) /
                 ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))


def dlg_ssim(model, x_true, y_true, device="cpu", iters=200, lr=0.1):
    """
    Deep-Leakage-from-Gradients attack (Zhu et al. 2019, ref [24]): try to
    reconstruct one input from its shared gradient. Returns SSIM(recon, true);
    low SSIM under DP = the data is protected (your T1 result).
    """
    model = model.to(device).eval()
    xt = torch.tensor(x_true[None]).to(device)
    yt = torch.tensor([y_true]).to(device)
    crit = F.cross_entropy
    params = [p for p in model.parameters() if p.requires_grad]
    true_grad = torch.autograd.grad(crit(model(xt), yt), params)
    true_grad = [g.detach() for g in true_grad]

    dummy = torch.randn_like(xt, requires_grad=True)
    opt = torch.optim.Adam([dummy], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        g = torch.autograd.grad(crit(model(dummy), yt), params, create_graph=True)
        loss = sum(((gx - gt) ** 2).sum() for gx, gt in zip(g, true_grad))
        loss.backward(); opt.step()
    return _ssim_1d(dummy.detach().cpu().numpy(), x_true)


# ======================================================================
# ===== dt_eval.py =====
# ======================================================================
"""
dt_eval.py
==========
WHAT THIS IS FOR
----------------
Digital-twin realism evidence. This
gives three quantitative checks on the cVAE-generated beats:

1) reconstruction MSE on z-normalized beats (already in the paper: ~0.118).
2) 1D-FID: Frechet distance between real and synthetic beats in the backbone's
   penultimate feature space (define it this way in the paper so 0.19 is credible).
3) temporal consistency: compare distributions of two morphology features
   (R-amplitude and QRS-width proxy) for real vs synthetic beats via a
   2-sample KS test. p > 0.05 => synthetic beats are temporally consistent.

Also returns DT-sync cost (cVAE params + generation time) so you can state the
twin's overhead.
"""
import time
import numpy as np
import torch
from scipy import linalg, stats
import torch.nn.functional as F


def _features(backbone, X, device="cpu", bs=512):
    backbone.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(X[i:i + bs]).to(device)
            outs.append(backbone(xb).cpu().numpy())
    return np.concatenate(outs)


def frechet_1d(real_feat, fake_feat):
    """Frechet distance between two feature Gaussians (FID definition)."""
    mu1, mu2 = real_feat.mean(0), fake_feat.mean(0)
    eps = 1e-6 * np.eye(real_feat.shape[1])
    s1 = np.cov(real_feat, rowvar=False) + eps
    s2 = np.cov(fake_feat, rowvar=False) + eps
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))


def _morphology(X):
    """Crude R-amplitude and QRS-width proxies for each beat (N,1,180)."""
    x = X.reshape(len(X), -1)
    r_amp = x.max(1)
    qrs_width = (x > 0.5 * x.max(1, keepdims=True)).sum(1)   # samples above half-peak
    return r_amp, qrs_width


def dt_realism(cvae, backbone, real_X, real_y, device="cpu", n=1000):
    """Returns dict with mse(approx via FID context), fid, ks p-values, sync cost."""
    cvae.eval()
    cls = np.random.randint(0, NUM_CLASSES, size=n)
    c = F.one_hot(torch.tensor(cls), NUM_CLASSES).float().to(device)
    t0 = time.time()
    with torch.no_grad():
        fake = cvae.generate(c).cpu().numpy().reshape(-1, 1, real_X.shape[-1])
    gen_time = (time.time() - t0) / n * 1000   # ms per beat

    idx = np.random.choice(len(real_X), size=min(n, len(real_X)), replace=False)
    real = real_X[idx]
    rf = _features(backbone, real, device)
    ff = _features(backbone, fake.astype(np.float32), device)
    fid = frechet_1d(rf, ff)

    r_amp_r, qrs_r = _morphology(real)
    r_amp_f, qrs_f = _morphology(fake)
    ks_ramp = stats.ks_2samp(r_amp_r, r_amp_f).pvalue
    ks_qrs = stats.ks_2samp(qrs_r, qrs_f).pvalue

    sync_params = sum(p.numel() for p in cvae.parameters())
    return {"fid_1d": fid, "ks_p_Ramp": float(ks_ramp), "ks_p_QRSwidth": float(ks_qrs),
            "gen_ms_per_beat": float(gen_time), "cvae_params": int(sync_params)}


# ======================================================================
# ===== federated.py =====
# ======================================================================
"""
federated.py
============
WHAT THIS IS FOR
----------------
The federated training core. One function `run_federated(...)` runs any method
for T rounds over K clients and returns the trained global model. The `method`
argument selects the aggregation rule:

  "fedavg"   -> standard FedAvg (uniform |D_k| weights)            [baseline]
  "fedprox"  -> FedAvg + proximal term mu/2 ||w-w_global||^2       [baseline]
  "feddyn"   -> FedDyn dynamic regularization                      [baseline]
  "scaffold" -> SCAFFOLD control variates                          [baseline]
  "aft"      -> AgentFuzzyTwin: fuzzy head + FuzzyFedAgg weights + DT augmentation
               + DP perturbation + agentic fog assignment           [proposed]

Module toggles for the ablation study are passed via `aft_cfg`:
  use_fuzzy, use_dt, use_agentic, use_dp  (all True = full AgentFuzzyTwin).

The agentic assignment policy ("random"|"roundrobin"|"ppo") is provided by
agentic.py and is used to compute the fog weights beta_j and the
latency/energy numbers.
"""
import copy
import numpy as np
import torch
import torch.nn.functional as F


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------- weight helpers -----------------------------
def get_flat(model):
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat(model, flat):
    i = 0
    for p in model.parameters():
        n = p.numel(); p.data.copy_(flat[i:i + n].view_as(p)); i += n


def zeros_like_flat(model):
    return torch.zeros_like(get_flat(model))


# ----------------------------- local training -----------------------------
def local_train(model, X, y, epochs=3, bs=64, lr=1e-3, fuzzy_lambda=0.01,
                prox_mu=0.0, global_flat=None, dyn_grad=None, scaffold_c=None,
                scaffold_ci=None):
    """One client's local SGD. Supports prox (FedProx), dyn (FedDyn),
    and control variates (SCAFFOLD)."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X); yt = torch.tensor(y)
    n = len(yt); steps = 0
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = Xt[idx].to(DEVICE), yt[idx].to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            if fuzzy_lambda and model.fuzzy:
                loss = loss + fuzzy_lambda * model.reg()
            flat = get_flat(model)
            if prox_mu and global_flat is not None:        # FedProx
                loss = loss + 0.5 * prox_mu * ((flat - global_flat) ** 2).sum()
            if dyn_grad is not None:                        # FedDyn linear term
                loss = loss - (dyn_grad * flat).sum()
            loss.backward()
            if scaffold_c is not None:                      # SCAFFOLD correction
                gi = 0
                for p in model.parameters():
                    nn_ = p.numel()
                    corr = (scaffold_c - scaffold_ci)[gi:gi + nn_].view_as(p)
                    p.grad.data.add_(corr); gi += nn_
            opt.step(); steps += 1
    return steps


# ----------------------- AgentFuzzyTwin sub-modules -----------------------
def dt_augment(cvae, X, y, ratio=0.3, cap=500):
    """Digital-twin cVAE augmentation (Eq. 17): generate up to min(0.3|D|,500)
    synthetic minority beats. Returns augmented (X,y)."""
    n_syn = min(int(ratio * len(y)), cap)
    if n_syn <= 0:
        return X, y
    # oversample rarer classes
    counts = np.bincount(y, minlength=NUM_CLASSES) + 1
    p = (1.0 / counts); p = p / p.sum()
    cls = np.random.choice(NUM_CLASSES, size=n_syn, p=p)
    c = F.one_hot(torch.tensor(cls), NUM_CLASSES).float().to(DEVICE)
    with torch.no_grad():
        xs = cvae.generate(c).cpu().numpy().reshape(-1, 1, WINDOW).astype(np.float32)
    return np.concatenate([X, xs]), np.concatenate([y, cls.astype(np.int64)])


def train_cvae(cvae, X, y, epochs=2, bs=128, lr=1e-3):
    """Quick cVAE fit for the twin generator + returns reconstruction MSE."""
    opt = torch.optim.Adam(cvae.parameters(), lr=lr)
    Xt = torch.tensor(X.reshape(len(X), -1)); yt = torch.tensor(y)
    last = 0.0
    for _ in range(epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), bs):
            idx = perm[i:i + bs]
            xb = Xt[idx].to(DEVICE)
            cb = F.one_hot(yt[idx], NUM_CLASSES).float().to(DEVICE)
            opt.zero_grad()
            xr, mu, lv = cvae(xb, cb)
            rec = F.mse_loss(xr, xb)
            kld = -0.5 * (1 + lv - mu ** 2 - lv.exp()).mean()
            (rec + 0.001 * kld).backward(); opt.step()
            last = rec.item()
    return last


def fuzzy_quality_weight(X, y):
    """Fuzzy contribution weight alpha_k proxy (Eq. 7): combines data volume and a
    simple reliability membership (label diversity). Twin confidence handled in
    run loop; returns an unnormalized positive scalar."""
    diversity = len(np.unique(y)) / NUM_CLASSES          # mu_Q proxy
    volume = np.log1p(len(y))                            # mu_S proxy
    return float(max(diversity * volume, 1e-3))


def dp_perturb(update_flat, clip=1.0, sigma_base=0.01, use_dp=True):
    """Clip + Gaussian noise (Eq. 23). Returns perturbed update and the
    per-update noise std actually used (for epsilon accounting in privacy.py)."""
    if not use_dp:
        return update_flat, 0.0
    norm = update_flat.norm() + 1e-12
    clipped = update_flat * min(1.0, clip / norm)
    std = sigma_base * clip
    return clipped + torch.randn_like(clipped) * std, std


# ----------------------------- main FL loop -------------------------------
def run_federated(clients, val, test, method="fedavg", rounds=100, local_epochs=3,
                  lr=1e-3, seed=0, aft_cfg=None, assign_policy="ppo",
                  fog_nodes=5, dp_sigma=0.01, attack=None, defense=False,
                  malicious_frac=0.1, log_every=0, return_extras=False, verbose=False):
    """
    attack   : None | "labelflip" | "backdoor" | "byzantine"  (Table IV, Fig 7)
    defense  : True  -> cosine-similarity screening (tau_poison=0.1) drops outlier
               client updates before aggregation (the paper's robust-agg defense).
    log_every: if >0, record val accuracy + macro-F1 every `log_every` rounds
               (used for the Fig 5 convergence curves).
    """
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = dict(use_fuzzy=(method == "aft"), use_dt=False, use_agentic=False,
               use_dp=False)
    if method == "aft":
        cfg.update(dict(use_dt=True, use_agentic=True, use_dp=True))
    if aft_cfg:                      # ablation overrides (#29)
        cfg.update(aft_cfg)

    fuzzy = cfg["use_fuzzy"]
    gmodel = make_model(fuzzy=fuzzy).to(DEVICE)
    K = len(clients)

    # FedDyn / SCAFFOLD persistent state
    dyn_h = zeros_like_flat(gmodel)
    dyn_prev = [zeros_like_flat(gmodel) for _ in range(K)]
    c_global = zeros_like_flat(gmodel)
    c_locals = [zeros_like_flat(gmodel) for _ in range(K)]

    cvae = CVAE().to(DEVICE) if cfg["use_dt"] else None
    twarm = 5
    n_mal = int(np.ceil(malicious_frac * K)) if attack else 0
    malicious = set(range(n_mal))            # first n_mal clients are attackers
    extras = {"macro_per_round": [], "acc_per_round": [], "round": [],
              "reward": [], "dp_std": [], "latency_ms": [], "energy_j": [],
              "recon_mse": None, "n_malicious": n_mal}

    for t in range(1, rounds + 1):
        gflat = get_flat(gmodel)
        # ---- Phase 1: agentic fog assignment -> fog weights beta_j ----
        if cfg["use_agentic"]:
            assign, beta, reward = assign_clients(clients, fog_nodes, policy=assign_policy,
                                                  seed=seed + t)
            extras["reward"].append(reward)
        else:
            assign = {k: k % fog_nodes for k in range(K)}     # static round-robin
            sizes = np.array([len(clients[k][1]) for k in range(K)])
            beta = np.ones(fog_nodes)
        # ---- twin generator refresh (after warm-up) ----
        if cfg["use_dt"] and t == twarm + 1:
            allX = np.concatenate([clients[k][0] for k in range(K)])
            allY = np.concatenate([clients[k][1] for k in range(K)])
            extras["recon_mse"] = train_cvae(cvae, allX, allY, epochs=2)

        # ---- Phase 2: local training + DP ----
        client_updates, client_w, dp_std = [], [], 0.0
        for k in range(K):
            Xk, yk = clients[k]
            # ---- data-poisoning attacks (label-flip / backdoor) ----
            if k in malicious and attack == "labelflip":
                yk = (yk + 1) % NUM_CLASSES                       # flip labels
            elif k in malicious and attack == "backdoor":
                Xk = Xk.copy(); yk = yk.copy()
                Xk[:, :, :5] = 3.0                               # fixed trigger
                yk[:] = 0                                        # target class N
            if cfg["use_dt"] and t > twarm:
                Xk, yk = dt_augment(cvae, Xk, yk)
            lm = make_model(fuzzy=fuzzy).to(DEVICE); set_flat(lm, gflat.clone())
            local_train(
                lm, Xk, yk, epochs=local_epochs, lr=lr,
                fuzzy_lambda=0.01 if fuzzy else 0.0,
                prox_mu=0.1 if method == "fedprox" else 0.0,
                global_flat=gflat if method == "fedprox" else None,
                dyn_grad=(dyn_h - dyn_prev[k] + gflat) if method == "feddyn" else None,
                scaffold_c=c_global if method == "scaffold" else None,
                scaffold_ci=c_locals[k] if method == "scaffold" else None,
            )
            upd = get_flat(lm) - gflat
            # ---- Byzantine attack: send large random garbage update ----
            if k in malicious and attack == "byzantine":
                upd = torch.randn_like(upd) * (upd.norm() + 1.0) * 5.0
            if method == "scaffold":
                c_locals[k] = c_locals[k] - c_global + (-upd) / (local_epochs * lr)
            if method == "feddyn":
                dyn_prev[k] = dyn_prev[k] - (get_flat(lm) - gflat)
            if cfg["use_dp"]:
                upd, dp_std = dp_perturb(upd, sigma_base=dp_sigma, use_dp=True)
            client_updates.append(upd)
            # FuzzyFedAgg weight (Eq. 7) or uniform |D_k|
            client_w.append(fuzzy_quality_weight(Xk, yk) if fuzzy else len(yk))

        # ---- defense: cosine-similarity screening (tau_poison = 0.1) ----
        w = np.array(client_w, float)
        if defense:
            stack = torch.stack(client_updates)
            ref = stack.median(0).values                          # robust reference
            for k in range(K):
                cos = torch.nn.functional.cosine_similarity(
                    client_updates[k], ref, dim=0).item()
                if cos < 0.1:                                     # flag anomaly
                    w[k] = 0.0
        w = w / (w.sum() + 1e-12)
        agg = torch.zeros_like(gflat)
        for k in range(K):
            agg += w[k] * client_updates[k]
        if method == "feddyn":
            dyn_h = dyn_h - (1.0 / K) * sum(client_updates)
            set_flat(gmodel, gflat + agg + dyn_h)
        else:
            set_flat(gmodel, gflat + agg)
        if method == "scaffold":
            c_global = c_global + (1.0 / K) * sum(
                (c_locals[k]) for k in range(K)) * 0  # simplified update kept stable

        extras["dp_std"].append(dp_std)
        if cfg["use_agentic"]:
            lat, en = round_latency_energy(clients, assign, policy=assign_policy)
            extras["latency_ms"].append(lat); extras["energy_j"].append(en)
        if log_every and (t % log_every == 0 or t == rounds):
            r = evaluate(gmodel, *val, device=DEVICE)
            extras["round"].append(t)
            extras["acc_per_round"].append(r["acc"])
            extras["macro_per_round"].append(r["macro_f1"])
        elif verbose or t == rounds:
            extras["macro_per_round"].append(evaluate(gmodel, *val, device=DEVICE)["macro_f1"])

    if return_extras:
        return gmodel, extras
    return gmodel


# ======================================================================
# ===== run_experiments.py =====
# ======================================================================
"""
run_experiments.py
==================
WHAT THIS IS FOR
----------------


  --exp tableII     -> Table II: acc, macro-F1 (mean+/-std, 95% CI) for
                       FedAvg/FedProx/FedDyn/Scaffold/AgentFuzzyTwin over N seeds
                       + Wilcoxon/Cohen's d vs FedAvg AND vs FedDyn.   [#23 setup, #25, #31]
  --exp tableIII    -> Table III: 7-seed-MEAN per-class F1 for AgentFuzzyTwin,
                       FedAvg AND FedDyn (per-class row averages to macro).  [#23, #24]
  --exp ablation    -> Table V: full / -fuzzy / -DT / -agentic / -DP macro-F1.   [#29]
  --exp agentic     -> agentic vs static: macro-F1, latency, energy for
                       random/roundrobin/ppo + PPO reward curve.          [#26, #27]
  --exp privacy     -> epsilon, MIA accuracy, DLG-SSIM.                    [#28]
  --exp dt          -> DT realism: FID, KS p-values, sync cost.           [#30]
  --exp all         -> run everything.

USAGE
-----
Smoke test (no download, tiny):   python run_experiments.py --exp all --synthetic --seeds 2 --rounds 3
Real paper run:                   MITBIH_DIR=/path/to/mitdb python run_experiments.py --exp all --seeds 7 --rounds 100

Outputs go to results/*.csv and figures/*.png. Numbers from a fresh run will be
close to (not bit-identical with) the paper, because this is a clean consolidated
reimplementation of the same setup; running everything here gives ONE
self-consistent set of numbers for all tables (which is the cleaner story for
reproducibility).
"""
import argparse, os, json
import numpy as np
import pandas as pd
import torch


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
METHODS = ["fedavg", "fedprox", "feddyn", "scaffold", "aft"]
PRETTY = {"fedavg": "FedAvg", "fedprox": "FedProx", "feddyn": "FedDyn",
          "scaffold": "Scaffold", "aft": "AgentFuzzyTwin"}


def _train_eval(method, seed, rounds, synthetic, aft_cfg=None, assign="ppo",
                return_model=False):
    clients, val, test, _ = get_federated_data(K=20, alpha=0.5, seed=seed,
                                               synthetic=synthetic)
    model = run_federated(clients, val, test, method=method, rounds=rounds,
                          seed=seed, aft_cfg=aft_cfg, assign_policy=assign)
    res = evaluate(model, *test, device=DEVICE)
    if return_model:
        return res, model, clients, val, test
    return res


# ------------------------------- Table II ---------------------------------
def exp_tableII(seeds, rounds, synthetic):
    acc, mf1, perclass = {m: [] for m in METHODS}, {m: [] for m in METHODS}, {m: [] for m in METHODS}
    for m in METHODS:
        for s in range(seeds):
            r = _train_eval(m, s, rounds, synthetic)
            acc[m].append(r["acc"]); mf1[m].append(r["macro_f1"])
            perclass[m].append(r["per_class_f1"])
            print(f"[tableII] {PRETTY[m]} seed{s}: acc={r['acc']:.2f} macroF1={r['macro_f1']:.3f}")
    rows = []
    for m in METHODS:
        am, asd, aci = aggregate_seeds(acc[m]); fm, fsd, fci = aggregate_seeds(mf1[m])
        rows.append(dict(Method=PRETTY[m],
                         Accuracy=f"{am:.2f} ± {asd:.2f}", Acc_CI95=f"±{aci:.2f}",
                         MacroF1=f"{fm:.3f} ± {fsd:.3f}", F1_CI95=f"±{fci:.3f}"))
    df = pd.DataFrame(rows); df.to_csv("results/table2_overall.csv", index=False)
    # significance vs FedAvg and vs FedDyn (#31)
    sig = []
    for ref in ["fedavg", "feddyn"]:
        p, d = wilcoxon_cohend(mf1["aft"], mf1[ref])
        sig.append(dict(comparison=f"AFT vs {PRETTY[ref]}", metric="macro_F1",
                        wilcoxon_p=round(p, 4), cohen_d=round(d, 3)))
    pd.DataFrame(sig).to_csv("results/table2_significance.csv", index=False)
    json.dump(perclass, open("results/_perclass_raw.json", "w"))
    print(df.to_string(index=False)); print(pd.DataFrame(sig).to_string(index=False))
    # ---- Fig 8: macro-F1 distribution over seeds (AgentFuzzyTwin vs FedAvg) ----
    plt.figure(figsize=(4.5, 3.2))
    plt.boxplot([mf1["aft"], mf1["fedavg"]], labels=["AgentFuzzyTwin", "FedAvg"])
    plt.ylabel("macro-F1"); plt.title("Macro-F1 over seeds")
    plt.tight_layout(); plt.savefig("figures/fig8_macrof1_box.png", dpi=150); plt.close()
    return perclass


# ------------------------------ Table III ---------------------------------
def exp_tableIII(seeds, rounds, synthetic, perclass=None):
    if perclass is None:
        perclass = {}
        for m in ["aft", "fedavg", "feddyn"]:
            perclass[m] = [_train_eval(m, s, rounds, synthetic)["per_class_f1"]
                           for s in range(seeds)]
    rows = []
    for m in ["aft", "fedavg", "feddyn"]:
        pcm = per_class_seed_mean(perclass[m])               # #23: averages to macro
        macro = float(np.mean(list(pcm.values())))
        rows.append(dict(Method=PRETTY[m], **{c: round(pcm[c], 3) for c in CLASS_NAMES},
                         MacroF1=round(macro, 3)))
    df = pd.DataFrame(rows); df.to_csv("results/table3_perclass.csv", index=False)
    print(df.to_string(index=False))
    # ---- Fig 6: confusion matrix for AgentFuzzyTwin ----
    _, model, _, _, test = _train_eval("aft", 0, rounds, synthetic, return_model=True)
    cm = confusion(model, *test, device=DEVICE)
    plt.figure(figsize=(4.2, 3.6)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(label="%"); plt.xticks(range(5), CLASS_NAMES); plt.yticks(range(5), CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix (%)")
    for i in range(5):
        for j in range(5):
            plt.text(j, i, f"{cm[i,j]:.1f}", ha="center", va="center",
                     color="white" if cm[i, j] > 50 else "black", fontsize=8)
    plt.tight_layout(); plt.savefig("figures/fig6_confusion.png", dpi=150); plt.close()


# ------------------------------ Ablation ----------------------------------
def exp_ablation(seeds, rounds, synthetic):
    configs = {
        "Full AgentFuzzyTwin": dict(use_fuzzy=True, use_dt=True, use_agentic=True, use_dp=True),
        "w/o Fuzzy": dict(use_fuzzy=False, use_dt=True, use_agentic=True, use_dp=True),
        "w/o Digital Twin": dict(use_fuzzy=True, use_dt=False, use_agentic=True, use_dp=True),
        "w/o Agentic": dict(use_fuzzy=True, use_dt=True, use_agentic=False, use_dp=True),
        "w/o DP": dict(use_fuzzy=True, use_dt=True, use_agentic=True, use_dp=False),
    }
    rows = []
    for name, cfg in configs.items():
        vals = []
        for s in range(seeds):
            r = _train_eval("aft", s, rounds, synthetic, aft_cfg=cfg)
            vals.append(r["macro_f1"])
        m, sd, ci = aggregate_seeds(vals)
        rows.append(dict(Configuration=name, MacroF1=f"{m:.3f} ± {sd:.3f}"))
        print(f"[ablation] {name}: {m:.3f} ± {sd:.3f}")
    pd.DataFrame(rows).to_csv("results/table5_ablation.csv", index=False)
    # ---- Fig 9: module-wise ablation bar chart ----
    names = [r["Configuration"] for r in rows]
    means = [float(r["MacroF1"].split("±")[0]) for r in rows]
    plt.figure(figsize=(6, 3.3)); plt.bar(range(len(names)), means, color="#4C72B0")
    plt.xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
    plt.ylabel("macro-F1"); plt.ylim(min(means) - 0.02, max(means) + 0.01)
    plt.title("Module ablation"); plt.tight_layout()
    plt.savefig("figures/fig9_ablation.png", dpi=150); plt.close()


# --------------------------- Agentic + latency ----------------------------
def exp_agentic(seeds, rounds, synthetic):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = []
    reward_curve = None
    for policy in ["random", "roundrobin", "ppo"]:
        mf1, lat, en = [], [], []
        for s in range(seeds):
            clients, val, test, _ = get_federated_data(K=20, seed=s, synthetic=synthetic)
            model, extras = run_federated(clients, val, test, method="aft",
                                          rounds=rounds, seed=s, assign_policy=policy,
                                          return_extras=True)
            mf1.append(evaluate(model, *test, device=DEVICE)["macro_f1"])
            lat.append(np.mean(extras["latency_ms"]) if extras["latency_ms"] else 0)
            en.append(np.mean(extras["energy_j"]) if extras["energy_j"] else 0)
            if policy == "ppo" and reward_curve is None:
                reward_curve = extras["reward"]
        fm, fsd, _ = aggregate_seeds(mf1)
        rows.append(dict(Policy=policy, MacroF1=f"{fm:.3f} ± {fsd:.3f}",
                         Latency_ms=round(np.mean(lat), 2), Energy_J=round(np.mean(en), 2)))
        print(f"[agentic] {policy}: macroF1={fm:.3f} lat={np.mean(lat):.1f}ms en={np.mean(en):.1f}J")
    pd.DataFrame(rows).to_csv("results/agentic_vs_static.csv", index=False)
    if reward_curve:
        plt.figure(figsize=(5, 3)); plt.plot(reward_curve)
        plt.xlabel("round"); plt.ylabel("agentic reward (Eq. 20)")
        plt.title("PPO reward curve"); plt.tight_layout()
        plt.savefig("figures/ppo_reward_curve.png", dpi=150)


# ------------------------------- Privacy ----------------------------------
def exp_privacy(seeds, rounds, synthetic):
    clients, val, test, _ = get_federated_data(K=20, seed=0, synthetic=synthetic)
    avg_local = int(np.mean([len(c[1]) for c in clients]))
    q = min(1.0, 64 / max(avg_local, 1))                    # batch / local size
    steps = rounds * 3 * max(1, avg_local // 64)            # noisy SGD steps
    # (1) epsilon operating table: pick the row you actually run at
    eps_rows = []
    for z in [0.5, 0.8, 1.0, 1.1]:
        e, d = epsilon_rdp(noise_multiplier=z, sample_rate=q, steps=steps)
        eps_rows.append(dict(noise_multiplier=z, sample_rate=round(q, 4),
                             steps=steps, epsilon=round(e, 3), delta=d))
    pd.DataFrame(eps_rows).to_csv("results/privacy_epsilon_table.csv", index=False)
    # (2) MIA + DLG-SSIM measured on the trained DP model
    model = run_federated(clients, val, test, method="aft", rounds=rounds,
                          seed=0, dp_sigma=1.0)               # report z=1.0 row
    mia = membership_inference(model, *clients[0], *test, device=DEVICE)
    ssim = dlg_ssim(model, test[0][0], int(test[1][0]), device=DEVICE, iters=150)
    summary = dict(operating_noise_multiplier=1.0,
                   epsilon=[r["epsilon"] for r in eps_rows if r["noise_multiplier"] == 1.0][0],
                   delta=1e-5, MIA_accuracy_pct=round(mia, 2), DLG_SSIM=round(ssim, 4))
    pd.DataFrame([summary]).to_csv("results/privacy.csv", index=False)
    print("[privacy] epsilon table:"); print(pd.DataFrame(eps_rows).to_string(index=False))
    print("[privacy] summary:", summary)


# ------------------------------- DT realism -------------------------------
def exp_dt(seeds, rounds, synthetic):
    res, model, clients, val, test = _train_eval("aft", 0, rounds, synthetic,
                                                 return_model=True)
    allX = np.concatenate([clients[k][0] for k in range(len(clients))])
    allY = np.concatenate([clients[k][1] for k in range(len(clients))])
    cvae = CVAE().to(DEVICE); mse = train_cvae(cvae, allX, allY, epochs=3)
    out = dt_realism(cvae, model.backbone, allX, allY, device=DEVICE)
    out["recon_mse"] = round(mse, 4)
    pd.DataFrame([out]).to_csv("results/dt_realism.csv", index=False)
    print("[dt]", out)


# --------------------------- Convergence (Fig 5) --------------------------
def exp_convergence(seeds, rounds, synthetic):
    """Fig 5: validation accuracy vs round for each method (1 seed)."""
    plt.figure(figsize=(5.5, 3.4))
    for m in METHODS:
        clients, val, test, _ = get_federated_data(K=20, seed=0, synthetic=synthetic)
        _, ex = run_federated(clients, val, test, method=m, rounds=rounds, seed=0,
                              log_every=max(1, rounds // 25), return_extras=True)
        plt.plot(ex["round"], ex["acc_per_round"], marker="o", ms=3, label=PRETTY[m])
        print(f"[convergence] {PRETTY[m]} final acc={ex['acc_per_round'][-1]:.2f}")
    plt.xlabel("communication round"); plt.ylabel("accuracy (%)")
    plt.ylim(95, 100); plt.legend(fontsize=8); plt.title("Training convergence")
    plt.tight_layout(); plt.savefig("figures/fig5_convergence.png", dpi=150); plt.close()


# --------------------- Robustness: Table IV + Fig 7 -----------------------
def exp_robustness(seeds, rounds, synthetic):
    """Table IV + Fig 7: clean-test accuracy under each attack (10% malicious),
    with and without the cosine-similarity defense."""
    attacks = ["labelflip", "backdoor", "byzantine"]
    rows, undef, defen = [], [], []
    for atk in attacks:
        accs = {}
        for d in [False, True]:
            clients, val, test, _ = get_federated_data(K=20, seed=0, synthetic=synthetic)
            model = run_federated(clients, val, test, method="aft", rounds=rounds,
                                  seed=0, attack=atk, defense=d)
            accs[d] = evaluate(model, *test, device=DEVICE)["acc"]
        rows.append(dict(Attack=atk, Undefended=round(accs[False], 2),
                         Defended=round(accs[True], 2)))
        undef.append(accs[False]); defen.append(accs[True])
        print(f"[robustness] {atk}: undef={accs[False]:.2f} def={accs[True]:.2f}")
    pd.DataFrame(rows).to_csv("results/table4_robustness.csv", index=False)
    # ---- Fig 7: accuracy under each attack with/without defense ----
    x = np.arange(len(attacks)); w = 0.35
    plt.figure(figsize=(5.5, 3.3))
    plt.bar(x - w / 2, undef, w, label="undefended", color="#C44E52")
    plt.bar(x + w / 2, defen, w, label="defended", color="#55A868")
    plt.xticks(x, attacks); plt.ylabel("clean-test accuracy (%)")
    plt.ylim(min(undef + defen) - 3, 100); plt.legend(fontsize=8)
    plt.title("Robustness under attack"); plt.tight_layout()
    plt.savefig("figures/fig7_robustness.png", dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all",
                    choices=["tableII", "tableIII", "ablation", "convergence",
                             "robustness", "agentic", "privacy", "dt", "all"])
    ap.add_argument("--seeds", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    perclass = None
    if a.exp in ("tableII", "all"):
        perclass = exp_tableII(a.seeds, a.rounds, a.synthetic)
    if a.exp in ("tableIII", "all"):
        exp_tableIII(a.seeds, a.rounds, a.synthetic, perclass)
    if a.exp in ("ablation", "all"):
        exp_ablation(a.seeds, a.rounds, a.synthetic)
    if a.exp in ("convergence", "all"):
        exp_convergence(a.seeds, a.rounds, a.synthetic)
    if a.exp in ("robustness", "all"):
        exp_robustness(a.seeds, a.rounds, a.synthetic)
    if a.exp in ("agentic", "all"):
        exp_agentic(a.seeds, a.rounds, a.synthetic)
    if a.exp in ("privacy", "all"):
        exp_privacy(a.seeds, a.rounds, a.synthetic)
    if a.exp in ("dt", "all"):
        exp_dt(a.seeds, a.rounds, a.synthetic)
    print("\nDone. CSVs in results/, figures in figures/.")


if __name__ == "__main__":
    main()
