"""
aft/fed.py -- federated training engine (all methods share this code).

Speed: all K clients train IN PARALLEL on one GPU with torch.func.vmap over stacked
client parameters (the model is tiny, so a per-client python loop would leave the
GPU idle). Every client runs the same number of local SGD steps per round
(`local_steps`); with equal steps FedNova's normalisation is the identity, so the
objective-inconsistency issue it fixes does not arise.

Local algorithms (cfg.method)
  fedavg   : plain local SGD
  fedprox  : + mu/2 ||w - w_g||^2                                  (Li et al., 2020)
  scaffold : gradient correction g + c - c_k, option-II control variates
             c_k+ = c_k - c + (w_g - w_k)/(tau*lr),  c += mean_k(c_k+ - c_k)
             (Karimireddy et al., 2020). The first version multiplied the server
             update by 0 and never reset it, so SCAFFOLD collapsed to 83.97 % there.
  feddyn   : L_k(w) - <g_k, w> + a/2 ||w - w_g||^2 ; g_k -= a (w_k - w_g);
             h -= a * mean_k(w_k - w_g); w_g = mean_k(w_k) - h/a     (Acar et al., 2021)
  moon     : + mu * model-contrastive loss on features (Li et al., 2021)

Server weighting (cfg.agg) -- see fuzzyagg.py
  size | uniform | fuzzy (FuzzyFedAgg) | crisp_linear | crisp_threshold |
  softmax_rel | fedadp | ida ;  cfg.rule_aware=True adds per-rule weights for the
  fuzzy head.  Any local algorithm can be combined with any weighting, which gives
  the "plug-in" experiments (e.g. FedProx + FuzzyFedAgg).

Hooks used by later modules: cfg.participation(t, K) -> bool mask (agentic engine),
twin (digital-twin augmentation + confidence), dp (DP-SGD).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .model import Classifier, federated_kmeans
from . import metrics as MET
from . import fuzzyagg as FA

RULE_SUFFIXES = ("centers", "log_sigma", "A", "b")


@dataclass
class FedConfig:
    method: str = "fedavg"
    agg: str = "size"
    rule_aware: bool = False
    head: str = "softmax"            # softmax | tsk  (head on CNN features)
    twin_head: Optional[str] = None  # None | tsk | linear | mlp  (head on twin semantic features)
    M_twin: int = 8
    tsk_mode: str = "htsk"
    M: int = 16
    use_rr: bool = True
    rounds: int = 100
    local_steps: int = 50
    batch: int = 64
    lr: float = 0.01                 # chosen on DS1 folds (config D)
    momentum: float = 0.9
    weight_decay: float = 0.0
    prox_mu: float = 0.01
    dyn_alpha: float = 0.01
    moon_mu: float = 1.0
    moon_tau: float = 0.5
    fuzzy_lambda: float = 0.01
    loss: str = "cw"                 # ce | bal (local-prior logit adjustment) | cw (class-weighted)
    twin_conf: bool = False          # use twin confidence T_k in the weighting (mu_T)
    dp_z: Optional[float] = None     # DP-SGD noise multiplier (None = no DP)
    dp_clip: float = 1.0             # per-example L2 clipping bound C
    dp_delta: float = 1e-5
    dp_aux_z: float = 2.0            # noise multiplier of the one-shot feature-statistics release
    attack: Optional[str] = None     # model poisoning: sign_flip | scaling | alie
    attack_frac: float = 0.2
    defense: Optional[str] = None    # None | cosine (first version) | median | fuzzy_robust
    sigma_r: float = 1.0             # width of the update-deviation membership (fuzzy_robust)
    pretrain: Optional[str] = None   # "public": pre-train centrally on public INCART + SVDB first
    pretrain_epochs: int = 3
    trainable: Optional[str] = None  # "last": train only backbone.fc + RR branch + heads (rest frozen)
    scheduler: Optional[str] = None  # fog orchestration: random | round_robin | greedy | agent
    fog_scenario: str = "normal"     # normal | drift | failures
    sigma_q: float = 0.30            # graded: a client with R=0.7 keeps ~60% trust (no exclusion)
    sigma_s: float = 0.5
    sigma_t: float = 0.3
    mu_floor: float = 0.05
    tsk_init: str = "fedkmeans"      # fedkmeans | random
    seed: int = 0
    eval_every: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    participation: Optional[Callable] = field(default=None, repr=False)
    twin: Optional[object] = field(default=None, repr=False)
    dp: Optional[object] = field(default=None, repr=False)

    def public(self):
        d = asdict(self)
        for k in ("participation", "twin", "dp"):
            d[k] = None if getattr(self, k) is None else type(getattr(self, k)).__name__
        return d


# ------------------------------------------------------------------- data on device
class Packed:
    """Client beats padded into (K, Nmax, ...) tensors on the device."""
    def __init__(self, sets, device):
        self.K = len(sets)
        n = [len(s) for s in sets]
        N, C, W = max(n), sets[0].X.shape[1], sets[0].X.shape[-1]
        self.X = torch.zeros(self.K, N, C, W)
        self.R = torch.zeros(self.K, N, sets[0].rr.shape[1])
        self.Y = torch.zeros(self.K, N, dtype=torch.long)
        for k, s in enumerate(sets):
            self.X[k, :n[k]] = torch.from_numpy(s.X)
            self.R[k, :n[k]] = torch.from_numpy(s.rr)
            self.Y[k, :n[k]] = torch.from_numpy(s.y)
        self.X, self.R, self.Y = self.X.to(device), self.R.to(device), self.Y.to(device)
        self.n = torch.tensor(n, device=device)
        self.n_np = np.array(n)

    def sample(self, B, gen):
        idx = (torch.rand(self.K, B, generator=gen, device=self.n.device) * self.n[:, None]).long()
        ar = torch.arange(self.K, device=self.n.device)[:, None]
        return self.X[ar, idx], self.R[ar, idx], self.Y[ar, idx]


def _stack(p, K):
    return {k: v.detach().unsqueeze(0).repeat(K, *[1] * v.dim()).clone() for k, v in p.items()}


def _zeros_like(p):
    return {k: torch.zeros_like(v) for k, v in p.items()}


def _flat(d, keys):
    return torch.cat([d[k].reshape(d[k].shape[0], -1) for k in keys], 1)


# ------------------------------------------------------------------------ trainer
class FedTrainer:
    def __init__(self, cfg: FedConfig, clients, client_val, test, public=None):
        self.cfg = cfg
        assert cfg.pretrain is None or public is not None, "pretrain='public' needs the public BeatSet"
        dev = cfg.device
        # Reproducibility: same seed + same config -> same result on the same GPU type.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
        self.gen = torch.Generator(device=dev); self.gen.manual_seed(cfg.seed)
        self.model = Classifier(cfg.head, cfg.M, cfg.use_rr, cfg.tsk_mode, norm="gn",
                                in_ch=clients[0].X.shape[1], twin_head=cfg.twin_head,
                                M_twin=cfg.M_twin).to(dev)
        if cfg.dp_z is not None:
            assert cfg.method == "fedavg" and cfg.agg in ("size", "uniform") and not cfg.rule_aware, \
                "DP mode: fedavg with size/uniform weights, no rule-aware statistics (see privacy.py)"
            cfg.tsk_init = "random"                  # no data-dependent k-means initialisation
        if cfg.twin_head is not None:
            assert clients[0].rr.shape[1] >= 10, "twin_head needs the twin protocol (spec twin=True)"
            # standardisation of the 6 twin features from pooled client sums (sum, sum of squares, n)
            Zs = [c.rr[:, 4:10].astype(np.float64) for c in clients]
            n = sum(len(z) for z in Zs); s1 = sum(z.sum(0) for z in Zs); s2 = sum((z ** 2).sum(0) for z in Zs)
            if cfg.dp_z is not None:                 # Gaussian release; features are in [0, log 21]
                rng = np.random.default_rng(cfg.seed + 777)
                b = np.log(21.0); sens = np.sqrt(6 * b ** 2 + 6 * b ** 4)
                s1 = s1 + rng.normal(0, cfg.dp_aux_z * sens, (len(Zs), 6)).sum(0)
                s2 = s2 + rng.normal(0, cfg.dp_aux_z * sens, (len(Zs), 6)).sum(0)
            mu = s1 / n; sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 1e-8))
            if cfg.pretrain == "public":             # statistics of PUBLIC data: no privacy cost
                Zp = public.rr[:, 4:10].astype(np.float64)
                mu, sd = Zp.mean(0), Zp.std(0) + 1e-8
            self.model.z_mu.copy_(torch.tensor(mu, dtype=torch.float32))
            self.model.z_sd.copy_(torch.tensor(sd, dtype=torch.float32))
        self.tsk_prefix = ("twin_head." if cfg.twin_head == "tsk" else
                           "head." if cfg.head == "tsk" else None)
        self.M_rules = cfg.M_twin if cfg.twin_head == "tsk" else cfg.M
        self.keys = [k for k, _ in self.model.named_parameters()]
        self.K = len(clients)
        self.clients, self.client_val, self.test = clients, client_val, test
        self.data = Packed(clients, dev)
        self.R = np.array([FA.client_reliability(c.X[:, :1], c.y) for c in clients])   # raw beat channel
        self.T = None
        if cfg.twin_conf:
            from .twin import twin_confidence
            from .data import BeatSet
            self.T = np.array([twin_confidence(BeatSet(c.X[:, :1], c.rr, c.y, c.rec, c.t)) for c in clients])
        cnt = np.stack([np.bincount(c.y, minlength=5) for c in clients]).astype(np.float32) + 1.0
        prior = cnt / cnt.sum(1, keepdims=True)
        self.logprior = torch.tensor(np.log(prior), device=dev)          # (K,5), local only
        cw = (1.0 / prior) ** 0.5
        self.cw = torch.tensor(cw / cw.mean(1, keepdims=True), device=dev)  # (K,5)
        if cfg.dp_z is not None:   # class weights from the PUBLIC MIT-BIH beat-type table (not client data)
            pub = np.array([0.828, 0.0254, 0.0661, 0.0073, 0.0734])
            pw = (1.0 / pub) ** 0.5; pw = pw / pw.mean()
            self.cw = torch.tensor(np.tile(pw, (len(clients), 1)), device=dev, dtype=torch.float32)
        if cfg.pretrain == "public":
            self._pretrain(public)
        else:
            if cfg.head == "tsk" and cfg.tsk_init == "fedkmeans":
                self._init_tsk()
            if cfg.twin_head == "tsk" and cfg.tsk_init == "fedkmeans":
                self._init_twin_tsk()
        if cfg.trainable == "last":                  # frozen parameters stay inside the module
            pref = ("backbone.fc.", "rr.", "head.", "twin_head.")
            self.keys = [k for k in self.keys if k.startswith(pref)]
        self.w = {k: v.detach().clone() for k, v in self.model.named_parameters() if k in self.keys}
        self.n_trainable = int(sum(v.numel() for v in self.w.values()))
        self.state = {}
        if cfg.method == "scaffold":
            self.state["c"] = _zeros_like(self.w)
            self.state["ck"] = _stack(self.state["c"], self.K)
        if cfg.method == "feddyn":
            self.state["gk"] = _stack(_zeros_like(self.w), self.K)
            self.state["h"] = _zeros_like(self.w)
        if cfg.method == "moon":
            self.state["prev"] = _stack(self.w, self.K)
        self.fedadp = FA.FedAdpState(self.K) if cfg.agg == "fedadp" else None
        self.attackers = np.array([], int)
        if cfg.attack is not None:                 # fixed set of malicious clients for the whole run
            rng = np.random.default_rng(20_000 + cfg.seed)
            self.attackers = np.sort(rng.choice(self.K, max(1, int(round(cfg.attack_frac * self.K))), replace=False))
        self.fog = None
        if cfg.scheduler is not None:              # stragglers/failures decide who is aggregated
            from .agentic import FogSim
            self.fog = FogSim(self.K, cfg.rounds, cfg.scheduler, cfg.fog_scenario, seed=cfg.seed,
                              local_steps=cfg.local_steps, batch=cfg.batch).run()
        self.history = dict(round=[], val_macro_f1=[], alpha=[], firing_entropy=[], time=[])

    # -- fuzzy head initialisation by one-shot federated k-means on client features
    @torch.no_grad()
    def _init_tsk(self, per_client=400):
        feats = []
        for c in self.clients:
            i = np.random.choice(len(c), min(per_client, len(c)), replace=False)
            x = torch.from_numpy(c.X[i]).to(self.cfg.device)
            r = torch.from_numpy(c.rr[i]).to(self.cfg.device)
            feats.append(self.model.features(x, r).cpu().numpy())
        cents = federated_kmeans(feats, self.cfg.M, local_k=4, seed=self.cfg.seed)
        self.model.head.init_from_features(np.concatenate(feats), centers=cents)

    @torch.no_grad()
    def _init_twin_tsk(self, per_client=400):
        """Twin rule centres: one-shot federated k-means on standardised twin features."""
        mu, sd = self.model.z_mu.cpu().numpy(), self.model.z_sd.cpu().numpy()
        feats = []
        for c in self.clients:
            i = np.random.choice(len(c), min(per_client, len(c)), replace=False)
            feats.append(((c.rr[i, 4:10] - mu) / sd).astype(np.float32))
        cents = federated_kmeans(feats, self.cfg.M_twin, local_k=4, seed=self.cfg.seed)
        self.model.twin_head.init_from_features(np.concatenate(feats), centers=cents)

    def _pretrain(self, public, batch=256):
        """Centralised training on PUBLIC databases (INCART + SVDB): costs no privacy."""
        cfg, dev = self.cfg, self.cfg.device
        m = self.model
        if cfg.twin_head == "tsk":
            mu, sd = m.z_mu.cpu().numpy(), m.z_sd.cpu().numpy()
            rng = np.random.default_rng(cfg.seed)
            i = rng.choice(len(public), min(5000, len(public)), replace=False)
            m.twin_head.init_from_features(((public.rr[i, 4:10] - mu) / sd).astype(np.float32), seed=cfg.seed)
        X = torch.from_numpy(public.X).to(dev); Rr = torch.from_numpy(public.rr).to(dev)
        Y = torch.from_numpy(public.y).to(dev)
        cnt = np.bincount(public.y, minlength=5) + 1.0
        w = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32, device=dev); w = w / w.mean()
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        g = torch.Generator(device=dev); g.manual_seed(cfg.seed + 55)
        m.train()
        for _ in range(cfg.pretrain_epochs):
            perm = torch.randperm(len(Y), generator=g, device=dev)
            for j in range(0, len(Y), batch):
                b = perm[j:j + batch]
                loss = F.cross_entropy(m(X[b], Rr[b]), Y[b], weight=w) + cfg.fuzzy_lambda * m.reg()
                if cfg.twin_head == "tsk":
                    loss = loss + cfg.fuzzy_lambda * m.twin_head.reg()
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        del X, Rr, Y

    # -- local objective for ONE client (vmapped over clients)
    def _loss(self, p, x, r, y, cc, gc):
        cfg = self.cfg
        out, h = functional_call(self.model, p, (x, r), {"return_features": True})
        if cfg.loss == "bal":        # Balanced-Softmax / FedLC-style: train on logits + log local prior
            loss = F.cross_entropy(out + cc["logprior"], y)
        elif cfg.loss == "cw":
            loss = F.cross_entropy(out, y, weight=cc["cw"])
        else:
            loss = F.cross_entropy(out, y)
        if self.tsk_prefix is not None and cfg.fuzzy_lambda:
            sig = p[self.tsk_prefix + "log_sigma"].exp().clamp_min(0.05)
            loss = loss + cfg.fuzzy_lambda * sig.norm(dim=1).mean()
        if cfg.method in ("fedprox", "feddyn"):
            coef = cfg.prox_mu if cfg.method == "fedprox" else cfg.dyn_alpha
            loss = loss + 0.5 * coef * sum(((p[k] - gc["w"][k]) ** 2).sum() for k in self.keys)
        if cfg.method == "feddyn":
            loss = loss - sum((cc["gk"][k] * p[k]).sum() for k in self.keys)
        if cfg.method == "moon":
            _, hg = functional_call(self.model, gc["w"], (x, r), {"return_features": True})
            _, hp = functional_call(self.model, cc["prev"], (x, r), {"return_features": True})
            sg = F.cosine_similarity(h, hg.detach(), dim=1) / cfg.moon_tau
            sp = F.cosine_similarity(h, hp.detach(), dim=1) / cfg.moon_tau
            loss = loss + cfg.moon_mu * (-sg + torch.logsumexp(torch.stack([sg, sp]), 0)).mean()
        return loss

    def _client_ctx(self):
        cc = {"logprior": self.logprior, "cw": self.cw}
        if self.cfg.method == "feddyn":
            cc["gk"] = self.state["gk"]
        if self.cfg.method == "moon":
            cc["prev"] = self.state["prev"]
        return cc

    # -- one communication round
    def round(self, t):
        cfg, K = self.cfg, self.K
        mask = np.ones(K, bool) if cfg.participation is None else np.asarray(cfg.participation(t, K), bool)
        if self.fog is not None:
            mask = self.fog.mask[t - 1].copy()
        if not mask.any():                          # nobody made the deadline: keep the model
            self.history["alpha"].append([0.0] * K)
            return
        P = _stack(self.w, K)
        mom = [torch.zeros_like(P[k]) for k in self.keys] if cfg.momentum else None
        scaf_corr = ([(self.state["c"][k] - self.state["ck"][k]) for k in self.keys]
                     if cfg.method == "scaffold" else None)
        gc = {"w": self.w}
        cc = self._client_ctx()
        gfn = vmap(grad(self._loss), in_dims=(0, 0, 0, 0, 0, None))
        for _ in range(cfg.local_steps):
            if cfg.dp_z is not None:
                g = self._dp_grads(P)
            else:
                x, r, y = self.data.sample(cfg.batch, self.gen)
                g = gfn(P, x, r, y, cc, gc)
            with torch.no_grad():                       # fused (foreach) parameter update
                G = [g[k] for k in self.keys]
                Pl = [P[k] for k in self.keys]
                if cfg.method == "scaffold":
                    G = torch._foreach_add(G, scaf_corr)
                if cfg.weight_decay:
                    G = torch._foreach_add(G, Pl, alpha=cfg.weight_decay)
                if mom is not None:
                    torch._foreach_mul_(mom, cfg.momentum); torch._foreach_add_(mom, G); G = mom
                torch._foreach_add_(Pl, G, alpha=-cfg.lr)
        delta = {k: P[k] - self.w[k] for k in self.keys}
        if len(self.attackers):
            delta = self._poison(delta, mask)
            P = {k: self.w[k] + delta[k] for k in self.keys}
        self._aggregate(t, P, delta, mask)

    @torch.no_grad()
    def _poison(self, delta, mask):
        """Malicious clients replace their update (model poisoning)."""
        a = torch.tensor(self.attackers, device=self.cfg.device)
        honest = torch.tensor([k for k in range(self.K) if k not in set(self.attackers.tolist()) and mask[k]],
                              device=self.cfg.device)
        out = {}
        for k in self.keys:
            d = delta[k].clone()
            if self.cfg.attack == "sign_flip":
                d[a] = -d[a]
            elif self.cfg.attack == "scaling":
                d[a] = 10.0 * d[a]
            elif self.cfg.attack == "alie":           # "A Little Is Enough" (Baruch et al., 2019)
                mu, sd = d[honest].mean(0), d[honest].std(0)
                d[a] = (mu - 1.5 * sd).unsqueeze(0).expand_as(d[a])
            else:
                raise ValueError(self.cfg.attack)
            out[k] = d
        return out

    def _defense_weights(self, alpha, delta, mask):
        """cosine: screening of the first version (cos to the coordinate-wise median update
        < 0.1 -> weight 0). fuzzy_robust: extra Gaussian membership on the normalised
        distance of each update to the median update (graded, no hard exclusion)."""
        flat = _flat(delta, self.keys)
        idx = torch.tensor(np.where(mask)[0], device=flat.device)
        med = flat[idx].median(0).values
        if self.cfg.defense == "cosine":
            cos = F.cosine_similarity(flat, med[None], dim=1).cpu().numpy()
            w = alpha * (cos >= 0.1)
        else:
            dist = (flat - med[None]).norm(dim=1).cpu().numpy()
            scale = np.median(dist[mask]) + 1e-12
            dn = dist / scale
            mu_r = np.maximum(self.cfg.mu_floor * 0.1, np.exp(-np.maximum(0.0, dn - 1.0) ** 2 / (2 * self.cfg.sigma_r ** 2)))
            w = alpha * mu_r
        w = w * mask
        return w / w.sum() if w.sum() > 0 else alpha

    # -- DP-SGD: Poisson sampling, per-example clipping, Gaussian noise (all clients at once)
    def _dp_grads(self, P):
        cfg, dev, K = self.cfg, self.cfg.device, self.K
        n = self.data.n.float()
        q = (cfg.batch / n).clamp(max=1.0)
        b = torch.distributions.Binomial(total_count=n, probs=q).sample().long()      # Poisson batch sizes
        Bmax = int(max(1, b.max().item()))
        Nmax = self.data.X.shape[1]
        keys = torch.rand(K, Nmax, generator=self.gen, device=dev)
        keys[torch.arange(Nmax, device=dev)[None, :] >= self.data.n[:, None]] = 2.0   # never pick padding
        idx = torch.topk(-keys, Bmax, dim=1).indices                                   # uniform w/o replacement
        mask = (torch.arange(Bmax, device=dev)[None, :] < b[:, None]).float()
        ar = torch.arange(K, device=dev)[:, None]
        x, r, y = self.data.X[ar, idx], self.data.R[ar, idx], self.data.Y[ar, idx]
        w = torch.gather(self.cw, 1, y) * mask                                          # (K, Bmax)

        def ex_loss(p, xi, ri, yi, wi):
            out = functional_call(self.model, p, (xi[None], ri[None]))
            return wi * F.cross_entropy(out, yi[None])
        per_ex = vmap(vmap(grad(ex_loss), in_dims=(None, 0, 0, 0, 0)), in_dims=(0, 0, 0, 0, 0))(P, x, r, y, w)
        sq = sum(per_ex[k].reshape(K, Bmax, -1).pow(2).sum(-1) for k in self.keys)
        factor = (cfg.dp_clip / (sq.sqrt() + 1e-12)).clamp(max=1.0) * mask             # (K, Bmax)
        g = {}
        for k in self.keys:
            gk = (factor.reshape(K, Bmax, *[1] * (per_ex[k].dim() - 2)) * per_ex[k]).sum(1)
            gk = gk + torch.randn(gk.shape, generator=self.gen, device=dev) * (cfg.dp_z * cfg.dp_clip)
            g[k] = gk / cfg.batch
        if self.tsk_prefix is not None and cfg.fuzzy_lambda:                           # data-independent
            def reg(p):
                return cfg.fuzzy_lambda * p[self.tsk_prefix + "log_sigma"].exp().clamp_min(0.05).norm(dim=1).mean()
            gr = vmap(grad(reg))(P)
            for k in gr:
                g[k] = g[k] + gr[k]
        return g

    def dp_report(self):
        from .privacy import client_epsilons
        steps = self.cfg.rounds * self.cfg.local_steps
        aux = self.cfg.dp_aux_z if (self.cfg.twin_head and self.cfg.pretrain != "public") else None
        eps = client_epsilons(self.data.n_np.tolist(), self.cfg.batch, self.cfg.dp_z, steps,
                              self.cfg.dp_delta, aux)
        return dict(z=self.cfg.dp_z, C=self.cfg.dp_clip, delta=self.cfg.dp_delta, expected_batch=self.cfg.batch,
                    steps=steps, q_max=float(self.cfg.batch / self.data.n_np.min()),
                    eps_worst=float(max(eps)), eps_median=float(np.median(eps)), eps_per_client=eps,
                    trainable_params=self.n_trainable, public_pretraining=self.cfg.pretrain,
                    unit="example (beat window + RR/twin context)", accountant="RDP subsampled Gaussian (Mironov 2019) + Balle 2020 conversion")

    @torch.no_grad()
    def _client_firing(self, P, n_eval=256):
        x, r, _ = self.data.sample(n_eval, self.gen)
        def fire(p, xx, rr):
            _, w = functional_call(self.model, p, (xx, rr), {"return_firing": True})
            return w.mean(0)
        return vmap(fire)(P, x, r).cpu().numpy()            # (K, M)

    @torch.no_grad()
    def _aggregate(self, t, P, delta, mask):
        cfg, K = self.cfg, self.K
        m_t = torch.tensor(mask, device=cfg.device, dtype=torch.float32)
        T = self.T
        if cfg.agg == "fedfnn":
            alpha = self.data.n_np * mask / (self.data.n_np * mask).sum()
        elif cfg.agg == "fedadp":
            alpha = self.fedadp.weights(_flat(delta, self.keys), self.data.n_np, mask)
        elif cfg.agg == "ida":
            alpha = FA.ida_weights(_flat(delta, self.keys), mask)
        else:
            Rm = np.where(mask, self.R, 0.0)
            alpha, _ = FA.static_weights(cfg.agg, np.maximum(self.data.n_np * mask, 1e-9), Rm,
                                         T, cfg.sigma_q, cfg.sigma_s, cfg.sigma_t, cfg.mu_floor)
            alpha = alpha * mask; alpha = alpha / alpha.sum()
        if cfg.defense in ("cosine", "fuzzy_robust"):
            alpha = self._defense_weights(alpha, delta, mask)
        a = torch.tensor(alpha, device=cfg.device, dtype=torch.float32)
        rule_w, ent = None, None
        Mr = self.M_rules
        if self.tsk_prefix is not None and cfg.dp_z is None:        # logging/rule-aware only outside DP
            fire = self._client_firing(P)
            ent = float((-(fire * np.log(fire + 1e-12)).sum(1) / np.log(Mr)).mean())
            if cfg.agg == "fedfnn":       # FedFNN-style: binary rule activation x data size
                act = (fire >= 1.0 / Mr).astype(float) * mask[:, None]
                wk = self.data.n_np[:, None] * act
                colsum = wk.sum(0, keepdims=True)
                rw = np.where(colsum > 0, wk / np.maximum(colsum, 1e-12), alpha[:, None])
                rule_w = torch.tensor(rw, device=cfg.device, dtype=torch.float32)
            elif cfg.rule_aware:
                rule_w = torch.tensor(FA.rule_aware(alpha, fire), device=cfg.device, dtype=torch.float32)

        def wavg(k, src):
            v = src[k]
            if (rule_w is not None and k.startswith(self.tsk_prefix)
                    and k[len(self.tsk_prefix):] in RULE_SUFFIXES):     # (K, M, ...)
                ww = rule_w.reshape(K, Mr, *[1] * (v.dim() - 2))
                return (ww * v).sum(0)
            return (a.reshape(K, *[1] * (v.dim() - 1)) * v).sum(0)

        if cfg.method == "feddyn":
            st = self.state
            for k in self.keys:
                st["gk"][k] -= cfg.dyn_alpha * delta[k] * m_t.reshape(K, *[1] * (delta[k].dim() - 1))
                st["h"][k] -= cfg.dyn_alpha * (delta[k] * m_t.reshape(K, *[1] * (delta[k].dim() - 1))).sum(0) / K
                self.w[k] = wavg(k, P) - st["h"][k] / cfg.dyn_alpha
        elif cfg.defense == "median":                  # coordinate-wise median of participants
            idx = torch.tensor(np.where(mask)[0], device=cfg.device)
            for k in self.keys:
                self.w[k] = self.w[k] + delta[k][idx].median(0).values
        else:
            for k in self.keys:
                self.w[k] = self.w[k] + wavg(k, delta)
        if cfg.method == "scaffold":
            st = self.state
            for k in self.keys:
                # option-II control variate; with heavy-ball momentum the effective step is lr/(1-beta)
                eff_lr = cfg.lr / (1.0 - cfg.momentum)
                ck_new = st["ck"][k] - st["c"][k] - delta[k] / (cfg.local_steps * eff_lr)
                mk = m_t.reshape(K, *[1] * (ck_new.dim() - 1))
                dc = (ck_new - st["ck"][k]) * mk
                st["ck"][k] = st["ck"][k] + dc
                st["c"][k] = st["c"][k] + dc.sum(0) / K
        if cfg.method == "moon":
            mk = mask
            for k in self.keys:
                self.state["prev"][k][mk] = P[k][mk]
        self.history["alpha"].append(np.round(alpha, 5).tolist())
        if ent is not None:
            self.history["firing_entropy"].append(ent)

    # -- evaluation with the global model
    @torch.no_grad()
    def predict(self, bs, w=None, batch=4096):
        w = self.w if w is None else w
        probs = []
        for i in range(0, len(bs), batch):
            x = torch.from_numpy(bs.X[i:i + batch]).to(self.cfg.device)
            r = torch.from_numpy(bs.rr[i:i + batch]).to(self.cfg.device)
            probs.append(torch.softmax(functional_call(self.model, w, (x, r)), 1).cpu().numpy())
        return np.concatenate(probs)

    def evaluate(self, bs):
        return MET.evaluate_probs(bs.y, self.predict(bs))

    def fit(self, log=print):
        t0 = time.time()
        from .data import concat
        val = concat(self.client_val) if self.client_val else None
        for t in range(1, self.cfg.rounds + 1):
            self.round(t)
            if (t % self.cfg.eval_every == 0 or t == self.cfg.rounds) and val is not None:
                vm = self.evaluate(val)["macro_f1"]
                self.history["round"].append(t); self.history["val_macro_f1"].append(vm)
                self.history["time"].append(time.time() - t0)
                if log:
                    log(f"  round {t:3d}  val macroF1={vm:.3f}  ({time.time()-t0:.0f}s)")
            if not all(torch.isfinite(v).all() for v in self.w.values()):
                raise FloatingPointError(f"non-finite global model at round {t}")
        prob = self.predict(self.test)
        res = MET.evaluate_probs(self.test.y, prob)
        pred = prob.argmax(1)
        res["per_record_confusion"] = {                       # for patient-level statistics
            int(r): np.bincount(self.test.y[self.test.rec == r] * 5 + pred[self.test.rec == r],
                                minlength=25).reshape(5, 5).tolist()
            for r in np.unique(self.test.rec)}
        if self.cfg.dp_z is not None:
            res["dp"] = self.dp_report()
        if self.fog is not None:
            res["fog"] = self.fog.summary()
        res["train_time_s"] = time.time() - t0
        return res
