"""
aft/runner.py -- resumable experiment runner (built for free Colab sessions).

Every run is identified by a hash of (data protocol + config). Its result is written
to <out>/<run_id>.json as soon as it finishes; a run whose JSON already exists is
skipped. So when Colab disconnects, just re-run the same cell: finished runs are not
repeated.

Usage (in a notebook):
    from aft.runner import Runner
    R = Runner(data_root=BASE + '/data', out=BASE + '/results/main')
    R.run(dict(protocol='inter_patient'), dict(method='fedavg', agg='size'), seed=0)
    df = R.table()          # all finished runs as a pandas DataFrame
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import traceback

import numpy as np
import torch

from . import data as D
from .fed import FedConfig, FedTrainer


def _hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


class Runner:
    def __init__(self, data_root, out, save_models=False, log=print):
        self.root, self.out, self.save_models, self.log = data_root, out, save_models, log
        os.makedirs(out, exist_ok=True)
        self._db = {}

    # ---------------------------------------------------------------- data
    def db(self, name, twin=False):
        key = (name, twin)
        if key not in self._db:
            bs = D.load_database(os.path.join(self.root, name), name)
            if twin:                                   # [beat, beat - twin template]
                from .twin import add_twin_channel
                bs = add_twin_channel(bs)
            self._db[key] = bs
        return self._db[key]

    def noise_bank(self):
        if not hasattr(self, "_noise"):
            from .unreliable import load_noise_bank
            self._noise = load_noise_bank(os.path.join(self.root, "nstdb"))
        return self._noise

    def public(self, spec):
        """Public pre-training data: the whole INCART and SVDB databases."""
        tw = spec.get("twin", False)
        return D.concat([self.db("incartdb", tw), self.db("svdb", tw)])

    def make_trainer(self, spec, cfg, seed):
        """Rebuild the exact trainer of a run (for loading its saved weights)."""
        fd = self.build(spec, seed)
        public = self.public(spec) if cfg.get("pretrain") == "public" else None
        return FedTrainer(FedConfig(**cfg, seed=seed), fd.clients, fd.client_val, fd.test, public=public), fd

    def build(self, spec, seed):
        fd = self._build(spec, seed)
        u = spec.get("unreliable")
        if u:                       # e.g. dict(frac=0.3, snr_db=0, label_flip=0.2)
            from .unreliable import corrupt
            bank = self.noise_bank() if u.get("snr_db") is not None else None
            fd, bad = corrupt(fd, bank, frac=u.get("frac", 0.3), snr_db=u.get("snr_db"),
                              label_flip=u.get("label_flip", 0.0), seed=seed,
                              twin=spec.get("twin", False))
            self.log(f"   unreliable clients: {bad}")
        aug = spec.get("augment")
        if aug and aug != "none":                 # client-side augmentation of TRAINING data only
            from .augment import augment_client
            fd.clients = [augment_client(c, aug, seed * 1000 + k) for k, c in enumerate(fd.clients)]
            self.log(f"   augmentation '{aug}': training beats now {sum(len(c) for c in fd.clients)}")
        return fd

    def _build(self, spec, seed):
        p = spec["protocol"]
        tw = spec.get("twin", False)
        if p == "inter_patient":
            return D.inter_patient(self.db("mitdb", tw), drop_202=spec.get("drop_202", False))
        if p == "dirichlet":
            base = D.inter_patient(self.db("mitdb", tw))
            return D.dirichlet_clients(base, K=spec.get("K", 20), alpha=spec["alpha"], seed=seed)
        if p == "intra_random":
            return D.intra_patient_random(self.db("mitdb", tw), K=spec.get("K", 20),
                                          alpha=spec.get("alpha", 0.5), seed=seed)
        if p == "ds1_fold":                     # tuning only: never touches DS2
            tr, va = D.ds1_patient_folds(spec.get("n_folds", 2), spec.get("fold_seed", 0))[spec["fold"]]
            mit = self.db("mitdb", tw)
            clients, vals = [], []
            for r in tr:
                a, b = D._temporal_holdout(mit.by_records([r]))
                clients.append(a); vals.append(b)
            return D.FedData(clients, vals, mit.by_records(va), name=f"ds1_fold{spec['fold']}")
        if p == "lodo":                         # cross-hospital: leave one database out
            dbs = {d: self.db(d, tw) for d in ("mitdb", "incartdb", "svdb")}
            return D.lodo(dbs, spec["test_db"], spec.get("clients_per_db", 10))
        raise ValueError(p)

    # ---------------------------------------------------------------- runs
    def run_id(self, spec, cfg, seed):
        c = {k: v for k, v in cfg.items() if k != "device"}      # device does not change results' identity
        return _hash(dict(spec=spec, cfg=c, seed=seed, v=3))   # v3: new defaults (lr .01, momentum .9, cw loss)

    def run(self, spec, cfg, seed=0, tag=""):
        rid = self.run_id(spec, cfg, seed)
        path = os.path.join(self.out, rid + ".json")
        if os.path.exists(path):
            return json.load(open(path))
        fd = self.build(spec, seed)
        fc = FedConfig(**cfg, seed=seed)
        public = self.public(spec) if cfg.get("pretrain") == "public" else None
        self.log(f"[run {rid}] {tag} {spec} {cfg} seed={seed} on {fc.device}")
        t0 = time.time()
        try:
            tr = FedTrainer(fc, fd.clients, fd.client_val, fd.test, public=public)
            res = tr.fit(log=self.log)
            status = "ok"
        except Exception as e:                       # keep going, but record the failure
            self.log(traceback.format_exc())
            res, tr, status = {"error": repr(e)}, None, "failed"
        rec = dict(run_id=rid, tag=tag, spec=spec, cfg=cfg, seed=seed, status=status,
                   result=res, wall_s=time.time() - t0,
                   history=(tr.history if tr is not None else None),
                   R_k=(tr.R.tolist() if tr is not None else None),
                   T_k=(tr.T.tolist() if tr is not None and tr.T is not None else None),
                   corrupted=fd.info.get("corrupted"),
                   device=fc.device, gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
        if self.save_models and tr is not None:
            torch.save({k: v.cpu() for k, v in tr.w.items()}, os.path.join(self.out, rid + ".pt"))
        json.dump(rec, open(path + ".tmp", "w"), default=float)
        os.replace(path + ".tmp", path)
        if status == "ok":
            self.log(f"[done {rid}] acc={res['acc']:.2f} macroF1(NSVF)={res['macro_f1']:.3f} "
                     f"F1 S={res['f1']['S']:.3f} F={res['f1']['F']:.3f} ECE={res['ece']:.3f} "
                     f"({rec['wall_s']/60:.1f} min)")
        return rec

    def table(self):
        import pandas as pd
        rows = []
        for f in sorted(os.listdir(self.out)):
            if not f.endswith(".json"):
                continue
            r = json.load(open(os.path.join(self.out, f)))
            if r["status"] != "ok":
                continue
            res = r["result"]
            rows.append(dict(tag=r["tag"], protocol=r["spec"]["protocol"], twin=r["spec"].get("twin", False),
                             seed=r["seed"],
                             method=r["cfg"].get("method"), agg=r["cfg"].get("agg"),
                             head=r["cfg"].get("head"), rule_aware=r["cfg"].get("rule_aware", False),
                             acc=res["acc"], macro_f1=res["macro_f1"],
                             **{f"F1_{c}": res["f1"][c] for c in "NSVF"},
                             ece=res["ece"], brier=res["brier"], minutes=r["wall_s"] / 60,
                             run_id=r["run_id"]))
        return pd.DataFrame(rows)
