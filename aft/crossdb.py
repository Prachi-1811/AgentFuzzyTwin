"""
aft/crossdb.py -- external (independent-dataset) evaluation of models trained on
MIT-BIH DS1 in the main experiment: the saved global model is applied unchanged to
whole external databases (INCART, SVDB), i.e. unseen hospitals, devices, sampling
rates and populations. Macro-F1 is reported over N, S, V because SVDB has only 23 F
beats and INCART 219.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import metrics as MET


def external_eval(R, spec, cfg, seed, test_db):
    from .fed import FedConfig, FedTrainer
    rid = R.run_id(spec, cfg, seed)
    wpath = os.path.join(R.out, rid + ".pt")
    if not os.path.exists(wpath):
        return None
    tr, fd = R.make_trainer(spec, cfg, seed)               # rebuilds model buffers exactly
    tr.w = {k: v.to(tr.cfg.device) for k, v in torch.load(wpath, map_location="cpu").items()}
    ext = R.db(test_db, spec.get("twin", False))
    prob = tr.predict(ext)
    out = MET.evaluate_probs(ext.y, prob, macro_classes=(0, 1, 2))
    out["macro_f1_NSV"] = out.pop("macro_f1")
    return out
