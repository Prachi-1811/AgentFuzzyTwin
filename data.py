"""
aft/data.py -- ECG beat datasets for AgentFuzzyTwin.

What this module does
---------------------
1. Reads MIT-BIH (mitdb), INCART (incartdb) and MIT-BIH SVDB (svdb) records with wfdb.
2. Pre-processes every record the same way:
     - picks the lead by NAME (MLII for mitdb; II for incartdb; ECG1 for svdb),
     - resamples to 360 Hz (mitdb is already 360 Hz),
     - zero-phase band-pass 0.5-40 Hz (removes baseline wander + mains noise),
     - per-record z-score (uses only that patient's own signal -> computable on device).
3. Cuts one R-peak-centred window per annotated beat (default 90 samples before,
   90 after = 180 samples, same as the first version) and maps the beat symbol to the
   5 AAMI EC57 classes N/S/V/F/Q.
4. Computes 4 causal RR-interval features per beat (needed for S-class detection in
   inter-patient evaluation):
     pre/long, post/long, local/long, pre/post
   where pre = RR to previous beat, post = RR to next beat, local = mean of previous
   10 RRs, long = mean RR over the previous 5 minutes (only past data, plus a
   one-beat look-ahead for `post`).
5. Builds federated splits:
     - inter_patient()  : de Chazal DS1 (train) / DS2 (test), one client per DS1 patient,
                          paced records 102/104/107/217 excluded (AAMI recommendation).
     - intra_patient_random(): the random 70/15/15 beat split of the first version
                          (kept only to quantify leakage).
     - dirichlet_clients(): label-skew partition of a training pool (alpha sweep).
   Every beat keeps its record id and time stamp, so the digital-twin module can replay
   each patient chronologically.

MIT-BIH facts encoded here (checked against the record headers):
  * Record 114 stores MLII in channel 1, not 0 -> lead is selected by name.
  * Records 201 and 202 come from the SAME patient (202.hea: "taken from the same
    analog tape as record 201"). de Chazal puts 201 in DS1 and 202 in DS2, so
    inter_patient(drop_202=True) removes this overlap for a leakage-free check.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

AAMI = ["N", "S", "V", "F", "Q"]
NUM_CLASSES = 5
FS = 360

# AAMI EC57 mapping of MIT-BIH beat symbols
SYMBOL2AAMI = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
    "/": 4, "f": 4, "Q": 4,
    # symbols that appear in INCART / SVDB but not in MIT-BIH:
    "n": 0,   # supraventricular escape beat -> N (escape beats e, j are N in EC57)
    "B": 0,   # bundle-branch-block beat, unspecified -> N (like L, R)
}
# Non-beat annotations that are skipped on purpose: + (rhythm change), ~ (signal
# quality), | (isolated QRS-like artefact), ! (flutter wave), x, [, ], ", etc.

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203,
       205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214,
       219, 221, 222, 228, 231, 232, 233, 234]
PACED = [102, 104, 107, 217]

LEAD_BY_DB = {"mitdb": ["MLII"], "incartdb": ["II"], "svdb": ["ECG1", "ECG"]}


# ----------------------------------------------------------------------------- data
@dataclass
class BeatSet:
    X: np.ndarray            # (n, 1, W) float32 beat windows
    rr: np.ndarray           # (n, 4) float32 RR features
    y: np.ndarray            # (n,) int64 AAMI label
    rec: np.ndarray          # (n,) record id (string-free int code)
    t: np.ndarray            # (n,) float32 beat time in seconds within its record
    db: str = "mitdb"
    meta: dict = field(default_factory=dict)   # rec -> {"age":..,"sex":..,"name":..}

    def __len__(self):
        return len(self.y)

    def subset(self, idx):
        idx = np.asarray(idx)
        return BeatSet(self.X[idx], self.rr[idx], self.y[idx], self.rec[idx],
                       self.t[idx], self.db, self.meta)

    def records(self):
        return sorted(np.unique(self.rec).tolist())

    def by_records(self, recs):
        return self.subset(np.where(np.isin(self.rec, recs))[0])

    def class_counts(self):
        return np.bincount(self.y, minlength=NUM_CLASSES)

    def patients(self):
        """(n,) patient id of every beat (records of the same person share an id)."""
        lut = {r: m.get("patient", r) for r, m in self.meta.items()}
        return np.array([lut.get(int(r), int(r)) for r in self.rec], dtype=np.int32)

    def by_patients(self, pids):
        return self.subset(np.where(np.isin(self.patients(), pids))[0])


def concat(sets):
    sets = [s for s in sets if len(s)]
    return BeatSet(np.concatenate([s.X for s in sets]), np.concatenate([s.rr for s in sets]),
                   np.concatenate([s.y for s in sets]), np.concatenate([s.rec for s in sets]),
                   np.concatenate([s.t for s in sets]), sets[0].db,
                   {k: v for s in sets for k, v in s.meta.items()})


# ------------------------------------------------------------------ pre-processing
def _bandpass(x, fs=FS, lo=0.5, hi=40.0, order=3):
    b, a = signal.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return signal.filtfilt(b, a, x)


def _parse_patient(db, name, comments):
    """Patient id shared by records of the same person.
    mitdb : 201 and 202 are the same subject -> both map to patient 201.
    incartdb: header line 'patient 14' (75 records from 32 patients).
    svdb  : headers carry no subject info -> each record treated as its own patient
            (stated as an assumption in the paper)."""
    if db == "mitdb":
        return 201 if name in ("201", "202") else int(name)
    if db == "incartdb":
        for c in comments or []:
            toks = c.strip().split()
            if len(toks) == 2 and toks[0].lower() == "patient" and toks[1].isdigit():
                return 1000 + int(toks[1])
        return _rec_code(db, name)
    return _rec_code(db, name)


def _parse_header_meta(comments):
    """MIT-BIH/INCART header comment: '# 69 M 1085 1629 x1' -> age 69, sex M."""
    age, sex = None, None
    for c in comments or []:
        toks = c.replace("#", " ").split()
        for i, tok in enumerate(toks):
            if tok.isdigit() and i + 1 < len(toks) and toks[i + 1] in ("M", "F"):
                age, sex = int(tok), toks[i + 1]
                break
            if tok.lower().startswith("<age>:") and i + 1 < len(toks):
                age = int(toks[i + 1]) if toks[i + 1].isdigit() else None
            if tok.lower().startswith("<sex>:") and i + 1 < len(toks):
                sex = toks[i + 1][:1].upper()
        if age is not None or sex is not None:
            break
    return {"age": age, "sex": sex}


def _rr_features(r_times):
    """Causal RR features for beats at times r_times (seconds). Returns (n,4) and
    a boolean mask of beats that have both a previous and a next beat."""
    n = len(r_times)
    rr = np.diff(r_times)                         # rr[i] = r[i+1]-r[i]
    feats = np.zeros((n, 4), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    for i in range(1, n - 1):
        pre, post = rr[i - 1], rr[i]
        local = rr[max(0, i - 10):i].mean()
        lo = np.searchsorted(r_times, r_times[i] - 300.0)
        long_ = rr[max(0, lo):i].mean() if i - lo >= 1 else pre
        feats[i] = (pre / long_, post / long_, local / long_, pre / max(post, 1e-3))
        ok[i] = True
    return np.clip(feats, 0, 5), ok


def load_record(path, db="mitdb", pre=90, post=90, ann_ext="atr"):
    """Return a BeatSet for one record file path (without extension)."""
    import wfdb
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, ann_ext)
    names = [s.upper() for s in rec.sig_name]
    ch = None
    for want in LEAD_BY_DB.get(db, []):
        if want.upper() in names:
            ch = names.index(want.upper()); break
    if ch is None:
        ch = 0
    x = rec.p_signal[:, ch].astype(np.float64)
    x = np.nan_to_num(x)
    fs = rec.fs
    samples = np.asarray(ann.sample)
    if fs != FS:                                   # resample to 360 Hz
        g = np.gcd(int(FS), int(fs))
        x = signal.resample_poly(x, FS // g, int(fs) // g)
        samples = np.round(samples * FS / fs).astype(int)
    x = _bandpass(x)
    x = (x - x.mean()) / (x.std() + 1e-8)

    sym = np.asarray(ann.symbol)
    is_beat = np.isin(sym, list(SYMBOL2AAMI.keys()))
    s_b, sym_b = samples[is_beat], sym[is_beat]
    r_t = s_b / FS
    rr, rr_ok = _rr_features(r_t)

    keep = rr_ok & (s_b - pre >= 0) & (s_b + post <= len(x))
    idx = np.where(keep)[0]
    W = np.stack([x[s - pre:s + post] for s in s_b[idx]]) if len(idx) else \
        np.zeros((0, pre + post))
    name = os.path.basename(path)
    rec_id = _rec_code(db, name)
    meta = {rec_id: dict(name=name, db=db, patient=_parse_patient(db, name, rec.comments),
                         **_parse_header_meta(rec.comments))}
    return BeatSet(W.astype(np.float32)[:, None, :], rr[idx].astype(np.float32),
                   np.array([SYMBOL2AAMI[s] for s in sym_b[idx]], dtype=np.int64),
                   np.full(len(idx), rec_id, dtype=np.int32),
                   r_t[idx].astype(np.float32), db, meta)


def _rec_code(db, name):
    """Unique integer per (db, record): mitdb 100-234 kept as is; incart I01->1001;
    svdb 800-894 -> 2800-2894."""
    if db == "mitdb":
        return int(name)
    if db == "incartdb":
        return 1000 + int(name.lstrip("Ii"))
    if db == "svdb":
        return 2000 + int(name)
    raise ValueError(db)


def list_records(root):
    """Record names from RECORDS if present, otherwise from the .hea files."""
    p = os.path.join(root, "RECORDS")
    if os.path.exists(p):
        with open(p) as f:
            recs = [r.strip() for r in f if r.strip()]
        if recs:
            return recs
    if not os.path.isdir(root):
        raise FileNotFoundError(f"database folder not found: {root}")
    recs = sorted(f[:-4] for f in os.listdir(root) if f.endswith(".hea"))
    if not recs:
        raise FileNotFoundError(f"no .hea files in {root} -- download the database first")
    return recs


def load_database(root, db="mitdb", records=None, cache=True, pre=90, post=90):
    """Load (and cache to <root>/_beats_<db>_<pre>_<post>.npz) a whole database."""
    cpath = os.path.join(root, f"_beats_v2_{db}_{pre}_{post}.npz")   # v2: n/B mapping, patient ids
    if cache and os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=True)
        return BeatSet(z["X"], z["rr"], z["y"], z["rec"], z["t"], db, z["meta"].item())
    if records is None:
        records = list_records(root)
    sets = [load_record(os.path.join(root, str(r)), db, pre, post) for r in records]
    bs = concat(sets)
    if cache:
        np.savez_compressed(cpath, X=bs.X, rr=bs.rr, y=bs.y, rec=bs.rec, t=bs.t,
                            meta=np.array(bs.meta, dtype=object))
    return bs


# --------------------------------------------------------------------- splits
@dataclass
class FedData:
    clients: list            # list[BeatSet] training data per client
    client_val: list         # list[BeatSet] local validation per client (may be empty)
    test: BeatSet
    name: str = ""
    info: dict = field(default_factory=dict)


def _temporal_holdout(bs, frac=0.15):
    """Last `frac` of each record (by time) -> validation. Keeps time order."""
    tr, va = [], []
    for r in bs.records():
        idx = np.where(bs.rec == r)[0]
        idx = idx[np.argsort(bs.t[idx])]
        cut = int(round(len(idx) * (1 - frac)))
        tr.append(idx[:cut]); va.append(idx[cut:])
    return bs.subset(np.concatenate(tr)), bs.subset(np.concatenate(va))


def inter_patient(mitdb: BeatSet, val_frac=0.15, drop_202=False):
    """de Chazal inter-patient protocol: DS1 -> 22 patient-clients, DS2 -> test."""
    test_recs = [r for r in DS2 if not (drop_202 and r == 202)]
    clients, vals = [], []
    for r in DS1:
        tr, va = _temporal_holdout(mitdb.by_records([r]), val_frac)
        clients.append(tr); vals.append(va)
    return FedData(clients, vals, mitdb.by_records(test_recs),
                   name="mitdb_inter_patient" + ("_no202" if drop_202 else ""),
                   info=dict(train_records=DS1, test_records=test_recs))


def ds1_patient_folds(n_folds=2, seed=0):
    """Patient-wise folds INSIDE DS1 for design/tuning decisions, so that DS2 (the
    test set) is never used to choose models or hyper-parameters."""
    rng = np.random.default_rng(seed)
    recs = np.array(DS1)
    rng.shuffle(recs)
    folds = np.array_split(recs, n_folds)
    return [(sorted(np.concatenate([f for j, f in enumerate(folds) if j != i]).tolist()),
             sorted(folds[i].tolist())) for i in range(n_folds)]


def intra_patient_random(mitdb: BeatSet, K=20, alpha=0.5, seed=0, exclude_paced=False):
    """Protocol of the first version (random 70/15/15 beat split + Dirichlet clients).
    Patients appear in both train and test -> optimistic. Kept for comparison only."""
    bs = mitdb
    if exclude_paced:
        bs = bs.subset(np.where(~np.isin(bs.rec, PACED))[0])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(bs))
    a, b = int(0.70 * len(idx)), int(0.85 * len(idx))
    train, val, test = bs.subset(idx[:a]), bs.subset(idx[a:b]), bs.subset(idx[b:])
    parts = dirichlet_partition(train.y, K, alpha, seed)
    return FedData([train.subset(p) for p in parts], [val], test,
                   name="mitdb_intra_patient_random", info=dict(K=K, alpha=alpha))


def dirichlet_partition(y, K=20, alpha=0.5, seed=0, min_size=10):
    """Label-skew partition (Dirichlet over class proportions). Re-draws until every
    client has at least `min_size` beats."""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        parts = [[] for _ in range(K)]
        for c in range(NUM_CLASSES):
            ci = np.where(y == c)[0]
            rng.shuffle(ci)
            p = rng.dirichlet([alpha] * K)
            cuts = (np.cumsum(p) * len(ci)).astype(int)[:-1]
            for k, part in enumerate(np.split(ci, cuts)):
                parts[k].extend(part.tolist())
        if min(len(p) for p in parts) >= min_size:
            break
    return [np.array(sorted(p), dtype=np.int64) for p in parts]


def dirichlet_clients(fd: FedData, K=20, alpha=0.5, seed=0):
    """Re-partition the inter-patient TRAIN pool (DS1) with Dirichlet label skew.
    Test set stays DS2, so the alpha sweep keeps the leakage-free test."""
    pool = concat(fd.clients)
    parts = dirichlet_partition(pool.y, K, alpha, seed)
    vpool = concat(fd.client_val)
    vparts = dirichlet_partition(vpool.y, K, alpha, seed + 999, min_size=1)
    return FedData([pool.subset(p) for p in parts], [vpool.subset(p) for p in vparts],
                   fd.test, name=f"{fd.name}_dirichlet{alpha}",
                   info=dict(fd.info, K=K, alpha=alpha))


def symbol_census(root, records=None, ext="atr"):
    """Count every annotation symbol in a database (to check the AAMI mapping on
    INCART / SVDB before trusting it). Returns {symbol: count}, header comments."""
    import wfdb
    from collections import Counter
    if records is None:
        records = list_records(root)
    cnt, headers = Counter(), {}
    for r in records:
        p = os.path.join(root, str(r))
        cnt.update(wfdb.rdann(p, ext).symbol)
        h = wfdb.rdheader(p)
        headers[str(r)] = dict(fs=h.fs, sig=h.sig_name, n=h.sig_len, comments=h.comments)
    return dict(cnt), headers


def describe(fd: FedData):
    """Small text summary used in notebooks and the paper's setup table."""
    lines = [f"[{fd.name}] clients={len(fd.clients)}"]
    tot = sum(c.class_counts() for c in fd.clients)
    lines.append("train  " + " ".join(f"{AAMI[i]}={tot[i]}" for i in range(5))
                 + f"  total={tot.sum()}")
    vt = sum(c.class_counts() for c in fd.client_val) if fd.client_val else np.zeros(5, int)
    lines.append("val    " + " ".join(f"{AAMI[i]}={vt[i]}" for i in range(5))
                 + f"  total={vt.sum()}")
    te = fd.test.class_counts()
    lines.append("test   " + " ".join(f"{AAMI[i]}={te[i]}" for i in range(5))
                 + f"  total={te.sum()}")
    return "\n".join(lines)


def lodo(dbs: dict, test_db: str, clients_per_db=10, val_frac=0.15, part_seed=0):
    """Leave-one-database-out (cross-hospital) protocol.
    dbs: {name: BeatSet} for mitdb / incartdb / svdb. Every database except `test_db`
    is a hospital whose patients are grouped into `clients_per_db` clients (records of
    one patient always stay together); the whole `test_db` is the unseen test hospital.
    MIT-BIH paced records are excluded everywhere (AAMI)."""
    rng = np.random.default_rng(part_seed)
    clients, vals = [], []
    for name, bs in dbs.items():
        if name == "mitdb":
            bs = bs.subset(np.where(~np.isin(bs.rec, PACED))[0])
        if name == test_db:
            test = bs
            continue
        pats = np.unique(bs.patients())
        rng.shuffle(pats)
        for group in np.array_split(pats, min(clients_per_db, len(pats))):
            tr, va = _temporal_holdout(bs.by_patients(group.tolist()), val_frac)
            clients.append(tr); vals.append(va)
    return FedData(clients, vals, test, name=f"lodo_test_{test_db}",
                   info=dict(test_db=test_db, clients_per_db=clients_per_db,
                             train_dbs=[d for d in dbs if d != test_db]))
