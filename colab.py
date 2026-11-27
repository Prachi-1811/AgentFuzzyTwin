"""
aft/colab.py -- data preparation that does not depend on large Drive writes.

Raw PhysioNet files (~1 GB) are downloaded to the Colab VM's local disk every
session (fast, and avoids incomplete Drive syncs). Only the processed beat caches
(.npz) are copied to Drive, so later sessions can skip the download entirely.

    from aft.colab import prepare_data, drive_check
    drive_check(BASE)                               # prints what Drive really contains
    DATA = prepare_data(BASE, ['mitdb'])            # returns the local data root
    R = Runner(DATA, BASE + '/results/...')
"""
from __future__ import annotations

import os
import shutil
import time

from . import data as D

LOCAL = "/content/data"


def drive_check(base):
    """Write + read a small test file and list the AFT2 folder, so Drive problems
    (wrong account, full storage, unsynced writes) show up immediately."""
    os.makedirs(base, exist_ok=True)
    p = os.path.join(base, "_drive_write_test.txt")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(p, "w") as f:
        f.write(stamp)
    ok = open(p).read() == stamp
    print("Drive folder:", base)
    print("Drive write/read test:", "OK" if ok else "FAILED")
    for root, dirs, files in os.walk(base):
        depth = root[len(base):].count(os.sep)
        if depth > 2:
            continue
        n_json = sum(f.endswith(".json") for f in files)
        print("  " * depth + (os.path.basename(root) or root) + "/",
              f"({len(files)} files, {n_json} json)")
    try:
        tot, used, free = shutil.disk_usage("/content/drive")
        print(f"Drive mount usage: used {used/1e9:.1f} GB of {tot/1e9:.1f} GB (free {free/1e9:.1f} GB)")
    except Exception:
        pass


def _download_complete(db, local_dir, tries=4):
    """Download until every record has its .hea, .dat and .atr file (an interrupted
    download leaves some files missing; wfdb skips files that are already complete)."""
    import wfdb
    records = wfdb.get_record_list(db)
    for attempt in range(tries + 1):
        missing = [r for r in records
                   if not all(os.path.exists(os.path.join(local_dir, f"{r}.{e}")) and
                              os.path.getsize(os.path.join(local_dir, f"{r}.{e}")) > 0
                              for e in ("hea", "dat", "atr"))]
        if not missing:
            print(f"{db}: all {len(records)} records complete on local disk")
            return
        print(f"{db}: {len(missing)} of {len(records)} records missing/incomplete -> downloading (attempt {attempt + 1})")
        for r in missing:                                   # one record at a time, retry on server errors
            for e in ("hea", "dat", "atr"):
                p = os.path.join(local_dir, f"{r}.{e}")
                if os.path.exists(p):
                    os.remove(p)
            for k in range(6):
                try:
                    wfdb.dl_database(db, local_dir, records=[r], overwrite=True)
                    break
                except Exception as err:                    # e.g. 502 Bad Gateway from PhysioNet
                    wait = 10 * (k + 1)
                    print(f"   {r}: {type(err).__name__} ({str(err)[:60]}...) -> retry in {wait}s")
                    time.sleep(wait)
    raise RuntimeError(f"{db}: download still incomplete after {tries} attempts -- check the internet connection and re-run")


def prepare_data(base, dbs=("mitdb",), pre=90, post=90):
    """Make beat caches available under LOCAL/<db>/ and return LOCAL."""
    import wfdb
    cache_dir = os.path.join(base, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    for db in dbs:
        if db == "nstdb":                       # noise records only (no beats)
            local_dir = os.path.join(LOCAL, db)
            os.makedirs(local_dir, exist_ok=True)
            if not os.path.exists(os.path.join(local_dir, "em.hea")):
                print("nstdb: downloading noise records em/ma/bw ...")
                wfdb.dl_database("nstdb", local_dir, records=["em", "ma", "bw"], annotators=None)
            print("nstdb: noise records ready")
            continue
        name = f"_beats_v2_{db}_{pre}_{post}.npz"
        local_dir = os.path.join(LOCAL, db)
        os.makedirs(local_dir, exist_ok=True)
        local_cache, drive_cache = os.path.join(local_dir, name), os.path.join(cache_dir, name)
        if os.path.exists(local_cache):
            print(f"{db}: local cache present")
        elif os.path.exists(drive_cache) and os.path.getsize(drive_cache) > 1e6:
            shutil.copy(drive_cache, local_cache)
            print(f"{db}: cache copied from Drive")
        else:
            _download_complete(db, local_dir)
            D.load_database(local_dir, db, pre=pre, post=post)          # builds local cache
            shutil.copy(local_cache, drive_cache)
            print(f"{db}: cache built and saved to Drive ({os.path.getsize(drive_cache)/1e6:.0f} MB)")
        bs = D.load_database(local_dir, db, pre=pre, post=post)
        print(f"   {db}: {len(bs)} beats, N/S/V/F/Q = {bs.class_counts()}, "
              f"patients = {len(set(bs.patients().tolist()))}")
    return LOCAL
