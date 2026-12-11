#!/usr/bin/env python3
"""Step 2: measure the 40 clinical markers for every ECG of one split.

    python scripts/02_extract_markers.py --split train [--limit N] [--procs 8]

Reads  data/echonext/derived/echonext_<split>_valid.csv   (which ECGs, and their rows)
       data/echonext/EchoNext_<split>_waveforms.npy       (raw signals, read memory-mapped)
Writes data/echonext/derived/markers_<split>.csv          (restricted: stays on the cluster)

The ECGs are independent, so they are processed in parallel by a pool of worker
processes. A few minutes for the training split on 4 cores.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgpipe.markers import MARKERS, QC, extract_markers  # noqa: E402
from ecgpipe.paths import DERIVED_DIR, check_data, label_file, waveform_file  # noqa: E402

_WAVES = None   # waveform array, opened once per worker process


def _init_worker(path):
    """Runs once in each worker: open the waveform file memory-mapped (read on demand)."""
    global _WAVES
    _WAVES = np.load(path, mmap_mode="r")


def _work(rows):
    """Markers for a list of row numbers. _WAVES[r, 0] is one ECG of shape (2500, 12)."""
    return [extract_markers(np.array(_WAVES[r, 0])) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N ECGs (quick test)")
    # NSLOTS is the number of cores granted by the SCC batch system.
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NSLOTS", 4)))
    ap.add_argument("--out", default=None, help="output CSV (default: derived/markers_<split>.csv)")
    a = ap.parse_args()
    check_data()

    # Which ECGs to process, and where each one sits in the waveform file.
    lab = pd.read_csv(label_file(a.split))
    if a.limit:
        lab = lab.iloc[:a.limit]
    rows = lab["row_in_split"].astype(int).tolist()
    chunks = [rows[i:i + 200] for i in range(0, len(rows), 200)]   # 200 ECGs per task

    t0 = time.time()
    res = []
    with Pool(a.procs, initializer=_init_worker, initargs=(str(waveform_file(a.split)),)) as pool:
        # imap keeps the chunks in order, so the results line up with the label table.
        for k, part in enumerate(pool.imap(_work, chunks)):
            res.extend(part)
            if k % 20 == 0:
                print(f"{len(res)}/{len(rows)} ECGs  {time.time() - t0:.0f}s", flush=True)

    # One row per ECG: the 40 markers followed by the two quality-control columns.
    feats = pd.DataFrame(res, columns=MARKERS + QC)
    # Keep the identifiers next to the markers so the tables can be joined later.
    out = pd.concat([lab[["ecg_key", "patient_key", "split", "row_in_split"]].reset_index(drop=True), feats], axis=1)
    path = a.out or DERIVED_DIR / f"markers_{a.split}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path}  shape={out.shape}  {time.time() - t0:.0f}s")
    # Missing values are expected (e.g. no P wave in atrial fibrillation); step 5 fills them.
    print("share of ECGs where each marker could not be measured:")
    print(feats.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
