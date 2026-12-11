#!/usr/bin/env python3
"""Step 1: one cleaned label table per split, with only the ECGs that have BOTH echo values.

    python scripts/01_make_split_csvs.py

Reads  data/echonext/echonext_metadata_100k.csv          (one row per ECG, 100,000 rows)
Writes data/echonext/derived/echonext_{train,val,test}_valid.csv

Columns: ecg_key, patient_key, split, row_in_split, lvef_value, lvwt_max,
         lvef_lte_45_flag, lvwt_gte_13_flag

Why this step matters: in EchoNext a missing echo value is stored with a flag of 0,
and 0 also means "healthy". Keeping those ECGs would train the models on wrong
labels, so only ECGs with both LVEF and wall thickness measured are kept.
"""
import os
import sys

import pandas as pd

# Make the ecgpipe package (in src/) importable without installing it.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgpipe.paths import DATA_DIR, DERIVED_DIR, SPLITS, check_data  # noqa: E402

COLS = ["ecg_key", "patient_key", "split", "row_in_split", "lvef_value",
        "lvwt_max", "lvef_lte_45_flag", "lvwt_gte_13_flag"]


def main():
    check_data()
    # index_col=0: the first CSV column is just a row counter, not a feature.
    meta = pd.read_csv(DATA_DIR / "echonext_metadata_100k.csv", index_col=0)

    # Position of each ECG inside its split. The metadata rows of a split are in the
    # same order as the rows of EchoNext_<split>_waveforms.npy, so this number is the
    # index of the ECG's waveform. It is computed BEFORE filtering so it stays valid.
    meta["row_in_split"] = meta.groupby("split").cumcount()

    # EchoNext gives two wall measurements (septum and posterior wall, in cm);
    # the thick-wall label uses the larger of the two.
    meta["lvwt_max"] = meta[["ivs_measurement", "lvpw_measurement"]].max(axis=1)

    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        d = meta[meta["split"] == split]
        # Keep the ECG only if both echo measurements exist (see the note at the top).
        valid = d[d["lvef_value"].notna() & d["lvwt_max"].notna()][COLS]
        out = DERIVED_DIR / f"echonext_{split}_valid.csv"
        valid.to_csv(out, index=False)
        print(f"{split:5s} {len(valid):6d} of {len(d):6d} ECGs kept ({len(d) - len(valid)} dropped) -> {out}")
        print(f"      weak pumping: {valid['lvef_lte_45_flag'].mean():.3f}   "
              f"thick wall: {valid['lvwt_gte_13_flag'].mean():.3f}   "
              f"patients: {valid['patient_key'].nunique()}")

    # The official splits must not share patients, otherwise test scores are optimistic.
    # Collect the set of patient ids of each split and check that the sets do not overlap.
    keys = {s: set(pd.read_csv(DERIVED_DIR / f"echonext_{s}_valid.csv").patient_key) for s in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not keys[a] & keys[b], f"patients shared between {a} and {b}"
    print("check passed: no patient appears in two splits")


if __name__ == "__main__":
    main()
