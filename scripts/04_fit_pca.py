#!/usr/bin/env python3
"""Step 4: compress the 768-d ECG-FM embeddings to 40 PCA features.

    python scripts/04_fit_pca.py [--n-components 40]

PCA (from the course) finds the directions in which the embeddings vary most: the
top eigenvectors of the training covariance matrix. Keeping 40 of them gives the
learned features the same size as our 40 clinical markers, so the comparison is fair.
The 40 components keep about 71% of the variance.

The scaler and PCA are fitted on the TRAINING embeddings only and then applied
unchanged to validation and test (no leakage).

Reads  outputs/embeddings/ecgfm_emb_{train,val,test}.npy
       data/echonext/derived/echonext_{split}_valid.csv
Writes data/echonext/derived/ecgfm_pca40_{split}.csv     (ids, labels, pc_01 ... pc_40)
       checkpoints/ecgfm_pca40.joblib                     (the fitted transform)
"""
import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgpipe.paths import CHECKPOINT_DIR, DERIVED_DIR, EMBEDDING_DIR, SPLITS, label_file  # noqa: E402

ID_COLS = ["ecg_key", "patient_key", "split", "row_in_split"]
LABELS = ["lvef_value", "lvwt_max", "lvef_lte_45_flag", "lvwt_gte_13_flag"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-components", type=int, default=40)
    ap.add_argument("--out-dir", default=str(DERIVED_DIR), help="where to write the CSVs")
    a = ap.parse_args()
    k = a.n_components
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Label tables (for the ids) and the raw 768-number embeddings of every split.
    lab = {s: pd.read_csv(label_file(s)) for s in SPLITS}
    emb = {s: np.load(EMBEDDING_DIR / f"ecgfm_emb_{s}.npy") for s in SPLITS}
    for s in SPLITS:   # one embedding per labelled ECG, in the same order
        assert emb[s].shape == (len(lab[s]), 768), (s, emb[s].shape)

    # Standardise every embedding dimension, then PCA. Fitted on train only.
    pca_pipe = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=0))
    pca_pipe.fit(emb["train"])
    # Share of the total variance captured by the kept components (about 0.71 for 40).
    kept = pca_pipe[-1].explained_variance_ratio_.sum()
    print(f"{k} components keep {kept:.1%} of the variance of the training embeddings")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pca_pipe, CHECKPOINT_DIR / f"ecgfm_pca{k}.joblib")   # reusable transform

    pc_cols = [f"pc_{i + 1:02d}" for i in range(k)]
    for s in SPLITS:
        Z = pca_pipe.transform(emb[s])          # (n_ecgs, 40): uses the TRAIN mean, scale and axes
        table = pd.concat([lab[s][ID_COLS + LABELS].reset_index(drop=True),
                           pd.DataFrame(Z, columns=pc_cols)], axis=1)
        path = out_dir / f"ecgfm_pca{k}_{s}.csv"
        table.to_csv(path, index=False)
        print(f"wrote {path}  {table.shape}")


if __name__ == "__main__":
    main()
