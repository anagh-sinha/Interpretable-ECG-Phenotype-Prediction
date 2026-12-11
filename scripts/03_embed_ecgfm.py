#!/usr/bin/env python3
"""Step 3: ECG-FM embeddings (768 numbers per ECG) for one split. Needs a GPU for the
full training split (about 7 minutes for all 74,903 ECGs on one GPU).

    python scripts/03_embed_ecgfm.py --split train [--limit 10]

Run it in the "fairseq" environment (setup/setup_ecgfm_env.sh), for example as the
batch job  qsub -v SPLIT=train jobs/embed_ecgfm.qsub

Reads  data/echonext/derived/echonext_<split>_valid.csv and EchoNext_<split>_waveforms.npy
Writes outputs/embeddings/ecgfm_emb_<split>.npy    (rows in the same order as the CSV)
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgpipe import ecgfm  # noqa: E402
from ecgpipe.paths import CHECKPOINT_DIR, DERIVED_DIR, EMBEDDING_DIR, check_data, waveform_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N ECGs (pilot run)")
    ap.add_argument("--batch", type=int, default=64, help="ECGs per forward pass")
    a = ap.parse_args()
    check_data()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"   # CPU works for a small pilot

    # Download the pretrained weights the first time.
    ckpt = CHECKPOINT_DIR / "ecg-fm" / ecgfm.CKPT_FILE
    if not ckpt.exists():
        ecgfm.download_checkpoint(ckpt.parent)

    lab = ecgfm.split_rows(DERIVED_DIR, a.split)
    # Row numbers into the waveform file. [:None] keeps everything, so --limit is optional.
    rows = lab["row_in_split"].astype(int).to_numpy()[:a.limit]
    model = ecgfm.load_model(ckpt, device)

    t0 = time.time()
    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
    # Pilot runs get their own file name so they never overwrite the full embeddings.
    name = f"ecgfm_emb_{a.split}" + ("_pilot" if a.limit else "")
    parts = EMBEDDING_DIR / "parts" / name       # resumable blocks of 5,000 ECGs
    emb = ecgfm.embed_split(model, waveform_file(a.split), rows, a.batch, device=device, part_dir=str(parts))

    # Sanity checks before saving: one finite 768-d vector per ECG.
    assert emb.shape == (len(rows), ecgfm.EMB_DIM) and np.isfinite(emb).all()
    tmp = EMBEDDING_DIR / f"{name}.tmp.npy"
    np.save(tmp, emb)
    os.replace(tmp, EMBEDDING_DIR / f"{name}.npy")   # rename only once the file is complete
    print(f"{a.split}: {emb.shape} saved to {EMBEDDING_DIR / name}.npy  ({time.time() - t0:.0f}s on {device})")


if __name__ == "__main__":
    main()
