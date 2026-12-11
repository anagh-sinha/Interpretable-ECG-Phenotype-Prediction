"""Folder locations used by every script and notebook.

Import these instead of typing paths by hand:

    from ecgpipe.paths import DATA_DIR, DERIVED_DIR, CHECKPOINT_DIR, OUTPUT_DIR

Layout (all paths are found from the location of this file, so they work for
every team member who clones the repository):

    data/echonext/            symbolic link to the EchoNext download (raw .npy + metadata CSV)
    data/echonext/derived/    per-ECG tables we create (labels, markers, PCA features)
    checkpoints/              the downloaded ECG-FM model weights
    outputs/                  embeddings and aggregate results

EchoNext is restricted data (PhysioNet data-use agreement). The raw files and
everything derived per patient stay on the BU cluster. .gitignore excludes
data/, checkpoints/ and outputs/, so none of it can be committed by accident.
"""
import os
from pathlib import Path

# This file is src/ecgpipe/paths.py, so the repository root is three levels up.
PROJECT_DIR = Path(__file__).resolve().parents[2]

# EchoNext folder. Either create the link once:
#     ln -sfn /path/to/echonext data/echonext
# or point the ECHONEXT_DIR environment variable at the download.
DATA_DIR = Path(os.environ.get("ECHONEXT_DIR", PROJECT_DIR / "data" / "echonext"))

# Tables we derive from EchoNext (still restricted, so they live next to the data).
DERIVED_DIR = DATA_DIR / "derived"

# Pretrained model weights and all results. OUTPUT_DIR can be redirected with an
# environment variable, which is handy for test runs that should not overwrite results.
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
OUTPUT_DIR = Path(os.environ.get("ECG_OUTPUT_DIR", PROJECT_DIR / "outputs"))
EMBEDDING_DIR = OUTPUT_DIR / "embeddings"     # ECG-FM vectors, one .npy per split
RESULTS_DIR = OUTPUT_DIR / "results"          # metrics, ablations, predictions

# Report material produced by scripts/06_make_figures.py (aggregate numbers only).
FIGURE_DIR = PROJECT_DIR / "docs" / "report" / "figures"
TABLE_DIR = PROJECT_DIR / "docs" / "report" / "tables"

# The three official EchoNext splits. "no_split" is never used.
SPLITS = ["train", "val", "test"]


def waveform_file(split):
    """Path of the raw waveform array of one split, shape (n_ecgs, 1, 2500, 12)."""
    return DATA_DIR / f"EchoNext_{split}_waveforms.npy"


def label_file(split):
    """Path of our cleaned label table of one split (made by scripts/01_make_split_csvs.py)."""
    return DERIVED_DIR / f"echonext_{split}_valid.csv"


def check_data():
    """Stop early with a clear message if the EchoNext folder cannot be found."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"EchoNext data not found at {DATA_DIR}.\n"
            "Create the link with  ln -sfn <EchoNext folder> data/echonext  "
            "or set the ECHONEXT_DIR environment variable."
        )
