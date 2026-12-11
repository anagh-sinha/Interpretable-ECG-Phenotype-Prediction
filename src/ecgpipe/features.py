"""The five feature sets and the preprocessing applied before every classifier.

Feature sets (one row per ECG; the same ECGs, in the same order, in every set).
The name in brackets is the one used in the report and slides.
    machine4   4 intervals measured by the ECG device itself (EchoNext metadata):
               ventricular rate, PR interval, QRS duration, corrected QT
               ["ECG device features (4)"]
    markers40  the 40 existing, human-readable ECG features we measure ourselves
               (ecgpipe.markers)                       ["existing features (40)"]
    ecgfm40    the first 40 PCA components of the ECG-FM embeddings
                                                       ["deep-learning features, top 40"]
    combined   markers40 + ecgfm40 side by side        ["existing + deep-learning (80)"]
    ecgfm768   all 768 ECG-FM numbers, without PCA     ["deep-learning features (768)"]

Preprocessing follows the 7-step workflow from the course. Every step is fitted on the
training split only and then applied unchanged to validation and test, so no
information from the test patients can leak into training.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .paths import DATA_DIR, DERIVED_DIR, EMBEDDING_DIR, SPLITS

# The two prediction targets and the label column of each.
TARGETS = {"LVEF": "lvef_lte_45_flag",     # weak pumping: ejection fraction <= 45%
           "LVWT": "lvwt_gte_13_flag"}     # thick wall: wall thickness >= 1.3 cm

# Interval columns of the EchoNext metadata measured by the ECG machine itself.
MACHINE4 = ["ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected"]

FEATURE_SETS = ["machine4", "markers40", "ecgfm40", "combined", "ecgfm768"]
# Plain-language names used in every figure legend (same wording as the report).
FEATURE_LABEL = {"machine4": "ECG device features (4)", "markers40": "Existing features (40)",
                 "ecgfm40": "Deep-learning features, top 40 (PCA)", "combined": "Existing + deep-learning (80)",
                 "ecgfm768": "Deep-learning features, all 768"}

# Columns of the marker table that are identifiers or quality flags, not features.
_NOT_FEATURES = ("ecg_key", "patient_key", "split", "row_in_split", "qc_noise", "qc_ok")


def load_feature_sets(quick=False, seed=0):
    """Load labels and all five feature sets for train, val and test.

    Returns {split: {"y": {target: labels}, "lab": label table, <feature set>: DataFrame}}.
    With quick=True the training split is cut to 3,000 random ECGs (smoke test).
    """
    # The metadata table holds the 4 device intervals; indexing by ecg_key lets us pick
    # the rows of exactly the ECGs in each label table, in the same order.
    meta = pd.read_csv(DATA_DIR / "echonext_metadata_100k.csv", index_col=0).set_index("ecg_key")
    out = {}
    for s in SPLITS:
        lab = pd.read_csv(DERIVED_DIR / f"echonext_{s}_valid.csv")      # labels, one row per ECG
        mk = pd.read_csv(DERIVED_DIR / f"markers_{s}.csv")              # 40 markers
        pc = pd.read_csv(DERIVED_DIR / f"ecgfm_pca40_{s}.csv")          # 40 PCA components
        # All tables must list the same ECGs in the same order.
        assert (mk.ecg_key.values == lab.ecg_key.values).all()
        assert (pc.ecg_key.values == lab.ecg_key.values).all()
        # Keep only the real feature columns (drop ids and quality-control flags).
        mcols = [c for c in mk.columns if c not in _NOT_FEATURES]
        pcols = [c for c in pc.columns if c.startswith("pc_")]
        assert len(mcols) == 40 and len(pcols) == 40
        out[s] = {
            "y": {t: lab[c].to_numpy(int) for t, c in TARGETS.items()},     # 0 = healthy, 1 = sick
            "machine4": meta.loc[lab.ecg_key, MACHINE4].reset_index(drop=True),
            "markers40": mk[mcols].reset_index(drop=True),
            "ecgfm40": pc[pcols].reset_index(drop=True),
            "lab": lab,
        }
        # The combined set is just the two 40-column tables placed side by side.
        out[s]["combined"] = pd.concat([out[s]["markers40"], out[s]["ecgfm40"]], axis=1)
        emb = np.load(EMBEDDING_DIR / f"ecgfm_emb_{s}.npy")             # raw 768-d embeddings
        assert emb.shape == (len(lab), 768)
        out[s]["ecgfm768"] = pd.DataFrame(emb, columns=[f"e{j:03d}" for j in range(768)])

    if quick:
        # Keep 3,000 random training ECGs (the same ones for every feature set).
        t = out["train"]
        keep = np.sort(np.random.default_rng(seed).choice(len(t["lab"]), 3000, replace=False))
        # Cut every entry of the training dict with the same row numbers: label arrays
        # are indexed directly, DataFrames with iloc.
        out["train"] = {k: ({kk: vv[keep] for kk, vv in v.items()} if k == "y"
                            else v.iloc[keep].reset_index(drop=True))
                        for k, v in t.items()}
        out["train"]["keep"] = keep       # remembered so the raw embeddings can be cut the same way
    return out


class Clipper(BaseEstimator, TransformerMixin):
    """Outlier handling: clip each feature to its training 0.5th and 99.5th percentiles.

    Written as a scikit-learn transformer so it can sit inside a Pipeline: the limits
    are learned in fit() on the training data and reused in transform().
    """

    def __init__(self, lo=0.5, hi=99.5):
        self.lo, self.hi = lo, hi

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.a_ = np.percentile(X, self.lo, axis=0)     # lower limit per feature
        self.b_ = np.percentile(X, self.hi, axis=0)     # upper limit per feature
        return self

    def transform(self, X):
        # Values outside the training limits are set to the nearest limit.
        return np.clip(np.asarray(X, float), self.a_, self.b_)


def preprocessor(clip=True, indicators=True):
    """The preprocessing steps placed in front of every classifier.

    1. Missing values: fill with the training median. With indicators=True a 0/1
       "was missing" column is added per incomplete feature, so the model can use
       the fact that a marker could not be measured.
    2. Outliers: clip to the training 0.5-99.5% range (Clipper).
    3. Standardise to mean 0 and standard deviation 1, which k-NN, the SVMs, the
       neural network and the regularised linear models need.
    """
    # Returned as a list so the caller can append a classifier and build a Pipeline;
    # the Pipeline then fits all of these steps on the training data only.
    steps = [SimpleImputer(strategy="median", add_indicator=indicators)]
    if clip:
        steps.append(Clipper())
    steps.append(StandardScaler())
    return steps
