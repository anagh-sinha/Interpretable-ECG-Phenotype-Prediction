#!/usr/bin/env python3
"""Step 5: every classification experiment in the final report.

    python scripts/05_run_experiments.py --part main|ablations|interp|all --jobs 8
    python scripts/05_run_experiments.py --quick        # smoke test, 3,000 training ECGs

Parts
-----
main       9 classifiers x 5 feature sets x 2 targets = 90 models. Settings are chosen
           on validation; each chosen model is evaluated ONCE on the test split, with
           bootstrap 95% intervals and paired comparisons between feature sets.
ablations  experiments that change one thing at a time: number of PCA components,
           class weights, missing-value handling, regularisation strength, training size.
interp     which markers matter: single-marker AUROC, regression weights, and which
           clinical measurements the ECG-FM components follow.

Writes aggregate results to outputs/results/. The per-ECG test predictions are
restricted data and stay in outputs/ (excluded from Git).
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgpipe.evaluation import bootstrap, metrics, paired_auroc_difference, spec90_cut, youden_cut  # noqa: E402
from ecgpipe.features import FEATURE_SETS, TARGETS, load_feature_sets, preprocessor  # noqa: E402
from ecgpipe.models import SEED, model_grid, score  # noqa: E402
from ecgpipe.paths import EMBEDDING_DIR, RESULTS_DIR, SPLITS  # noqa: E402

warnings.filterwarnings("ignore")   # convergence warnings of the weakest settings in the grid

# Feature-set pairs compared with the paired bootstrap: (a, b) reports AUROC(a) - AUROC(b).
COMPARISONS = [("ecgfm40", "markers40"), ("ecgfm40", "machine4"), ("markers40", "machine4"),
               ("combined", "ecgfm40"), ("ecgfm768", "ecgfm40"), ("ecgfm768", "markers40"),
               ("ecgfm768", "combined")]


# ============================================================================= main experiment
def run_one(D, fs, target, n_boot):
    """Tune, select and test all nine classifiers on one feature set and one target."""
    rng = np.random.default_rng(SEED)
    # Feature tables and 0/1 labels of the three splits for this experiment.
    Xtr, Xva, Xte = D["train"][fs], D["val"][fs], D["test"][fs]
    ytr, yva, yte = D["train"]["y"][target], D["val"]["y"][target], D["test"]["y"][target]
    # 10,000 training ECGs used to report the training AUROC (to see overfitting).
    tr_eval = rng.choice(len(ytr), min(10000, len(ytr)), replace=False)
    rows, preds = [], {}

    for mname, grid in model_grid().items():
        best = None                    # (validation AUROC, setting, fitted pipeline, ...)
        # ---- tuning: fit every setting on train, score it on validation
        for plabel, make, sub in grid:
            # Training rows to use: all of them, or a fixed random subset for the slow RBF SVM.
            idx = (np.arange(len(ytr)) if sub is None or sub >= len(ytr)
                   else np.sort(np.random.default_rng(SEED).choice(len(ytr), sub, replace=False)))
            # The preprocessing is part of the pipeline, so it is fitted on train only.
            pipe = make_pipeline(*preprocessor(), make())
            t0 = time.time()
            pipe.fit(Xtr.iloc[idx], ytr[idx])
            fit_s = time.time() - t0
            sva = score(pipe, Xva)                                     # validation risk scores
            auc_va = roc_auc_score(yva, sva)
            rows.append({"feature_set": fs, "target": target, "model": mname, "params": plabel,
                         "val_auroc": auc_va, "fit_seconds": fit_s, "n_train": len(idx), "stage": "tuning"})
            if best is None or auc_va > best[0]:
                best = (auc_va, plabel, pipe, sva, fit_s, len(idx))

        # ---- testing: only the setting with the best validation AUROC
        auc_va, plabel, pipe, sva, fit_s, ntr = best
        t0 = time.time()
        ste = score(pipe, Xte)
        pred_ms = (time.time() - t0) / len(yte) * 1000 * 1000      # ms per 1000 ECGs
        str_ = score(pipe, Xtr.iloc[tr_eval])                       # training scores (overfitting check)
        # Both thresholds come from the validation scores, never from test.
        cut, cut90 = youden_cut(yva, sva), spec90_cut(yva, sva)
        m = metrics(yte, ste, cut, cut90)
        ci = bootstrap(yte, ste, cut, cut90, np.random.default_rng(SEED), n_boot)
        r = {"feature_set": fs, "target": target, "model": mname, "params": plabel, "stage": "test",
             "val_auroc": auc_va, "train_auroc": roc_auc_score(ytr[tr_eval], str_),
             "fit_seconds": fit_s, "predict_ms_per_1000": pred_ms, "n_train": ntr}
        r.update({f"test_{k}": v for k, v in m.items()})
        r.update({f"test_{k}_ci": v for k, v in ci.items()})
        rows.append(r)
        preds[mname] = {"test": ste, "val": sva}                    # kept for the paired comparisons
    return rows, preds


def part_main(D, jobs, n_boot):
    # The 10 (feature set, target) combinations run in parallel.
    tasks = [(fs, t) for fs in FEATURE_SETS for t in TARGETS]
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(run_one)(D, fs, t, n_boot) for fs, t in tasks)
    # Parallel returns the results in the order of the tasks, so zip lines them up again.
    rows, preds = [], {}
    for (fs, t), (r, p) in zip(tasks, out):
        rows += r
        preds[(fs, t)] = p
    df = pd.DataFrame(rows)
    df.to_json(RESULTS_DIR / "main_results.json", orient="records", indent=1)
    test = df[df.stage == "test"].copy()

    # For each feature set, the classifier with the best VALIDATION AUROC represents it.
    best = test.loc[test.groupby(["feature_set", "target"]).val_auroc.idxmax()]
    diffs = []
    for t in TARGETS:
        yte = D["test"]["y"][t]
        b = best[best.target == t].set_index("feature_set")
        # Test scores of the chosen classifier of every feature set.
        s = {fs: preds[(fs, t)][b.loc[fs, "model"]]["test"] for fs in FEATURE_SETS}
        for a, c in COMPARISONS:
            diff, lo, hi = paired_auroc_difference(yte, s[a], s[c], np.random.default_rng(SEED), n_boot)
            diffs.append({"target": t, "a": a, "b": c, "model_a": b.loc[a, "model"], "model_b": b.loc[c, "model"],
                          "auroc_diff": diff, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(diffs).to_csv(RESULTS_DIR / "paired_differences.csv", index=False)
    best.to_json(RESULTS_DIR / "best_per_feature_set.json", orient="records", indent=1)
    # Test scores of every model, used for the ROC figure (restricted: stays in outputs/).
    np.save(RESULTS_DIR / "test_predictions.npy",
            {f"{fs}|{t}|{m}": v["test"] for (fs, t), p in preds.items() for m, v in p.items()}, allow_pickle=True)
    print(test[["feature_set", "target", "model", "params", "val_auroc", "train_auroc", "test_auroc"]].round(3).to_string())
    print(pd.DataFrame(diffs).round(3).to_string())


# ============================================================================= ablations
def lr_auc(Xtr, ytr, Xva, yva, C=1.0, weight="balanced", **pp):
    """Fit logistic regression (with the usual preprocessing) and return validation AUROC."""
    pipe = make_pipeline(*preprocessor(**pp), LogisticRegression(C=C, class_weight=weight, max_iter=3000))
    pipe.fit(Xtr, ytr)
    return roc_auc_score(yva, pipe.predict_proba(Xva)[:, 1]), pipe


def part_ablations(D):
    """Change one thing at a time and record the validation (or test) AUROC."""
    rows = []

    # A1: how many PCA components? PCA up to 320 components on the raw embeddings,
    # then logistic regression on the first k of them.
    E = {s: np.load(EMBEDDING_DIR / f"ecgfm_emb_{s}.npy") for s in SPLITS}
    if "keep" in D["train"]:                       # quick mode: same subsample as the features
        E["train"] = E["train"][D["train"]["keep"]]
    sc = StandardScaler().fit(E["train"])
    Z = {s: sc.transform(E[s]) for s in SPLITS}
    pca = PCA(n_components=320, random_state=SEED).fit(Z["train"])
    P = {s: pca.transform(Z[s]) for s in SPLITS}
    cum = np.cumsum(pca.explained_variance_ratio_)  # variance kept by the first k components
    for t in TARGETS:
        for k in (2, 5, 10, 20, 40, 80, 160, 320):
            a, _ = lr_auc(P["train"][:, :k], D["train"]["y"][t], P["val"][:, :k], D["val"]["y"][t], C=1.0)
            rows.append({"ablation": "pca_components", "target": t, "setting": k, "val_auroc": a, "variance": cum[k - 1]})
        # 768 = no PCA. More features need a stronger penalty (smaller C).
        a, _ = lr_auc(Z["train"], D["train"]["y"][t], Z["val"], D["val"]["y"][t], C=0.01)
        rows.append({"ablation": "pca_components", "target": t, "setting": 768, "val_auroc": a, "variance": 1.0})

    # A2: class weights vs. a tuned threshold (ECG-FM 40, logistic regression), on test.
    # Without weights the default threshold 0.5 misses most patients, but AUROC is unchanged.
    for t in TARGETS:
        for w in ("balanced", None):
            _, pipe = lr_auc(D["train"]["ecgfm40"], D["train"]["y"][t], D["val"]["ecgfm40"], D["val"]["y"][t], weight=w)
            sva, ste = pipe.predict_proba(D["val"]["ecgfm40"])[:, 1], pipe.predict_proba(D["test"]["ecgfm40"])[:, 1]
            yte = D["test"]["y"][t]
            cut = youden_cut(D["val"]["y"][t], sva)
            rows.append({"ablation": "class_weight", "target": t, "setting": str(w),
                         "test_auroc": roc_auc_score(yte, ste),
                         "test_bal_acc_at_0.5": balanced_accuracy_score(yte, ste >= 0.5),
                         "test_sens_at_0.5": (ste[yte == 1] >= 0.5).mean(),
                         "test_spec_at_0.5": (ste[yte == 0] < 0.5).mean(),
                         "test_bal_acc_at_val_cut": balanced_accuracy_score(yte, ste >= cut)})

    # A3: missing values and outliers (markers, logistic regression).
    for t in TARGETS:
        ytr, yva = D["train"]["y"][t], D["val"]["y"][t]
        Xtr, Xva = D["train"]["markers40"], D["val"]["markers40"]
        # Option 1: drop every ECG with a missing marker (and see how many are left).
        ok_tr, ok_va = Xtr.notna().all(1).to_numpy(), Xva.notna().all(1).to_numpy()
        a, _ = lr_auc(Xtr[ok_tr], ytr[ok_tr], Xva[ok_va], yva[ok_va])
        rows.append({"ablation": "missing", "target": t, "setting": "drop incomplete ECGs", "val_auroc": a,
                     "coverage_val": ok_va.mean()})
        # Options 2-4: fill in instead of dropping, with and without flags and clipping.
        for lab, pp in [("median imputation", dict(indicators=False)),
                        ("median + missing flags", dict(indicators=True)),
                        ("median + flags, no clipping", dict(indicators=True, clip=False))]:
            a, _ = lr_auc(Xtr, ytr, Xva, yva, **pp)
            rows.append({"ablation": "missing", "target": t, "setting": lab, "val_auroc": a, "coverage_val": 1.0})

    # A4: regularisation path: training and validation AUROC as the penalty changes.
    for fs in ("markers40", "ecgfm40"):
        for t in TARGETS:
            for C in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100):
                pipe = make_pipeline(*preprocessor(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
                pipe.fit(D["train"][fs], D["train"]["y"][t])
                rows.append({"ablation": "regularization", "target": t, "feature_set": fs, "setting": C,
                             "train_auroc": roc_auc_score(D["train"]["y"][t], pipe.predict_proba(D["train"][fs])[:, 1]),
                             "val_auroc": roc_auc_score(D["val"]["y"][t], pipe.predict_proba(D["val"][fs])[:, 1])})

    # A5: learning curve: validation AUROC against the number of training ECGs, for a
    # simple model (logistic regression) and a flexible one (gradient-boosted trees).
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(D["train"]["lab"]))
    for fs in ("ecgfm40", "markers40"):
        for t in TARGETS:
            for n in (250, 1000, 4000, 16000, 65968):
                if n > len(order):
                    continue
                idx = np.sort(order[:n])     # nested subsets: each size contains the smaller ones
                for mname, est in [("Logistic regression", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
                                   ("Gradient-boosted trees", HistGradientBoostingClassifier(
                                       learning_rate=0.05, max_leaf_nodes=15, max_iter=600, early_stopping=True,
                                       n_iter_no_change=30, class_weight="balanced", random_state=SEED))]:
                    pipe = make_pipeline(*preprocessor(), est).fit(D["train"][fs].iloc[idx], D["train"]["y"][t][idx])
                    rows.append({"ablation": "learning_curve", "target": t, "feature_set": fs, "model": mname, "setting": n,
                                 "val_auroc": roc_auc_score(D["val"]["y"][t], pipe.predict_proba(D["val"][fs])[:, 1])})

    df = pd.DataFrame(rows)
    df.to_json(RESULTS_DIR / "ablations.json", orient="records", indent=1)
    print(df.round(3).to_string())


# ============================================================================= interpretability
def part_interp(D):
    """Which features drive the predictions (training split only, so test stays untouched)."""
    rng = np.random.default_rng(SEED)

    # I1: AUROC of each marker on its own (training split). Values below 0.5 mean the
    # marker is LOWER in patients; the figure shows max(AUROC, 1 - AUROC) and the direction.
    uni = []
    for c in D["train"]["markers40"].columns:
        x = D["train"]["markers40"][c]
        ok = x.notna().to_numpy()
        for t in TARGETS:
            a = roc_auc_score(D["train"]["y"][t][ok], x[ok])
            uni.append({"marker": c, "target": t, "auroc": a, "missing": 1 - ok.mean()})
    pd.DataFrame(uni).to_csv(RESULTS_DIR / "univariate_auroc.csv", index=False)

    # I2: standardised logistic-regression weights of the markers, with bootstrap
    # intervals over 100 resamples of the training set. Some markers are sums of others
    # (Cornell = R(aVL) + |S(V3)|), so these weights are unstable; the report therefore
    # shows the single-marker AUROC instead.
    coefs = []
    names = list(D["train"]["markers40"].columns)
    for t in TARGETS:
        X, y = D["train"]["markers40"], D["train"]["y"][t]
        B = []
        for b in range(101):
            i = np.arange(len(y)) if b == 0 else rng.integers(0, len(y), len(y))   # b = 0: full data
            pipe = make_pipeline(*preprocessor(indicators=False), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
            pipe.fit(X.iloc[i], y[i])
            B.append(pipe[-1].coef_[0][:len(names)])
        B = np.array(B)
        for j, n in enumerate(names):
            coefs.append({"marker": n, "target": t, "coef": B[0, j],
                          "ci_lo": np.percentile(B[1:, j], 2.5), "ci_hi": np.percentile(B[1:, j], 97.5)})
    pd.DataFrame(coefs).to_csv(RESULTS_DIR / "marker_coefficients.csv", index=False)

    # I3: what do the most important ECG-FM components measure? Spearman (rank)
    # correlation of each with every marker and machine interval, training split.
    rel = []
    ref = pd.concat([D["train"]["markers40"], D["train"]["machine4"].add_prefix("machine_")], axis=1)
    rk = ref.rank()
    for t in TARGETS:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
        pipe.fit(D["train"]["ecgfm40"], D["train"]["y"][t])
        w = pipe[-1].coef_[0]
        for j in np.argsort(-np.abs(w))[:5]:          # the 5 components with the largest weights
            pc = D["train"]["ecgfm40"].iloc[:, j].rank()
            r = rk.corrwith(pc).dropna()              # Pearson on ranks = Spearman correlation
            top = r.abs().sort_values(ascending=False).index[:3]
            rel.append({"target": t, "component": f"pc_{j + 1:02d}", "coef": w[j],
                        "top_related": "; ".join(f"{n} ({r[n]:+.2f})" for n in top)})
    pd.DataFrame(rel).to_csv(RESULTS_DIR / "ecgfm_component_meaning.csv", index=False)
    print(pd.DataFrame(rel).to_string())


# ============================================================================= entry point
def main():
    global RESULTS_DIR      # redirected to a sub-folder in quick mode
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", choices=["main", "ablations", "interp", "all"])
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("NSLOTS", 4)), help="parallel workers")
    ap.add_argument("--quick", action="store_true", help="smoke test on 3,000 training ECGs")
    a = ap.parse_args()

    n_boot = 1000
    if a.quick:            # fewer resamples, and results in a separate folder
        n_boot = 50
        RESULTS_DIR = RESULTS_DIR / "quick"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # Load every feature set once; all three parts reuse the same data.
    D = load_feature_sets(quick=a.quick, seed=SEED)
    if a.part in ("main", "all"):
        part_main(D, a.jobs, n_boot)
    if a.part in ("ablations", "all"):
        part_ablations(D)
    if a.part in ("interp", "all"):
        part_interp(D)
    with open(RESULTS_DIR / f"run_{a.part}.json", "w") as f:
        json.dump({"seconds": time.time() - t0, "part": a.part}, f)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
