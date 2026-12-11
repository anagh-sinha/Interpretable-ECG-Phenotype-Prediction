#!/usr/bin/env python3
"""Step 6: figures and LaTeX tables for the report, from the aggregate results.

    python scripts/06_make_figures.py [--results outputs/results]

Reads  outputs/results/*.json, *.csv, test_predictions.npy and the test labels
Writes docs/report/figures/fig_*.pdf/.png and docs/report/tables/*.tex

Only aggregate numbers (AUROC, curves, counts) leave the cluster this way; no
per-patient data ends up in the figures or tables.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                        # draw to files, no display needed on the cluster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgpipe.features import FEATURE_LABEL as FSL, FEATURE_SETS as FS, TARGETS  # noqa: E402
from ecgpipe.models import MODEL_ORDER as MODELS  # noqa: E402
from ecgpipe.paths import DERIVED_DIR, FIGURE_DIR, RESULTS_DIR, TABLE_DIR  # noqa: E402

TNAME = {"LVEF": "Weak pumping (LVEF $\\leq$ 45%)", "LVWT": "Thick heart wall ($\\geq$ 1.3 cm)"}
# Okabe-Ito colour-blind-safe palette, one fixed colour per feature set in every figure.
COL = {"machine4": "#999999", "markers40": "#E69F00", "ecgfm40": "#0072B2", "combined": "#009E73", "ecgfm768": "#CC79A7"}
# Readable names of the markers for the figure axes.
NICE = {"hr_bpm": "Heart rate", "rr_mean_ms": "Mean beat-to-beat interval", "sdnn_ms": "Heart-rate variability (SDNN)",
        "rmssd_ms": "Heart-rate variability (RMSSD)", "qrs_ms": "QRS duration", "qt_ms": "QT interval",
        "qtc_bazett_ms": "QTc (Bazett)", "qtc_fridericia_ms": "QTc (Fridericia)", "qrs_axis_deg": "QRS axis",
        "t_axis_deg": "T-wave axis", "qrs_t_angle_deg": "QRS-T angle", "qrs_vector_energy": "QRS energy (all leads)",
        "t_vector_peak": "T-wave peak (all leads)", "sokolow_lyon": "Sokolow-Lyon voltage", "cornell": "Cornell voltage"}
for _p in ("r", "s", "t", "p"):
    for _l in ("I", "II", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"):
        NICE[f"{_p}_{_l}"] = f"{_p.upper()} wave height, lead {_l}"

# One consistent look for all figures (serif font to match the LaTeX report).
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "legend.frameon": False, "savefig.bbox": "tight"})


def save(fig, name):
    """Save a figure as PDF (for LaTeX) and PNG (for slides), then free it."""
    fig.savefig(FIGURE_DIR / f"{name}.pdf")
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=200)
    plt.close(fig)


def fmt_ci(v, ci, pct=False):
    """'0.888 [0.875, 0.899]' style text for a value and its interval."""
    if pct:
        return f"{100 * v:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def write_rows(name, rows):
    """Write table rows (LaTeX, without the table header) to docs/report/tables/<name>.tex."""
    with open(TABLE_DIR / f"{name}.tex", "w") as f:
        f.write("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS_DIR))
    a = ap.parse_args()
    R = Path(a.results)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # All results written by step 5. main_results has one row per (classifier, feature set,
    # target, stage); we only plot the "test" stage, i.e. the model chosen on validation.
    main_df = pd.read_json(R / "main_results.json")
    test = main_df[main_df.stage == "test"].copy()
    best = pd.read_json(R / "best_per_feature_set.json")
    # Test-set scores of every model, stored as a dict {"<features>|<target>|<model>": scores}.
    preds = np.load(R / "test_predictions.npy", allow_pickle=True).item()
    test_labels = pd.read_csv(DERIVED_DIR / "echonext_test_valid.csv")
    yte = {t: test_labels[c].to_numpy() for t, c in TARGETS.items()}

    # ------------------------------------------------ ROC curves of the best model per feature set
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, t in zip(axes, TARGETS):
        for fs in FS:
            b = best[(best.feature_set == fs) & (best.target == t)].iloc[0]
            # fpr = share of healthy patients flagged, tpr = share of sick patients caught,
            # computed for every possible threshold on the score.
            fpr, tpr, _ = roc_curve(yte[t], preds[f"{fs}|{t}|{b.model}"])
            ax.plot(fpr, tpr, color=COL[fs], lw=1.6, label=f"{FSL[fs]}: {b.test_auroc:.3f}")
        ax.plot([0, 1], [0, 1], ls=":", color="k", lw=0.8)          # coin-flip diagonal
        ax.set(title=TNAME[t], xlabel="Healthy patients flagged (false alarms)", ylabel="Sick patients caught (sensitivity)",
               xlim=(0, 1), ylim=(0, 1))
        ax.legend(title="Features: test AUROC", fontsize=7, title_fontsize=7, loc="lower right", framealpha=0.9, frameon=True)
    save(fig, "fig_roc")

    # ------------------------------------------------ every classifier x feature set, test AUROC with 95% interval
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.6), sharey=True)
    for ax, t in zip(axes, TARGETS):
        for k, fs in enumerate(FS):
            d = test[(test.feature_set == fs) & (test.target == t)].set_index("model").loc[MODELS]
            y = np.arange(len(MODELS)) + (k - 2) * 0.15                # small vertical offset per feature set
            # errorbar() wants distances from the point, not the interval ends themselves.
            lo = d.test_auroc - d.test_auroc_ci.map(lambda c: c[0])
            hi = d.test_auroc_ci.map(lambda c: c[1]) - d.test_auroc
            ax.errorbar(d.test_auroc, y, xerr=[lo, hi], fmt="o", ms=3.5, color=COL[fs], lw=1, label=FSL[fs])
        ax.set_yticks(range(len(MODELS)), MODELS)
        ax.invert_yaxis()                                              # first classifier at the top
        ax.set(title=TNAME[t], xlabel="Test AUROC (line = 95% interval)")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(1.05, -0.16), ncol=3)
    save(fig, "fig_models")

    abl = pd.read_json(R / "ablations.json")

    # ------------------------------------------------ number of PCA components vs. AUROC and variance kept
    d = abl[abl.ablation == "pca_components"]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for t, ls in zip(TARGETS, ("-", "--")):
        dd = d[d.target == t].sort_values("setting")
        ax.plot(dd.setting, dd.val_auroc, ls, marker="o", ms=3, color="#0072B2", label={"LVEF": "Weak pumping", "LVWT": "Thick wall"}[t] + ": validation AUROC")
    ax2 = ax.twinx()                                                  # second y-axis for the variance
    dd = d[d.target == "LVEF"].sort_values("setting")
    ax2.plot(dd.setting, dd.variance, color="#999999", lw=1, marker=".", label="Share of variance kept")
    ax2.set_ylabel("Share of variance kept", color="#666666")
    ax2.set_ylim(0, 1.02)
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.axvline(40, color="k", lw=0.7, ls=":")                         # the 40 components we use
    ax.set(xscale="log", xlabel="Deep-learning features kept by PCA (768 = all)", ylabel="Validation AUROC")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    save(fig, "fig_pca")

    # ------------------------------------------------ learning curve (training-set size)
    d = abl[abl.ablation == "learning_curve"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, t in zip(axes, TARGETS):
        for fs in ("ecgfm40", "markers40"):
            for m, ls in (("Logistic regression", "-"), ("Gradient-boosted trees", "--")):
                dd = d[(d.target == t) & (d.feature_set == fs) & (d.model == m)].sort_values("setting")
                ax.plot(dd.setting, dd.val_auroc, ls, marker="o", ms=3, color=COL[fs], label=f"{FSL[fs]}, {m}")
        ax.set(xscale="log", title=TNAME[t], xlabel="Number of training ECGs", ylabel="Validation AUROC")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, "fig_learning")

    # ------------------------------------------------ regularisation path (training vs. validation AUROC)
    d = abl[abl.ablation == "regularization"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, t in zip(axes, TARGETS):
        for fs in ("markers40", "ecgfm40"):
            dd = d[(d.target == t) & (d.feature_set == fs)].sort_values("setting")
            ax.plot(dd.setting, dd.train_auroc, "--", color=COL[fs], lw=1, label=f"{FSL[fs]}, training")
            ax.plot(dd.setting, dd.val_auroc, "-", marker="o", ms=3, color=COL[fs], label=f"{FSL[fs]}, validation")
        ax.set(xscale="log", title=TNAME[t], xlabel="C (larger = weaker penalty)", ylabel="AUROC")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, "fig_reg")

    # ------------------------------------------------ the single markers that separate patients best
    # Single-marker AUROC is shown instead of regression weights because several markers
    # are exact or near-exact combinations of others (Cornell = R_aVL + |S_V3|; two QTc
    # formulas), which makes individual regression weights unstable (multicollinearity).
    uni = pd.read_csv(R / "univariate_auroc.csv")
    uni["sep"] = np.maximum(uni.auroc, 1 - uni.auroc)                 # separation, whatever the direction
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"wspace": 0.95})
    for ax, t in zip(axes, TARGETS):
        dd = uni[uni.target == t].sort_values("sep", ascending=False).head(10)[::-1]
        c = np.where(dd.auroc > 0.5, "#D55E00", "#0072B2")             # orange = higher in patients
        ax.barh([NICE.get(m, m) for m in dd.marker], dd.sep - 0.5, left=0.5, color=c)
        ax.set(title=TNAME[t], xlabel="AUROC of this feature alone", xlim=(0.5, 0.72))
        ax.tick_params(axis="y", labelsize=7.5)
    axes[1].legend(handles=[Patch(color="#D55E00", label="higher in sick patients"), Patch(color="#0072B2", label="lower in sick patients")],
                   fontsize=7, loc="upper center", bbox_to_anchor=(-0.4, -0.22), ncol=2)
    save(fig, "fig_coef")

    # ================================================ LaTeX tables (rows only; headers are in the .tex files)
    # Short feature-set names so the tables fit in one column of the report.
    SHORT_FS = {"machine4": "Device (4)", "markers40": "Existing (40)", "ecgfm40": "Deep-learning, top 40",
                "combined": "Combined (80)", "ecgfm768": "Deep-learning (768)"}
    SHORT_M = {"Logistic regression": "Logistic reg.", "LDA": "LDA", "k-NN": "$k$-NN", "Linear SVM": "Linear SVM",
               "RBF-kernel SVM": "RBF SVM", "Gradient-boosted trees": "Gradient boosting", "Random forest": "Random forest",
               "AdaBoost (stumps)": "AdaBoost", "Neural network (MLP)": "MLP"}
    TN = {"LVEF": "Weak pump", "LVWT": "Thick wall"}            # short condition names

    # Main results: best classifier per feature set and target.
    rows = []
    for t in TARGETS:
        for fs in FS:
            # best_per_feature_set holds the classifier with the highest validation AUROC.
            b = best[(best.feature_set == fs) & (best.target == t)].iloc[0]
            rows.append(f"{TN[t]} & {SHORT_FS[fs]} & {SHORT_M[b.model]} & {fmt_ci(b.test_auroc, b.test_auroc_ci)} & "
                        f"{b.test_auprc:.3f} & {100 * b.test_bal_acc:.1f} & {100 * b.test_sens_at_spec90:.1f} \\\\")
        rows.append("\\midrule")
    write_rows("main_table", rows[:-1])                               # drop the last \midrule

    # Every classifier x feature set (best value per column in bold) + fitting time.
    rows = []
    for m in MODELS:
        cells = []
        for t in TARGETS:
            for fs in FS:
                d = test[(test.feature_set == fs) & (test.target == t) & (test.model == m)].iloc[0]
                bestv = test[(test.feature_set == fs) & (test.target == t)].test_auroc.max()
                v = f"{d.test_auroc:.3f}"
                cells.append(f"\\textbf{{{v}}}" if np.isclose(d.test_auroc, bestv) else v)
        # Fitting time is reported for one representative case (weak pumping, top-40 features).
        tr = test[(test.model == m) & (test.target == "LVEF") & (test.feature_set == "ecgfm40")].iloc[0]
        rows.append(f"{SHORT_M[m]} & " + " & ".join(cells) + f" & {tr.fit_seconds:.1f} \\\\")
    write_rows("models_table", rows)

    # Class weights vs. threshold.
    d = abl[abl.ablation == "class_weight"]
    rows = []
    for t in TARGETS:
        for w in ("balanced", "None"):
            r = d[(d.target == t) & (d.setting == w)].iloc[0]
            rows.append(f"{TN[t]} & {'yes' if w == 'balanced' else 'no'} &{r.test_auroc:.3f} & {100 * r['test_sens_at_0.5']:.1f} & "
                        f"{100 * r['test_spec_at_0.5']:.1f} & {100 * r['test_bal_acc_at_0.5']:.1f} & {100 * r.test_bal_acc_at_val_cut:.1f} \\\\")
    write_rows("classweight_table", rows)

    # Missing-value strategies.
    d = abl[abl.ablation == "missing"]
    LBL = {"drop incomplete ECGs": "Drop incomplete ECGs", "median imputation": "Median fill",
           "median + missing flags": "Median fill + flags (used)", "median + flags, no clipping": "Same, no outlier clipping"}
    rows = []
    for s in LBL:
        r = d[d.setting == s].set_index("target")
        rows.append(f"{LBL[s]} &{100 * r.loc['LVEF', 'coverage_val']:.0f}\\% & {r.loc['LVEF', 'val_auroc']:.3f} & {r.loc['LVWT', 'val_auroc']:.3f} \\\\")
    write_rows("missing_table", rows)

    # Paired bootstrap differences between feature sets.
    diffs = pd.read_csv(R / "paired_differences.csv")
    write_rows("diff_table", [f"{r.target} & {FSL[r.a]} vs {FSL[r.b]} & {r.auroc_diff:+.3f} & [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] \\\\"
                              for _, r in diffs.iterrows()])

    # What the important ECG-FM components correlate with (underscores escaped for LaTeX).
    mean = pd.read_csv(R / "ecgfm_component_meaning.csv")
    esc = lambda s: s.replace("_", "\\_")
    write_rows("pc_meaning_table", [f"{r.target} & {esc(r.component)} & {r.coef:+.2f} &{esc(r.top_related)} \\\\"
                                    for _, r in mean.iterrows()])
    print("figures and tables written to", FIGURE_DIR, "and", TABLE_DIR)


if __name__ == "__main__":
    main()
