"""Metrics, decision thresholds and bootstrap confidence intervals.

AUROC: the chance that a randomly chosen sick patient gets a higher score than a
randomly chosen healthy one (0.5 = coin flip, 1 = perfect). It needs no threshold.

Thresholds are always chosen on the VALIDATION split and then applied unchanged to
the test split.
"""
import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve


def youden_cut(y, s):
    """Threshold that maximises sensitivity + specificity - 1 (Youden's J).
    This is the same as maximising balanced accuracy."""
    # roc_curve tries every distinct score as a threshold and returns the false-positive
    # rate (1 - specificity) and true-positive rate (sensitivity) at each one.
    fpr, tpr, thr = roc_curve(y, s)
    # tpr - fpr = sensitivity + specificity - 1, so its maximum is Youden's J.
    return thr[np.argmax(tpr - fpr)]


def spec90_cut(y, s):
    """Lowest threshold whose specificity is at least 90%, i.e. at most 1 in 10
    healthy patients is flagged. Used for the triage operating point."""
    neg = np.sort(s[y == 0])                          # scores of the healthy patients
    # The score below which 90% of healthy patients fall. Predictions use ">=", so a tiny
    # constant is added to keep exactly that 90% on the "not flagged" side.
    return neg[int(np.ceil(0.9 * len(neg))) - 1] + 1e-12


def metrics(y, s, cut, cut90):
    """All test metrics for labels y, scores s and the two thresholds."""
    p, p90 = s >= cut, s >= cut90                     # yes/no predictions at both thresholds
    return {"auroc": roc_auc_score(y, s),
            "auprc": average_precision_score(y, s),   # area under precision-recall
            "bal_acc": balanced_accuracy_score(y, p),
            "sens": p[y == 1].mean(),                 # share of sick patients flagged
            "spec": (~p[y == 0]).mean(),              # share of healthy patients not flagged
            "sens_at_spec90": p90[y == 1].mean(), "spec_at_spec90": (~p90[y == 0]).mean()}


def bootstrap(y, s, cut, cut90, rng, n_boot=1000):
    """95% confidence intervals by resampling the test patients with replacement.

    Each of the n_boot resamples draws len(y) patients with replacement; the 2.5th
    and 97.5th percentiles of a metric over the resamples give its interval.
    """
    keys = ["auroc", "auprc", "bal_acc", "sens_at_spec90"]       # metrics that get an interval
    vals = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)                     # n random patient indices, repeats allowed
        if y[i].min() == y[i].max():                  # a resample with one class only has no AUROC
            continue
        m = metrics(y[i], s[i], cut, cut90)
        for k in keys:
            vals[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}


def paired_auroc_difference(y, s_a, s_b, rng, n_boot=1000):
    """AUROC(a) - AUROC(b) with a paired bootstrap 95% interval.

    "Paired" means both models are scored on exactly the same resampled patients, so
    the luck of which patients were drawn cancels out of the difference. If the
    interval does not contain 0, the difference is unlikely to be chance.
    """
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))           # the SAME resample for both models
        d.append(roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i]))
    # Point estimate on the full test set, then the 2.5th / 97.5th percentiles.
    return (roc_auc_score(y, s_a) - roc_auc_score(y, s_b),
            float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
