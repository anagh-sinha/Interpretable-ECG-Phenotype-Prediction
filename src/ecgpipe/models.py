"""The nine classifiers compared in the project and the settings searched for each.

Linear decision boundary : logistic regression, LDA, linear SVM
Curved decision boundary : k-NN, RBF-kernel SVM, random forest, AdaBoost with stumps,
                           gradient-boosted trees, a small neural network (MLP)

For every classifier we try each setting in its list, keep the one with the best
validation AUROC, and only then evaluate it on the test split.
"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

SEED = 0   # one fixed random seed, so every run gives the same numbers

# Order used in the figures and tables.
MODEL_ORDER = ["Logistic regression", "LDA", "k-NN", "Linear SVM", "RBF-kernel SVM", "Neural network (MLP)",
               "Random forest", "AdaBoost (stumps)", "Gradient-boosted trees"]


def model_grid():
    """Return {classifier name: [(setting label, function that builds the model, subsample)]}.

    The models are built by small functions (lambdas) so each setting gets a fresh,
    untrained estimator. `subsample` is the number of training ECGs to use, or None
    for all of them. The `c=c` style default arguments freeze the loop value inside
    each lambda (otherwise all lambdas would see the last value of the loop).

    class_weight="balanced" makes a mistake on the rarer positive class cost more, in
    proportion to how rare it is (only 20-27% of patients are positive).
    """
    g = {}
    # L2-regularised logistic regression; C is the inverse penalty strength.
    g["Logistic regression"] = [(f"C={c:g}", lambda c=c: LogisticRegression(C=c, class_weight="balanced", max_iter=3000), None)
                                for c in (1e-3, 1e-2, 1e-1, 1, 10)]
    # LDA: one Gaussian per class with a shared covariance, MAP rule. Equal priors
    # play the same role as balanced class weights.
    g["LDA"] = [("equal priors", lambda: LinearDiscriminantAnalysis(priors=[0.5, 0.5]), None)]
    # k-nearest neighbours; large k because the data set is large and noisy.
    g["k-NN"] = [(f"k={k}", lambda k=k: KNeighborsClassifier(n_neighbors=k, n_jobs=1), None) for k in (25, 100, 300)]
    # Linear SVM (hinge loss). dual=False is faster when there are many more samples than features.
    g["Linear SVM"] = [(f"C={c:g}", lambda c=c: LinearSVC(C=c, class_weight="balanced", dual=False, max_iter=5000), None)
                       for c in (1e-3, 1e-2, 1e-1)]
    # RBF-kernel SVM. Its training cost grows roughly with the square of the number of
    # samples, so it is trained on a random 15,000 ECGs (the full set takes ~20x longer).
    g["RBF-kernel SVM"] = [(f"C={c:g}", lambda c=c: SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced", cache_size=2000), 15000)
                           for c in (0.5, 2.0)]
    # Gradient-boosted trees (boosting generalised to the log-loss). Early stopping on
    # an internal 10% split decides the number of trees.
    g["Gradient-boosted trees"] = [(f"lr={lr:g},leaves={lv}", lambda lr=lr, lv=lv: HistGradientBoostingClassifier(
        learning_rate=lr, max_leaf_nodes=lv, max_iter=600, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, class_weight="balanced", random_state=SEED), None)
        for lr in (0.05, 0.1) for lv in (15, 63)]
    # Random forest: bagging of deep trees with a random subset of features per split.
    g["Random forest"] = [(f"leaf={lf}", lambda lf=lf: RandomForestClassifier(
        n_estimators=200, max_features="sqrt", min_samples_leaf=lf, class_weight="balanced_subsample",
        n_jobs=1, random_state=SEED), None) for lf in (5, 25)]
    # AdaBoost with decision stumps (trees of depth 1), as in the boosting lecture.
    g["AdaBoost (stumps)"] = [(f"T={T}", lambda T=T: AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1), n_estimators=T, learning_rate=1.0,
        random_state=SEED), None) for T in (100, 400)]
    # One hidden layer of 64 units; alpha is the L2 penalty on the weights.
    g["Neural network (MLP)"] = [(f"alpha={a:g}", lambda a=a: MLPClassifier(
        hidden_layer_sizes=(64,), alpha=a, early_stopping=True, max_iter=200, random_state=SEED), None)
        for a in (1e-4, 1e-2)]
    return g


def score(est, X):
    """Continuous risk score of a fitted model: a probability if it has one, otherwise
    the signed distance to the decision boundary (linear SVM). AUROC only needs the order."""
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1]
    return est.decision_function(X)
