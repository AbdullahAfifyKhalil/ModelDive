"""Fixtures of every scikit-learn estimator that predicts, each with rows and its own answers.

    python make.py            (scikit-learn 1.9)

NAME.joblib is the model, NAME.json holds {"rows": [...], "label": [...], "scores": [...] or null}.
"""
import json, os, sys, warnings
import joblib, numpy as np
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.utils import all_estimators
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.svm import SVC, SVR, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier, StackingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
Xc, yc = make_classification(48, 4, n_informative=3, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=0)
Xr, yr = make_regression(48, 4, noise=2, random_state=0)
Xb, _ = make_blobs(48, 4, centers=3, random_state=0)
lr, tree = LogisticRegression(), DecisionTreeClassifier(max_depth=3, random_state=0)
words = np.array(["cat", "dog", "owl"])[yc]
sub = {
    "StackingClassifier": dict(estimators=[("a", lr), ("b", tree)]), "VotingClassifier": dict(estimators=[("a", lr), ("b", SVC()), ("c", tree)]),
    "StackingRegressor": dict(estimators=[("a", Ridge()), ("b", SVR())]), "VotingRegressor": dict(estimators=[("a", Ridge()), ("b", SVR())]),
    "OneVsRestClassifier": dict(estimator=lr), "OneVsOneClassifier": dict(estimator=LinearSVC()), "OutputCodeClassifier": dict(estimator=lr, random_state=0),
    "MultiOutputRegressor": dict(estimator=Ridge()), "MultiOutputClassifier": dict(estimator=lr), "RegressorChain": dict(estimator=Ridge(), order=[1, 0]),
    "ClassifierChain": dict(estimator=lr), "SelfTrainingClassifier": dict(estimator=lr), "FixedThresholdClassifier": dict(estimator=lr, threshold=0.6),
    "TunedThresholdClassifierCV": dict(estimator=lr, cv=2), "MLPClassifier": dict(hidden_layer_sizes=(6,)), "MLPRegressor": dict(hidden_layer_sizes=(6,)),
    "RadiusNeighborsClassifier": dict(radius=9.0), "RadiusNeighborsRegressor": dict(radius=9.0), "QuadraticDiscriminantAnalysis": dict(reg_param=0.2),
    "CalibratedClassifierCV": dict(cv=2), "LocalOutlierFactor": dict(novelty=True, n_neighbors=5), "CCA": dict(n_components=1), "PLSCanonical": dict(n_components=1),
}
MANY = {"MultiOutputRegressor", "MultiOutputClassifier", "RegressorChain", "ClassifierChain", "CCA", "PLSCanonical", "MultiTaskLasso", "MultiTaskLassoCV", "MultiTaskElasticNet", "MultiTaskElasticNetCV"}
EXTRA = {"GaussianMixture", "BayesianGaussianMixture", "IsolationForest", "OneClassSVM", "LocalOutlierFactor", "EllipticEnvelope", "SGDOneClassSVM"}


def save(name, m, X, y=None):
    m.fit(X) if y is None else m.fit(X, y)
    T = (X[:10] + (0 if name.startswith(("Categorical", "Isotonic")) else 0.03)).astype(np.float32)
    joblib.dump(m, f"{HERE}/{name}.joblib", compress=9)
    m = joblib.load(f"{HERE}/{name}.joblib")
    if name == "GaussianProcessClassifier":  # 1.9.1 leaves numbers above the diagonal of L_
        for e in m.base_estimator_.estimators_:
            e.L_ = np.tril(e.L_)
    T64 = T.astype(np.float64)
    label = np.asarray(m.predict(T64))
    scores = None
    if getattr(m, "voting", "") != "hard":
        for f in ("predict_proba", "decision_function"):
            try:
                scores = np.asarray(getattr(m, f)(T64), float).reshape(len(T), -1).tolist()
                break
            except (AttributeError, NotImplementedError, ValueError):
                pass
    if isinstance(getattr(m, "estimators_", None), list) and name in MANY:
        scores = None
    json.dump({"rows": T.astype(float).tolist(), "label": label.reshape(-1).tolist(), "scores": scores}, open(f"{HERE}/{name}.json", "w"))


def main():
    done = 0
    for n, E in all_estimators():
        kinds = getattr(E, "_estimator_type", None) or ""
        if not hasattr(E, "predict") and n not in sub or n in ("DBSCAN",):
            continue
        try:
            m = E(**sub.get(n, {}))
        except TypeError:
            continue
        for k, v in (("n_estimators", 3), ("max_iter", 40), ("max_leaf_nodes", 6), ("random_state", 0)):
            if k in m.get_params():
                m.set_params(**{k: v})
        if n in EXTRA:
            tries = [(Xb, None)]
        elif n == "IsotonicRegression":
            tries = [(Xr[:, :1], yr)]
        elif n in MANY:
            tries = [(Xr, np.c_[yr, yr * 2 + Xr[:, 0]]), (Xc, np.c_[yc > 0, yc > 1].astype(int))] if n != "MultiOutputClassifier" and n != "ClassifierChain" else [(Xc, np.c_[yc > 0, yc > 1].astype(int))]
        elif "Threshold" in n:
            tries = [(Xc, (yc > 0).astype(int))]
        elif n in ("PoissonRegressor", "GammaRegressor", "TweedieRegressor"):
            tries = [(Xr, np.exp(yr / 90))]
        elif n in ("MultinomialNB", "ComplementNB", "CategoricalNB"):
            tries = [(np.floor(np.abs(Xc) * 2), yc)]
        else:
            tries = [(Xc, yc)] if hasattr(E, "classes_") or "Classifier" in n or "SVC" in n or n.endswith("NB") or n in ("LogisticRegression", "LogisticRegressionCV", "Perceptron", "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis", "NearestCentroid", "LabelPropagation", "LabelSpreading") else [(Xr, yr), (Xb, None)]
        for X, y in tries:
            try:
                save(n, m, X, y)
                done += 1
                break
            except Exception as e:
                why = str(e)[:80]
        else:
            print("skipped", n, why)
    for n, m in {
        "words_forest_vote": VotingClassifier([("a", lr), ("b", tree)], voting="soft", weights=[1, 2]),
        "words_svc_bag": BaggingClassifier(SVC(), n_estimators=3, max_features=0.75, random_state=0),
        "words_pipeline": make_pipeline(SimpleImputer(), StandardScaler(), PolynomialFeatures(2), lr),
        "words_grid": GridSearchCV(lr, {"C": [0.5, 1]}, cv=2),
        "words_isotonic": CalibratedClassifierCV(tree, method="isotonic", cv=2),
        "words_temperature": CalibratedClassifierCV(make_pipeline(StandardScaler(), lr), method="temperature", cv=2),
        "words_neighbours": KNeighborsClassifier(4, weights="distance", p=1),
    }.items():
        save(n, m, Xc, words)
        done += 1
    print(done, "fixtures")


main()
