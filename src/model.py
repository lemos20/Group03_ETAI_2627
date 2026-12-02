"""Model construction."""
from sklearn.linear_model import LogisticRegression
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from .preprocessing import build_preprocessor, AnomalyScore
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted
import warnings

import numpy as np



def oblique_random_forest(n_estimators: int = 100, n_components: int = 10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    """
    A forest of oblique trees: each tree is fit on a bootstrap sample, on `n_components`
    random sparse linear combinations of the features (a new set per tree), so its splits are
    hyperplanes. `tree_params` go to every tree (`max_features` defaults to "sqrt"). Tuned as
    `model__estimator__tree__<param>` and `model__estimator__project__<param>`.
    """
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)

def adaboost(max_depth: int = 1, **params):
    """
    AdaBoost over decision trees of depth `max_depth` (1 = stumps); `params` go to
    AdaBoostClassifier. The trees' depth is tuned as `model__estimator__max_depth`.
    """
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


_MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}

def build_model(model_config: dict):
    model_type = model_config["type"]
    params = model_config.get("params") or {}

    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")

    return _MODELS[model_type](**params)

class ThresholdPipeline(Pipeline):
    """Binary classifier pipeline with a cloneable decision threshold.

    Probability-based metrics still use the original predict_proba.
    The threshold is part of the estimator and is saved with joblib.
    """
    def __init__(self, steps, *, memory=None, verbose=False, decision_threshold=0.5):
        super().__init__(steps, memory=memory, verbose=verbose)
        self.decision_threshold = decision_threshold

    def predict(self, X, **params):
        if not 0 <= self.decision_threshold <= 1:
            raise ValueError("decision_threshold must be between 0 and 1.")
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("ThresholdPipeline requires binary classes 0 and 1.")
        return (self.predict_proba(X, **params)[:, 1] >= self.decision_threshold).astype(int)


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict = None,
                   memory=None, anomaly_config: dict = None) -> Pipeline:
    """
    The estimator that is cross-validated, tuned and refit: preprocessing, the anomaly score
    (if `anomaly_config["method"]` is not "none"), feature selection (if
    `selection_config["enabled"]`) and model as one Pipeline, so every learned step is re-fit
    on the training part of each fold. Step names address hyperparameters from outside
    (`model__max_depth`, `select__min_votes`, `anomaly__n_neighbors`). `memory` (a folder)
    caches the fitted preprocessing, anomaly and selection steps: a fit on the same rows with
    the same settings is reused instead of repeated, so tuning the model doesn't refit them in
    every trial.
    """
    steps = [("prep", build_preprocessor(preprocessing_config))]
    if anomaly_config and anomaly_config.get("method", "none") != "none":
        steps.append(("anomaly", AnomalyScore(method=anomaly_config["method"],
                                              n_neighbors=anomaly_config.get("n_neighbors", 20),
                                              random_state=anomaly_config.get("random_state"))))
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(min_votes=selection_config.get("min_votes", 2),
                                             random_state=selection_config.get("random_state"))))
    steps.append(("model", build_model(model_config)))
    if model_config['type'] == 'xgboost' or 'decision_threshold' in model_config:
        return ThresholdPipeline(steps, memory=memory,
                                 decision_threshold=model_config.get('decision_threshold', 0.5))
    return Pipeline(steps, memory=memory)

class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training
    rows only: a random forest and gradient boosting vote for features with above-average
    importance, an L1-penalised logistic regression for features it doesn't shrink to zero.
    """

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        if self.min_votes not in (1, 2, 3):
            raise ValueError('min_votes must be 1, 2 or 3.')
        self.n_features_in_ = X.shape[1]
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
        booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        lasso = LogisticRegression(penalty="l1", l1_ratio=1.0, C=0.01, solver="liblinear", random_state=self.random_state).fit(X, y)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(lasso.coef_[0]) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        self.fallback_used_ = not self.support_.any()
        if self.fallback_used_:
            # Keep one feature: highest vote count, then forest importance.
            best = np.lexsort((forest.feature_importances_, self.votes_))[-1]
            self.support_[best] = True
            warnings.warn('VoteSelector selected no features; retaining the highest-ranked feature.', RuntimeWarning)
        return self

    def _get_support_mask(self):
        check_is_fitted(self, 'support_')
        return self.support_