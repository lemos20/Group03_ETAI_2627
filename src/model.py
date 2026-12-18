"""Model construction."""
from sklearn.linear_model import LogisticRegression
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from .preprocessing import build_preprocessor, AnomalyScore, HistoricalRepeatFeatures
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
    """Bagged trees on sparse random projections."""
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)


def adaboost(max_depth: int = 1, **params):
    """Build an AdaBoost classifier with a decision tree of the requested depth.

    The remaining parameters are forwarded to AdaBoostClassifier; fitting is
    deferred to the training pipeline.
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
    """Instantiate the configured classifier without fitting it.

    Resolve model.type against the supported model registry and forward
    model.params to its factory. Reject unknown model types explicitly.
    """
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")
    return _MODELS[model_type](**params)


class ThresholdPipeline(Pipeline):
    """Binary classifier pipeline with a cloneable decision threshold."""
    def __init__(self, steps, *, memory=None, verbose=False, decision_threshold=0.5):
        """Keep the positive-class decision threshold as a cloneable pipeline parameter.

        The threshold changes predicted class labels, not predicted probabilities,
        so it can be selected independently during CV.
        """
        super().__init__(steps, memory=memory, verbose=verbose)
        self.decision_threshold = decision_threshold

    def predict(self, X, **params):
        """Return 1 when the fitted positive-class probability reaches the threshold.

        Require a threshold in [0, 1] and fitted binary classes ordered as [0, 1]
        so the second probability column unambiguously represents repeat purchase.
        """
        if not 0 <= self.decision_threshold <= 1:
            raise ValueError("decision_threshold must be between 0 and 1.")
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("ThresholdPipeline requires binary classes 0 and 1.")
        return (self.predict_proba(X, **params)[:, 1] >= self.decision_threshold).astype(int)


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict = None,
                   memory=None, anomaly_config: dict = None,
                   prediction_horizon_days=90, date_column="purchase_date") -> Pipeline:
    """Construct an unfitted classification pipeline with optional historical features,
    anomaly scoring, feature selection and a configurable decision threshold.

    Learned steps are fitted on the training rows during cross-validation or final refit.
    """
    steps = []
    historical_config = preprocessing_config.get("historical_repeat", {})
    if historical_config.get("enabled", False):
        steps.append(("historical_repeat", HistoricalRepeatFeatures(
            alpha=historical_config.get("alpha", 2),
            horizon_days=historical_config.get("horizon_days", 90))))
    steps.append(("prep", build_preprocessor(
        preprocessing_config, prediction_horizon_days=prediction_horizon_days,
        date_column=date_column)))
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
    """Select features using votes from three fitted models."""
    def __init__(self, min_votes: int = 2, random_state=None):
        """Set the number of votes needed to keep a feature and the voters' random seed.

        Valid thresholds are one, two or three votes from the classification voters.
        """
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        """Learn a feature mask using only the supplied training fold.

        Random forest and gradient boosting vote for importances above their own
        mean; the L1 logistic model votes for |coefficient| > 1e-8. Keep features
        with enough votes. If none qualify, retain the feature ranked highest by
        votes, breaking ties with random forest importance.
        """
        if self.min_votes not in (1, 2, 3):
            raise ValueError('min_votes must be 1, 2 or 3.')
        self.n_features_in_ = X.shape[1]
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
        booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear", random_state=self.random_state).fit(X, y)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(lasso.coef_[0]) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        self.fallback_used_ = not self.support_.any()
        if self.fallback_used_:
            best = np.lexsort((forest.feature_importances_, self.votes_))[-1]
            self.support_[best] = True
            warnings.warn('VoteSelector selected no features; retaining the highest-ranked feature.', RuntimeWarning)
        return self

    def _get_support_mask(self):
        """Return the fitted Boolean mask in the original transformed-feature order."""
        check_is_fitted(self, 'support_')
        return self.support_

