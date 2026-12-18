"""Regression model factory, feature selection and complete estimator pipeline."""
import warnings
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted
from copy import deepcopy
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor
from src.regression_preprocessing import build_regression_preprocessor, RegressionAnomalyScore


def oblique_random_forest_regression(
    n_estimators=100, n_components=10, density="auto",
    random_state=None, n_jobs=None, **tree_params
):
    """Bag projected regression trees, matching the custom classifier design."""
    tree_params.setdefault("max_features", "sqrt")
    estimator = Pipeline([
        ("project", SparseRandomProjection(
            n_components=n_components, density=density,
            random_state=random_state,
        )),
        ("tree", DecisionTreeRegressor(
            random_state=random_state, **tree_params
        )),
    ])
    return BaggingRegressor(
        estimator=estimator, n_estimators=n_estimators,
        random_state=random_state, n_jobs=n_jobs,
    )


def adaboost_regression(max_depth=3, random_state=None, **params):
    """AdaBoost.R2 over shallow regression trees."""
    return AdaBoostRegressor(
        estimator=DecisionTreeRegressor(
            max_depth=max_depth, random_state=random_state,
        ),
        random_state=random_state, **params,
    )


_REGRESSORS = {
    "ridge": Ridge,
    "linear_regression": LinearRegression,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "oblique_random_forest": oblique_random_forest_regression,
    "adaboost": adaboost_regression,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}

def build_regression_model(model_config):
    """Build an unfitted regressor from its own configured parameter mapping."""
    name = model_config["type"]
    if name not in _REGRESSORS:
        raise ValueError(f"Unknown regressor: {name}; options: {list(_REGRESSORS)}")
    return _REGRESSORS[name](**(model_config.get("params") or {}))


class RegressionPipeline(Pipeline):
    """A regression pipeline with a consistent optional non-negative decision rule."""
    def __init__(self, steps, *, memory=None, verbose=False, nonnegative_predictions=True):
        """Configure whether negative regressor outputs are clipped to zero at predict time.

        Keep the decision rule a cloneable parameter shared by CV and deployment.
        """
        super().__init__(steps, memory=memory, verbose=verbose)
        self.nonnegative_predictions = nonnegative_predictions

    def predict(self, X, **params):
        """Predict spend with the fitted pipeline and optionally clip negative outputs.

        If a TransformedTargetRegressor wraps this pipeline, clipping occurs in
        the model's target scale before the outer inverse transformation.
        """
        values = super().predict(X, **params)
        return np.maximum(values, 0.0) if self.nonnegative_predictions else values


class RegressionVoteSelector(SelectorMixin, BaseEstimator):
    """Select features using RF, Gradient Boosting and standardized Lasso votes.

    Voters impute their own inputs, allowing an HGB final estimator to retain
    native NaNs. Lasso's target is standardized to make alpha interpretable.
    min_votes=0 keeps all features. The fallback retains one best-ranked
    feature if the configured vote threshold selects nothing.
    """
    def __init__(self, min_votes=2, random_state=42,
                 forest_estimators=100, lasso_alpha=0.01):
        """Configure the regression voters and the feature-retention threshold.

        min_votes=0 bypasses selection; thresholds 1-3 require agreement from the
        voters. forest_estimators sets the forest size and lasso_alpha controls the
        Lasso penalty on standardized inputs and target.
        """
        self.min_votes = min_votes
        self.random_state = random_state
        self.forest_estimators = forest_estimators
        self.lasso_alpha = lasso_alpha

    def fit(self, X, y):
        """Learn feature votes from the supplied training fold only.

        Median-impute the voters' inputs without modifying the data passed to the
        final regressor. Forest and boosting importances above their own means
        earn votes, as do standardized Lasso coefficients with |coefficient| > 1e-8.
        A zero threshold keeps all features; if none meet a positive threshold,
        retain the highest-voted feature, breaking ties by forest importance.
        """
        if self.min_votes not in (0, 1, 2, 3):
            raise ValueError("min_votes must be 0, 1, 2 or 3")
        self.n_features_in_ = X.shape[1]
        self.fallback_used_ = False
        if self.min_votes == 0:
            self.votes_ = np.zeros(self.n_features_in_, dtype=int)
            self.support_ = np.ones(self.n_features_in_, dtype=bool)
            return self
        values = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X)
        forest = RandomForestRegressor(
            n_estimators=self.forest_estimators, min_samples_leaf=10,
            random_state=self.random_state, n_jobs=1,
        ).fit(values, y)
        booster = GradientBoostingRegressor(random_state=self.random_state).fit(values, y)
        target = np.asarray(y, dtype=float)
        spread = target.std()
        standardized_target = (target - target.mean()) / (spread if spread > 0 else 1.0)
        lasso = Pipeline([
            ("scale", StandardScaler()),
            ("model", Lasso(alpha=self.lasso_alpha, max_iter=10000,
                            random_state=self.random_state)),
        ]).fit(values, standardized_target)
        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + (np.abs(lasso.named_steps["model"].coef_) > 1e-8).astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():
            best = np.lexsort((forest.feature_importances_, self.votes_))[-1]
            self.support_[best] = True
            self.fallback_used_ = True
            warnings.warn("No feature met the vote threshold; retaining one highest-ranked feature.", RuntimeWarning)
        return self

    def _more_tags(self):
        """Declare support for missing feature values through the legacy sklearn tags API."""
        return {"allow_nan": True}

    def __sklearn_tags__(self):
        """Declare NaN support through the current sklearn estimator tags API.

        The voters impute their input internally, so the selector can preserve
        missing values for the downstream estimator.
        """
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _get_support_mask(self):
        """Return the fitted Boolean mask used to select the original feature columns."""
        check_is_fitted(self, "support_")
        return self.support_

def build_regression_pipeline(config, memory=None,
                              prediction_horizon_days=90, date_column="purchase_date"):
    """Build preprocessing -> optional anomaly -> optional selection -> regressor."""
    reg = config["regression"]
    selected = reg["model"]["type"]
    if selected not in reg["models"]:
        raise ValueError(f"No regression parameters configured for {selected!r}")
    params = deepcopy(reg["models"][selected].get("params") or {})
    transformer = build_regression_preprocessor(
        config, prediction_horizon_days=prediction_horizon_days,
        date_column=date_column,
    )
    steps = [("prep", transformer)]
    anomaly = reg.get("anomaly_config") or {}
    if anomaly.get("method", "none") != "none":
        steps.append(("anomaly", RegressionAnomalyScore(
            method=anomaly["method"], n_neighbors=anomaly.get("n_neighbors", 20),
            random_state=anomaly.get("random_state", 42),
        )))
    selection = reg.get("feature_selection") or {}
    if selection.get("enabled", False):
        steps.append(("select", RegressionVoteSelector(
            min_votes=selection.get("min_votes", 2),
            random_state=selection.get("random_state", 42),
            forest_estimators=selection.get("forest_estimators", 100),
            lasso_alpha=selection.get("lasso_alpha", 0.01),
        )))
    steps.append(("model", build_regression_model({"type": selected, "params": params})))
    pipeline = RegressionPipeline(
        steps, memory=memory,
        nonnegative_predictions=reg.get("nonnegative_predictions", True),
    )

    target_transform = (reg.get("target_transform") or "none").lower()
    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
    if target_transform not in ("none", "identity"):
        raise ValueError(f"Unsupported regression.target_transform: {target_transform}")

    return pipeline
