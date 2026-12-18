"""
Hyperparameter tuning with Optuna, and nested cross-validation.

Tuning uses the development set only, and scores every candidate by cross-validation of the
whole pipeline on the same folds. The best trial's score is the maximum of many noisy scores,
so it is optimistic; `nested_cross_validate` evaluates the tuning procedure on outer
folds not used by the inner search. Repeated manual selection using outer scores can
still bias the final performance estimate.
"""
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, get_scorer
from sklearn.model_selection import cross_val_score
from .preprocessing import build_cv


def inner_cv_config(config):
    """Use the outer strategy and gap with the tuning fold settings."""
    cv = config["cv"].copy()
    tuning = config["tuning"]
    cv.update(n_splits=tuning["n_splits"], validation_days=tuning["validation_days"])
    if cv["method"] == "sliding_window":
        cv["train_size"] = tuning["train_size"]
    return {**config, "cv": cv}


def tune_pipeline(pipeline, X, y, cv, scorer, search_space: dict, n_trials: int,
                  random_state: int, n_jobs: int = 1):
    """
        Runs an Optuna study (seeded TPE sampler) on (X, y). Each trial draws one value per entry
        of `search_space` (`type`: int / float / categorical; keys are Pipeline parameter names,
        e.g. `model__max_depth`), sets them on a fresh copy of `pipeline`, and returns its mean
        CV score over `cv` with `scorer` (the selection metric).
    
        Returns (best_pipeline, study): an unfitted copy of `pipeline` with the best trial's
        hyperparameters, and the in-memory study with trial scores and fold standard deviations.
    """

    def objective(trial):
        """Sample one configured parameter set and evaluate a fresh pipeline clone.

        Return mean inner-CV scorer value to maximize (negative errors for loss
        scorers) and record fold-score standard deviation in the Optuna trial.
        Each candidate uses the same supplied folds.
        """
        params = {}
        for name, spec in search_space.items():
            if spec["type"] == "int":
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(f"Unknown search-space type for {name}: {spec['type']}. "
                                 "Options: int, float, categorical")
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scorer, n_jobs=n_jobs)
        trial.set_user_attr("std", float(scores.std(ddof=1)))
        return scores.mean()
    
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))    
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study


def nested_cross_validate(pipeline, X, y, extras, outer_cv,config, scorers, selection_metric,search_space, n_trials, random_state,n_jobs=1, *, return_predictions=False):
    """Estimate the classifier tuning procedure on untouched outer validation folds.

    For each outer fold, build maturity-aware inner temporal folds using only
    outer training rows, tune the pipeline, and refit the chosen parameters on
    that outer training set. Record the train/validation selection metric, its
    gap, all validation metrics, and the best inner score and parameters. Return out-of-fold probabilities and,
    optionally, fitted decisions; rows never validated remain NaN. Outer
    validation scores are not used to select parameters within the fold.
    """
    rows = []
    oof_proba = np.full(len(X), np.nan)
    oof_pred = np.full(len(X), np.nan)

    inner_config = inner_cv_config(config)

    for fold, (train_idx, val_idx) in enumerate(outer_cv, start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        extras_train = (
            extras.iloc[train_idx]
            if extras is not None else None
        )

        date_column = config["data"]["date_column"]
        outer_validation_start = extras.iloc[val_idx][date_column].min()
        inner_cv = build_cv(X_train, y_train, extras_train, inner_config,
                            labels_known_by=outer_validation_start)
        best_pipeline, study = tune_pipeline(pipeline, X_train, y_train, inner_cv, scorers[selection_metric], search_space, n_trials, random_state, n_jobs)
        best_pipeline.fit(X_train, y_train)
        train_score = scorers[selection_metric](best_pipeline, X_train, y_train)
        val_scores = {name: scorer(best_pipeline, X_val, y_val) for name, scorer in scorers.items()}
        oof_proba[val_idx] = best_pipeline.predict_proba(X_val)[:, 1]
        if return_predictions:
            oof_pred[val_idx] = best_pipeline.predict(X_val)
        rows.append({"fold": fold,"train": train_score,"validation": val_scores[selection_metric],"gap": train_score - val_scores[selection_metric],**val_scores,"inner_best": study.best_value,**study.best_params})
        fold_metrics = " | ".join(f"{name.upper()}={value:.3f}" for name, value in val_scores.items())
        print(f"Fold {fold} | nested | {fold_metrics}", flush=True)

    if return_predictions:
        return pd.DataFrame(rows), oof_proba, oof_pred
    return pd.DataFrame(rows), oof_proba


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """
    Best hyperparameters and top trials of the final study, plus the optimism check (mean
    tuning score vs mean honest score over the outer folds), as text.
    """
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()
    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False).head(top)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds (validation)     mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}   -> report the honest one",
    ]
    if "select__min_votes" in nested_scores.columns:
        lines += ["", "Selected min_votes per outer fold:",
                  nested_scores[["fold", "select__min_votes"]].to_string(index=False)]
    if "decision_threshold" in nested_scores.columns:
        lines += ["", "Selected decision_threshold per outer fold:",
                  nested_scores[["fold", "decision_threshold"]].to_string(index=False)]
    text = "\n".join(lines)
    print(text)
    return text