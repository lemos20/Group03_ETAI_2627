"""Evaluation -- single train/test split, no cross-validation (yet)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, get_scorer, fbeta_score

def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers

def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1, *, return_predictions=False):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part.

    Returns (fold_scores, y_oof):
      - fold_scores: one row per fold with the train score, the validation score and their gap;
      - y_oof: out-of-fold predictions, each row predicted by the fold model that did not
        train on it, taken from the same fits as the scores. `cv` must be a partition
        (each row validated exactly once).
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, len(cv) + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]
    
    oof_proba = np.full(len(X), np.nan)
    oof_pred = np.full(len(X), np.nan)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        X_val = X.iloc[val_idx]
        oof_proba[val_idx] = model.predict_proba(X_val)[:, 1]
        if return_predictions:
            oof_pred[val_idx] = model.predict(X_val)
    if return_predictions:
        return fold_scores, oof_proba, oof_pred
    return fold_scores, oof_proba

def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    text = "\n".join(lines)
    print(text)
    return text

def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}

def oof_classification_report(y_true, oof_proba, threshold: float = 0.5, *, predictions=None) -> str:
    """Confusion matrix and classification report of the out-of-fold predictions, as text."""
    valid = np.isfinite(oof_proba)

    y_true = np.asarray(y_true)[valid]
    oof_proba = oof_proba[valid]
    y_pred = ((oof_proba >= threshold).astype(int) if predictions is None
              else np.asarray(predictions)[valid].astype(int))
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[0, 1]), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    decision_rule = f"threshold {threshold}" if predictions is None else "fitted model decisions"
    return (f"Classification report ({decision_rule}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")


def fairness_report(y_true, oof_proba, extras: pd.DataFrame, sensitive_attr: str = "race",
                    threshold: float = 0.5, *, predictions=None) -> str:
    """
    False positive rate (share of people who did not reoffend but were predicted to) per
    group of `sensitive_attr`, for the model's out-of-fold predictions and for COMPAS's own
    score (`score_text` other than "Low" counts as predicted to reoffend), on the same rows.
    Rows with an unknown group are reported as "unknown". A simple check, not a full audit.
    """
    valid = np.isfinite(oof_proba)

    y_true = np.asarray(y_true)[valid]
    oof_proba = oof_proba[valid]
    if extras is None or not sensitive_attr or sensitive_attr not in extras.columns:
        return "Fairness report skipped (no sensitive_attr configured)."
    extras = extras.iloc[np.flatnonzero(valid)].copy()
    
    df = extras.copy()
    df[sensitive_attr] = df[sensitive_attr].astype(object).replace(["?", ""], pd.NA).fillna("unknown")
    df["y_true"] = pd.Series(y_true).values
    df["y_pred_model"] = ((oof_proba >= threshold).astype(int) if predictions is None
                          else np.asarray(predictions)[valid].astype(int))
    predictors = [("Our model", "y_pred_model")]
    if "score_text" in df.columns:
        df["y_pred_compas"] = (df["score_text"] != "Low").astype(int)
        predictors.append(("COMPAS's own score", "y_pred_compas"))

    lines = [
        f"False positive rate by {sensitive_attr} (development set, out-of-fold)",
        "(share of people who did NOT reoffend, but were predicted to)",
        "",
    ]
    for label, col in predictors:
        lines.append(f"  {label}:")
        for group, g in df.groupby(sensitive_attr):
            negatives = g[g["y_true"] == 0]
            if len(negatives) == 0:
                continue
            fpr = (negatives[col] == 1).mean()
            lines.append(f"    {group:<20s} FPR = {fpr:.2f}  (n={len(negatives)})")
        lines.append("")
    return "\n".join(lines)


def evaluate_holdout(pipeline, X_test, y_test, scorers: dict) -> str:
    """Evaluate a fitted model on the reserved temporal holdout."""
    holdout_scores = {
        name: scorer(pipeline, X_test, y_test)
        for name, scorer in scorers.items()
    }
    holdout_proba = pipeline.predict_proba(X_test)[:, 1]
    holdout_pred = pipeline.predict(X_test)
    holdout_report = (
        f"\nInternal temporal holdout ({len(X_test)} rows):\n"
        + "\n".join(
            f"  {name:<18s} {score:.4f}"
            for name, score in holdout_scores.items()
        )
        + "\n\n"
        + oof_classification_report(
            y_test, holdout_proba, predictions=holdout_pred
        )
    )
    return holdout_report
