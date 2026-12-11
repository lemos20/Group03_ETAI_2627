"""Configurable regression baselines and nested temporal evaluation."""

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from predict import load_model_artifact

from src.data import load_data, build_history, clean_data, drop_empty_rows, prepare_transaction_features
from src.customer_enrichment import  enrich_with_customers
from src.preprocessing import (
    build_cv,
    clean_dataset,
    drop_duplicate_rows,
    split_dev_test,
    split_features_target,
    add_engineered_features,
    prepare_external_data
)
from src.regression_model import build_regression_pipeline
from src.regression_preprocessing import (
    observed_regression_folds,
    merge_regression_preprocessing,
)
from src.regression_evaluate import regression_metrics
from src.regression_results import (
    save_regression_table,
    save_regression_run,
    save_regression_pipeline,
    append_regression_scoreboard,
    format_trial_scores,
)
from src.regression_tuning import (
    SCORERS,
    inner_regression_config,
    tune_regression,
    natural_regression_score,
)


def selection_details(fitted):
    """Report feature counts and any predefined selector fallback."""
    estimator = getattr(fitted, "regressor_", None) or getattr(fitted, "regressor", None) or fitted
    named_steps = getattr(estimator, "named_steps", None) or {}
    selector = named_steps.get("select")

    if selector is None:
        return {
            "n_features": fitted.named_steps["model"].n_features_in_,
            "fallback_used": False,
        }

    return {
        "n_features": int(selector.get_support().sum()),
        "min_votes": selector.min_votes,
        "fallback_used": bool(selector.fallback_used_),
    }

REGRESSION_SPEND_FEATURES = [
    "spend_rate_90d",
    "spend_rate_365d",
    "spend_rate_tenure",
    "current_vs_mean_spend",
    "value_per_detail",
]


def add_regression_spend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add spend-rate and relative-order features strictly for regression."""
    out = df.copy()

    if "spend_90d" in out.columns:
        out["spend_rate_90d"] = pd.to_numeric(out["spend_90d"], errors="coerce") / 90.0

    if "spend_365d" in out.columns:
        out["spend_rate_365d"] = pd.to_numeric(out["spend_365d"], errors="coerce") / 365.0

    if {"prior_total_spend", "customer_tenure_days"}.issubset(out.columns):
        total_spend = pd.to_numeric(out["prior_total_spend"], errors="coerce")
        tenure = np.maximum(pd.to_numeric(out["customer_tenure_days"], errors="coerce"), 1.0)
        out["spend_rate_tenure"] = total_spend / tenure

    if {"Total Liquido", "prior_mean_purchase_value"}.issubset(out.columns):
        liq = pd.to_numeric(out["Total Liquido"], errors="coerce")
        mean_prev = pd.to_numeric(out["prior_mean_purchase_value"], errors="coerce")
        out["current_vs_mean_spend"] = np.where(mean_prev > 0, liq / mean_prev, np.nan)

    if {"Total Liquido", "N_ Detalhes"}.issubset(out.columns):
        liq = pd.to_numeric(out["Total Liquido"], errors="coerce")
        details = np.maximum(pd.to_numeric(out["N_ Detalhes"], errors="coerce"), 1.0)
        out["value_per_detail"] = liq / details

    present = [col for col in REGRESSION_SPEND_FEATURES if col in out.columns]
    if present:
        out[present] = out[present].replace([np.inf, -np.inf], np.nan)

    return out

def run_regression(config_path="config.yaml", *, model=None):
    """Evaluate conditional spend on returners with observed targets.

    Classification labels define the returner population and shared folds.
    Neither target is passed as a predictor. Learned pipeline steps are
    fitted within each training fold.
    """
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    reg = config["regression"]

    if model is not None:
        reg["model"]["type"] = model

    metric = reg.get("selection_metric", "mae")

    if metric not in SCORERS:
        raise ValueError(
            "regression.selection_metric must be mae, rmse or r2"
        )

    if reg["target"] != "spend_next_90d":
        raise ValueError(
            "This conditional regression runner expects spend_next_90d"
        )

    model_name = reg["model"]["type"]

    # Load the already-cleaned CSV.
    frame = load_data(config["data"]["path"])
    frame, _ = drop_empty_rows(frame)
    frame = frame.reset_index(drop=True)
    if config.get("cleaning", {}).get("enabled", True):
        history = build_history(frame)
        frame = clean_data(frame, history)
    else:
        frame = prepare_transaction_features(frame)

    frame = clean_dataset(
        frame,
        config["diagnostics"],
        config["data"],
    )

    frame = drop_duplicate_rows(
        frame,
        config["diagnostics"].get("id_column"),
    ).reset_index(drop=True)

    if not frame.index.is_unique:
        raise ValueError(
            "A unique dataframe index is required for target alignment"
        )
    
    prep_config = merge_regression_preprocessing(config)

    if config.get("customer_join", {}).get("enabled", False):
        frame = enrich_with_customers(
            frame,
            join_config=config["customer_join"],
            date_col=config["data"]["date_column"],
        )

    frame = add_engineered_features(
        frame,
        date_col=config["data"]["date_column"],
    )

    frame = add_regression_spend_features(frame)

    X, y_class, extras = split_features_target(
        frame,
        config["data"],
        prep_config.get("mnar_indicator_sources", []),
    )

    if config["data"]["target"] != "repeat_purchase_90d":
        raise ValueError(
            "Keep data.target=repeat_purchase_90d; "
            "put the spend target under regression.target"
        )

    X = X.drop(
        columns=["repeat_purchase_90d", "spend_next_90d"],
        errors="ignore",
    )

    X_dev, _, y_class_dev, _, extras_dev, _ = split_dev_test(
        X,
        y_class,
        extras,
        config,
    )

    y_spend = pd.to_numeric(
        frame.loc[X_dev.index, reg["target"]],
        errors="raise",
    )

    returned = y_class_dev.eq(1)
    eligible = returned & y_spend.notna()
    observed = y_spend.loc[eligible]

    if (
        observed.empty
        or (~np.isfinite(observed) | observed.lt(0)).any()
    ):
        raise ValueError(
            "Observed returner targets must be finite and non-negative"
        )

    holdout = config.get("test_set") or {}

    cutoff = (
        holdout["validation_start"]
        if holdout.get("enabled", True)
        else config["data"]["final_training_cutoff"]
    )

    # Build temporal windows before filtering observed returner targets.
    outer_full = build_cv(
        X_dev,
        y_class_dev,
        extras_dev,
        config,
        labels_known_by=cutoff,
    )

    outer_observed = observed_regression_folds(
        outer_full,
        eligible,
    )

    dates = pd.to_datetime(
        extras_dev[config["data"]["date_column"]]
    ).dt.normalize()

    options = reg.get("tuning") or {}
    tuned = bool(options.get("enabled", False))
    trials = options.get("n_trials", 10)
    seed = options.get("random_state", 42)
    tuning_jobs = options.get("n_jobs", 1)

    spaces = options.get("search_spaces") or {}
    space = deepcopy(spaces.get(model_name) or {})
    selection = reg.get("feature_selection") or {}

    if tuned and selection.get("enabled", False):
        space.update(
            deepcopy(selection.get("search_space") or {})
        )

    if tuned and not spaces.get(model_name):
        raise ValueError(
            f"No regression tuning space configured for {model_name}"
        )

    run = (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + "_"
        + uuid4().hex[:8]
    )

    output = reg["output"]

    classification_model_path = config.get("output", {}).get(
        "model_path",
        "models/model.joblib",
    )

    if (
        Path(output["model_path"]).resolve()
        == Path(classification_model_path).resolve()
    ):
        raise ValueError(
            "Classification and regression must use "
            "different saved model paths"
        )

    results_dir = Path(output["results_dir"])
    report_path = results_dir / f"run_{run}.txt"

    # Identify experiments using the same data, targets and outer folds.
    digest = hashlib.sha256()

    for obj in (X_dev, y_class_dev, y_spend, dates):
        digest.update(
            pd.util.hash_pandas_object(
                obj,
                index=True,
            ).to_numpy().tobytes()
        )

    fold_indices = [
        (train.tolist(), validation.tolist())
        for train, validation in outer_full
    ]

    digest.update(json.dumps(fold_indices).encode())
    fingerprint = digest.hexdigest()

    missing_returners = int((returned & ~eligible).sum())

    print(
        f"Regression model: {model_name} | "
        f"metric: {metric} | nested tuning: {tuned}",
        flush=True,
    )
    print(
        f"Returners excluded due to missing spend: "
        f"{missing_returners}",
        flush=True,
    )
    print(f"Report: {report_path}", flush=True)

    rows = []
    tuning_details = []
    oof = np.full(len(X_dev), np.nan)

    report_lines = [
        (
            f"Regression model: {model_name}; "
            f"metric: {metric}; nested tuning: {tuned}"
        ),
        "Evaluation: actual returners with observed spend targets only.",
        "Classification gating is not evaluated in this runner.",
        (
            "Internal holdout enabled: "
            f"{holdout.get('enabled', True)}; cutoff: {cutoff}"
        ),
        f"Missing returner targets: {missing_returners}",
    ]

    with TemporaryDirectory(
        prefix="etai_regression_cache_"
    ) as cache:
        pipeline = build_regression_pipeline(
            config,
            memory=cache,
        )

        paired_folds = zip(outer_full, outer_observed)

        for fold, (
            (full_tr, full_va),
            (tr, va),
        ) in enumerate(paired_folds, start=1):
            X_train = X_dev.iloc[tr]
            target_train = y_spend.iloc[tr]
            X_val = X_dev.iloc[va]
            target_val = y_spend.iloc[va]

            counts = {
                "n_train_returners": len(tr),
                "n_val_returners": len(va),
                "n_train_missing_target": int(
                    (
                        returned.iloc[full_tr]
                        & y_spend.iloc[full_tr].isna()
                    ).sum()
                ),
                "n_val_missing_target": int(
                    (
                        returned.iloc[full_va]
                        & y_spend.iloc[full_va].isna()
                    ).sum()
                ),
                "validation_start": str(
                    dates.iloc[full_va].min().date()
                ),
                "validation_end_observed": str(
                    dates.iloc[full_va].max().date()
                ),
            }

            # References use the same observed training/validation rows.
            for name, strategy in (
                ("dummy_mean", "mean"),
                ("dummy_median", "median"),
            ):
                dummy = DummyRegressor(
                    strategy=strategy
                ).fit(
                    X_train,
                    target_train,
                )

                rows.append({
                    "model": name,
                    "phase": "reference",
                    "fold": fold,
                    **counts,
                    **regression_metrics(
                        target_val,
                        dummy.predict(X_val),
                    ),
                })

            # Evaluate the fixed recipe on the outer fold.
            baseline = clone(pipeline).fit(
                X_train,
                target_train,
            )

            baseline_predictions = baseline.predict(X_val)

            baseline_metrics = regression_metrics(
                target_val,
                baseline_predictions,
            )

            train_metric = regression_metrics(
                target_train,
                baseline.predict(X_train),
            )[metric]

            baseline_gap = (
                train_metric - baseline_metrics[metric]
                if metric == "r2"
                else baseline_metrics[metric] - train_metric
            )

            rows.append({
                "model": model_name,
                "phase": "untuned",
                "fold": fold,
                **counts,
                **baseline_metrics,
                "train_selection_metric": train_metric,
                "gap": baseline_gap,
                **selection_details(baseline),
            })

            chosen = baseline
            phase = "untuned"

            if tuned:
                # Construct inner windows on all outer-training purchases.
                X_pool = X_dev.iloc[full_tr]
                y_class_pool = y_class_dev.iloc[full_tr]
                extras_pool = extras_dev.iloc[full_tr]
                target_pool = y_spend.iloc[full_tr]
                eligible_pool = eligible.iloc[full_tr]

                inner_full = build_cv(
                    X_pool,
                    y_class_pool,
                    extras_pool,
                    inner_regression_config(config),
                    labels_known_by=dates.iloc[full_va].min(),
                )

                inner = observed_regression_folds(
                    inner_full,
                    eligible_pool,
                )

                best, study = tune_regression(
                    pipeline,
                    X_pool,
                    target_pool,
                    inner,
                    metric,
                    space,
                    trials,
                    seed,
                    n_jobs=tuning_jobs,
                )

                # Refit the selected recipe on observed outer-train targets.
                chosen = best.fit(
                    X_train,
                    target_train,
                )

                inner_best = natural_regression_score(
                    study.best_value,
                    metric,
                )

                tuning_details.extend([
                    "",
                    (
                        f"Outer fold {fold}: best inner "
                        f"{metric} = {inner_best:.6f}"
                    ),
                    (
                        "Chosen parameters: "
                        + json.dumps(
                            study.best_params,
                            sort_keys=True,
                        )
                    ),
                    "Inner trial scores:",
                    format_trial_scores(study, metric),
                ])

                predicted = chosen.predict(X_val)

                values = regression_metrics(
                    target_val,
                    predicted,
                )

                train_metric = regression_metrics(
                    target_train,
                    chosen.predict(X_train),
                )[metric]

                gap = (
                    train_metric - values[metric]
                    if metric == "r2"
                    else values[metric] - train_metric
                )

                rows.append({
                    "model": model_name,
                    "phase": "nested",
                    "fold": fold,
                    **counts,
                    **values,
                    "train_selection_metric": train_metric,
                    "gap": gap,
                    "inner_best": inner_best,
                    **selection_details(chosen),
                    **study.best_params,
                })

                phase = "nested"

            predictions = chosen.predict(X_val)
            oof[va] = predictions

            current = regression_metrics(
                target_val,
                predictions,
            )

            print(
                f"Fold {fold} | {phase} | "
                f"MAE={current['mae']:.2f} | "
                f"RMSE={current['rmse']:.2f} | "
                f"R2={current['r2']:.3f}",
                flush=True,
            )

        scores = pd.DataFrame(rows)

        summary = scores.groupby(
            ["model", "phase"],
            sort=False,
        )[["mae", "rmse", "r2"]].agg(["mean", "std"])

        valid_oof = np.isfinite(oof)

        pooled = regression_metrics(
            y_spend.iloc[np.flatnonzero(valid_oof)],
            oof[valid_oof],
        )

        gap_note = (
            "Gap is train_r2 - val_r2; positive values mean lower R2 on validation than training."
            if metric == "r2"
            else f"Gap is val_{metric} - train_{metric}; positive values mean higher error on validation than training."
        )

        report_lines.extend([
            "",
            "Mean and sample standard deviation:",
            summary.to_string(
                float_format=lambda value: f"{value:.4f}"
            ),
            "",
            "Per-fold metrics:",
            scores.to_string(index=False),
            "",
            (
                "Pooled OOF metrics "
                f"(different from fold means): {pooled}"
            ),
            gap_note,
        ])

        report_lines.extend(tuning_details)

        print(
            "\nMean and sample standard deviation:",
            flush=True,
        )
        print(summary.to_string(), flush=True)

        final_pipeline = clone(pipeline)
        final_params = {}

        if tuned:
            final_full = build_cv(
                X_dev,
                y_class_dev,
                extras_dev,
                inner_regression_config(config),
                labels_known_by=cutoff,
            )

            final_inner = observed_regression_folds(
                final_full,
                eligible,
            )

            final_pipeline, study = tune_regression(
                pipeline,
                X_dev,
                y_spend,
                final_inner,
                metric,
                space,
                trials,
                seed,
                n_jobs=tuning_jobs,
            )

            final_params = study.best_params

            final_inner_best = natural_regression_score(
                study.best_value,
                metric,
            )

            report_lines.extend([
                "",
                "Final inner trial scores:",
                format_trial_scores(study, metric),
                "",
                (
                    f"Final inner-CV best {metric} "
                    "(selection score, not outer assessment): "
                    f"{final_inner_best}"
                ),
                f"Final chosen parameters: {final_params}",
            ])

        # Fit the deployment pipeline on all eligible development rows.
        final_idx = np.flatnonzero(eligible.to_numpy())

        final_pipeline.fit(
            X_dev.iloc[final_idx],
            y_spend.iloc[final_idx],
        )

        target_estimator = (
            getattr(final_pipeline, "regressor_", None)
        or getattr(final_pipeline, "regressor", None)
        or final_pipeline
        )
        if "memory" in target_estimator.get_params(deep=False):
            target_estimator.set_params(memory=None)

            model_path = Path(output["model_path"])

        save_regression_pipeline(
            model_path,
            final_pipeline,
        )

        target_estimator = (
            getattr(final_pipeline, "regressor_", None)
            or getattr(final_pipeline, "regressor", None)
            or final_pipeline
        )
        if "memory" in target_estimator.get_params(deep=False):
            target_estimator.set_params(memory=None)

        model_path = Path(output["model_path"])

        save_regression_pipeline(
            model_path,
            final_pipeline,
        )

        named_steps = getattr(target_estimator, "named_steps", {})
        names_before = named_steps["prep"].get_feature_names_out()

        if "anomaly" in named_steps:
            names_before = named_steps[
                "anomaly"
            ].get_feature_names_out(names_before)

        selector = named_steps.get("select")

        support = (
            selector.get_support()
            if selector is not None
            else np.ones(len(names_before), dtype=bool)
        )

        votes = (
            selector.votes_
            if selector is not None
            else np.full(len(names_before), np.nan)
        )

        feature_table = pd.DataFrame({
            "feature": names_before,
            "votes": votes,
            "kept": support,
        })

        report_lines.extend([
            "",
            "Final feature selection:",
            feature_table.to_string(index=False),
            "",
            f"Final features kept: {int(support.sum())}",
            (
                "Final selector fallback: "
                f"{getattr(selector, 'fallback_used_', False)}"
            ),
            f"Saved regressor: {model_path}",
            "Internal holdout and external test were not evaluated.",
        ])

        report_path = save_regression_run(
            results_dir,
            run,
            config,
            "\n".join(report_lines),
        )

    final_phase = "nested" if tuned else "untuned"

    final_rows = scores.loc[
        (scores.model == model_name)
        & (scores.phase == final_phase)
    ]

    row = {
        "run": run,
        "task": "regression",
        "model": model_name,
        "tuned": tuned,
        "metric": metric,
        "mean": final_rows[metric].mean(),
        "std": final_rows[metric].std(ddof=1),
        "comparison_fingerprint": fingerprint,
        "preprocessing": json.dumps(
            reg.get("preprocessing", {}),
            sort_keys=True,
        ),
        "encoder": prep_config.get("encoder"),
        "scaler": prep_config.get("scaler"),
        "imputation": prep_config.get(
            "imputation", {}
        ).get("numeric_strategy"),
        **selection_details(final_pipeline),
        "feature_selection": bool(
            selection.get("enabled", False)
        ),
        "anomaly": (
            reg.get("anomaly_config") or {}
        ).get("method", "none"),
        "n_trials": trials if tuned else 0,
        **{
            f"{name}_{stat}": getattr(
                final_rows[name],
                stat,
            )()
            for name in ("mae", "rmse", "r2")
            for stat in ("mean", "std")
        },
        **{
            f"fold_{int(result['fold'])}": result[metric]
            for _, result in final_rows.iterrows()
        },
        "final_params": json.dumps(
            final_params,
            sort_keys=True,
        ),
        "report_path": str(report_path),
    }

    scoreboard = Path(
        output.get(
            "scoreboard",
            str(Path(output["results_dir"]) / "runs.csv"),
        )
    )

    runs = append_regression_scoreboard(
        scoreboard,
        row,
    )

    comparable = runs.loc[
        (runs["metric"] == metric)
        & (
            runs["comparison_fingerprint"]
            == fingerprint
        )
    ]

    board = comparable.sort_values(
        "mean",
        ascending=metric != "r2",
    )

    print(
        "\nRegression scoreboard "
        "(same data, targets and folds):",
        flush=True,
    )

    print(
        board[[
            "run",
            "model",
            "tuned",
            "feature_selection",
            "anomaly",
            "metric",
            "mean",
            "std",
        ]].to_string(index=False),
        flush=True,
    )

    print(
        f"\nReport: {report_path}\n"
        f"Scoreboard: {scoreboard}\n"
        f"Saved model: {model_path}",
        flush=True,
    )

    return scores, summary


def predict_conditional_spend(
    config_path,
    input_path,
    output_path,
    classification_model=None,
):
    """Apply saved models to an already-prepared batch.

    Return only classifier-predicted returners. Use the classifier's
    stored decision rule, including its tuned threshold when present.

    Input predictors must have the same upstream preparation as training.
    This function does not run cleaning.py historical reconstruction.
    """
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    reg = config["regression"]

    classifier_path = (
        classification_model
        or config["output"]["model_path"]
    )

    classifier, threshold, meta = load_model_artifact(classifier_path)
    regressor = joblib.load(reg["output"]["model_path"])

    raw = load_data(input_path)

    id_column = config["diagnostics"]["id_column"]
    class_target = config["data"]["target"]

    config_class = deepcopy(config)
    config_class["preprocessing"]["mnar_indicator_sources"] = config["preprocessing"].get(
        "mnar_indicator_sources", []
    )

    config_reg = deepcopy(config)
    config_reg["preprocessing"] = merge_regression_preprocessing(config)

    X_class, _, _ = prepare_external_data(raw, config_class)
    X_reg, _, _ = prepare_external_data(raw, config_reg)

    targets = [class_target, reg["target"]]
    X_class = X_class.drop(columns=targets, errors="ignore")
    X_reg = X_reg.drop(columns=targets, errors="ignore")

    has_explicit_threshold = (
        isinstance(meta, dict) and "decision_threshold" in meta
    ) or (
        classification_model is None
        and getattr(classifier, "decision_threshold", None) is not None
    )

    if has_explicit_threshold and threshold is not None and hasattr(classifier, "predict_proba"):
        proba = np.asarray(classifier.predict_proba(X_class))
        if proba.ndim != 2 or proba.shape[1] < 2:
            raise ValueError(
                "The saved classifier must return 2-column probabilities for thresholding"
            )
        decisions = (proba[:, 1] >= float(threshold)).astype(int)
    else:
        decisions = np.asarray(classifier.predict(X_class))

    if (
        decisions.shape != (len(raw),)
        or not np.isin(decisions, [0, 1]).all()
    ):
        raise ValueError(
            "The saved classifier must predict binary classes 0 and 1"
        )

    positions = np.flatnonzero(decisions == 1)

    values = (
        regressor.predict(X_reg.iloc[positions])
        if len(positions)
        else np.array([], dtype=float)
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "The saved regressor produced non-finite predictions"
        )

    result = pd.DataFrame({
        id_column: raw[id_column].iloc[positions].to_numpy(),
        class_target: np.ones(len(positions), dtype=int),
        reg["target"]: values,
    })

    save_regression_table(
        output_path,
        result,
    )

    print(
        f"{len(result)} predicted returners "
        f"out of {len(raw)} rows -> {output_path}"
    )

    return result


def main():
    """Run regression assessment or predict an already-prepared batch."""
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "config",
        nargs="?",
        default="config.yaml",
    )

    choice = parser.add_mutually_exclusive_group()

    choice.add_argument(
        "--model",
        help="Override regression.model.type for this run",
    )

    choice.add_argument(
        "--all-models",
        action="store_true",
        help="Assess every configured regressor",
    )

    parser.add_argument(
        "--predict",
        metavar="PREPARED_CSV",
        help="Predict an already-prepared batch using both saved models",
    )

    parser.add_argument(
        "--output",
        default="results/regression/predictions.csv",
    )

    parser.add_argument(
        "--classification-model",
        help="Override the saved classification model path",
    )

    args = parser.parse_args()

    if args.predict:
        if args.model or args.all_models:
            parser.error(
                "--predict uses saved models; "
                "do not combine it with training options"
            )

        predict_conditional_spend(
            args.config,
            args.predict,
            args.output,
            args.classification_model,
        )

    elif args.all_models:
        with open(args.config, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)

        for name in config["regression"]["models"]:
            run_regression(
                args.config,
                model=name,
            )

    else:
        run_regression(
            args.config,
            model=args.model,
        )


if __name__ == "__main__":
    main()