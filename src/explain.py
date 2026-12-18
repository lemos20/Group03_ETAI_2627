"""SHAP explanations of final classification and regression pipelines."""

import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from category_encoders import BinaryEncoder
from src.preprocessing import CyclicalEncoder

DEFAULTS = {
    "n_rows": 100, "n_background": 30, "max_display": 15,
    "shap_permutations": 2, "random_state": 42, "ids": [],
}


def check_shap_dependencies():
    """Check optional packages before starting an enabled SHAP run."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "SHAP needs its package. Run: python -m pip install -r requirements.txt"
        ) from exc


def _inner(pipeline):
    """Return the fitted feature pipeline, unwrapping a transformed-target regressor."""
    return pipeline.regressor_ if isinstance(pipeline, TransformedTargetRegressor) else pipeline


def model_input(pipeline, X):
    """Return the selected, transformed features actually received by the model."""
    inner = _inner(pipeline)
    values = inner[:-1].transform(X)
    if sparse.issparse(values):
        values = values.toarray()
    return pd.DataFrame(
        np.asarray(values, dtype=float),
        columns=inner[:-1].get_feature_names_out(), index=X.index,
    )


def _feature_sources(pipeline):
    """Map encoded and selected features to their original input columns."""
    inner = _inner(pipeline)
    prep = inner.named_steps["prep"]
    sources = []

    for _, transformer, columns in prep.transformers_:
        if isinstance(transformer, str) and transformer == "drop":
            continue

        columns = list(columns)

        if isinstance(transformer, str):
            sources.extend(columns)
            continue

        encoder = getattr(transformer, "named_steps", {}).get("encode")

        if isinstance(encoder, OneHotEncoder):
            encoded_columns = transformer[:-1].get_feature_names_out(columns)

            for column, count in zip(
                encoded_columns, encoder._n_features_outs
            ):
                sources.extend([column] * int(count))

        elif isinstance(encoder, BinaryEncoder):
            source_by_bit = {
                encoded_name: mapping["col"]
                for mapping in encoder.mapping
                for encoded_name in mapping["mapping"].columns
            }
            sources.extend(
                source_by_bit[name]
                for name in encoder.get_feature_names_out()
            )

        elif isinstance(encoder, CyclicalEncoder):
            sources.extend(
                column
                for column in encoder.feature_names_in_
                for _ in range(2)
            )

        else:
            sources.extend(
                transformer.get_feature_names_out(columns)
            )

    if "anomaly" in inner.named_steps:
        sources.append("anomaly_score")

    if "select" in inner.named_steps:
        sources = list(
            np.asarray(sources)[
                inner.named_steps["select"].get_support()
            ]
        )

    names = inner[:-1].get_feature_names_out()

    if len(sources) != len(names):
        raise ValueError(
            "Explanation feature names do not match model inputs."
        )

    return list(sources)


def _model_function(pipeline, task):
    """Explain probabilities, or the final regression prediction in original units."""
    inner = _inner(pipeline)
    model = inner.steps[-1][1]
    if task == "classification":
        positive = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
        return lambda z: model.predict_proba(np.asarray(z))[:, positive]

    def predict(z):
        """Predict from the already transformed feature matrix.

        Reproduce the fitted pipeline's optional non-negative clipping and inverse
        target transformation so regression SHAP values explain the final output
        in spending units rather than an intermediate target scale.
        """
        values = model.predict(np.asarray(z))
        if getattr(inner, "nonnegative_predictions", False):
            values = np.maximum(values, 0)
        if isinstance(pipeline, TransformedTargetRegressor):
            values = pipeline.transformer_.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()
        return np.asarray(values)
    return predict


def shap_explanation(pipeline, X, X_background, options, task="classification"):
    """Use TreeSHAP where supported, otherwise permutation SHAP on final outputs."""
    import shap

    Z = model_input(pipeline, X)
    background = model_input(pipeline, X_background)
    predict = _model_function(pipeline, task)
    model = _inner(pipeline).steps[-1][1]
    explanation = None
    method = "TreeSHAP"
    fallback = None
    # A nonlinear inverse target transform or clipping must be explained as a function.
    use_tree = task == "classification" or (
        not isinstance(pipeline, TransformedTargetRegressor)
        and not getattr(_inner(pipeline), "nonnegative_predictions", False)
    )
    if use_tree:
        try:
            explanation = shap.TreeExplainer(
                model, data=background.to_numpy(), feature_perturbation="interventional",
                model_output="probability" if task == "classification" else "raw",
                feature_names=list(Z.columns),
            )(Z.to_numpy())
            if explanation.values.ndim == 3:
                explanation = explanation[:, :, 1]
            reconstructed = explanation.base_values + explanation.values.sum(axis=1)
            if not np.allclose(reconstructed, predict(Z), rtol=1e-4, atol=1e-6):
                raise ValueError("TreeSHAP did not reconstruct the requested prediction units.")
        except Exception as exc:
            explanation = None
            fallback = f"{type(exc).__name__}: {exc}"
    if explanation is None:
        method = "Permutation SHAP (model-agnostic approximation)"
        if fallback is None:
            fallback = "Explain the regression clipping/inverse transform in original spending units."
        
        class ExactIndependent(shap.maskers.Independent):
            """Keep small input differences that can cross a tree split."""

            def invariants(self, x):
                """Identify background values exactly equal to the query, treating NaNs as equal.

                Zero tolerance prevents a small numerical difference that crosses a tree
                split from being incorrectly treated as invariant by the masker.
                """
                return np.isclose(
                    x, self.data,
                    rtol=0.0,
                    atol=0.0,
                    equal_nan=True,
                )

        masker = ExactIndependent(
            background.to_numpy(),
            max_samples=len(background),
        )
        
        explainer = shap.Explainer(
            predict, masker, algorithm="permutation", feature_names=list(Z.columns),
            seed=options["random_state"],
        )
        explanation = explainer(
            Z.to_numpy(), max_evals=(2 * Z.shape[1] + 1) * options["shap_permutations"],
            silent=True,
        )
    expected = predict(Z)
    actual = pipeline.predict_proba(X)[:, 1] if task == "classification" else pipeline.predict(X)
    if not np.allclose(expected, actual, rtol=1e-6, atol=1e-6):
        raise ValueError("The SHAP prediction function differs from the fitted pipeline.")
    error = np.abs(explanation.base_values + explanation.values.sum(axis=1) - expected)
    if not np.isfinite(error).all() or error.max(initial=0) > 1e-4 * max(1, np.abs(expected).max(initial=0)):
        raise ValueError("SHAP additivity check failed; explanations were not accepted.")
    return explanation, Z, {"method": method, "fallback_reason": fallback, "max_additivity_error": float(error.max(initial=0))}


def _group_shap(explanation, sources):
    """Sum signed SHAP contributions per row by their original feature.

    Group encoded columns rather than their absolute values to preserve the
    additive decomposition of the prediction.
    """
    grouped = pd.DataFrame(explanation.values).T.groupby(sources, sort=False).sum().T
    return grouped


def _save_shap_plot(explanation, function, path, max_display):
    """Save a non-interactive SHAP plot with the displayed feature count capped.

    Close matplotlib figures after writing the image to avoid accumulating
    open figures across global and local explanations.
    """
    function(explanation, max_display=min(max_display, len(explanation.feature_names)), show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def _plot_grouped(importance, unit, path, max_display):
    """Save the top original features ranked by mean absolute grouped SHAP value.

    The horizontal axis uses the explained output's units (probability or EUR).
    """
    selected = importance.head(max_display).iloc[::-1]
    fig, axis = plt.subplots(figsize=(8, .35 * len(selected) + 2))
    axis.barh(selected.index, selected.values, color="#eb6834")
    axis.set_xlabel(f"Mean |SHAP| ({unit})")
    axis.set_title("SHAP grouped by original feature")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_local(contributions, row, row_id, prediction, base, unit, path, max_display):
    """Plot the largest absolute grouped contributions for one purchase.

    Show their signed direction alongside the prepared input values, and
    identify the SHAP base value and final prediction in the requested units.
    """
    selected = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(max_display).iloc[::-1]
    labels = []
    for name in selected.index:
        value = row.get(name, "derived")
        display = "<missing>" if pd.isna(value) else f"{value:.3g}" if isinstance(value, (float, np.floating)) else str(value)
        labels.append(f"{name} = {display}")
    fig, axis = plt.subplots(figsize=(10, .4 * len(selected) + 2))
    axis.barh(labels, selected.values, color=np.where(selected > 0, "#d6336c", "#2a78d6"))
    axis.axvline(0, color="grey", linewidth=.8)
    axis.set_xlabel(f"SHAP contribution ({unit})")
    axis.set_title(f"Purchase {row_id}: base {base:.3f} -> prediction {prediction:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def explain_run(pipeline, X, config, run, row_ids, task="classification"):
    """Explain a final fitted model on eligible development rows, without training."""
    import shap

    if task not in {"classification", "regression"}:
        raise ValueError("SHAP task must be classification or regression.")
    scope = config if task == "classification" else config["regression"]
    options = {**DEFAULTS, **(scope.get("explain") or {})}
    for key in ("n_rows", "n_background", "max_display", "shap_permutations"):
        if options[key] < 1:
            raise ValueError(f"explain.{key} must be positive.")
    if X.empty:
        raise ValueError("No eligible development rows to explain.")
    unit = "probability" if task == "classification" else "EUR"
    out_dir = Path(scope["output"]["results_dir"]) / f"shap_{run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    background = X.sample(min(options["n_background"], len(X)), random_state=options["random_state"])
    sample = X.sample(min(options["n_rows"], len(X)), random_state=options["random_state"])
    print(f"Computing SHAP | {task} | rows={len(sample)} | background={len(background)}", flush=True)
    explanation, Z, details = shap_explanation(pipeline, sample, background, options, task)
    sources = _feature_sources(pipeline)
    grouped = _group_shap(explanation, sources)
    encoded_importance = pd.Series(np.abs(explanation.values).mean(axis=0), index=Z.columns).sort_values(ascending=False)
    importance = grouped.abs().mean().sort_values(ascending=False)
    encoded_importance.to_csv(out_dir / "shap_importance_encoded.csv", header=["mean_abs_shap"], index_label="feature")
    importance.to_csv(out_dir / "shap_importance_grouped.csv", header=["mean_abs_shap"], index_label="feature")
    pd.DataFrame(explanation.values, columns=Z.columns, index=sample.index).to_csv(out_dir / "shap_values.csv", index_label="development_index")
    pd.DataFrame({
        "development_index": sample.index, "id": row_ids.loc[sample.index].to_numpy(),
        "base_value": explanation.base_values,
        "reconstructed": explanation.base_values + explanation.values.sum(axis=1),
        "prediction": _model_function(pipeline, task)(Z),
    }).to_csv(out_dir / "shap_additivity.csv", index=False)
    _save_shap_plot(explanation, shap.plots.bar, out_dir / "shap_bar.png", options["max_display"])
    if len(sample) >= 2:
        _save_shap_plot(explanation, shap.plots.beeswarm, out_dir / "shap_beeswarm.png", options["max_display"])
    _plot_grouped(importance, unit, out_dir / "shap_bar_grouped.png", options["max_display"])

    predictions = pipeline.predict_proba(X)[:, 1] if task == "classification" else pipeline.predict(X)
    ids = row_ids.loc[X.index]
    requested = options.get("ids") or []
    missing_ids = [value for value in requested if value not in set(ids)]
    if requested:
        rows = X.loc[ids.isin(requested)]
    else:
        positions = list(dict.fromkeys([int(np.argmin(predictions)), int(np.argmax(predictions))]))
        if len(positions) == 1 and len(X) > 1:
            positions.append(len(X) - 1)
        rows = X.iloc[positions]
    local_report, metadata = [], []
    if not rows.empty:
        local, _, local_details = shap_explanation(pipeline, rows, background, options, task)
        local_grouped = _group_shap(local, sources)
        for i, (index, row) in enumerate(rows.iterrows()):
            row_id = ids.loc[index]
            token = re.sub(r"[^A-Za-z0-9_.-]", "_", str(row_id)) + f"_{i}"
            prediction = float(pipeline.predict_proba(rows.iloc[[i]])[0, 1]) if task == "classification" else float(pipeline.predict(rows.iloc[[i]])[0])
            base = float(local.base_values[i])
            contributions = local_grouped.iloc[i]
            _save_shap_plot(local[i], shap.plots.waterfall, out_dir / f"shap_waterfall_{token}.png", options["max_display"])
            _plot_local(contributions, row, row_id, prediction, base, unit, out_dir / f"shap_local_{token}.png", options["max_display"])
            contributions.to_csv(out_dir / f"shap_local_{token}.csv", header=["contribution"])
            row.to_csv(out_dir / f"inputs_{token}.csv", header=["prepared_value"])
            metadata.append({
                "id": row_id, "development_index": index, "prediction": prediction,
                "base_value": base, "contribution_sum": float(local.values[i].sum()),
                "method": local_details["method"],
            })
            top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(5)
            local_report.extend([
                f"\nPurchase {row_id}: prediction={prediction:.4f} {unit}",
                f"SHAP base={base:.4f}; contributions sum={local.values[i].sum():+.4f}",
                top.to_string(),
            ])
    pd.DataFrame(metadata).to_csv(out_dir / "local_summary.csv", index=False)
    manifest = {
        "task": task, "units": unit, "options": options, **details,
        "missing_requested_ids": missing_ids, "selected_rows": metadata,
        "scope": "Final model on development rows only; regression uses actual returners with observed spend. No holdout or external-test data.",
        "inputs": "SHAP explains the selected, transformed model inputs. Dates/customer IDs remain context for fitted temporal steps; they are not separately attributed.",
        "grouping": "Onehot contributions are summed by original feature before averaging their absolute values. Encoded plots show transformed values, not raw categories.",
        "interpretation": "These are explanations of model predictions, not causal effects. Correlated features can share attribution. Background choice affects contributions.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    top = importance.head(3)
    text = "\nSHAP explanations\n" + "\n".join([
        f"Task: {task}; output units: {unit}", manifest["scope"], manifest["inputs"],
        manifest["grouping"], manifest["interpretation"],
        f"Method: {details['method']}; maximum additivity error: {details['max_additivity_error']:.6g}",
        f"Requested IDs not eligible: {missing_ids}",
        "\nGlobal mean |SHAP| grouped by original feature:", importance.to_string(),
        *local_report, f"SHAP files: {out_dir}",
    ])
    (out_dir / "explanations.txt").write_text(text, encoding="utf-8")
    draft = [
        f"# SHAP — {task}", "", f"Output units: {unit}.", "",
        "## Three highest mean absolute SHAP contributions", "",
        *[f"- {name}: {value:.5f}" for name, value in top.items()],
        "", "## Local explanations", "", *local_report, "",
        "Interpret the directions and customer context before copying this draft into the project README. These explanations do not establish causality.",
    ]
    (out_dir / "readme_summary.md").write_text("\n".join(draft), encoding="utf-8")
    return text
