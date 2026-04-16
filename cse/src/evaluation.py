"""Model evaluation, validation, threshold selection, and summary outputs."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from cse.src.config import BOOTSTRAP_ITERATIONS, CALIBRATION_BINS, CV_SPLITS, RANDOM_STATE, RESULTS_DIR

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover - available on modern sklearn versions
    StratifiedGroupKFold = None


def slugify_model_name(model_name):
    """Convert a human-readable model name into a filesystem-safe slug."""
    return model_name.lower().replace(" ", "_")


def build_pipeline(preprocessor, model):
    """Create a fresh sklearn pipeline instance."""
    return Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("classifier", clone(model)),
        ]
    )


def find_optimal_threshold(y_true, y_pred_proba):
    """Select the probability threshold that maximises F1 on validation scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_index = int(np.argmax(f1_scores))
    if best_index < len(thresholds):
        return float(thresholds[best_index])
    return 0.5


def expected_calibration_error(y_true, y_pred_proba, n_bins=CALIBRATION_BINS):
    """Compute expected calibration error using equal-width bins."""
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_pred_proba, bin_edges[1:-1], right=True)

    ece = 0.0
    for bin_index in range(n_bins):
        mask = bin_ids == bin_index
        if not np.any(mask):
            continue
        observed_frequency = y_true[mask].mean()
        predicted_confidence = y_pred_proba[mask].mean()
        ece += mask.mean() * abs(observed_frequency - predicted_confidence)

    return float(ece)


def compute_probability_metrics(y_true, y_pred_proba):
    """Metrics that depend on ranking/probability quality rather than a threshold."""
    return {
        "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_true, y_pred_proba)),
        "brier_score": float(brier_score_loss(y_true, y_pred_proba)),
        "log_loss": float(log_loss(y_true, y_pred_proba)),
        "ece": expected_calibration_error(y_true, y_pred_proba),
    }


def compute_threshold_metrics(y_true, y_pred):
    """Metrics for a fixed operating threshold."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "specificity": float(specificity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_all_metrics(y_true, y_pred_proba, threshold):
    """Combine threshold-independent and threshold-dependent metrics."""
    y_pred = (np.asarray(y_pred_proba) >= threshold).astype(int)
    metrics = compute_probability_metrics(y_true, y_pred_proba)
    metrics.update(compute_threshold_metrics(y_true, y_pred))
    metrics["threshold"] = float(threshold)
    return metrics


def bootstrap_confidence_intervals(y_true, y_pred_proba, threshold):
    """Estimate uncertainty intervals for key test metrics using bootstrap resampling."""
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    rng = np.random.default_rng(RANDOM_STATE)

    tracked_metrics = {
        "ROC_AUC": [],
        "PR_AUC": [],
        "F1": [],
        "Recall": [],
        "Specificity": [],
        "MCC": [],
    }

    for _ in range(BOOTSTRAP_ITERATIONS):
        sample_indices = rng.integers(0, len(y_true), size=len(y_true))
        y_sample = y_true[sample_indices]
        if np.unique(y_sample).size < 2:
            continue

        sample_metrics = compute_all_metrics(
            y_sample,
            y_pred_proba[sample_indices],
            threshold,
        )
        tracked_metrics["ROC_AUC"].append(sample_metrics["roc_auc"])
        tracked_metrics["PR_AUC"].append(sample_metrics["pr_auc"])
        tracked_metrics["F1"].append(sample_metrics["f1"])
        tracked_metrics["Recall"].append(sample_metrics["recall"])
        tracked_metrics["Specificity"].append(sample_metrics["specificity"])
        tracked_metrics["MCC"].append(sample_metrics["mcc"])

    interval_lookup = {}
    interval_rows = []
    for metric_name, values in tracked_metrics.items():
        values = np.asarray(values, dtype=float)
        lower, median, upper = np.percentile(values, [2.5, 50.0, 97.5])
        interval_lookup[metric_name] = {
            "lower": float(lower),
            "median": float(median),
            "upper": float(upper),
        }
        interval_rows.append(
            {
                "Metric": metric_name,
                "Lower_95_CI": float(lower),
                "Median": float(median),
                "Upper_95_CI": float(upper),
            }
        )

    return interval_lookup, pd.DataFrame(interval_rows)


def _standard_deviation(values):
    """Compute sample standard deviation with a safe fallback."""
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def _prepare_internal_cv(y_train, groups, n_splits):
    """Choose the strongest feasible training-only CV strategy."""
    if groups is None:
        return (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
            None,
            {
                "strategy": "row_stratified",
                "n_splits": n_splits,
                "uses_groups": False,
                "note": "No source-file groups were supplied for internal validation.",
            },
        )

    group_series = pd.Series(groups).reset_index(drop=True)
    y_array = np.asarray(y_train)
    positive_group_count = int(group_series[y_array == 1].nunique())
    total_group_count = int(group_series.nunique())

    if StratifiedGroupKFold is not None and positive_group_count >= 2 and total_group_count >= 2:
        effective_splits = min(n_splits, positive_group_count, total_group_count)
        if effective_splits >= 2:
            return (
                StratifiedGroupKFold(
                    n_splits=effective_splits,
                    shuffle=True,
                    random_state=RANDOM_STATE,
                ),
                group_series,
                {
                    "strategy": "stratified_group",
                    "n_splits": effective_splits,
                    "uses_groups": True,
                    "note": (
                        "Internal validation respects source-file boundaries "
                        "because the training split contains multiple positive groups."
                    ),
                },
            )

    note = (
        "Falling back to row-level stratified CV for internal model selection because "
        f"the training split contains {positive_group_count} positive source file(s). "
        "The external test set remains source-file disjoint."
    )
    return (
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
        None,
        {
            "strategy": "row_stratified_fallback",
            "n_splits": n_splits,
            "uses_groups": False,
            "note": note,
        },
    )


def _save_classification_report(model_name, y_true, y_pred):
    """Persist the per-class classification report for later write-up use."""
    report_df = (
        pd.DataFrame(
            classification_report(
                y_true,
                y_pred,
                target_names=["Benign", "Malicious"],
                output_dict=True,
                zero_division=0,
            )
        )
        .transpose()
        .reset_index()
        .rename(columns={"index": "Label"})
    )
    report_path = RESULTS_DIR / f"classification_report_{slugify_model_name(model_name)}.csv"
    report_df.to_csv(report_path, index=False)
    return report_df


def cross_validate_models(models, X_train, y_train, preprocessor, groups=None, n_splits=CV_SPLITS):
    """Perform training-only CV and tune thresholds on out-of-fold scores."""
    print("\n" + "=" * 80)
    print("INTERNAL MODEL-SELECTION CROSS-VALIDATION")
    print("=" * 80)

    splitter, cv_groups, cv_metadata = _prepare_internal_cv(y_train, groups, n_splits)
    print(
        f"Strategy: {cv_metadata['strategy']} | "
        f"Splits: {cv_metadata['n_splits']} | "
        f"Uses groups: {cv_metadata['uses_groups']}"
    )
    print(cv_metadata["note"])
    fold_rows = []
    summary_rows = []
    threshold_lookup = {}

    y_train_array = np.asarray(y_train)

    for model_name, model in models.items():
        print(f"\nCross-validating {model_name}...")
        oof_proba = np.zeros(len(y_train_array), dtype=float)
        fold_metrics = []

        if cv_groups is not None:
            split_iter = splitter.split(X_train, y_train, groups=cv_groups)
        else:
            split_iter = splitter.split(X_train, y_train)

        for fold_index, (train_idx, valid_idx) in enumerate(split_iter, start=1):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_valid = X_train.iloc[valid_idx]
            y_fold_valid = y_train.iloc[valid_idx]

            pipeline = build_pipeline(preprocessor, model)
            start_time = perf_counter()
            pipeline.fit(X_fold_train, y_fold_train)
            fit_seconds = perf_counter() - start_time

            valid_proba = pipeline.predict_proba(X_fold_valid)[:, 1]
            oof_proba[valid_idx] = valid_proba

            probability_metrics = compute_probability_metrics(y_fold_valid, valid_proba)
            fold_metrics.append(probability_metrics)
            fold_rows.append(
                {
                    "Model": model_name,
                    "CV_Strategy": cv_metadata["strategy"],
                    "Fold": fold_index,
                    "ROC_AUC": probability_metrics["roc_auc"],
                    "PR_AUC": probability_metrics["pr_auc"],
                    "Brier_Score": probability_metrics["brier_score"],
                    "Log_Loss": probability_metrics["log_loss"],
                    "ECE": probability_metrics["ece"],
                    "Fit_Time_Seconds": fit_seconds,
                }
            )
            print(
                f"  Fold {fold_index}: "
                f"ROC-AUC={probability_metrics['roc_auc']:.4f}, "
                f"PR-AUC={probability_metrics['pr_auc']:.4f}"
            )

        optimal_threshold = find_optimal_threshold(y_train_array, oof_proba)
        oof_metrics = compute_all_metrics(y_train_array, oof_proba, optimal_threshold)
        threshold_lookup[model_name] = {
            "optimal_threshold": optimal_threshold,
            "oof_proba": oof_proba,
        }

        summary_row = {
            "Model": model_name,
            "CV_Strategy": cv_metadata["strategy"],
            "CV_N_Splits": cv_metadata["n_splits"],
            "Optimal_Threshold": optimal_threshold,
            "CV_ROC_AUC_Mean": float(np.mean([fold["roc_auc"] for fold in fold_metrics])),
            "CV_ROC_AUC_Std": _standard_deviation([fold["roc_auc"] for fold in fold_metrics]),
            "CV_PR_AUC_Mean": float(np.mean([fold["pr_auc"] for fold in fold_metrics])),
            "CV_PR_AUC_Std": _standard_deviation([fold["pr_auc"] for fold in fold_metrics]),
            "CV_Brier_Mean": float(np.mean([fold["brier_score"] for fold in fold_metrics])),
            "CV_Brier_Std": _standard_deviation([fold["brier_score"] for fold in fold_metrics]),
            "CV_ECE_Mean": float(np.mean([fold["ece"] for fold in fold_metrics])),
            "CV_ECE_Std": _standard_deviation([fold["ece"] for fold in fold_metrics]),
            "OOF_Precision": oof_metrics["precision"],
            "OOF_Recall": oof_metrics["recall"],
            "OOF_F1": oof_metrics["f1"],
            "OOF_Specificity": oof_metrics["specificity"],
        }
        summary_rows.append(summary_row)

        print(
            f"  OOF threshold={optimal_threshold:.4f} | "
            f"CV ROC-AUC={summary_row['CV_ROC_AUC_Mean']:.4f} +/- {summary_row['CV_ROC_AUC_Std']:.4f} | "
            f"CV PR-AUC={summary_row['CV_PR_AUC_Mean']:.4f} +/- {summary_row['CV_PR_AUC_Std']:.4f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows).sort_values(
        by="CV_PR_AUC_Mean", ascending=False
    )

    fold_df.to_csv(RESULTS_DIR / "cross_validation_fold_metrics.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / "cross_validation_summary.csv", index=False)
    print(f"\nCV fold metrics saved to: {RESULTS_DIR / 'cross_validation_fold_metrics.csv'}")
    print(f"CV summary saved to: {RESULTS_DIR / 'cross_validation_summary.csv'}")

    return summary_df, fold_df, threshold_lookup, cv_metadata


def evaluate_model(name, model, X_train, X_test, y_train, y_test, preprocessor, threshold):
    """Fit on the full training split and evaluate once on the untouched test set."""
    print(f"\n{'-' * 80}")
    print(f"MODEL: {name}")
    print(f"{'-' * 80}")

    pipeline = build_pipeline(preprocessor, model)

    print("Training final model...")
    start_time = perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = perf_counter() - start_time

    print("Evaluating on held-out test set...")
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = compute_all_metrics(y_test, y_pred_proba, threshold)
    y_pred = (y_pred_proba >= threshold).astype(int)

    confidence_intervals, interval_df = bootstrap_confidence_intervals(
        y_test,
        y_pred_proba,
        threshold,
    )
    interval_df.insert(0, "Model", name)
    interval_path = RESULTS_DIR / f"bootstrap_intervals_{slugify_model_name(name)}.csv"
    interval_df.to_csv(interval_path, index=False)

    _save_classification_report(name, y_test, y_pred)

    print("\nPerformance Metrics:")
    print(f"  ROC-AUC:           {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:            {metrics['pr_auc']:.4f}")
    print(f"  Threshold:         {threshold:.4f}")
    print(f"  Precision:         {metrics['precision']:.4f}")
    print(f"  Recall:            {metrics['recall']:.4f}")
    print(f"  F1-score:          {metrics['f1']:.4f}")
    print(f"  Specificity:       {metrics['specificity']:.4f}")
    print(f"  MCC:               {metrics['mcc']:.4f}")
    print(f"  Brier Score:       {metrics['brier_score']:.4f}")
    print(f"  Expected Cal. Err: {metrics['ece']:.4f}")

    return {
        "name": name,
        "pipeline": pipeline,
        "fit_time_seconds": fit_seconds,
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba,
        "confidence_intervals": confidence_intervals,
        **metrics,
    }


def build_model_comparison_table(results, cv_summary_df):
    """Combine validation and test metrics into a single summary table."""
    cv_lookup = cv_summary_df.set_index("Model").to_dict(orient="index")

    summary_rows = []
    interval_rows = []
    for result in results:
        cv_row = cv_lookup[result["name"]]
        summary_rows.append(
            {
                "Model": result["name"],
                "CV_Strategy": cv_row.get("CV_Strategy"),
                "CV_N_Splits": cv_row.get("CV_N_Splits"),
                "Optimal_Threshold": result["threshold"],
                "CV_ROC_AUC_Mean": cv_row["CV_ROC_AUC_Mean"],
                "CV_ROC_AUC_Std": cv_row["CV_ROC_AUC_Std"],
                "CV_PR_AUC_Mean": cv_row["CV_PR_AUC_Mean"],
                "CV_PR_AUC_Std": cv_row["CV_PR_AUC_Std"],
                "CV_Brier_Mean": cv_row["CV_Brier_Mean"],
                "CV_ECE_Mean": cv_row["CV_ECE_Mean"],
                "Test_ROC_AUC": result["roc_auc"],
                "Test_PR_AUC": result["pr_auc"],
                "Accuracy": result["accuracy"],
                "Balanced_Accuracy": result["balanced_accuracy"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1": result["f1"],
                "Specificity": result["specificity"],
                "MCC": result["mcc"],
                "Brier_Score": result["brier_score"],
                "ECE": result["ece"],
                "Fit_Time_Seconds": result["fit_time_seconds"],
            }
        )

        for metric_name, interval in result["confidence_intervals"].items():
            interval_rows.append(
                {
                    "Model": result["name"],
                    "Metric": metric_name,
                    "Lower_95_CI": interval["lower"],
                    "Median": interval["median"],
                    "Upper_95_CI": interval["upper"],
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(by="Test_PR_AUC", ascending=False)
    intervals_df = pd.DataFrame(interval_rows)

    summary_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    intervals_df.to_csv(RESULTS_DIR / "bootstrap_confidence_intervals.csv", index=False)

    return summary_df, intervals_df
