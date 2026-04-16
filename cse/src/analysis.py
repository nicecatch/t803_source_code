"""Interpretability, calibration, robustness, and statistical analysis."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from cse.src.config import (
    BENIGN_LABEL,
    CALIBRATION_BINS,
    MODEL_SELECTION_METRIC,
    PERMUTATION_MAX_SAMPLES,
    PERMUTATION_REPEATS,
    RANDOM_STATE,
    RESULTS_DIR,
    SAMPLING_RATES,
    SAMPLING_REPEATS,
)
from cse.src.evaluation import build_pipeline, compute_probability_metrics, slugify_model_name


def select_reference_model(cv_summary_df):
    """Choose the reference model using training-only validation performance."""
    return cv_summary_df.sort_values(by=MODEL_SELECTION_METRIC, ascending=False).iloc[0]["Model"]


def permutation_feature_importance_analysis(reference_result, X_test, y_test):
    """Estimate permutation importance for the selected reference model."""
    print("\n" + "=" * 80)
    print("PERMUTATION FEATURE IMPORTANCE")
    print("=" * 80)

    permutation = permutation_importance(
        reference_result["pipeline"],
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
        max_samples=PERMUTATION_MAX_SAMPLES,
    )

    importance_df = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": permutation.importances_mean,
                "importance_std": permutation.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    output_path = RESULTS_DIR / "permutation_importance.csv"
    importance_df.to_csv(output_path, index=False)
    print(f"\nTop 15 features ({reference_result['name']}):")
    print(importance_df.head(15).to_string(index=False))
    print(f"\nSaved to: {output_path}")

    return importance_df


def logistic_coefficient_analysis(results):
    """Save signed coefficient magnitudes for the logistic regression baseline."""
    print("\n" + "=" * 80)
    print("LOGISTIC COEFFICIENT ANALYSIS")
    print("=" * 80)

    logistic_result = next((result for result in results if result["name"] == "Logistic Regression"), None)
    if logistic_result is None:
        print("No logistic regression result found.")
        return None

    pipeline = logistic_result["pipeline"]
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())

    coefficient_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": classifier.coef_.ravel(),
            }
        )
        .assign(abs_coefficient=lambda frame: frame["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )

    output_path = RESULTS_DIR / "logistic_coefficients.csv"
    coefficient_df.to_csv(output_path, index=False)
    print("\nTop 15 absolute coefficients:")
    print(coefficient_df.head(15).to_string(index=False))
    print(f"\nSaved to: {output_path}")

    return coefficient_df


def error_analysis_by_attack_category(results, y_test, attack_cat_test):
    """Measure category-specific detection behaviour for each model."""
    print("\n" + "=" * 80)
    print("ATTACK-CATEGORY ERROR ANALYSIS")
    print("=" * 80)

    combined_rows = []

    for result in results:
        model_rows = []
        analysis_df = pd.DataFrame(
            {
                "attack_cat": attack_cat_test,
                "true_label": y_test,
                "pred_label": result["y_pred"],
            }
        )

        for attack_category, category_df in analysis_df.groupby("attack_cat"):
            total = len(category_df)
            predicted_malicious = int((category_df["pred_label"] == 1).sum())
            predicted_benign = int((category_df["pred_label"] == 0).sum())
            is_benign = str(attack_category).strip() == BENIGN_LABEL

            row = {
                "Model": result["name"],
                "Attack_Category": attack_category,
                "Samples": total,
                "Predicted_Malicious": predicted_malicious,
                "Predicted_Benign": predicted_benign,
            }

            if is_benign:
                row["Operational_Metric"] = "False Positive Rate"
                row["Rate"] = predicted_malicious / total if total else 0.0
            else:
                row["Operational_Metric"] = "Detection Rate"
                row["Rate"] = predicted_malicious / total if total else 0.0

            model_rows.append(row)
            combined_rows.append(row)

        model_df = pd.DataFrame(model_rows).sort_values(by="Samples", ascending=False)
        output_path = RESULTS_DIR / f"attack_category_analysis_{slugify_model_name(result['name'])}.csv"
        model_df.to_csv(output_path, index=False)
        print(f"\n{result['name']}:")
        print(model_df.to_string(index=False))

    summary_df = pd.DataFrame(combined_rows)
    summary_df.to_csv(RESULTS_DIR / "attack_category_analysis_all_models.csv", index=False)

    benign_false_positive_summary = (
        summary_df[summary_df["Attack_Category"].astype(str).str.strip() == BENIGN_LABEL]
        .loc[:, ["Model", "Rate"]]
        .rename(columns={"Rate": "Benign_False_Positive_Rate"})
    )
    benign_false_positive_summary.to_csv(
        RESULTS_DIR / "benign_traffic_false_positive_rates.csv",
        index=False,
    )

    return summary_df


def calibration_analysis(results, y_test):
    """Create per-model reliability data for calibration assessment."""
    print("\n" + "=" * 80)
    print("CALIBRATION ANALYSIS")
    print("=" * 80)

    calibration_rows = []
    for result in results:
        prob_true, prob_pred = calibration_curve(
            y_test,
            result["y_pred_proba"],
            n_bins=CALIBRATION_BINS,
            strategy="quantile",
        )
        model_df = pd.DataFrame(
            {
                "Model": result["name"],
                "Mean_Predicted_Probability": prob_pred,
                "Observed_Positive_Rate": prob_true,
            }
        )
        calibration_rows.append(model_df)

        output_path = RESULTS_DIR / f"calibration_curve_{slugify_model_name(result['name'])}.csv"
        model_df.to_csv(output_path, index=False)
        print(
            f"{result['name']}: Brier={result['brier_score']:.4f}, "
            f"ECE={result['ece']:.4f}"
        )

    combined_df = pd.concat(calibration_rows, ignore_index=True)
    combined_df.to_csv(RESULTS_DIR / "calibration_curves.csv", index=False)
    return combined_df


def sampling_robustness_test(reference_model_name, reference_model, X_train, X_test, y_train, y_test, preprocessor):
    """Repeat stratified subsampling to test sensitivity to reduced training data."""
    print("\n" + "=" * 80)
    print("SAMPLING ROBUSTNESS TEST")
    print("=" * 80)

    detailed_rows = []
    for rate in SAMPLING_RATES:
        print(f"\nSampling rate: {rate:.0%}")
        for repetition in range(SAMPLING_REPEATS):
            sample_seed = RANDOM_STATE + repetition
            if rate < 1.0:
                X_sample, _, y_sample, _ = train_test_split(
                    X_train,
                    y_train,
                    train_size=rate,
                    stratify=y_train,
                    random_state=sample_seed,
                )
            else:
                X_sample = X_train
                y_sample = y_train

            pipeline = build_pipeline(preprocessor, reference_model)
            pipeline.fit(X_sample, y_sample)
            y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics = compute_probability_metrics(y_test, y_pred_proba)

            detailed_rows.append(
                {
                    "Model": reference_model_name,
                    "Sampling_Rate": rate,
                    "Repetition": repetition + 1,
                    "Training_Samples": len(X_sample),
                    "ROC_AUC": metrics["roc_auc"],
                    "PR_AUC": metrics["pr_auc"],
                    "Brier_Score": metrics["brier_score"],
                }
            )
            print(
                f"  Rep {repetition + 1}: "
                f"ROC-AUC={metrics['roc_auc']:.4f}, "
                f"PR-AUC={metrics['pr_auc']:.4f}"
            )

    detailed_df = pd.DataFrame(detailed_rows)
    summary_df = (
        detailed_df.groupby("Sampling_Rate", as_index=False)
        .agg(
            Mean_Training_Samples=("Training_Samples", "mean"),
            ROC_AUC_Mean=("ROC_AUC", "mean"),
            ROC_AUC_Std=("ROC_AUC", "std"),
            PR_AUC_Mean=("PR_AUC", "mean"),
            PR_AUC_Std=("PR_AUC", "std"),
            Brier_Score_Mean=("Brier_Score", "mean"),
            Brier_Score_Std=("Brier_Score", "std"),
        )
        .sort_values("Sampling_Rate", ascending=False)
    )

    detailed_df.to_csv(RESULTS_DIR / "sampling_robustness_detailed.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / "sampling_robustness_summary.csv", index=False)
    print(f"\n{summary_df.to_string(index=False)}")

    return summary_df, detailed_df