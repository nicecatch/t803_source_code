"""
CSE-CIC-IDS2018 port-443 flow classification experiment.

This pipeline compares three model families for malicious port-443 flow detection
using CICFlowMeter-extracted payload-free flow and packet-timing metadata.
Only traffic destined for port 443 is included as an HTTPS/TLS proxy.

Evaluation components:
    - day-based holdout evaluation
    - out-of-fold threshold tuning on the training split
    - fold-wise internal validation summaries
    - bootstrap confidence intervals
    - calibration analysis
    - permutation importance
    - attack-category error analysis
    - repeated sampling robustness
    - pairwise significance testing
"""

import warnings

from cse.src.analysis import (
    calibration_analysis,
    error_analysis_by_attack_category,
    logistic_coefficient_analysis,
    permutation_feature_importance_analysis,
    sampling_robustness_test,
    select_reference_model,
)
from cse.src.config import PORT_FILTER, RESULTS_DIR, TEST_SOURCE_FILES
from cse.src.data import build_source_split_summary, load_data, prepare_features
from cse.src.evaluation import build_model_comparison_table, cross_validate_models, evaluate_model
from cse.src.models import build_models
from cse.src.visualization import generate_all_plots

warnings.filterwarnings("ignore")


def main():
    """Run the complete experimental workflow."""
    print("\n" + "=" * 80)
    print("CSE-CIC-IDS2018 PORT-443 FLOW CLASSIFICATION EXPERIMENT")
    print("=" * 80)

    train, test = load_data()
    split_summary_df = build_source_split_summary(train, test)
    split_summary_path = RESULTS_DIR / "day_holdout_split_summary.csv"
    split_summary_df.to_csv(split_summary_path, index=False)
    print(f"\nSaved split summary to: {split_summary_path}")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        attack_cat_test,
        preprocessor,
        feature_metadata,
    ) = prepare_features(train, test)

    models = build_models()

    cv_summary_df, _, threshold_lookup, cv_metadata = cross_validate_models(
        models,
        X_train,
        y_train,
        preprocessor,
        groups=train.get("source_file"),
    )

    reference_model_name = select_reference_model(cv_summary_df)
    print("\n" + "=" * 80)
    print(f"REFERENCE MODEL SELECTED FROM TRAINING CV: {reference_model_name}")
    print("=" * 80)
    print(f"Configured port filter: {PORT_FILTER}")
    print(f"Configured holdout source files: {', '.join(TEST_SOURCE_FILES)}")

    results = []
    print("\n" + "=" * 80)
    print("HELD-OUT TEST SET EVALUATION")
    print("=" * 80)

    for model_name, model in models.items():
        result = evaluate_model(
            model_name,
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            preprocessor,
            threshold_lookup[model_name]["optimal_threshold"],
        )
        results.append(result)

    summary_df, _ = build_model_comparison_table(results, cv_summary_df)

    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    print(
        summary_df[
            [
                "Model",
                "CV_PR_AUC_Mean",
                "CV_PR_AUC_Std",
                "Test_PR_AUC",
                "Test_ROC_AUC",
                "Precision",
                "Recall",
                "F1",
                "Specificity",
                "ECE",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    reference_result = next(
        result for result in results if result["name"] == reference_model_name
    )
    importance_df = permutation_feature_importance_analysis(reference_result, X_test, y_test)
    logistic_coefficient_analysis(results)
    attack_analysis_df = error_analysis_by_attack_category(results, y_test, attack_cat_test)
    calibration_analysis(results, y_test)
    sampling_summary_df, _ = sampling_robustness_test(
        reference_model_name,
        models[reference_model_name],
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    )

    generate_all_plots(
        results,
        y_test,
        importance_df=importance_df,
        sampling_summary_df=sampling_summary_df,
        attack_analysis_df=attack_analysis_df,
        reference_model_name=reference_model_name,
    )

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {RESULTS_DIR.absolute()}")
    print(
        "Feature groups used: "
        f"{len(feature_metadata['numeric_features'])} numeric, "
        f"{len(feature_metadata['categorical_features'])} categorical"
    )


if __name__ == "__main__":
    main()
