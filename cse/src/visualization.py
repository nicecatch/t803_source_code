"""Visualization utilities for model comparison and analysis outputs."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from cse.src.config import PLOTS_DIR

sns.set_theme(style="whitegrid")


def plot_roc_curves(results, y_test):
    """Plot ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(10, 8))
    for result in results:
        fpr, tpr, _ = roc_curve(y_test, result["y_pred_proba"])
        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{result['name']} (AUC={result['roc_auc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random chance")
    ax.set_title("ROC Curves — Port-443 Holdout")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = PLOTS_DIR / "roc_curves.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_pr_curves(results, y_test):
    """Plot precision-recall curves for all models."""
    fig, ax = plt.subplots(figsize=(10, 8))
    baseline = y_test.mean()

    for result in results:
        precision, recall, _ = precision_recall_curve(y_test, result["y_pred_proba"])
        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{result['name']} (AP={result['pr_auc']:.4f})",
        )

    ax.axhline(y=baseline, color="k", linestyle="--", linewidth=1, label=f"Baseline={baseline:.3f}")
    ax.set_title("Precision-Recall Curves — Port-443 Holdout")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    fig.tight_layout()
    path = PLOTS_DIR / "pr_curves.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_confusion_matrices(results, y_test):
    """Plot per-model confusion matrices using the fixed operating thresholds."""
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for axis, result in zip(axes, results):
        matrix = confusion_matrix(y_test, result["y_pred"])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axis,
            xticklabels=["Benign", "Malicious"],
            yticklabels=["Benign", "Malicious"],
        )
        axis.set_title(f"{result['name']}\nthreshold={result['threshold']:.3f}")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")

    fig.tight_layout()
    path = PLOTS_DIR / "confusion_matrices.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_feature_importance(importance_df, model_name, top_n=15):
    """Plot permutation importance for the reference model."""
    fig, ax = plt.subplots(figsize=(12, 8))
    top = importance_df.head(top_n).iloc[::-1]
    sns.barplot(
        data=top,
        x="importance_mean",
        y="feature",
        orient="h",
        palette="crest",
        ax=ax,
    )
    ax.set_title(f"Top {top_n} Permutation Importances ({model_name})")
    ax.set_xlabel("Mean decrease in average precision")
    ax.set_ylabel("")
    fig.tight_layout()
    path = PLOTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_calibration_curves(results, y_test):
    """Plot reliability diagrams for all models."""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")

    for result in results:
        observed, predicted = calibration_curve(
            y_test,
            result["y_pred_proba"],
            n_bins=10,
            strategy="quantile",
        )
        ax.plot(
            predicted,
            observed,
            marker="o",
            linewidth=2,
            label=f"{result['name']} (ECE={result['ece']:.3f})",
        )

    ax.set_title("Calibration Curves — Port-443 Holdout")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = PLOTS_DIR / "calibration_curves.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_sampling_robustness(sampling_summary_df):
    """Plot performance under reduced training sample sizes."""
    plot_df = sampling_summary_df.copy()
    plot_df["Sampling_Label"] = (plot_df["Sampling_Rate"] * 100).round().astype(int).astype(str) + "%"

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(
        plot_df["Sampling_Label"],
        plot_df["PR_AUC_Mean"],
        yerr=plot_df["PR_AUC_Std"].fillna(0.0),
        marker="o",
        linewidth=2,
        capsize=4,
        label="PR-AUC",
    )
    ax.errorbar(
        plot_df["Sampling_Label"],
        plot_df["ROC_AUC_Mean"],
        yerr=plot_df["ROC_AUC_Std"].fillna(0.0),
        marker="s",
        linewidth=2,
        capsize=4,
        label="ROC-AUC",
    )
    ax.set_title("Sampling Robustness — Port-443 Holdout")
    ax.set_xlabel("Training data retained")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = PLOTS_DIR / "sampling_robustness.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_attack_category_rates(attack_analysis_df, reference_model_name):
    """Plot attack-category rates for the selected reference model."""
    plot_df = attack_analysis_df.loc[
        attack_analysis_df["Model"] == reference_model_name
    ].copy()
    plot_df = plot_df.sort_values(by="Rate", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=plot_df, x="Rate", y="Attack_Category", palette="mako", ax=ax)
    ax.set_title(f"Attack-Category Rates ({reference_model_name})")
    ax.set_xlabel("Rate")
    ax.set_ylabel("")
    fig.tight_layout()
    path = PLOTS_DIR / "attack_category_rates.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def generate_all_plots(
    results,
    y_test,
    importance_df=None,
    sampling_summary_df=None,
    attack_analysis_df=None,
    reference_model_name=None,
):
    """Generate the full set of publication-ready figures."""
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    plot_roc_curves(results, y_test)
    plot_pr_curves(results, y_test)
    plot_confusion_matrices(results, y_test)
    plot_calibration_curves(results, y_test)

    if importance_df is not None and reference_model_name is not None:
        plot_feature_importance(importance_df, reference_model_name)
    if sampling_summary_df is not None:
        plot_sampling_robustness(sampling_summary_df)
    if attack_analysis_df is not None and reference_model_name is not None:
        plot_attack_category_rates(attack_analysis_df, reference_model_name)

    print(f"\nAll plots saved to: {PLOTS_DIR}")
