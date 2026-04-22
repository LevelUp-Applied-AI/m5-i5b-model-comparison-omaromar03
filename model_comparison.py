"""
Module 5 Week B — Integration Task: Model Comparison & Decision Memo

Run with:  python model_comparison.py
Tests:     pytest tests/ -v
"""

import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "contract_months",
]


def load_and_preprocess(filepath="data/telecom_churn.csv", random_state=42):
    """Load the Petra Telecom dataset and split into train/test sets."""
    df = pd.read_csv(filepath)
    X = df[NUMERIC_FEATURES]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def define_models():
    """Define the 6 required model configurations."""
    models = {
        "Dummy": Pipeline([
            ("scaler", "passthrough"),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        "LR_default": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "LR_balanced": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            )),
        ]),
        "DT_depth5": Pipeline([
            ("scaler", "passthrough"),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]),
        "RF_default": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )),
        ]),
        "RF_balanced": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight="balanced",
                random_state=42
            )),
        ]),
    }
    return models


def run_cv_comparison(models, X, y, n_splits=5, random_state=42):
    """Run 5-fold stratified cross-validation on all models."""
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    results = []

    for model_name, model in models.items():
        accuracy_scores = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        pr_auc_scores = []

        for train_idx, val_idx in skf.split(X, y):
            X_train_fold = X.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_train_fold = y.iloc[train_idx]
            y_val_fold = y.iloc[val_idx]

            model.fit(X_train_fold, y_train_fold)

            y_pred = model.predict(X_val_fold)
            y_proba = model.predict_proba(X_val_fold)[:, 1]

            accuracy_scores.append(accuracy_score(y_val_fold, y_pred))
            precision_scores.append(
                precision_score(y_val_fold, y_pred, zero_division=0)
            )
            recall_scores.append(
                recall_score(y_val_fold, y_pred, zero_division=0)
            )
            f1_scores.append(
                f1_score(y_val_fold, y_pred, zero_division=0)
            )
            pr_auc_scores.append(
                average_precision_score(y_val_fold, y_proba)
            )

        results.append({
            "model": model_name,
            "accuracy_mean": np.mean(accuracy_scores),
            "accuracy_std": np.std(accuracy_scores),
            "precision_mean": np.mean(precision_scores),
            "precision_std": np.std(precision_scores),
            "recall_mean": np.mean(recall_scores),
            "recall_std": np.std(recall_scores),
            "f1_mean": np.mean(f1_scores),
            "f1_std": np.std(f1_scores),
            "pr_auc_mean": np.mean(pr_auc_scores),
            "pr_auc_std": np.std(pr_auc_scores),
        })

    return pd.DataFrame(results)


def save_comparison_table(results_df, output_path="results/comparison_table.csv"):
    """Save the comparison table to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path, index=False)


def _top3_by_test_pr_auc(models, X_test, y_test):
    """Helper: return top 3 fitted models by test PR-AUC."""
    model_scores = []

    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_proba)
        model_scores.append((name, model, pr_auc))

    top3 = sorted(model_scores, key=lambda x: x[2], reverse=True)[:3]
    return top3


def plot_pr_curves_top3(models, X_test, y_test, output_path="results/pr_curves.png"):
    """Plot PR curves for the top 3 models on one axes and save."""
    top3 = _top3_by_test_pr_auc(models, X_test, y_test)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model, pr_auc in top3:
        PrecisionRecallDisplay.from_estimator(
            model,
            X_test,
            y_test,
            name=f"{name} (PR-AUC={pr_auc:.3f})",
            ax=ax,
        )

    ax.set_title("Precision-Recall Curves (Top 3 Models)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_calibration_top3(models, X_test, y_test, output_path="results/calibration.png"):
    """Plot calibration curves for the top 3 models and save."""
    top3 = _top3_by_test_pr_auc(models, X_test, y_test)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model, pr_auc in top3:
        CalibrationDisplay.from_estimator(
            model,
            X_test,
            y_test,
            n_bins=10,
            name=f"{name} (PR-AUC={pr_auc:.3f})",
            ax=ax,
        )

    ax.set_title("Calibration Curves (Top 3 Models)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_best_model(best_model, output_path="results/best_model.joblib"):
    """Persist the best model to disk with joblib."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dump(best_model, output_path)


def log_experiment(results_df, output_path="results/experiment_log.csv"):
    """Log all model mean results with timestamps."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    timestamp = datetime.now().isoformat()
    log_rows = []

    for _, row in results_df.iterrows():
        log_rows.append({
            "model_name": row["model"],
            "accuracy": row["accuracy_mean"],
            "precision": row["precision_mean"],
            "recall": row["recall_mean"],
            "f1": row["f1_mean"],
            "pr_auc": row["pr_auc_mean"],
            "timestamp": timestamp,
        })

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(output_path, index=False)


def find_tree_vs_linear_disagreement(
    rf_model,
    lr_model,
    X_test,
    y_test,
    feature_names,
    min_diff=0.15,
):
    """Find one test sample where RF and LR disagree most."""
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    lr_proba = lr_model.predict_proba(X_test)[:, 1]

    prob_diffs = np.abs(rf_proba - lr_proba)
    max_idx_pos = np.argmax(prob_diffs)
    max_diff = prob_diffs[max_idx_pos]

    if max_diff < min_diff:
        return None

    sample_idx = X_test.index[max_idx_pos]
    sample_features = X_test.iloc[max_idx_pos]
    feature_values = {
        feature: sample_features[feature]
        for feature in feature_names
    }

    return {
        "sample_idx": int(sample_idx),
        "feature_values": feature_values,
        "rf_proba": float(rf_proba[max_idx_pos]),
        "lr_proba": float(lr_proba[max_idx_pos]),
        "prob_diff": float(max_diff),
        "true_label": int(y_test.iloc[max_idx_pos]),
    }


# ---------------------------
# Challenge Tier 1
# ---------------------------

def threshold_sweep(model, X_test, y_test, output_path="results/threshold_sweep.png"):
    """Sweep thresholds and save a threshold plot."""
    thresholds = np.arange(0.1, 0.95, 0.05)
    y_proba = model.predict_proba(X_test)[:, 1]

    rows = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        alerts_rate = y_pred.mean()
        alerts_per_1000 = alerts_rate * 1000
        alerts_per_10000 = alerts_rate * 10000

        rows.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "alerts_rate": alerts_rate,
            "alerts_per_1000": alerts_per_1000,
            "alerts_per_10000": alerts_per_10000,
        })

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(df["threshold"], df["precision"], label="Precision")
    ax.plot(df["threshold"], df["recall"], label="Recall")
    ax.plot(df["threshold"], df["f1"], label="F1")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Sweep")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    df.to_csv("results/threshold_sweep.csv", index=False)
    return df


# ---------------------------
# Challenge Tier 2
# ---------------------------

def compute_permutation_importance(model, X_test, y_test, n_repeats=10):
    """Compute permutation importance using average precision."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=42,
        scoring="average_precision",
    )

    importance_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    return importance_df


def plot_permutation_importance_top3(
    models,
    X_test,
    y_test,
    output_path="results/permutation_importance.png",
):
    """Compute and plot top-3-model permutation importance."""
    top3 = _top3_by_test_pr_auc(models, X_test, y_test)

    model_importance_frames = []
    top_feature_set = set()

    for name, model, _ in top3:
        imp_df = compute_permutation_importance(model, X_test, y_test, n_repeats=10)
        imp_df["model"] = name
        model_importance_frames.append(imp_df)
        top_feature_set.update(imp_df.head(8)["feature"].tolist())

    all_imps = pd.concat(model_importance_frames, ignore_index=True)
    top_features = list(top_feature_set)

    filtered = all_imps[all_imps["feature"].isin(top_features)].copy()

    feature_order = (
        filtered.groupby("feature")["importance_mean"]
        .mean()
        .sort_values(ascending=False)
        .index
        .tolist()
    )
    filtered["feature"] = pd.Categorical(
        filtered["feature"], categories=feature_order, ordered=True
    )
    filtered = filtered.sort_values(["feature", "model"])

    models_in_plot = filtered["model"].unique().tolist()
    x = np.arange(len(feature_order))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, model_name in enumerate(models_in_plot):
        subset = filtered[filtered["model"] == model_name].set_index("feature")
        heights = [subset.loc[f, "importance_mean"] if f in subset.index else 0.0 for f in feature_order]
        ax.bar(x + i * width, heights, width=width, label=model_name)

    ax.set_xticks(x + width)
    ax.set_xticklabels(feature_order, rotation=45, ha="right")
    ax.set_ylabel("Permutation Importance")
    ax.set_title("Permutation Importance Comparison (Top 3 Models)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    filtered.to_csv("results/permutation_importance.csv", index=False)
    return filtered


# ---------------------------
# Challenge Tier 3
# ---------------------------

class ModelSelector:
    """Simple configurable model-selection framework using JSON."""

    def __init__(self, config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

    def _build_pipeline_from_spec(self, spec):
        model_type = spec["type"]
        params = spec.get("params", {})
        use_scaler = spec.get("use_scaler", False)

        if model_type == "dummy":
            model = DummyClassifier(**params)
        elif model_type == "logistic":
            model = LogisticRegression(**params)
        elif model_type == "decision_tree":
            model = DecisionTreeClassifier(**params)
        elif model_type == "random_forest":
            model = RandomForestClassifier(**params)
        elif model_type == "gradient_boosting":
            model = GradientBoostingClassifier(**params)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        scaler = StandardScaler() if use_scaler else "passthrough"
        return Pipeline([
            ("scaler", scaler),
            ("model", model),
        ])

    def build_models(self):
        models = {}
        for name, spec in self.config["models"].items():
            models[name] = self._build_pipeline_from_spec(spec)
        return models

    def run(self, X_train, X_test, y_train, y_test, output_dir="results/config_run"):
        os.makedirs(output_dir, exist_ok=True)

        models = self.build_models()
        results_df = run_cv_comparison(
            models,
            X_train,
            y_train,
            n_splits=self.config.get("n_splits", 5),
            random_state=self.config.get("random_state", 42),
        )
        results_df.to_csv(os.path.join(output_dir, "comparison_table.csv"), index=False)

        fitted_models = {}
        for name, pipeline in models.items():
            pipeline.fit(X_train, y_train)
            fitted_models[name] = pipeline

        plot_pr_curves_top3(
            fitted_models,
            X_test,
            y_test,
            output_path=os.path.join(output_dir, "pr_curves.png"),
        )
        plot_calibration_top3(
            fitted_models,
            X_test,
            y_test,
            output_path=os.path.join(output_dir, "calibration.png"),
        )

        best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
        save_best_model(
            fitted_models[best_name],
            output_path=os.path.join(output_dir, "best_model.joblib"),
        )

        return results_df, fitted_models


def write_sample_configs():
    """Create example configs for Tier 3."""
    os.makedirs("results", exist_ok=True)

    base_config = {
        "random_state": 42,
        "n_splits": 5,
        "models": {
            "Dummy": {
                "type": "dummy",
                "params": {"strategy": "most_frequent"},
                "use_scaler": False
            },
            "LR_default": {
                "type": "logistic",
                "params": {"max_iter": 1000, "random_state": 42},
                "use_scaler": True
            },
            "LR_balanced": {
                "type": "logistic",
                "params": {
                    "class_weight": "balanced",
                    "max_iter": 1000,
                    "random_state": 42
                },
                "use_scaler": True
            },
            "DT_depth5": {
                "type": "decision_tree",
                "params": {"max_depth": 5, "random_state": 42},
                "use_scaler": False
            },
            "RF_default": {
                "type": "random_forest",
                "params": {"n_estimators": 100, "max_depth": 10, "random_state": 42},
                "use_scaler": False
            },
            "RF_balanced": {
                "type": "random_forest",
                "params": {
                    "n_estimators": 100,
                    "max_depth": 10,
                    "class_weight": "balanced",
                    "random_state": 42
                },
                "use_scaler": False
            },
        }
    }

    gb_config = {
        "random_state": 42,
        "n_splits": 5,
        "models": {
            "RF_default": {
                "type": "random_forest",
                "params": {"n_estimators": 100, "max_depth": 10, "random_state": 42},
                "use_scaler": False
            },
            "GB_depth3_lr01": {
                "type": "gradient_boosting",
                "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "random_state": 42},
                "use_scaler": False
            },
            "GB_depth2_lr01": {
                "type": "gradient_boosting",
                "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 2, "random_state": 42},
                "use_scaler": False
            },
            "GB_depth3_lr005": {
                "type": "gradient_boosting",
                "params": {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3, "random_state": 42},
                "use_scaler": False
            },
        }
    }

    with open("results/model_config_base.json", "w", encoding="utf-8") as f:
        json.dump(base_config, f, indent=2)

    with open("results/model_config_with_gb.json", "w", encoding="utf-8") as f:
        json.dump(gb_config, f, indent=2)


def main():
    """Orchestrate tasks and challenge extensions."""
    os.makedirs("results", exist_ok=True)

    # Task 1
    result = load_and_preprocess()
    if not result:
        print("load_and_preprocess not implemented. Exiting.")
        return

    X_train, X_test, y_train, y_test = result
    print(f"Data: {len(X_train)} train, {len(X_test)} test, "
          f"churn rate: {y_train.mean():.2%}")

    # Task 2
    models = define_models()
    if not models:
        print("define_models not implemented. Exiting.")
        return
    print(f"\n{len(models)} model configurations defined: {list(models.keys())}")

    # Task 3
    results_df = run_cv_comparison(models, X_train, y_train)
    if results_df is None:
        print("run_cv_comparison not implemented. Exiting.")
        return

    print("\n=== Model Comparison Table (5-fold CV) ===")
    print(results_df.to_string(index=False))

    # Task 4
    save_comparison_table(results_df)

    # Fit on full train
    fitted_models = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

    # Task 5
    plot_pr_curves_top3(fitted_models, X_test, y_test)

    # Task 6
    plot_calibration_top3(fitted_models, X_test, y_test)

    # Task 7
    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    best_model = fitted_models[best_name]
    print(f"\nBest model by PR-AUC: {best_name}")
    save_best_model(best_model)

    # Task 8
    log_experiment(results_df)

    # Task 9
    rf_pipeline = fitted_models["RF_default"]
    lr_pipeline = fitted_models["LR_default"]
    disagreement = find_tree_vs_linear_disagreement(
        rf_pipeline,
        lr_pipeline,
        X_test,
        y_test,
        NUMERIC_FEATURES,
    )

    if disagreement:
        print(f"\n--- Tree-vs-linear disagreement (sample idx={disagreement['sample_idx']}) ---")
        print(f"  RF P(churn=1)={disagreement['rf_proba']:.3f}  "
              f"LR P(churn=1)={disagreement['lr_proba']:.3f}")
        print(f"  |diff| = {disagreement['prob_diff']:.3f}   "
              f"true label = {disagreement['true_label']}")

        md_lines = [
            "# Tree vs. Linear Disagreement Analysis",
            "",
            "## Sample Details",
            "",
            f"- **Test-set index:** {disagreement['sample_idx']}",
            f"- **True label:** {disagreement['true_label']}",
            f"- **RF predicted P(churn=1):** {disagreement['rf_proba']:.4f}",
            f"- **LR predicted P(churn=1):** {disagreement['lr_proba']:.4f}",
            f"- **Probability difference:** {disagreement['prob_diff']:.4f}",
            "",
            "## Feature Values",
            "",
        ]
        for feat, val in disagreement["feature_values"].items():
            md_lines.append(f"- **{feat}:** {val}")
        md_lines.extend([
            "",
            "## Structural Explanation",
            "",
            "The Random Forest and Logistic Regression models disagree on this sample because the tree-based model can capture non-linear thresholds and feature interactions that the linear model cannot. A combination of features such as tenure, monthly charges, and support-call count can create a stronger churn signal only when they appear together, which Random Forest can represent through splits. Logistic Regression instead applies a single linear weighting scheme, so it cannot express the same interaction pattern as effectively.",
            "",
        ])
        with open("results/tree_vs_linear_disagreement.md", "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
        print("  Saved to results/tree_vs_linear_disagreement.md")

    # Challenge Tier 1
    threshold_df = threshold_sweep(best_model, X_test, y_test)

    filtered = threshold_df[threshold_df["alerts_per_10000"] <= 150]

    if not filtered.empty:
        best_row = filtered.sort_values("recall", ascending=False).iloc[0]
        print("\n=== Threshold Optimization ===")
        print(best_row.to_string())

        threshold_lines = [
            "# Threshold Recommendation",
            "",
            f"- **Recommended threshold:** {best_row['threshold']:.2f}",
            f"- **Precision:** {best_row['precision']:.4f}",
            f"- **Recall:** {best_row['recall']:.4f}",
            f"- **F1:** {best_row['f1']:.4f}",
            f"- **Expected alerts per 1,000:** {best_row['alerts_per_1000']:.2f}",
            f"- **Expected alerts per 10,000:** {best_row['alerts_per_10000']:.2f}",
            "",
            "This threshold was selected to satisfy the operational capacity constraint while maximizing recall.",
            "Lower thresholds increased recall but exceeded the contact limit, while higher thresholds reduced recall too much.",
            "",
        ]
        with open("results/threshold_recommendation.md", "w", encoding="utf-8") as f:
            f.write("\n".join(threshold_lines))
        print("Saved to results/threshold_recommendation.md")
    else:
        print("\nNo threshold satisfied the contact-capacity constraint (<= 150 alerts per 10,000).")

    # Challenge Tier 2
    perm_df = plot_permutation_importance_top3(fitted_models, X_test, y_test)
    print("\nSaved permutation importance outputs to results/")

    perm_summary = [
        "# Permutation Importance Summary",
        "",
        "Permutation importance shows that feature rankings differ across model families.",
        "Tree-based models can rely more on interactions and threshold behavior, while linear models emphasize additive linear effects.",
        "When features rank differently across models, it suggests the models are using different decision logic rather than simply agreeing on the same signal.",
        "",
        "Top rows from the computed table:",
        "",
        perm_df.head(15).to_markdown(index=False),
        "",
    ]
    with open("results/permutation_importance_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(perm_summary))

    # Challenge Tier 3
    write_sample_configs()
    selector = ModelSelector("results/model_config_base.json")
    selector.run(X_train, X_test, y_train, y_test, output_dir="results/config_run_base")

    selector_gb = ModelSelector("results/model_config_with_gb.json")
    selector_gb.run(X_train, X_test, y_train, y_test, output_dir="results/config_run_with_gb")

    readme_lines = [
        "# ModelSelector README",
        "",
        "## What it does",
        "",
        "The ModelSelector class reads a JSON configuration file, builds model pipelines, runs cross-validation, saves the comparison table, generates plots, and persists the best model.",
        "",
        "## How to add a new model family",
        "",
        "1. Add a new entry under `models` in the JSON config.",
        "2. Set `type` to one of the supported names: dummy, logistic, decision_tree, random_forest, gradient_boosting.",
        "3. Add the model hyperparameters under `params`.",
        "4. Set `use_scaler` to true only for models that require feature scaling.",
        "",
        "## Why this is useful",
        "",
        "This design separates experiment configuration from code, making it easier to reproduce experiments, add new models, and organize results into dedicated output folders.",
        "",
    ]
    with open("results/model_selector_README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(readme_lines))

    print("\n--- All results saved to results/ ---")
    print("Write your decision memo in the PR description (Task 10).")


if __name__ == "__main__":
    main()