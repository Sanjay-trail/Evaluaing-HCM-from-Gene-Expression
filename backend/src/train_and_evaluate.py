"""Train DualAttributionHCMModel, run 5-fold CV & ablation validation, and save model artifacts."""

import json
from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data_generator import create_sample_files, generate_hcm_cohort
from .models import DualAttributionHCMModel, build_logistic_baseline
from .schema import ALL_FEATURES, ENV_FEATURES, GENETIC_FEATURES


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = tn / max(1, tn + fp)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "support": int(len(y_true)),
        "positive_count": int(y_true.sum()),
    }


def train_and_validate() -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "backend" / "data"
    artifacts_dir = project_root / "backend" / "artifacts"
    samples_dir = project_root / "samples"
    data_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = generate_hcm_cohort(n_samples=2500, seed=42)
    df.to_csv(data_dir / "hcm_synthetic_cohort.csv", index=False)
    create_sample_files(samples_dir)

    X = df[ALL_FEATURES].to_numpy(dtype=float)
    y = df["hcm_label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 1. Stratified 5-Fold Cross-Validation on training set
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_records = []
    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        fold_model = DualAttributionHCMModel(random_state=42 + fold_idx)
        fold_model.fit(X_train[tr_idx], y_train[tr_idx])
        val_prob = fold_model.predict_proba(X_train[val_idx])[:, 1]
        m = compute_classification_metrics(y_train[val_idx], val_prob)
        m["fold"] = fold_idx
        cv_records.append(m)

    cv_summary = {
        metric: {
            "mean": round(float(np.mean([r[metric] for r in cv_records])), 4),
            "std": round(float(np.std([r[metric] for r in cv_records])), 4),
        }
        for metric in ["accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc"]
    }

    # 2. Final model & Logistic Regression baseline on held-out test set
    final_model = DualAttributionHCMModel(random_state=42)
    final_model.fit(X_train, y_train)

    lr_baseline = build_logistic_baseline(random_state=42)
    lr_baseline.fit(X_train, y_train)

    test_prob = final_model.predict_proba(X_test)[:, 1]
    base_probs = final_model.base_probabilities(X_test)
    held_out_metrics = compute_classification_metrics(y_test, test_prob)

    base_model_comparison = {
        "LogisticRegression_Baseline": compute_classification_metrics(y_test, lr_baseline.predict_proba(X_test)[:, 1]),
        "RandomForest": compute_classification_metrics(y_test, base_probs[:, 0]),
        "HistGradientBoosting": compute_classification_metrics(y_test, base_probs[:, 1]),
        "DualAttributionSoftVoting": held_out_metrics,
    }

    # 3. Single-Modality Ablation Study
    n_gene = len(GENETIC_FEATURES)
    gb_gene = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.06, random_state=42)
    gb_gene.fit(X_train[:, :n_gene], y_train)
    gene_only_metrics = compute_classification_metrics(y_test, gb_gene.predict_proba(X_test[:, :n_gene])[:, 1])

    gb_env = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.06, random_state=42)
    gb_env.fit(X_train[:, n_gene:], y_train)
    env_only_metrics = compute_classification_metrics(y_test, gb_env.predict_proba(X_test[:, n_gene:])[:, 1])

    ablation_study = {
        "Genetic_Only": gene_only_metrics,
        "Environment_Chemical_Only": env_only_metrics,
        "Multimodal_Gene_x_Env_Ensemble": held_out_metrics,
    }

    # 4. Age-Subgroup Validation (<35 Young vs 35+ Adult)
    age_idx = ALL_FEATURES.index("age")
    young_mask = X_test[:, age_idx] < 35.0
    adult_mask = ~young_mask
    age_subgroup_metrics = {
        "Young_Under_35": compute_classification_metrics(y_test[young_mask], test_prob[young_mask]),
        "Adult_35_Plus": compute_classification_metrics(y_test[adult_mask], test_prob[adult_mask]),
    }

    rf_importances = final_model.rf.feature_importances_
    global_importance = sorted(
        [
            {
                "feature": fname,
                "modality": "Genetic" if i < n_gene else "Environment / Chemical",
                "importance": round(float(rf_importances[i]), 4),
            }
            for i, fname in enumerate(ALL_FEATURES)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    validation_report = {
        "dataset_summary": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "positive_prevalence_pct": round(float(df["hcm_label"].mean() * 100.0), 2),
            "young_under_35_pct": round(float((df["age"] < 35).mean() * 100.0), 2),
            "n_genetic_features": len(GENETIC_FEATURES),
            "n_environmental_features": len(ENV_FEATURES),
        },
        "cv_5fold_summary": cv_summary,
        "cv_5fold_details": cv_records,
        "held_out_test_metrics": held_out_metrics,
        "base_model_comparison": base_model_comparison,
        "ablation_study": ablation_study,
        "age_subgroup_validation": age_subgroup_metrics,
        "global_feature_importance": global_importance[:12],
    }

    joblib.dump(final_model, artifacts_dir / "hcm_bundle.joblib")
    (artifacts_dir / "validation_metrics.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8"
    )
    print("Training & validation complete.")
    print("Held-out Test Metrics:", json.dumps(held_out_metrics, indent=2))
    return validation_report


if __name__ == "__main__":
    train_and_validate()
