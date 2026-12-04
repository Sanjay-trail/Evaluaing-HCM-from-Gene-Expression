"""Simplified, explainable Dual-Attribution Soft-Voting Ensemble (RandomForest + HistGradientBoosting)."""

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from typing import Any, Dict, List
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .schema import (
    ALL_FEATURES,
    ENV_FEATURES,
    FEATURE_DISPLAY_NAMES,
    GENETIC_FEATURES,
    HEALTHY_BASELINE,
)


class DualAttributionHCMModel:
    """Soft-voting ensemble of Random Forest and HistGradientBoosting with Gene vs. Env attribution."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.n_gene = len(GENETIC_FEATURES)
        self.n_env = len(ENV_FEATURES)
        self.rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        )
        self.gb = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.06,
            l2_regularization=0.5,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.rf.fit(X, y)
        self.gb.fit(X, y)
        return self

    def base_probabilities(self, X: np.ndarray) -> np.ndarray:
        p_rf = self.rf.predict_proba(X)[:, 1]
        p_gb = self.gb.predict_proba(X)[:, 1]
        return np.column_stack([p_rf, p_gb])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        base_probs = self.base_probabilities(X)
        # Balanced soft vote (50% Random Forest + 50% Gradient Boosting)
        p_pos = 0.5 * base_probs[:, 0] + 0.5 * base_probs[:, 1]
        return np.column_stack([1.0 - p_pos, p_pos])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def explain_patient(self, patient_features: Dict[str, float]) -> Dict[str, Any]:
        """Compute risk %, confidence spread, Genetic vs. Env/Chemical split, and top feature impacts."""
        x_vec = np.array([[float(patient_features[f]) for f in ALL_FEATURES]], dtype=float)
        base_vec = np.array([[float(HEALTHY_BASELINE[f]) for f in ALL_FEATURES]], dtype=float)

        base_probs = self.base_probabilities(x_vec)[0]
        final_prob = float(self.predict_proba(x_vec)[0, 1])
        baseline_prob = float(self.predict_proba(base_vec)[0, 1])

        model_std = float(np.std(base_probs))
        ci_low = max(0.0, final_prob - 1.96 * model_std)
        ci_high = min(1.0, final_prob + 1.96 * model_std)
        agreement_score = max(0.0, min(100.0, (1.0 - 2.2 * model_std) * 100.0))

        # Counterfactual ablation: isolate Genetic vs. Environmental/Chemical contributions
        x_gene_only = base_vec.copy()
        x_gene_only[0, : self.n_gene] = x_vec[0, : self.n_gene]
        p_gene_only = float(self.predict_proba(x_gene_only)[0, 1])

        x_env_only = base_vec.copy()
        x_env_only[0, self.n_gene :] = x_vec[0, self.n_gene :]
        p_env_only = float(self.predict_proba(x_env_only)[0, 1])

        delta_gene = max(0.0, p_gene_only - baseline_prob)
        delta_env = max(0.0, p_env_only - baseline_prob)
        delta_total = max(0.0, final_prob - baseline_prob)
        gxe_synergy = max(0.0, delta_total - (delta_gene + delta_env))

        denom = delta_gene + delta_env + 1e-6
        if delta_gene + delta_env < 0.02:
            genetic_share_pct = 50.0
            env_share_pct = 50.0
        else:
            genetic_share_pct = round(100.0 * delta_gene / denom, 1)
            env_share_pct = round(100.0 - genetic_share_pct, 1)

        # Single-feature perturbation attribution
        feature_impacts: List[Dict[str, Any]] = []
        for idx, fname in enumerate(ALL_FEATURES):
            if abs(x_vec[0, idx] - base_vec[0, idx]) < 1e-6:
                continue
            perturbed = x_vec.copy()
            perturbed[0, idx] = base_vec[0, idx]
            p_without = float(self.predict_proba(perturbed)[0, 1])
            impact = final_prob - p_without
            modality = "Genetic" if idx < self.n_gene else "Environment / Chemical"
            feature_impacts.append({
                "feature": fname,
                "label": FEATURE_DISPLAY_NAMES.get(fname, fname),
                "modality": modality,
                "value": round(float(x_vec[0, idx]), 3),
                "risk_contribution_pct": round(impact * 100.0, 2),
            })

        feature_impacts.sort(key=lambda d: abs(d["risk_contribution_pct"]), reverse=True)

        if final_prob >= 0.72:
            risk_tier = "Critical"
        elif final_prob >= 0.45:
            risk_tier = "High"
        elif final_prob >= 0.22:
            risk_tier = "Moderate"
        else:
            risk_tier = "Low"

        return {
            "hcm_probability": round(final_prob, 4),
            "hcm_risk_pct": round(final_prob * 100.0, 1),
            "risk_tier": risk_tier,
            "confidence_interval_pct": [round(ci_low * 100.0, 1), round(ci_high * 100.0, 1)],
            "ensemble_agreement_pct": round(agreement_score, 1),
            "base_model_probabilities_pct": {
                "RandomForest": round(float(base_probs[0]) * 100.0, 1),
                "HistGradientBoosting": round(float(base_probs[1]) * 100.0, 1),
            },
            "dual_attribution": {
                "genetic_share_pct": genetic_share_pct,
                "environmental_share_pct": env_share_pct,
                "genetic_isolated_risk_pct": round(p_gene_only * 100.0, 1),
                "environmental_isolated_risk_pct": round(p_env_only * 100.0, 1),
                "gxe_synergy_boost_pct": round(gxe_synergy * 100.0, 1),
            },
            "top_feature_attributions": feature_impacts[:6],
        }


def build_logistic_baseline(random_state: int = 42):
    """Simple linear baseline for model comparison."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, random_state=random_state),
    )
