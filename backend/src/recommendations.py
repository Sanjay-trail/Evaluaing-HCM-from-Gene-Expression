"""Clinical, chemical/lifestyle, and Autosomal Dominant Family Cascade Screening recommendations."""

from typing import Any, Dict, List
from .schema import PRIMARY_SARCOMERIC_GENES


def build_recommendations(
    patient_features: Dict[str, float],
    explanation: Dict[str, Any],
    detected_variants: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Generate family cascade screening plan and personalized environmental/chemical guidance."""
    age = float(patient_features.get("age", 30.0))
    risk_pct = explanation["hcm_risk_pct"]
    genetic_share = explanation["dual_attribution"]["genetic_share_pct"]
    max_sarcomeric = max(float(patient_features.get(g, 0.0)) for g in PRIMARY_SARCOMERIC_GENES)
    fam_hx = float(patient_features.get("family_history_hcm", 0.0)) >= 1.0

    has_pathogenic = max_sarcomeric >= 0.9
    has_vus = 0.4 <= max_sarcomeric < 0.9

    if has_pathogenic:
        inheritance_pattern = "Autosomal Dominant Sarcomeric Variant Detected"
        first_degree_risk_pct = 50
        second_degree_risk_pct = 25
        cascade_priority = "High Priority — Genetic Counseling & Cascade Testing Recommended"
        cascade_summary = (
            "A pathogenic/likely-pathogenic HCM sarcomeric variant was found. Because familial HCM "
            "follows autosomal dominant inheritance, each first-degree relative (parents, siblings, "
            "and children—of any age) has a 50% chance of carrying the same variant."
        )
        relative_actions = [
            "Offer targeted single-site genetic testing to first-degree relatives (parents, siblings, children).",
            "Schedule baseline 12-lead ECG and Transthoracic Echocardiogram (TTE) for untested or positive relatives.",
            "Young relatives (ages 10–21): repeat ECG + Echocardiogram every 1–2 years (or before competitive sports).",
            "Adult relatives (ages 21+): repeat ECG + Echocardiogram every 3–5 years even if asymptomatic.",
            "Second-degree relatives carry ~25% risk if an intervening parent is affected or untested.",
        ]
    elif fam_hx or has_vus or (risk_pct >= 45.0 and genetic_share >= 45.0):
        inheritance_pattern = "Possible Familial / VUS Predisposition"
        first_degree_risk_pct = 25 if fam_hx else 15
        second_degree_risk_pct = 10
        cascade_priority = "Moderate Priority — Baseline Clinical Family Screening Advised"
        cascade_summary = (
            "No confirmed pathogenic sarcomeric variant was found, or only a Variant of Uncertain "
            "Significance (VUS) / family history is present. Baseline cardiac checks for close relatives are advised."
        )
        relative_actions = [
            "Advise first-degree relatives to get a baseline 12-lead ECG and Echocardiogram.",
            "Consult a cardiogeneticist to review any VUS findings.",
            "Relatives of all ages should report unexplained fainting (syncope), palpitations, or chest tightness.",
        ]
    else:
        inheritance_pattern = "Low Familial Genetic Risk (Primarily Environmental / Chemical)"
        first_degree_risk_pct = 5
        second_degree_risk_pct = 2
        cascade_priority = "Routine — No Urgent Cascade Genetic Testing Indicated"
        cascade_summary = (
            "Current genetic markers show low inherited sarcomeric risk; risk is mainly driven by "
            "modifiable environmental, chemical, or lifestyle stressors."
        )
        relative_actions = [
            "Routine primary care checkups for relatives; no urgent HCM genetic cascade required.",
            "Re-evaluate if any close relative develops unexplained cardiac hypertrophy or early syncope.",
        ]

    if age < 35:
        if risk_pct >= 45.0 or has_pathogenic:
            age_guidance = (
                f"Young-Age Alert (Age {int(age)}): HCM is NOT only an older-adult condition—sarcomeric variants "
                "(especially MYH7 and TNNT2) frequently appear in teens and young adults and can trigger exertional "
                "arrhythmias. Get sports cardiology clearance before intense athletics."
            )
        else:
            age_guidance = (
                f"Young-Adult Baseline (Age {int(age)}): Genetic and overall risk are currently low; avoiding "
                "chemical toxins, tobacco, and heavy stimulants protects long-term myocardial gene expression."
            )
    else:
        age_guidance = (
            f"Adult Context (Age {int(age)}): Age-dependent gene penetrance (especially MYBPC3) can combine with "
            "cumulative environmental, chemical, and blood-pressure stress over time."
        )

    lifestyle_actions: List[Dict[str, str]] = []

    if patient_features.get("intense_athletic_exertion", 0) >= 1 and (has_pathogenic or risk_pct >= 45):
        lifestyle_actions.append({
            "category": "Intense Sports / Exertion",
            "severity": "High",
            "recommendation": "Pause competitive or burst sports until cleared by a sports cardiologist; switch to supervised moderate aerobic activity.",
        })

    chem = int(patient_features.get("chemical_toxin_exposure", 0))
    if chem >= 1:
        lifestyle_actions.append({
            "category": "Chemical / Toxin Exposure",
            "severity": "High" if chem == 2 else "Moderate",
            "recommendation": (
                "Reduce exposure to heavy metals, industrial solvents, or pesticides that cause oxidative DNA damage "
                "and alter cardiac gene expression; use PPE/ventilation and monitor cardiac markers."
            ),
        })

    living = int(patient_features.get("living_environment", 0))
    if living == 2:
        lifestyle_actions.append({
            "category": "Living Environment (Urban Pollution)",
            "severity": "Moderate",
            "recommendation": "Industrial/urban particulate pollution promotes vascular and myocardial inflammation. Use indoor HEPA filtration and avoid heavy outdoor exertion near traffic peaks.",
        })
    elif living == 1:
        lifestyle_actions.append({
            "category": "Living Environment (High Altitude)",
            "severity": "Moderate" if risk_pct >= 30 else "Info",
            "recommendation": "Lower oxygen at high altitude increases myocardial workload; stay well-hydrated and monitor exertional shortness of breath.",
        })

    if patient_features.get("smoking", 0) >= 1:
        lifestyle_actions.append({
            "category": "Smoking / Tobacco Carcinogens",
            "severity": "High",
            "recommendation": "Tobacco toxins drive oxidative DNA/epigenetic stress and myocardial fibrosis. Structured smoking cessation is strongly recommended.",
        })

    if patient_features.get("alcohol_heavy", 0) >= 1:
        lifestyle_actions.append({
            "category": "Alcohol Toxicity",
            "severity": "High" if risk_pct >= 45 else "Moderate",
            "recommendation": "Heavy alcohol exposure worsens myocardial remodeling and outflow gradients; reduce or abstain.",
        })

    if patient_features.get("unhealthy_diet_stimulants", 0) >= 1:
        lifestyle_actions.append({
            "category": "Diet & Energy Drinks",
            "severity": "Moderate",
            "recommendation": "Cut energy drinks/excess caffeine and shift from salty ultra-processed foods to a balanced whole-food diet.",
        })

    if not lifestyle_actions:
        lifestyle_actions.append({
            "category": "General Heart Protection",
            "severity": "Low",
            "recommendation": "No major chemical or lifestyle triggers reported. Maintain clean air, whole-food nutrition, and routine checkups.",
        })

    return {
        "clinical_disclaimer": (
            "Research & educational prototype only—not a clinical diagnosis. Confirm with a cardiologist, "
            "12-lead ECG, Echocardiogram, and certified genetic testing."
        ),
        "age_guidance": age_guidance,
        "family_cascade_screening": {
            "inheritance_pattern": inheritance_pattern,
            "priority": cascade_priority,
            "first_degree_relative_risk_pct": first_degree_risk_pct,
            "second_degree_relative_risk_pct": second_degree_risk_pct,
            "summary": cascade_summary,
            "recommended_actions": relative_actions,
            "detected_variant_count": len(detected_variants),
        },
        "lifestyle_and_environment_plan": lifestyle_actions,
    }
