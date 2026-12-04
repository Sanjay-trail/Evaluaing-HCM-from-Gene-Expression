"""Simplified canonical schema for HCM Gene x Environmental/Chemical ML."""

PRIMARY_SARCOMERIC_GENES = [
    "MYH7",
    "MYBPC3",
    "TNNT2",
    "TNNI3",
    "TPM1",
    "ACTC1",
    "MYL2",
    "MYL3",
]

GENETIC_FEATURES = PRIMARY_SARCOMERIC_GENES + ["family_history_hcm"]

LIVING_ENV_LABELS = {
    0: "Clean / Rural / Suburban",
    1: "High Altitude (Low Oxygen)",
    2: "Urban / Industrial Pollution",
}

CHEMICAL_EXPOSURE_LABELS = {
    0: "None / Minimal",
    1: "Moderate (Pesticides / Solvents / Smoke)",
    2: "High (Heavy Metals / Industrial Chemicals)",
}

ENV_FEATURES = [
    "age",
    "living_environment",
    "chemical_toxin_exposure",
    "smoking",
    "alcohol_heavy",
    "unhealthy_diet_stimulants",
    "intense_athletic_exertion",
]

ALL_FEATURES = GENETIC_FEATURES + ENV_FEATURES

FEATURE_DISPLAY_NAMES = {
    "MYH7": "MYH7 Gene Variant",
    "MYBPC3": "MYBPC3 Gene Variant",
    "TNNT2": "TNNT2 Gene Variant",
    "TNNI3": "TNNI3 Gene Variant",
    "TPM1": "TPM1 Gene Variant",
    "ACTC1": "ACTC1 Gene Variant",
    "MYL2": "MYL2 Gene Variant",
    "MYL3": "MYL3 Gene Variant",
    "family_history_hcm": "Family History of HCM",
    "age": "Age (years)",
    "living_environment": "Living Environment (Pollution / Altitude)",
    "chemical_toxin_exposure": "Chemical / Toxin Exposure",
    "smoking": "Smoking / Tobacco Carcinogens",
    "alcohol_heavy": "Heavy Alcohol Intake",
    "unhealthy_diet_stimulants": "High-Sodium / Processed Diet & Energy Drinks",
    "intense_athletic_exertion": "Intense / Competitive Sports",
}

HEALTHY_BASELINE = {
    "MYH7": 0.0,
    "MYBPC3": 0.0,
    "TNNT2": 0.0,
    "TNNI3": 0.0,
    "TPM1": 0.0,
    "ACTC1": 0.0,
    "MYL2": 0.0,
    "MYL3": 0.0,
    "family_history_hcm": 0.0,
    "age": 30.0,
    "living_environment": 0.0,
    "chemical_toxin_exposure": 0.0,
    "smoking": 0.0,
    "alcohol_heavy": 0.0,
    "unhealthy_diet_stimulants": 0.0,
    "intense_athletic_exertion": 0.0,
}
