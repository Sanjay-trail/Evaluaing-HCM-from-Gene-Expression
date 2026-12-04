"""Generate a clean, biologically grounded HCM Gene x Environmental/Chemical cohort and sample files."""

from pathlib import Path
import numpy as np
import pandas as pd

from .schema import ALL_FEATURES, PRIMARY_SARCOMERIC_GENES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_hcm_cohort(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic HCM cohort with 8 sarcomeric genes + 7 environmental/chemical factors."""
    rng = np.random.default_rng(seed)

    # 40% young (<35) and 60% adult (35+)
    n_young = int(n_samples * 0.40)
    ages = np.concatenate([
        rng.integers(10, 35, size=n_young),
        rng.integers(35, 79, size=n_samples - n_young),
    ]).astype(float)
    rng.shuffle(ages)

    archetype = rng.choice(
        ["healthy_bg", "sarcomeric_carrier", "env_chemical_heavy", "mild_vus"],
        size=n_samples,
        p=[0.50, 0.26, 0.14, 0.10],
    )

    gene_data = {g: np.zeros(n_samples, dtype=float) for g in PRIMARY_SARCOMERIC_GENES}

    for i, arch in enumerate(archetype):
        if arch == "sarcomeric_carrier":
            chosen = rng.choice(
                PRIMARY_SARCOMERIC_GENES,
                p=[0.28, 0.36, 0.10, 0.08, 0.06, 0.04, 0.04, 0.04],
            )
            gene_data[chosen][i] = rng.choice([0.5, 1.0, 1.5], p=[0.18, 0.74, 0.08])
        elif arch == "mild_vus":
            chosen = rng.choice(PRIMARY_SARCOMERIC_GENES)
            gene_data[chosen][i] = 0.5

    has_pathogenic = np.max(
        np.column_stack([gene_data[g] for g in PRIMARY_SARCOMERIC_GENES]),
        axis=1,
    ) >= 0.9

    family_history_hcm = rng.binomial(
        1,
        np.where(has_pathogenic, 0.62, 0.06),
    ).astype(float)

    env_boost = (archetype == "env_chemical_heavy").astype(float)

    # 0 = Clean/Rural, 1 = High Altitude, 2 = Urban/Industrial Pollution
    living_environment = np.where(
        env_boost == 1,
        rng.choice([1, 2], size=n_samples, p=[0.30, 0.70]),
        rng.choice([0, 1, 2], size=n_samples, p=[0.55, 0.18, 0.27]),
    ).astype(float)

    # 0 = None, 1 = Moderate (Pesticides/Solvents), 2 = High (Heavy Metals/Industrial)
    chemical_toxin_exposure = np.where(
        env_boost == 1,
        rng.choice([1, 2], size=n_samples, p=[0.45, 0.55]),
        rng.choice([0, 1, 2], size=n_samples, p=[0.74, 0.20, 0.06]),
    ).astype(float)

    smoking = np.where(
        ages >= 18,
        rng.binomial(1, 0.18 + 0.45 * env_boost),
        0,
    ).astype(float)

    alcohol_heavy = np.where(
        ages >= 18,
        rng.binomial(1, 0.12 + 0.45 * env_boost),
        0,
    ).astype(float)

    unhealthy_diet_stimulants = rng.binomial(1, 0.24 + 0.46 * env_boost).astype(float)
    intense_athletic_exertion = rng.binomial(1, np.where(ages < 35, 0.35, 0.14)).astype(float)

    # Biological risk: early onset for MYH7/TNNT2, age-accumulating penetrance for MYBPC3
    genetic_logit = (
        2.10 * gene_data["MYH7"]
        + 2.05 * gene_data["TNNT2"]
        + 1.85 * gene_data["MYBPC3"] * (0.60 + 0.60 * (ages / 65.0))
        + 1.65 * gene_data["TNNI3"]
        + 1.55 * gene_data["TPM1"]
        + 1.45 * gene_data["ACTC1"]
        + 1.40 * gene_data["MYL2"]
        + 1.35 * gene_data["MYL3"]
        + 0.75 * family_history_hcm
    )

    # Environmental / chemical stress (oxidative DNA/expression stress + hemodynamic load)
    env_logit = (
        0.45 * (living_environment == 1).astype(float)
        + 0.65 * (living_environment == 2).astype(float)
        + 0.75 * chemical_toxin_exposure
        + 0.70 * smoking
        + 0.65 * alcohol_heavy
        + 0.50 * unhealthy_diet_stimulants
        + 0.22 * ((ages - 30.0) / 30.0)
    )

    # GxE Synergy: genetic carriers exposed to chemical toxins, smoking, pollution, or intense sports
    gxe_synergy = (
        1.05 * has_pathogenic * intense_athletic_exertion
        + 0.65 * has_pathogenic * (chemical_toxin_exposure >= 1)
        + 0.55 * has_pathogenic * (living_environment >= 1)
        + 0.50 * has_pathogenic * smoking
    )

    total_logit = -3.15 + genetic_logit + env_logit + gxe_synergy + rng.normal(0.0, 0.38, size=n_samples)
    hcm_label = rng.binomial(1, _sigmoid(total_logit))

    df = pd.DataFrame({
        **gene_data,
        "family_history_hcm": family_history_hcm,
        "age": ages,
        "living_environment": living_environment,
        "chemical_toxin_exposure": chemical_toxin_exposure,
        "smoking": smoking,
        "alcohol_heavy": alcohol_heavy,
        "unhealthy_diet_stimulants": unhealthy_diet_stimulants,
        "intense_athletic_exertion": intense_athletic_exertion,
        "hcm_label": hcm_label,
    })

    return df[ALL_FEATURES + ["hcm_label"]]


def create_sample_files(samples_dir: Path) -> None:
    """Create ready-to-upload sample CSV and VCF files matching the simplified schema."""
    samples_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "MYH7": 1.0, "MYBPC3": 0.0, "TNNT2": 0.0, "TNNI3": 0.0,
        "TPM1": 0.0, "ACTC1": 0.0, "MYL2": 0.0, "MYL3": 0.0,
        "family_history_hcm": 1,
    }]).to_csv(samples_dir / "sample_young_sarcomeric.csv", index=False)

    pd.DataFrame([{
        "MYH7": 0.0, "MYBPC3": 0.0, "TNNT2": 0.0, "TNNI3": 0.0,
        "TPM1": 0.0, "ACTC1": 0.0, "MYL2": 0.0, "MYL3": 0.0,
        "family_history_hcm": 0,
    }]).to_csv(samples_dir / "sample_env_chemical_profile.csv", index=False)

    pd.DataFrame([{
        "MYH7": 0.0, "MYBPC3": 0.0, "TNNT2": 0.0, "TNNI3": 0.0,
        "TPM1": 0.0, "ACTC1": 0.0, "MYL2": 0.0, "MYL3": 0.0,
        "family_history_hcm": 0,
    }]).to_csv(samples_dir / "sample_low_risk.csv", index=False)

    vcf_content = """##fileformat=VCFv4.2
##source=HCM-GeneEnv-SampleGenerator
##INFO=<ID=GENE,Number=1,Type=String,Description="HGNC Gene Symbol">
##INFO=<ID=CLNSIG,Number=1,Type=String,Description="ClinVar Clinical Significance">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPATIENT_001
11\t47352957\trs397516037\tG\tA\t99\tPASS\tGENE=MYBPC3;CLNSIG=Pathogenic\tGT\t0/1
1\t201334382\trs121964856\tC\tT\t95\tPASS\tGENE=TNNT2;CLNSIG=Uncertain_significance\tGT\t0/1
"""
    (samples_dir / "sample_patient_variants.vcf").write_text(vcf_content, encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "backend" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cohort = generate_hcm_cohort()
    cohort.to_csv(data_dir / "hcm_synthetic_cohort.csv", index=False)
    create_sample_files(root / "samples")
    print(f"Generated cohort {cohort.shape}, positive rate={cohort['hcm_label'].mean():.3f}")
