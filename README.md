# CardioGxE: Simplified Hypertrophic Cardiomyopathy (HCM) Detection from Gene × Environmental/Chemical Data

An explainable, all-age Machine Learning and React.js clinical decision-support prototype for detecting **Hypertrophic Cardiomyopathy (HCM)** from **8 core sarcomeric genes** (`.csv` or `.vcf`) and **7 simple environmental, chemical, and lifestyle triggers**—complete with **Dual-Attribution (Genetic vs. Environmental/Chemical Risk Split)** and **Autosomal Dominant Family Cascade Screening**.

> **Why All Ages & Families Matter:** HCM is **not** exclusively an older-adult condition. Sarcomeric variants (especially `MYH7` and `TNNT2`) frequently express in teens and young adults, while environmental/chemical stressors (industrial air pollution, heavy metals/solvents/pesticides, smoking carcinogens, heavy alcohol, high-sodium/energy drinks, and intense athletics) can amplify cardiac remodeling and gene expression. Because familial HCM follows autosomal dominant inheritance, detecting a pathogenic variant means **first-degree relatives (parents, siblings, children)** have a **50% inheritance risk**.

---

## Simplified Design (16 Intuitive Features)

- **9 Genetic Features:** `MYH7`, `MYBPC3`, `TNNT2`, `TNNI3`, `TPM1`, `ACTC1`, `MYL2`, `MYL3` + `family_history_hcm` (supports `.vcf` and `.csv` uploads).
- **7 Environmental, Chemical & Lifestyle Features:** `age`, `living_environment` (Clean / High Altitude / Urban Industrial Pollution), `chemical_toxin_exposure` (None / Moderate Pesticides-Solvents / High Heavy Metals-Industrial), `smoking`, `alcohol_heavy`, `unhealthy_diet_stimulants`, and `intense_athletic_exertion`.
- **Explainable Soft-Voting Ensemble (`DualAttributionHCMModel`):** Combines `RandomForestClassifier` + `HistGradientBoostingClassifier` (50/50 probability average), benchmarked against a `LogisticRegression` linear baseline and single-modality ablations.

---

## System Workflow Diagrams (GitHub-Ready Mermaid)

### 1. End-to-End Screening & Family Cascade Workflow

```mermaid
flowchart TD
    A["Patient Inputs via React UI"] --> B["Genetic Upload: .VCF or .CSV<br/>(8 Core Sarcomeric Genes + Family History)"]
    A --> C["Simple Env & Chemical Form<br/>(Age, Living Place, Chemical Toxins, Smoking, Alcohol, Diet, Sports)"]
    B --> D["VCF / CSV Parser<br/>(Extract MYH7..MYL3 + GT + ClinVar)"]
    C --> E["Clean 7-Feature Env/Chemical Vector"]
    D --> F["16-Feature Multimodal Vector"]
    E --> F
    F --> G["DualAttributionHCMModel<br/>(RandomForest + HistGradientBoosting Soft Vote)"]
    G --> H["HCM Risk % + Risk Tier + 95% Ensemble CI"]
    G --> I["Genetic vs Env/Chemical Attribution + Top Drivers"]
    H --> J{"Pathogenic Sarcomeric Variant<br/>or High Genetic Share?"}
    I --> J
    J -- "Yes (Autosomal Dominant)" --> K["Family Cascade Screening Alert<br/>50% 1st-Degree Relative Risk + ECG/Echo Schedule"]
    J -- "No / Env-Chemical Driven" --> L["Routine Family Baseline + Chemical/Lifestyle Action Plan"]
    K --> M["Exportable JSON / Printable Clinical Summary"]
    L --> M
```

### 2. Dual-Attribution Classification & Baseline Comparison

```mermaid
flowchart LR
    X["16-Feature Matrix (9 Genetic + 7 Env/Chemical)"] --> RF["Random Forest (200 trees)"]
    X --> HGB["HistGradientBoosting (150 iters)"]
    RF --> VOTE["Soft-Voting Average (0.5 RF + 0.5 HGB)"]
    HGB --> VOTE
    VOTE --> OUT["Calibrated HCM Risk % + Agreement CI"]
    VOTE --> ATTR["Counterfactual Ablation vs Healthy Baseline<br/>(Genetic Share % vs Env/Chemical Share % + Synergy %)"]
```

---

## Project Structure

```text
hcm-gene-env-ml/
├── backend/
│   ├── app.py                     # FastAPI server (/api/predict, /api/metrics, /api/schema)
│   ├── requirements.txt
│   ├── artifacts/
│   │   ├── hcm_bundle.joblib      # Trained DualAttributionHCMModel
│   │   └── validation_metrics.json
│   ├── data/
│   │   └── hcm_synthetic_cohort.csv
│   ├── src/
│   │   ├── schema.py              # 16 canonical genetic & env/chemical features
│   │   ├── data_generator.py      # 2,500-sample cohort & sample file generator
│   │   ├── vcf_parser.py          # .VCF and .CSV parser for 8 core sarcomeric genes
│   │   ├── models.py              # RandomForest + HistGradientBoosting + Dual-Attribution
│   │   ├── recommendations.py     # 50% family cascade & chemical/lifestyle guidance
│   │   └── train_and_evaluate.py  # 5-fold CV, held-out test, ablation & age-subgroup validation
│   └── tests/
│       └── test_pipeline.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx                # Minimal React.js UI (Upload, Results/Family Advice, Validation)
│       ├── main.jsx
│       └── styles.css
└── samples/
    ├── sample_young_sarcomeric.csv
    ├── sample_patient_variants.vcf
    ├── sample_env_chemical_profile.csv
    └── sample_low_risk.csv
```

---

## Validation Results (2,500-Sample Biologically Grounded Cohort)

- **Train / Held-Out Split**: 2,000 train / 500 test (stratified, `30.24%` positive prevalence, `40.0%` young `< 35` years).
- **5-Fold Stratified Cross-Validation (Train)**:
  - Accuracy: **78.05% ± 1.89%** | Precision: **65.09% ± 3.88%** | Recall: **59.50% ± 3.30%** | Specificity: **86.09% ± 1.93%** | F1: **62.12% ± 3.10%** | ROC-AUC: **0.8118 ± 0.0186**

### Held-Out Test Set: Model Comparison & Modality Ablation ($n = 500$)

| Model / Modality | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Environment / Chemical Only | 67.0% | 40.8% | 20.5% | 87.1% | 27.3% | 0.580 |
| Genetic Only | 75.6% | 63.3% | 45.7% | 88.5% | 53.1% | 0.699 |
| HistGradientBoosting (Base) | 78.8% | 69.2% | 53.6% | 89.7% | 60.5% | 0.791 |
| Random Forest (Base) | 76.8% | 60.2% | 68.2% | 80.5% | 64.0% | 0.801 |
| Logistic Regression (Baseline) | 80.4% | 70.9% | 59.6% | 89.4% | 64.8% | 0.813 |
| **Dual-Attribution Soft-Voting Ensemble** | **78.8%** | **66.7%** | **59.6%** | **87.1%** | **62.9%** | **0.801** |

### Age-Subgroup Validation (Held-Out Test Set)

| Age Subgroup | Support ($n$) | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Young (`< 35` years)** | 204 | **78.9%** | 66.7% | 49.1% | **56.6%** | **0.758** |
| **Adult (`35+` years)** | 296 | **78.7%** | 66.7% | 66.0% | **66.3%** | **0.828** |

---

## How to Run Locally

```bash
# 1. Train & verify backend
python -m backend.src.train_and_evaluate
python backend/tests/test_pipeline.py
uvicorn backend.app:app --reload --port 8010

# 2. Start React frontend
cd frontend
npm install
npm run dev
```

> **Clinical Disclaimer:** Educational and research ML prototype only—not a clinical diagnosis. Confirm with a cardiologist, 12-lead ECG, Echocardiogram, and accredited genetic testing.
