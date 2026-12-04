import React, { useEffect, useState } from "react";

const SAMPLE_LABELS = {
  "sample_young_sarcomeric.csv": "Young Carrier (MYH7 CSV)",
  "sample_patient_variants.vcf": "Sarcomeric VCF (MYBPC3+TNNT2)",
  "sample_env_chemical_profile.csv": "Chemical / Env Heavy (CSV)",
  "sample_low_risk.csv": "Healthy Baseline (CSV)",
};

export default function App() {
  const [activeTab, setActiveTab] = useState("screen");
  const [geneFile, setGeneFile] = useState(null);
  const [selectedSample, setSelectedSample] = useState("sample_young_sarcomeric.csv");
  const [form, setForm] = useState({
    age: 22,
    living_environment: 0,
    chemical_toxin_exposure: 0,
    smoking: 0,
    alcohol_heavy: 0,
    unhealthy_diet_stimulants: 0,
    intense_athletic_exertion: 1,
    family_history_override: "auto",
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    fetch("/api/metrics")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setMetrics(data);
      })
      .catch(() => {});
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0] || null;
    setGeneFile(file);
    if (file) setSelectedSample("");
  };

  const handleSelectSample = (sampleName) => {
    setGeneFile(null);
    setSelectedSample(sampleName);
    if (sampleName === "sample_young_sarcomeric.csv") {
      setForm({
        age: 22,
        living_environment: 0,
        chemical_toxin_exposure: 0,
        smoking: 0,
        alcohol_heavy: 0,
        unhealthy_diet_stimulants: 0,
        intense_athletic_exertion: 1,
        family_history_override: "auto",
      });
    } else if (sampleName === "sample_env_chemical_profile.csv") {
      setForm({
        age: 44,
        living_environment: 2,
        chemical_toxin_exposure: 2,
        smoking: 1,
        alcohol_heavy: 1,
        unhealthy_diet_stimulants: 1,
        intense_athletic_exertion: 0,
        family_history_override: "auto",
      });
    } else if (sampleName === "sample_low_risk.csv") {
      setForm({
        age: 28,
        living_environment: 0,
        chemical_toxin_exposure: 0,
        smoking: 0,
        alcohol_heavy: 0,
        unhealthy_diet_stimulants: 0,
        intense_athletic_exertion: 0,
        family_history_override: "auto",
      });
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const fd = new FormData();
      if (geneFile) {
        fd.append("gene_file", geneFile);
      } else if (selectedSample) {
        fd.append("sample_name", selectedSample);
      }
      fd.append("age", String(form.age));
      fd.append("living_environment", String(form.living_environment));
      fd.append("chemical_toxin_exposure", String(form.chemical_toxin_exposure));
      fd.append("smoking", String(form.smoking));
      fd.append("alcohol_heavy", String(form.alcohol_heavy));
      fd.append("unhealthy_diet_stimulants", String(form.unhealthy_diet_stimulants));
      fd.append("intense_athletic_exertion", String(form.intense_athletic_exertion));
      if (form.family_history_override !== "auto") {
        fd.append("family_history_hcm", form.family_history_override);
      }

      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Prediction request failed.");
      }
      setResult(data);
      setActiveTab("results");
    } catch (err) {
      setError(err.message || "Unable to reach backend API.");
    } finally {
      setLoading(false);
    }
  };

  const downloadJsonReport = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "hcm_clinical_summary.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="container">
      <header className="header no-print">
        <div className="brand">
          <h1>CardioGxE — Hypertrophic Cardiomyopathy (HCM) Screening</h1>
          <p>Gene × Environmental/Chemical ML · Dual-Attribution · Family Cascade Guidance</p>
        </div>
        <nav className="tabs">
          <button
            className={`tab-btn ${activeTab === "screen" ? "active" : ""}`}
            onClick={() => setActiveTab("screen")}
          >
            1. Upload &amp; Profile
          </button>
          <button
            className={`tab-btn ${activeTab === "results" ? "active" : ""}`}
            disabled={!result}
            onClick={() => setActiveTab("results")}
          >
            2. Results &amp; Family Advice
          </button>
          <button
            className={`tab-btn ${activeTab === "validation" ? "active" : ""}`}
            onClick={() => setActiveTab("validation")}
          >
            3. Model Validation
          </button>
        </nav>
      </header>

      {error && <div className="error-banner no-print">{error}</div>}

      {activeTab === "screen" && (
        <form onSubmit={handleSubmit}>
          <div className="notice">
            <strong>All-Age Screening:</strong> HCM affects teens and young adults as well as older adults—key
            sarcomeric genes (<code>MYH7</code>, <code>MYBPC3</code>, <code>TNNT2</code>) can run in families, and
            chemical/environmental stressors can amplify gene expression and cardiac risk.
          </div>

          <div className="grid-2">
            <div className="card">
              <h2>Step A — Genetic Data Upload (CSV or VCF)</h2>
              <div className="upload-box">
                <div>
                  <strong>Upload patient gene file (.csv or .vcf)</strong>
                </div>
                <input type="file" accept=".csv,.vcf" onChange={handleFileChange} />
                {geneFile && (
                  <p style={{ margin: "8px 0 0", fontSize: "0.84rem", color: "#0f766e" }}>
                    Selected file: <strong>{geneFile.name}</strong>
                  </p>
                )}
              </div>

              <div style={{ fontSize: "0.82rem", color: "#475569", marginBottom: "6px" }}>
                Or load a built-in sample profile:
              </div>
              <div className="sample-row">
                {Object.entries(SAMPLE_LABELS).map(([fname, label]) => (
                  <button
                    key={fname}
                    type="button"
                    className={`btn btn-chip ${!geneFile && selectedSample === fname ? "selected" : ""}`}
                    onClick={() => handleSelectSample(fname)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="card">
              <h2>Step B — Age, Environment &amp; Chemical Factors</h2>
              <div className="form-grid">
                <div className="field">
                  <label>Age (years)</label>
                  <input
                    type="number"
                    min="8"
                    max="95"
                    value={form.age}
                    onChange={(e) => setForm({ ...form, age: Number(e.target.value) })}
                    required
                  />
                </div>
                <div className="field">
                  <label>Living Place / Environment</label>
                  <select
                    value={form.living_environment}
                    onChange={(e) => setForm({ ...form, living_environment: Number(e.target.value) })}
                  >
                    <option value={0}>Clean / Rural / Suburban</option>
                    <option value={1}>High Altitude (Low Oxygen)</option>
                    <option value={2}>Urban / Industrial Air Pollution</option>
                  </select>
                </div>
                <div className="field">
                  <label>Chemical / Toxin Exposure</label>
                  <select
                    value={form.chemical_toxin_exposure}
                    onChange={(e) =>
                      setForm({ ...form, chemical_toxin_exposure: Number(e.target.value) })
                    }
                  >
                    <option value={0}>None / Minimal</option>
                    <option value={1}>Moderate (Pesticides / Solvents)</option>
                    <option value={2}>High (Heavy Metals / Industrial)</option>
                  </select>
                </div>
                <div className="field">
                  <label>Smoking (Tobacco Carcinogens)</label>
                  <select
                    value={form.smoking}
                    onChange={(e) => setForm({ ...form, smoking: Number(e.target.value) })}
                  >
                    <option value={0}>Non-Smoker</option>
                    <option value={1}>Smoker</option>
                  </select>
                </div>
                <div className="field">
                  <label>Alcohol Intake</label>
                  <select
                    value={form.alcohol_heavy}
                    onChange={(e) => setForm({ ...form, alcohol_heavy: Number(e.target.value) })}
                  >
                    <option value={0}>None / Light</option>
                    <option value={1}>Heavy</option>
                  </select>
                </div>
                <div className="field">
                  <label>Diet &amp; Energy Drinks</label>
                  <select
                    value={form.unhealthy_diet_stimulants}
                    onChange={(e) =>
                      setForm({ ...form, unhealthy_diet_stimulants: Number(e.target.value) })
                    }
                  >
                    <option value={0}>Balanced Whole-Food Diet</option>
                    <option value={1}>High-Sodium / Processed / Energy Drinks</option>
                  </select>
                </div>
                <div className="field">
                  <label>Family History of HCM</label>
                  <select
                    value={form.family_history_override}
                    onChange={(e) => setForm({ ...form, family_history_override: e.target.value })}
                  >
                    <option value="auto">Use File Value</option>
                    <option value="1">Yes (Known Relative)</option>
                    <option value="0">No / Unknown</option>
                  </select>
                </div>
              </div>

              <div className="checkbox-row">
                <label>
                  <input
                    type="checkbox"
                    checked={form.intense_athletic_exertion === 1}
                    onChange={(e) =>
                      setForm({ ...form, intense_athletic_exertion: e.target.checked ? 1 : 0 })
                    }
                  />
                  Intense / Competitive Sports
                </label>
              </div>
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", marginTop: "8px" }}>
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? "Analyzing..." : "Analyze HCM Risk & Family Screening"}
            </button>
          </div>
        </form>
      )}

      {activeTab === "results" && result && (
        <div>
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "10px" }}>
              <div>
                <h2 style={{ marginBottom: "4px" }}>HCM Risk Assessment</h2>
                <div style={{ fontSize: "0.84rem", color: "#475569" }}>
                  Source: <strong>{result.input_summary.genetic_source}</strong> ({result.input_summary.file_format}) ·
                  Environment: <strong>{result.input_summary.living_environment_label}</strong> ·
                  Chemicals: <strong>{result.input_summary.chemical_exposure_label}</strong>
                </div>
              </div>
              <div className="no-print" style={{ display: "flex", gap: "8px" }}>
                <button className="btn" onClick={downloadJsonReport}>
                  Download JSON Report
                </button>
                <button className="btn" onClick={() => window.print()}>
                  Print / Save PDF
                </button>
              </div>
            </div>

            <div className="kpi-row" style={{ marginTop: "14px" }}>
              <div className="kpi">
                <div className="kpi-label">Predicted HCM Risk</div>
                <div className="kpi-value">
                  {result.prediction.hcm_risk_pct}%{" "}
                  <span className={`badge badge-${result.prediction.risk_tier}`}>
                    {result.prediction.risk_tier}
                  </span>
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">95% Ensemble Interval</div>
                <div className="kpi-value">
                  {result.prediction.confidence_interval_pct[0]}% –{" "}
                  {result.prediction.confidence_interval_pct[1]}%
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Model Agreement</div>
                <div className="kpi-value">{result.prediction.ensemble_agreement_pct}%</div>
              </div>
              <div className="kpi">
                <div className="kpi-label">1st-Degree Relative Risk</div>
                <div className="kpi-value">
                  {result.recommendations.family_cascade_screening.first_degree_relative_risk_pct}%
                </div>
              </div>
            </div>

            <h3>Dual-Attribution Decomposition (Genetic vs. Environmental/Chemical)</h3>
            <div className="dual-bar">
              <div
                className="dual-gene"
                style={{ width: `${Math.max(12, result.prediction.dual_attribution.genetic_share_pct)}%` }}
              >
                Genetic {result.prediction.dual_attribution.genetic_share_pct}%
              </div>
              <div
                className="dual-env"
                style={{
                  width: `${Math.max(12, result.prediction.dual_attribution.environmental_share_pct)}%`,
                }}
              >
                Env/Chem {result.prediction.dual_attribution.environmental_share_pct}%
              </div>
            </div>
            <div style={{ fontSize: "0.83rem", color: "#475569" }}>
              Isolated Genetic Risk: <strong>{result.prediction.dual_attribution.genetic_isolated_risk_pct}%</strong> ·
              Isolated Env/Chem Risk: <strong>{result.prediction.dual_attribution.environmental_isolated_risk_pct}%</strong> ·
              G×E Synergy Boost: <strong>+{result.prediction.dual_attribution.gxe_synergy_boost_pct}%</strong> · Base Models:{" "}
              RF {result.prediction.base_model_probabilities_pct.RandomForest}%, HGB{" "}
              {result.prediction.base_model_probabilities_pct.HistGradientBoosting}%
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h2>Family Cascade Screening (Relatives Advice)</h2>
              <div className="notice" style={{ marginBottom: "10px" }}>
                <strong>{result.recommendations.family_cascade_screening.inheritance_pattern}</strong>
                <br />
                {result.recommendations.family_cascade_screening.priority}
              </div>
              <p style={{ fontSize: "0.87rem", marginTop: 0 }}>
                {result.recommendations.family_cascade_screening.summary}
              </p>
              <ul style={{ paddingLeft: "18px", fontSize: "0.86rem", marginBottom: "10px" }}>
                {result.recommendations.family_cascade_screening.recommended_actions.map((item, i) => (
                  <li key={i} style={{ marginBottom: "6px" }}>
                    {item}
                  </li>
                ))}
              </ul>
              <p style={{ fontSize: "0.84rem", color: "#334155", background: "#f8fafc", padding: "10px", borderRadius: "8px" }}>
                {result.recommendations.age_guidance}
              </p>
            </div>

            <div className="card">
              <h2>Personalized Chemical &amp; Lifestyle Plan</h2>
              <table>
                <thead>
                  <tr>
                    <th>Factor</th>
                    <th>Priority</th>
                    <th>Recommendation</th>
                  </tr>
                </thead>
                <tbody>
                  {result.recommendations.lifestyle_and_environment_plan.map((item, idx) => (
                    <tr key={idx}>
                      <td><strong>{item.category}</strong></td>
                      <td>
                        <span
                          className={`badge ${
                            item.severity === "High"
                              ? "badge-High"
                              : item.severity === "Moderate"
                              ? "badge-Moderate"
                              : "badge-Low"
                          }`}
                        >
                          {item.severity}
                        </span>
                      </td>
                      <td>{item.recommendation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h2>Top Risk Drivers for This Patient</h2>
              {result.prediction.top_feature_attributions.length === 0 ? (
                <p style={{ fontSize: "0.86rem", color: "#64748b" }}>All features match healthy baseline.</p>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Modality</th>
                      <th>Value</th>
                      <th>Risk Impact</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.prediction.top_feature_attributions.map((f) => (
                      <tr key={f.feature}>
                        <td>{f.label}</td>
                        <td>{f.modality}</td>
                        <td>{f.value}</td>
                        <td style={{ fontWeight: 700, color: f.risk_contribution_pct >= 0 ? "#b91c1c" : "#15803d" }}>
                          {f.risk_contribution_pct >= 0 ? "+" : ""}
                          {f.risk_contribution_pct}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            <div className="card">
              <h2>Detected Genetic Variants</h2>
              {result.input_summary.detected_variants.length === 0 ? (
                <p style={{ fontSize: "0.86rem", color: "#64748b" }}>
                  No elevated sarcomeric variants detected in uploaded profile.
                </p>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>Gene</th>
                      <th>Variant</th>
                      <th>Classification</th>
                      <th>GT</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.input_summary.detected_variants.map((v, idx) => (
                      <tr key={idx}>
                        <td><strong>{v.gene}</strong></td>
                        <td>{v.variant_id}</td>
                        <td>{v.clnsig}</td>
                        <td>{v.genotype}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              <p style={{ fontSize: "0.78rem", color: "#64748b", marginTop: "12px" }}>
                {result.recommendations.clinical_disclaimer}
              </p>
            </div>
          </div>
        </div>
      )}

      {activeTab === "validation" && (
        <div>
          {!metrics ? (
            <div className="card">Loading validation metrics from backend...</div>
          ) : (
            <>
              <div className="card">
                <h2>Held-Out Test Validation (n = {metrics.held_out_test_metrics.support})</h2>
                <div className="kpi-row">
                  <div className="kpi">
                    <div className="kpi-label">Accuracy</div>
                    <div className="kpi-value">{(metrics.held_out_test_metrics.accuracy * 100).toFixed(1)}%</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-label">Precision</div>
                    <div className="kpi-value">{(metrics.held_out_test_metrics.precision * 100).toFixed(1)}%</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-label">Recall (Sensitivity)</div>
                    <div className="kpi-value">
                      {(metrics.held_out_test_metrics.recall_sensitivity * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-label">F1-Score</div>
                    <div className="kpi-value">{(metrics.held_out_test_metrics.f1_score * 100).toFixed(1)}%</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-label">ROC-AUC</div>
                    <div className="kpi-value">{metrics.held_out_test_metrics.roc_auc.toFixed(3)}</div>
                  </div>
                </div>

                <h3>Confusion Matrix (Held-Out Test Set)</h3>
                <div className="cm-grid">
                  <div className="cm-cell">
                    <span>True Negative (TN)</span>
                    <strong>{metrics.held_out_test_metrics.confusion_matrix.tn}</strong>
                  </div>
                  <div className="cm-cell">
                    <span>False Positive (FP)</span>
                    <strong>{metrics.held_out_test_metrics.confusion_matrix.fp}</strong>
                  </div>
                  <div className="cm-cell">
                    <span>False Negative (FN)</span>
                    <strong>{metrics.held_out_test_metrics.confusion_matrix.fn}</strong>
                  </div>
                  <div className="cm-cell">
                    <span>True Positive (TP)</span>
                    <strong>{metrics.held_out_test_metrics.confusion_matrix.tp}</strong>
                  </div>
                </div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <h2>5-Fold Stratified Cross-Validation</h2>
                  <table>
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th>Mean ± Std</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(metrics.cv_5fold_summary).map(([k, v]) => (
                        <tr key={k}>
                          <td>{k}</td>
                          <td>
                            {(v.mean * 100).toFixed(2)}% ± {(v.std * 100).toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="card">
                  <h2>Age-Subgroup Validation (Young vs. Adult)</h2>
                  <table>
                    <thead>
                      <tr>
                        <th>Subgroup</th>
                        <th>Accuracy</th>
                        <th>Recall</th>
                        <th>F1</th>
                        <th>ROC-AUC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(metrics.age_subgroup_validation).map(([name, m]) => (
                        <tr key={name}>
                          <td>{name.replaceAll("_", " ")} (n={m.support})</td>
                          <td>{(m.accuracy * 100).toFixed(1)}%</td>
                          <td>{(m.recall_sensitivity * 100).toFixed(1)}%</td>
                          <td>{(m.f1_score * 100).toFixed(1)}%</td>
                          <td>{m.roc_auc.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="card">
                <h2>Ablation &amp; Model Comparison</h2>
                <table>
                  <thead>
                    <tr>
                      <th>Model / Modality</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1-Score</th>
                      <th>ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ...Object.entries(metrics.ablation_study).filter(([k]) => k !== "Multimodal_Gene_x_Env_Ensemble"),
                      ...Object.entries(metrics.base_model_comparison),
                    ].map(([name, m]) => (
                      <tr key={name}>
                        <td><strong>{name.replaceAll("_", " ")}</strong></td>
                        <td>{(m.accuracy * 100).toFixed(1)}%</td>
                        <td>{(m.precision * 100).toFixed(1)}%</td>
                        <td>{(m.recall_sensitivity * 100).toFixed(1)}%</td>
                        <td>{(m.f1_score * 100).toFixed(1)}%</td>
                        <td>{m.roc_auc.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
