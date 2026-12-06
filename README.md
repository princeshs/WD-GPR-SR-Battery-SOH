# Battery State-of-Health Prediction Using Wide-and-Deep Gaussian Process Regression with Symbolic Residual Correction
### Wide-and-Deep SVGP with Uncertainty-Weighted Symbolic Regression (WD-GPR-SR)

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Notebook](https://img.shields.io/badge/Pipeline-All--in--One%20Jupyter%20Notebook-F37626?logo=jupyter&logoColor=white)](2401AI38_MLProject.ipynb)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20GPyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Cohort](https://img.shields.io/badge/Benchmark-40%20Cells%20%7C%201.55M%20Waveform%20Rows-2ea44f)](data/processed/)
[![Course](https://img.shields.io/badge/IIT%20Patna-CS3103%20PBL-4B0082)](https://www.iitp.ac.in/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An interpretable, uncertainty-quantified, physics-guided machine learning framework for Lithium-ion battery State-of-Health (SOH) estimation, conforming to the **IIT Patna Machine Learning Project Guidelines**.

- **Author:** Prince Kumar &bull; **Roll Number:** 2401AI38
- **Department:** Department of Computer Science and Engineering, Indian Institute of Technology Patna
- **Course:** CS3103 Project Based Learning — Machine Learning

---

## 📑 Key Project Deliverables

| Deliverable | Description | Format / Direct Link |
|---|---|---|
| **End-to-End Notebook** | Unified self-contained 40-cell + waveform notebook (executed sequentially with all outputs, plots & verification checks; zero external `.py` files) | [📓 `2401AI38_MLProject.ipynb`](2401AI38_MLProject.ipynb) |
| **Project Report** | Course Project Report synced with full 40-cell benchmark metrics | [📝 `2401AI38_MLProject_Report.docx`](2401AI38_MLProject_Report.docx) |
| **Presentation Poster** | Research Presentation Poster synced with 40-cell benchmark metrics | [🖼️ `WD_GPR_SR_poster.pptx`](WD_GPR_SR_poster.pptx) |
| **Literature & References** | Curated Open-Access Foundational Research Papers (20 papers) | [📚 `research_papers/`](research_papers/) |

*(Note: If PDF copies `2401AI38_MLProject_Report.pdf` / `WD_GPR_SR_poster.pdf` are submitted, re-export them from the updated `.docx` and `.pptx` via ONLYOFFICE / LibreOffice Impress.)*

---

## 1. Problem Formulation

> **Given** five charge-cycle electrochemical features (`cycle`, `cc_charge_time`, `cv_charge_time`, `ic_peak_height`, `ic_peak_voltage`),  
> **predict** the battery State of Health (`SOH %`) for unseen lithium-ion battery cells  
> **under** strict zero-leakage Leave-One-Cell-Out Cross-Validation (LOCO-CV),  
> **achieving** calibrated 95% prediction interval coverage $\text{PICP} \ge 90.0\%$ and competitive cross-domain generalization across all 40 battery cells.

---

## 2. System Architecture & Workflow

![WD-GPR-SR Architecture](architechure_diagram.png)

```text
                            RAW BATTERY CHARGING FEATURES
              [cycle, cc_charge_time, cv_charge_time, ic_peak_height, ic_peak_voltage]
                                          │
                                          ▼
                       ┌──────────────────────────────────────┐
                       │    Zero-Leakage Preprocessing        │
                       │   (Fitted on Training Cells Only)    │
                       └──────────────────┬───────────────────┘
                                          │ Scaled Features z
                 ┌────────────────────────┴────────────────────────┐
                 │                                                 │
                 ▼                                                 ▼
   ┌───────────────────────────┐                     ┌───────────────────────────┐
   │        WIDE BRANCH        │                     │        DEEP BRANCH        │
   │  w^T z + k_linear + ARD   │                     │   MLP φ_θ: R^5 -> R^4     │
   │   (Global Non-Stationary  │                     │  Local Non-Linear Health  │
   │      Macro Aging Trend)   │                     │     Indicator Manifold    │
   └─────────────┬─────────────┘                     └─────────────┬─────────────┘
                 │                                                 │
                 └────────────────────────┬────────────────────────┘
                                          ▼
                       ┌──────────────────────────────────────┐
                       │     Wide-and-Deep SVGP Engine        │
                       │   k_WD(x, x') = k_wide + k_deep      │
                       │   Variational Inducing Points Z (M=64)│
                       └──────────────────┬───────────────────┘
                                          │
                      Out-of-Fold Residuals r_i = y_i - μ_GP(x_i)
                      Predictive Uncertainties σ²_GP(x_i)
                      via Cell-Grouped Inner CV (LOCO / GroupKFold-5)
                                          │
                                          ▼
                       ┌──────────────────────────────────────┐
                       │   Uncertainty-Weighted SR (UW-SR)    │
                       │   Sample Weights: w_i = 1/(σ²_i + ε) │
                       │    Parsimonious Equation Mining:     │
                       │       g(x) via Genetic Programming   │
                       └──────────────────┬───────────────────┘
                                          │
                        Nested Validation Model Selection Gate
                        (Selects g*(x) ≡ 0 when noise-dominated)
                                          │
                                          ▼
                       ┌──────────────────────────────────────┐
                       │    Calibrated Inference & XAI        │
                       │       ŷ = μ_GP(x) + g*(x)            │
                       │       95% CI: ŷ ± 1.96 · s · σ_GP    │
                       │   SHAP / ARD / LIME / PDP / Symbolic │
                       └──────────────────────────────────────┘
```

---

## 3. Full 40-Cell + Waveform Dataset Cohort

We benchmark across **all 40 battery cells** (`7,817` clean cycles after robust $C_{\text{ref}}$ sanitization) plus **`1,556,088` intra-cycle charge/discharge waveform rows** ([cycle_timeseries.csv.gz](data/processed/cycle_timeseries.csv.gz)):
1. **NASA Ames Prognostics CoE (NASA):** All `34` cells `B0005`–`B0056` (`2,794` raw / `2,534` clean cycles across `24°C`, `43°C`, and `4°C` test conditions).
2. **CALCE CS2 (University of Maryland):** All `6` cells `CS2_33`–`CS2_38` (`5,663` raw / `5,283` clean cycles).

All features are extracted **strictly during the charging protocol** before discharge occurs to guarantee zero prospective data leakage.

---

## 4. Master Cross-Validation Leaderboards (40 Cells $\times$ 3 Seeds)

Evaluation conducted under strict Leave-One-Cell-Out Cross-Validation (LOCO-CV) across seeds `{42, 123, 999}`.

### Pooled 40-Cell Cross-Domain LOCO-CV (`pooled_40cell_summary.csv`)
| Model | RMSE (%) | MAE (%) | 95% PICP (%) |
|---|:---:|:---:|:---:|
| **WD-GPR (Proposed)** | **$9.48 \pm 8.61$** | $6.78$ | **96.6%** |
| BiLSTM | $9.62 \pm 8.94$ | $6.97$ | - |
| Random Forest | $9.66 \pm 9.38$ | $6.56$ | 78.8% |
| XGBoost | $10.00 \pm 9.66$ | $6.96$ | - |

### CALCE CS2 Benchmark (6 Cells, 5,283 Clean Cycles)
| Model | MAE (%) | RMSE (%) | $R^2$ (Mean) | 95% PICP (%) |
|---|:---:|:---:|:---:|:---:|
| BiLSTM | $1.40$ | **$2.45 \pm 2.46$** | **0.974** | - |
| XGBoost | $1.44$ | $3.14 \pm 3.28$ | 0.962 | - |
| Sparse GPR (SVGP) | $1.45$ | $3.31 \pm 3.52$ | 0.960 | 97.2% |
| DeepNN | $1.53$ | $3.46 \pm 4.00$ | 0.953 | - |
| Random Forest | $1.55$ | $3.79 \pm 4.93$ | 0.937 | 95.1% |
| **WD-GPR-SR (Proposed)** | $2.20$ | **$4.39 \pm 2.29$** | $0.935$ | **97.3%** |
| WD-GPR (Base Variant C) | $2.25$ | $4.59 \pm 2.49$ | $0.932$ | 97.0% |
| SVR (RBF) | $2.10$ | $4.76 \pm 4.64$ | 0.902 | - |
| Linear Regression | $1.99$ | $4.98 \pm 2.84$ | 0.922 | - |

### NASA Ames Benchmark (34 Cells, 2,534 Clean Cycles)
| Model | MAE (%) | RMSE (%) | Global $R^2$ | 95% PICP (%) |
|---|:---:|:---:|:---:|:---:|
| SVR (RBF) | $7.20$ | **$10.20 \pm 10.99$** | 0.275 | - |
| Linear Regression | $7.52$ | $10.27 \pm 9.53$ | **0.320** | - |
| Wide & Deep NN | $7.58$ | $10.36 \pm 9.61$ | 0.305 | - |
| **WD-GPR-SR (Proposed)** | $7.60$ | **$10.63 \pm 9.69$** | $0.251$ | **92.6%** |
| XGBoost | $7.50$ | $10.79 \pm 9.65$ | 0.221 | - |
| Random Forest | $7.67$ | $10.91 \pm 9.75$ | 0.183 | 95.3% |
| BiLSTM | $7.75$ | $10.92 \pm 9.48$ | 0.236 | - |
| Mean Predictor | $11.41$ | $13.78 \pm 8.94$ | -0.017 | - |

---

## 5. Key Insights & Explainable AI (XAI)

1. **Wide vs. Deep Kernel:** Removing the wide linear/ARD branch (Variant B) degrades CALCE RMSE from $4.59\%$ to $9.04\%$, confirming the necessity of the wide branch for non-stationary degradation trends.
2. **Selective Symbolic Residual Gate:** On CALCE (6 cells), the nested gate activates on 3/18 folds (`CS2_33`, `CS2_34`, `CS2_36`) and reduces RMSE from $4.59\%$ to $4.39\%$. On NASA (34 cells, $32.4\%$ per-cell offset variance + $4^\circ\text{C}\text{--}43^\circ\text{C}$ thermal regimes), the gate selects $g^*(x) \equiv 0$ in all 102 folds, preventing forced-SR degradation ($10.80\%$).
3. **Thermal Regime Breakdown (NASA):** Room-Temp (`~24°C`, 11 cells) achieves $4.25\%$ RMSE (`99.97%` PICP), High-Temp (`~43°C`, 7 cells) achieves $9.62\%$ RMSE (`91.1%` PICP), and Cold/Mixed (`4°C–18°C`, 16 cells) sees $15.46\%$ RMSE due to unobserved temperature effects in the shared 5-feature schema.
4. **XAI Consensus (`B0005`):** Across SHAP ($34.0\%$), ARD ($39.4\%$), LIME ($39.8\%$), and PDP/ICE ($39.3\%$), `cc_charge_time` is the dominant health driver, followed by `ic_peak_voltage` and `cycle`.

---

## 6. Quickstart (Notebook-Only Pipeline)

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 2401AI38_MLProject.ipynb
```

All outputs (metrics CSVs, checkpoints, discovered equations, figures, and self-verification checks) are saved to `results/`.

---

## 7. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
