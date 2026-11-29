# Uncertainty-Aware Water Potability Screening Under Noisy and Missing Sensor Data
### A Calibration, Robustness, and Ablation Study for Safety-Critical Deployment

[![Course](https://img.shields.io/badge/Course-AI2002%20Artificial%20Intelligence-blue.svg)](https://nu.edu.pk/)
[![Track](https://img.shields.io/badge/Track-Track%20A%20(R%26D)-green.svg)]()
[![Project ID](https://img.shields.io/badge/Project%20ID-F26--15-orange.svg)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)]()

---

## 📌 Project Overview
Automated water potability screening plays an essential role in municipal water delivery, residential filtration, and environmental monitoring. However, physical water quality sensors routinely suffer from telemetry failures, hardware fouling, and ambient noise. In safety-critical public health monitoring, prediction errors exhibit a fundamental **asymmetry of costs**:
* **Dangerous Mistake (False Potable):** Predicting contaminated water as safe delivers pathogens or toxins to consumers, risking illness or death.
* **Wasteful Mistake (False Non-Potable):** Predicting safe water as contaminated triggers redundant secondary filtration, incurring economic waste but safeguarding lives.

This project (**Project ID: F26-15**, Track A: Research & Development) evaluates predictive machine learning pipelines on the Kaggle Water Potability benchmark ($N=3,276$) under realistic sensor noise and missing telemetry. We investigate Interquartile Range (IQR) Winsorization, missingness indicator feature expansion, and zero-leakage Scikit-Learn pipelines across four distinct modeling paradigms: Majority-Class Baseline, $L_2$-regularized Logistic Regression, Random Forest (150 estimators), and Histogram-based Gradient Boosting with native missing-value routing.

---

## 👥 Group Members (F26-15)
* **Romaisa Sajjad** (24L-2608) — *Group Lead*
* **Aliyah Rasheed** (24L-2544)
* **Aima Shakeel** (24L-2531)

**Instructor:** Dr. Hajra Waheed  
**Course TA:** Saad bin Ather  
**Department:** Department of Computer Science, National University of Computer and Emerging Sciences (FAST-NUCES), Lahore  

---

## 🎥 Video Demonstration Link
* **Video Link:** `[INSERT_YOUR_RECORDED_VIDEO_LINK_HERE]`

---

## 📁 Repository Structure
```text
├── F26_15_p6_finalreport.pdf    # Final compiled PDF report
├── F26-15_Final_Report.tex      # Full academic LaTeX source (IEEE format)
├── references.bib               # BibTeX citations database
├── requirements.txt             # Python dependencies
├── README.md                    # Setup, reproduction instructions & project summary
├── app.py                       # Interactive Streamlit UI (Live Demo & Bonus marks)
├── .gitignore                   # Git ignore file for Python & LaTeX
├── scripts/
│   ├── train_and_export_models.py # End-to-end zero-leakage training, CV & export script
│   └── evaluate.py              # Holdout testing, error analysis & stress test suite
├── models/
│   ├── random_forest_pipeline.pkl      # Serialized Random Forest model pipeline
│   ├── hist_gradient_boosting.pkl      # Serialized HistGradientBoosting model
│   ├── logistic_regression_pipeline.pkl# Serialized Logistic Regression pipeline
│   └── model_metadata.json             # Benchmark performance & features metadata
├── notebooks/                   # Step-by-step Jupyter notebooks for all phases
│   ├── p2_.ipynb                # Phase 2: Data Cleaning, Preprocessing, WHO label & Covariate-Shift
│   ├── F26-15-p3.ipynb          # Phase 3: Pipelines, Imputation Ablation, Multi-seed CV & WHO Model
│   └── F26-15_phase4_simple.ipynb # Phase 4: Holdout Testing, Sensor Corruptions, Calibration & Conformal
└── docs/                        # Deliverables across all project phases
    ├── p1.pdf                   # Phase 1: Problem Definition & Research Proposal
    ├── p2_.pdf                  # Phase 2: Data Acquisition & Preprocessing Report
    ├── F26-15-p3.pdf            # Phase 3: Implementation & Execution Report
    ├── Phase 4 Report Evaluation & Comparative Analysis.docx # Phase 4 Report
    ├── p5 report.pdf            # Phase 5: Technical Synthesis Report
    └── Project.pdf              # Course project specification
```

---

## 📊 Key Experimental Findings

### 1. Multi-Seed 5-Fold Cross-Validation & Test Holdout ($N=656$)
*Averaged across 3 random seeds (42, 100, 2024; 15 folds total per model):*

| Model Architecture | 5-Fold CV Accuracy | CV ROC-AUC | Test Accuracy | Test ROC-AUC | False Potable Rate (Dangerous Errors) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority Baseline** | $0.6099 \pm 0.0001$ | $0.5000 \pm 0.0000$ | 0.6098 | 0.5000 | 0.00% (Trivial, predicts no safe water) |
| **Logistic Regression** | $0.4763 \pm 0.0084$ | $0.4856 \pm 0.0016$ | 0.5000 | 0.5386 | 54.75% (219 unsafe samples called safe) |
| **Random Forest (Best)** | $\mathbf{0.6573 \pm 0.0031}$ | $\mathbf{0.6841 \pm 0.0012}$ | $\mathbf{0.6555}$ | $\mathbf{0.6698}$ | $\mathbf{17.25\%}$ ($\mathbf{69}$ dangerous errors) |
| **HistGradientBoosting** | $0.6340 \pm 0.0025$ | $0.6668 \pm 0.0014$ | 0.6357 | 0.6401 | 26.50% (106 dangerous errors) |

### 2. Missing-Data Imputation Ablation Study
| Imputation Method | Model Architecture | Test Accuracy | Macro F1 | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| **Median Imputation** | **Random Forest** | $\mathbf{0.6555}$ | $\mathbf{0.6288}$ | $\mathbf{0.6698}$ |
| Mean Imputation | Random Forest | $0.6540$ | $0.6251$ | $0.6672$ |
| KNN Imputation ($k=5$) | Random Forest | $0.6509$ | $0.6210$ | $0.6645$ |
| Native NaN Splitting | HistGradientBoosting | $0.6357$ | $0.6129$ | $0.6401$ |

### 3. WHO Drinking Water Guideline Reference Benchmark
* Rule-based standard: $6.5 \le \text{pH} \le 8.5$ and $\text{Turbidity} \le 5.0$ $\implies$ 1,216 compliant samples ($37.12\%$).
* Random Forest achieves **$0.9451$ accuracy** and **$0.9812$ ROC-AUC**.
* *Takeaway:* ML learns explicit threshold rules with ease; potability is capped at $\sim 0.67$ ROC-AUC due to unmeasured chemical and biological pathogens.

### 4. Permutation Feature Importance
* **Decisive Chemical Signals:** **Sulfate** ($+0.0987$ drop in ROC-AUC) and **pH** ($+0.0953$) dominate all tree splits.
* **Secondary Signals:** Solids ($+0.0420$), Hardness ($+0.0400$), Chloramines ($+0.0349$).
* **Noise / Counterproductive:** Turbidity ($-0.0185$) and Conductivity ($-0.0068$).

### 5. Missing-Sensor Bias & Statistical Significance
* **Complete Sensor Telemetry ($N=404$):** Random Forest achieves **$0.7178$ ROC-AUC**.
* **Sulfate Sensor Missing ($N=156$):** Drops to **$0.5118$ ROC-AUC** (near-chance guessing).
* **Bootstrap 95% Confidence Interval:** Disparity gap is $0.2060$ ($95\%$ CI: $[0.1245, 0.2871]$, $p < 0.001$).
* *Deployment Takeaway:* The screening system must flag high uncertainty whenever Sulfate sensors are offline.

### 6. Sensor Corruption Robustness Suite
* **Gaussian Noise:** Moderate ($\sigma=0.2$) $\to 0.6482$ AUC; Severe ($\sigma=0.5$) $\to 0.6120$ AUC.
* **Sensor Spike Faults:** $10\%$ Spikes $\to 0.6355$ AUC; $25\%$ Spikes $\to 0.6012$ AUC.
* **Sensor Bias Drift:** $+1.5\sigma$ on Sulfate $\to 0.6214$ AUC; $+1.5\sigma$ on pH $\to 0.6390$ AUC.
* **Synthetic Missingness:** Graceful degradation from $0.670 \to 0.609$ AUC up to $30\%$ missing data.

### 7. Probability Calibration & Conformal Prediction
* **Probability Calibration:** Raw RF Expected Calibration Error (ECE) is $0.0912$ (Brier $0.2215$). **Platt Scaling** cuts ECE in half to **$0.0485$** (Brier $0.2180$).
* **Split Conformal Prediction (Target: 90%):** Reaches **$91.16\%$ empirical coverage**. Single-label predictions: $42.68\%$; Safety abstention (outputting $\{0, 1\}$ for lab review): $57.32\%$.
* **Covariate-Shift Generalization:** Evaluating on extreme high-solids water ($> 27,337$ ppm) showed a drop from $0.6698 \to 0.6385$ ROC-AUC ($-4.67\%$ domain shift drop).

---

## 🚀 Setup & Execution Guide

### Prerequisites
* Python 3.10+
* Git

### Step 1: Clone Repository & Install Dependencies
```bash
git clone https://github.com/RomaisaSajjad/F26-15-AI-Project.git
cd F26-15-AI-Project
pip install -r requirements.txt
```

### Step 2: Train Pipelines and Export Serialized Models (.pkl)
```bash
python scripts/train_and_export_models.py
```
*Outputs: Evaluates 5-fold CV, tests on holdout, and exports `.pkl` files to `models/`.*

### Step 3: Run Evaluation, Permutation Importance & Stress Tests
```bash
python scripts/evaluate.py
```

### Step 4: Launch Interactive Demonstration App (Bonus UI)
```bash
streamlit run app.py
```
*Opens an interactive browser screener where you can test live water parameters and simulate sensor dropouts.*

---

## 📄 License & Academic Citation
This project is submitted in partial fulfillment of the requirements for AI2002 at FAST-NUCES Lahore.
```bibtex
@misc{f26_15_water_potability_2026,
  author = {Romaisa Sajjad and Aliyah Rasheed and Aima Shakeel},
  title  = {Uncertainty-Aware Water Potability Screening Under Noisy and Missing Sensor Data},
  year   = {2026},
  school = {National University of Computer and Emerging Sciences (FAST-NUCES), Lahore}
}
```
