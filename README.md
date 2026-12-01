# Uncertainty-Aware Water Potability Screening Under Noisy and Missing Sensor Data
### A Calibration, Robustness, and Ablation Study for Safety-Critical Deployment

Course-AI2002 Artificial Intelligence
Track-TrackA
ProjectID-F26-15



---

## Project Overview
Automated water potability screening plays an essential role in municipal water delivery, residential filtration, and environmental monitoring. However, physical water quality sensors routinely suffer from telemetry failures, hardware fouling, and ambient noise. In safety-critical public health monitoring, prediction errors exhibit a fundamental **asymmetry of costs**:
* **Dangerous Mistake (False Potable):** Predicting contaminated water as safe delivers pathogens or toxins to consumers, risking illness or death.
* **Wasteful Mistake (False Non-Potable):** Predicting safe water as contaminated triggers redundant secondary filtration, incurring economic waste but safeguarding lives.

This project (**Project ID: F26-15**, Track A: Research & Development) evaluates predictive machine learning pipelines on the Kaggle Water Potability benchmark ($N=3,276$) under realistic sensor noise and missing telemetry. We investigate Interquartile Range (IQR) Winsorization, missingness indicator feature expansion, and zero-leakage Scikit-Learn pipelines across four distinct modeling paradigms: Majority-Class Baseline, $L_2$-regularized Logistic Regression, Random Forest (150 estimators), and Histogram-based Gradient Boosting with native missing-value routing.

---

## Group Members (F26-15)
* **Romaisa Sajjad** (24L-2608) — *Group Lead*
* **Aliyah Rasheed** (24L-2544)
* **Aima Shakeel** (24L-2531)

**Instructor:** Dr. Hajra Waheed  
**Course TA:** Saad bin Ather  
**Department:** Department of Computer Science, National University of Computer and Emerging Sciences (FAST-NUCES), Lahore  

---

## Repository Structure
```text
├── F26-15_Final_Report.tex      # Full academic LaTeX source (IEEE format)
├── references.bib               # BibTeX citations database
├── README.md                    # Setup, reproduction instructions & project summary
├── requirements.txt             # Python dependencies (scikit-learn 1.6.1 pinned)
├── .gitignore                   # Git ignore file for Python & LaTeX
├── data/
│   ├── water_potability.csv           # Raw Kaggle dataset (3,276 x 10)
│   └── water_potability_cleaned.csv   # Cleaned dataset used by Phase 3 and 4
├── models/
│   ├── random_forest_pipeline.pkl         # Serialized Random Forest model pipeline
│   ├── hist_gradient_boosting.pkl         # Serialized HistGradientBoosting model
│   └── logistic_regression_pipeline.pkl   # Serialized Logistic Regression pipeline
├── notebooks/                   # Step-by-step Jupyter notebooks for all phases
│   ├── PHASE_2.ipynb            # Phase 2: Data Cleaning, Preprocessing, WHO label & Covariate-Shift
│   ├── PHASE_3.ipynb            # Phase 3: Pipelines, Imputation Ablation, Multi-seed CV & WHO Model
│   └── PHASE_4.ipynb            # Phase 4: Holdout Testing, Sensor Corruptions, Calibration & Conformal
└── reports/                     # Deliverables across all project phases
    ├── F26-15-p1.pdf            # Phase 1: Problem Definition & Research Proposal
    ├── F26-15-p2.pdf            # Phase 2: Data Acquisition & Preprocessing Report
    ├── F26-15-p3.pdf            # Phase 3: Implementation & Execution Report
    ├── F26-15-p4.pdf            # Phase 4: Evaluation & Comparative Analysis Report
    ├── p5 report.pdf            # Phase 5: Technical Synthesis Report
    └── F26_15_p6.pdf            # Phase 6: Final compiled IEEE-format report
```

---

## Key Experimental Findings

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

## Setup & Execution Guide

### Prerequisites
* Python 3.10+
* Git

### Step 1: Clone Repository & Install Dependencies
```bash
git clone https://github.com/romaisa1122/Water-Potability-Screening.git
cd Water-Potability-Screening
pip install -r requirements.txt
```

### Step 2: Run the Notebooks
The notebooks read their CSV files by file name, so run them from inside the `data/` folder
(or copy the notebook next to the CSV). Run in this order:
1. `notebooks/PHASE_2.ipynb` - cleaning, WHO label, covariate-shift split (reads `water_potability.csv`)
2. `notebooks/PHASE_3.ipynb` - pipelines, imputation ablation, multi-seed CV (reads `water_potability_cleaned.csv`)
3. `notebooks/PHASE_4.ipynb` - holdout test, corruptions, calibration, conformal (reads `water_potability_cleaned.csv`)

### Running on Google Colab
Add this as the first cell of each notebook, then restart the runtime and run all cells:
```python
!git clone https://github.com/romaisa1122/Water-Potability-Screening.git
%cd Water-Potability-Screening/data
!pip install -q scikit-learn==1.6.1
```


---

##  License & Academic Citation
This project is submitted in partial fulfillment of the requirements for AI2002 at FAST-NUCES Lahore.
```bibtex
@misc{f26_15_water_potability_2026,
  author = {Romaisa Sajjad and Aliyah Rasheed and Aima Shakeel},
  title  = {Uncertainty-Aware Water Potability Screening Under Noisy and Missing Sensor Data},
  year   = {2026},
  school = {National University of Computer and Emerging Sciences (FAST-NUCES), Lahore}
}
```
