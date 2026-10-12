# Uncertainty-Aware Water Potability Screening Under Noisy and Missing Sensor Data

> **A Calibration and Ablation Study for Safety-Critical Deployment**  
> **Course:** Data Warehousing / Machine Learning | **Semester:** Fall 2026  
> **Institution:** Department of Computer Science, FAST-NUCES  
> **Team (Group F26-15):** Romaisa Sajjad (24L-2608), Aliyah Rasheed (24L-2544), Aima Shakeel (24L-2531)  
> **Instructor:** Dr. Hajra Waheed  

---

## 📌 Project Overview

In real-world water quality monitoring, sensors frequently fail or produce noisy data, and missing values are often coarsely imputed[cite: 2]. In safety-critical potability screening, misclassifying contaminated water as potable poses serious public health risks[cite: 2]. 

This project evaluates machine learning classifiers (Logistic Regression, Random Forest, and Histogram Gradient Boosting) against a majority-class baseline under synthetic missingness (MCAR, MAR, MNAR at 10–50%) and physical sensor faults (Gaussian noise, spikes, and bias)[cite: 3, 5]. It tests whether post-hoc probability calibration (Platt Scaling, Isotonic Regression) and split conformal prediction can quantify uncertainty and mitigate overconfident predictions[cite: 4, 6].

---

## 📊 Dataset Overview

* **Primary File (`water_potability.csv`):** 3,276 water samples across 9 physicochemical features (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`) with a binary `Potability` label[cite: 3].
* **Guideline Label Task (Derived):** Reference label set derived from World Health Organization (WHO) pH and turbidity thresholds[cite: 3, 4].
* **Synthetic Corruption Splits:** Controlled injections of missingness mechanisms and sensor noise profiles for robustness testing[cite: 3].

---

## 🚀 Quickstart

1. **Clone & Setup Environment:**
   ```bash
   git clone [https://github.com/YourUsername/water-potability-uncertainty.git](https://github.com/YourUsername/water-potability-uncertainty.git)
   cd water-potability-uncertainty
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
