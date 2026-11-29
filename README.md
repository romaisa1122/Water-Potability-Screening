Water Potability Screening Under Noisy and Missing Sensor Data

Project ID: F26-15 | Track: A (Research & Development)
Course: AI2002 – Artificial Intelligence (BDS-5A), FAST-NUCES Lahore | Instructor: Dr. Hajra Waheed 

Team: Romaisa Sajjad (24L-2608, lead), Aliyah Rasheed (24L-2544), Aima Shakeel (24L-2531)
---

Overview

Machine learning models can screen drinking water as potable or non-potable from sensor readings, but real sensors fail and leave missing values. Calling contaminated water "safe" (a false potable) is far more dangerous than the reverse. This project builds leakage-free pipelines on the Kaggle Water Potability dataset and studies how model quality, especially the false-potable rate, changes when sensor data is missing.

Dataset

Kadiwal, A. Water Potability, Kaggle: https://www.kaggle.com/datasets/adityakadiwal/water-potability

3,276 samples, 9 numeric features, binary target (1 = potable, 0 = not). 1,434 values are missing in ph (15.0%), Sulfate (23.8%) and Trihalomethanes (4.9%). Class balance is 61% non-potable / 39% potable.

Preprocessing (Phase 2): IQR winsorization of outliers (no rows dropped), three missing-indicator columns (ph_missing, Sulfate_missing, Trihalomethanes_missing), missing values kept as NaN until inside the training pipeline. Final file: 3,276 x 13.
