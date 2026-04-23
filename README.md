# Model Comparison & Decision Memo — Telecom Churn Prediction

This project implements an end-to-end machine learning evaluation pipeline for predicting customer churn in a telecom dataset. The objective is to compare multiple classification models, evaluate their performance, and provide a business-driven recommendation.

---

## 📌 Overview

We compare six model configurations using **5-fold stratified cross-validation** and analyze their performance using:

- Precision–Recall curves
- Calibration curves
- Threshold optimization (business constraints)
- Permutation feature importance
- Tree vs. linear model analysis

The final output combines technical evaluation with practical business insights.

---

## 🧠 Models Compared

- Dummy Classifier (baseline)
- Logistic Regression (default)
- Logistic Regression (`class_weight='balanced'`)
- Decision Tree (`max_depth=5`)
- Random Forest (default)
- Random Forest (`class_weight='balanced'`)

---

## ⚙️ Methodology

### Cross-Validation
- 5-fold StratifiedKFold to preserve class distribution

### Metrics
- Accuracy
- Precision
- Recall
- F1-score
- **PR-AUC (primary metric)**

PR-AUC is used because the dataset is imbalanced and we care about correctly identifying churners.

---

## 📊 Key Results

- **Best Model:** Random Forest (default)
- **PR-AUC:** ~0.51

### Key Insight

Using `class_weight='balanced'`:

- Increases **recall**
- Decreases **precision at the default 0.5 threshold**
- Does **not significantly change PR-AUC**

➡️ This means it changes the operating point, not the ranking quality.

---

## 📈 Visualizations

Generated outputs:

- `pr_curves.png` — Precision–Recall curves
- `calibration.png` — Calibration curves
- `threshold_sweep.png` — Threshold analysis
- `permutation_importance.png` — Feature importance

---

## 🎯 Threshold Optimization

Instead of using threshold = 0.5, we optimize based on business constraints.

### Constraint
- Max outreach: **150 customers / 10,000**

### Selected Threshold
- **Threshold ≈ 0.70**
- ~100 alerts per 10,000
- High precision, low recall

### Insight

- Lower threshold → higher recall but too many alerts  
- Higher threshold → fewer alerts but misses churners  

➡️ Chosen threshold balances business capacity and model performance.

---

## 🔍 Feature Importance

Permutation importance shows:

- Tree models capture **interactions**
- Linear models capture **additive effects**

➡️ Different models rely on different decision logic.

---

## 🌳 Tree vs Linear Insight

Example disagreement:

- RF: 0.60  
- LR: 0.17  
- Difference: 0.43  

### Interpretation

Tree-based models capture:
- Non-linear relationships  
- Feature interactions  
- Threshold effects  

Linear models cannot represent these patterns.

---

## 🏗️ Model Selection Framework

A configurable system (`ModelSelector`) was built:

- Uses JSON configs
- Easy to add new models
- Automates training, evaluation, and saving

---

## 📂 Project Structure
├── model_comparison.py
├── data/
│ └── telecom_churn.csv
├── results/
│ ├── comparison_table.csv
│ ├── pr_curves.png
│ ├── calibration.png
│ ├── threshold_sweep.png
│ ├── permutation_importance.png
│ ├── best_model.joblib
│ ├── experiment_log.csv
│ ├── tree_vs_linear_disagreement.md
│ ├── threshold_recommendation.md
│ └── permutation_importance_summary.md


---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python model_comparison.py
📦 Outputs

All results are saved in the results/ directory.

🧾 Decision Summary
Random Forest (default) is recommended
Best PR-AUC and stable performance
Good balance between precision and recall
Suitable for production with threshold tuning
⚠️ Limitations
Less interpretable than linear models
Sensitive to data drift → requires monitoring
🚀 Future Work
Hyperparameter tuning
Deployment as API
Drift monitoring system
Fairness analysis
