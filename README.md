# Model Comparison & Decision Memo — Telecom Churn Prediction

This project implements a full machine learning evaluation pipeline to compare multiple classification models for predicting customer churn in a telecom dataset. The goal is to identify the best-performing model and provide a business-oriented decision memo based on the results.

---

##  Overview

We compare 6 different model configurations using **5-fold stratified cross-validation**, evaluate their performance using multiple metrics, and analyze their behavior using:

- Precision-Recall curves
- Calibration curves
- Threshold optimization
- Feature importance (Permutation Importance)
- Tree vs Linear disagreement analysis

The final output includes both technical evaluation and a business-driven recommendation.

---

##  Models Compared

The following models were evaluated:

1. Dummy Classifier (baseline)
2. Logistic Regression (default)
3. Logistic Regression (class_weight='balanced')
4. Decision Tree (max_depth=5)
5. Random Forest (default)
6. Random Forest (class_weight='balanced')

---

##  Methodology

### Cross-Validation
- 5-fold **StratifiedKFold**
- Ensures class distribution consistency across folds

### Metrics Used
- Accuracy
- Precision
- Recall
- F1-score
- PR-AUC (Primary metric)

---

##  Key Results

- **Best Model:** Random Forest (default)
- **PR-AUC:** ~0.51 (highest among all models)

### Important Insight
- `class_weight='balanced'` significantly increases **recall**  
- But at the **default 0.5 threshold**, this comes at the cost of lower precision  
- **PR-AUC remains nearly unchanged**, meaning:
  > class_weight shifts the operating point, not the model’s ranking ability

---

##  Visualizations

The project generates the following plots:

- `pr_curves.png` → Precision-Recall curves (Top 3 models)
- `calibration.png` → Calibration curves
- `threshold_sweep.png` → Threshold optimization analysis
- `permutation_importance.png` → Feature importance comparison

---

##  Threshold Optimization (Challenge Tier 1)

Instead of using the default threshold (0.5), we optimize it based on business constraints.

### Business Constraint:
- Maximum: **150 customers per month**
- From: **10,000 total customers**

### Selected Threshold:
- Threshold ≈ **0.70**
- Alerts: ~100 per 10,000 customers
- Recall: Low but within operational capacity

### Insight:
Lower thresholds increase recall but exceed contact capacity, while higher thresholds reduce recall significantly.

---

##  Feature Importance (Challenge Tier 2)

Permutation importance reveals that:

- Tree-based models capture **feature interactions**
- Linear models rely on **additive relationships**

Differences in feature ranking indicate that models use different decision logic.

---

##  Tree vs Linear Analysis

We identified a sample where:

- Random Forest predicted: **0.60**
- Logistic Regression predicted: **0.17**
- Difference: **0.43**

### Interpretation:
Tree-based models capture:
- Feature interactions
- Threshold effects
- Non-linear relationships

Linear models cannot represent these patterns effectively.

---

##  Model Selection Framework (Challenge Tier 3)

A configurable system (`ModelSelector`) was implemented:

- Uses JSON configuration files
- Supports adding new models without modifying code
- Automatically runs:
  - Cross-validation
  - Plots
  - Model saving

---

##  Project Structure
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

## How to Run

```bash
pip install -r requirements.txt
python model_comparison.py
## Outputs

Running the script generates all required outputs in the results/ directory.
## Decision Summary
Random Forest (default) is recommended
Provides best PR-AUC and stable performance
Balances precision and recall without aggressive tradeoffs
Suitable for production with threshold tuning
## Limitations
Random Forest is less interpretable than linear models
Sensitive to data drift → requires monitoring and retraining
## Future Improvements
Hyperparameter tuning
Real-time deployment pipeline
Monitoring system for concept drift
Fairness and bias analysis
