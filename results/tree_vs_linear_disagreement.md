# Tree vs. Linear Disagreement Analysis

## Sample Details

- **Test-set index:** 4060
- **True label:** 0
- **RF predicted P(churn=1):** 0.5998
- **LR predicted P(churn=1):** 0.1700
- **Probability difference:** 0.4299

## Feature Values

- **tenure:** 36.0
- **monthly_charges:** 20.0
- **total_charges:** 1077.33
- **num_support_calls:** 2.0
- **senior_citizen:** 0.0
- **has_partner:** 0.0
- **has_dependents:** 0.0
- **contract_months:** 1.0

## Structural Explanation

The Random Forest and Logistic Regression models disagree on this sample because the tree-based model can capture non-linear thresholds and feature interactions that the linear model cannot. A combination of features such as tenure, monthly charges, and support-call count can create a stronger churn signal only when they appear together, which Random Forest can represent through splits. Logistic Regression instead applies a single linear weighting scheme, so it cannot express the same interaction pattern as effectively.
