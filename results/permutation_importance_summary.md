# Permutation Importance Summary

Permutation importance shows that feature rankings differ across model families.
Tree-based models can rely more on interactions and threshold behavior, while linear models emphasize additive linear effects.
When features rank differently across models, it suggests the models are using different decision logic rather than simply agreeing on the same signal.

Top rows from the computed table:

| feature           |   importance_mean |   importance_std | model       |
|:------------------|------------------:|-----------------:|:------------|
| num_support_calls |        0.188038   |      0.015122    | LR_default  |
| num_support_calls |        0.191966   |      0.017385    | RF_balanced |
| num_support_calls |        0.205286   |      0.0159629   | RF_default  |
| contract_months   |        0.0723606  |      0.00872563  | LR_default  |
| contract_months   |        0.114279   |      0.0168511   | RF_balanced |
| contract_months   |        0.097712   |      0.0180713   | RF_default  |
| tenure            |        0.0260196  |      0.00997952  | LR_default  |
| tenure            |        0.0416595  |      0.0190089   | RF_balanced |
| tenure            |        0.0623823  |      0.0171698   | RF_default  |
| monthly_charges   |       -0.00038992 |      0.000169103 | LR_default  |
| monthly_charges   |        0.0306032  |      0.0179851   | RF_balanced |
| monthly_charges   |        0.0597488  |      0.0158316   | RF_default  |
| has_partner       |       -0.0046259  |      0.00233885  | LR_default  |
| has_partner       |        0.00127134 |      0.0106907   | RF_balanced |
| has_partner       |        0.00282346 |      0.0083442   | RF_default  |
