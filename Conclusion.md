# Conclusion

## Project Summary

The objective of this project was to determine whether vehicle insurance policies could be ranked by their likelihood of resulting in a paid claim using information available when the policy begins.

We analyzed 802,036 historical insurance policy records from the Ethiopian Insurance Corporation and developed two binary classification models: Logistic Regression and Random Forest.

Throughout the project, we performed exploratory data analysis, data cleaning, feature engineering, chronological data splitting, model training, hyperparameter tuning, and performance evaluation.

Our final shared model evaluation consisted of 317,518 testing policies.

## Main Findings

### 1. Insurance Claim Risk Is Predictable

Both Logistic Regression and Random Forest demonstrated substantially better predictive performance than random selection.

| Evaluation Metric | Logistic Regression | Random Forest | Random Baseline |
|---|---:|---:|---:|
| ROC-AUC | 0.778 | 0.781 | 0.500 |
| PR-AUC | 0.209 | 0.211 | 0.083 |
| Top-10% Claim Capture | 28.7% | 28.2% | 10.0% |

Both final models successfully captured approximately 28% of all actual claims within the highest-risk 10% of policies.

This represents almost three times the expected claim capture rate of random selection.

These results demonstrate that historical vehicle and insurance policy characteristics contain useful information for predicting claim risk.

### 2. Premium Was the Most Important Random Forest Predictor

Our permutation importance analysis identified the following three predictors as the most important in the original Random Forest model:

1. Insurance premium.
2. Insured value.
3. Vehicle type.

Randomly shuffling premium decreased ROC-AUC by approximately 0.0842.

However, removing premium and retraining the model reduced ROC-AUC from approximately 0.7725 to 0.7634.

This suggests that premium contains valuable predictive information, but the remaining vehicle and policy characteristics also provide substantial information about claim risk.

### 3. Previous Claim History Provides Useful Information

Logistic Regression showed that having a paid claim during the previous policy was associated with approximately 53% higher claim odds, holding the other modeled predictors constant.

Random Forest also improved from a ROC-AUC of 0.773 to 0.781 when using the shared feature set, which included previous-policy claim history.

Although the improvement cannot be attributed exclusively to claim history, these findings highlight the importance of developing informative predictors.

### 4. Greater Model Complexity Did Not Provide a Substantial Advantage

Random Forest was selected because of its ability to capture nonlinear relationships and interactions between predictors.

However, when both models were evaluated using the same features, their ROC-AUC scores differed by only 0.003.

This small observed difference suggests that the additional flexibility of Random Forest did not provide a substantial predictive advantage for our particular dataset.

Our results also suggest that feature engineering may be more valuable than increasing algorithm complexity.

## Preferred Model

Based on our experimental results, Logistic Regression is our preferred model for this particular prediction problem.

Although Random Forest achieved slightly higher ROC-AUC and PR-AUC, Logistic Regression achieved slightly higher top-10% claim capture and provided more directly interpretable results.

Its coefficients and odds ratios allow us to explain how individual predictors are associated with claim risk.

Interpretability is particularly valuable in insurance applications because decision-makers may need to understand the factors influencing risk assessments.

Our preference is based on the observed performance and interpretability of the models. We did not conduct a formal statistical equivalence test.

## Answer to Our Research Question

Our original research question was:

Using only information available when a vehicle insurance policy begins, can we rank policies by paid claim risk, and which characteristics are most useful for predicting that risk?

Based on our results, the answer is yes, within the limitations of our dataset and evaluation procedure.

Both models demonstrated useful risk-ranking performance using vehicle characteristics, policy information, and available historical information.

Insurance premium, insured value, vehicle type, vehicle usage, and previous claim history were among the important predictors identified throughout our analysis.

However, these predictive relationships should not be interpreted as causal relationships.

## Future Work

Future research could improve our analysis by:

- Testing additional Random Forest hyperparameter configurations.
- Using multiple chronological validation periods.
- Investigating nonlinear relationships and feature interactions.
- Evaluating the individual contribution of previous claim history.
- Improving probability calibration.
- Testing the models on newer and fully observed insurance records.
- Conducting fairness and external validation analyses.
- Predicting claim severity in addition to claim occurrence.

Combining claim occurrence and claim severity predictions could provide a more complete assessment of expected insurance losses.

## Final Takeaway

This project demonstrated that successful data science involves more than selecting a complex machine learning algorithm.

Careful data preprocessing, appropriate evaluation metrics, meaningful feature engineering, and model interpretability all contributed to our final results.

Both Logistic Regression and Random Forest successfully identified higher-risk insurance policies, but their similar predictive performance demonstrated that a simpler and more interpretable model can be a competitive alternative to a more complex algorithm.

Overall, our findings emphasize the importance of choosing models and features based on the specific objectives, characteristics, and limitations of the prediction problem.

---

[Previous: Discussion](Discussion) | [Home](Home) | [Next: References](References)