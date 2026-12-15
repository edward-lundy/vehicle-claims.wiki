# Results

## Overview

The main objective of our project was to determine whether vehicle insurance policies could be ranked by their likelihood of resulting in a paid claim using information available when the policy begins.

We evaluated Logistic Regression and Random Forest using a shared chronological testing dataset containing 317,518 policies.

Approximately 8.3% of these policies resulted in paid claims.

Our evaluation focused on predictive performance, feature importance, model interpretability, and the practical usefulness of identifying higher-risk policies.

## 1. Evaluation Metrics

Because our dataset is highly imbalanced, classification accuracy was not selected as our primary evaluation metric.

A model predicting no claim for every testing observation would achieve approximately 91.7% accuracy without identifying any actual claims.

Instead, we evaluated the models using ROC-AUC, PR-AUC, and top-10% claim capture.

### ROC-AUC

ROC-AUC measures the ability of a model to distinguish between positive and negative observations across classification thresholds.

It represents the probability that a randomly selected claim policy receives a higher risk score than a randomly selected non-claim policy, with half credit for tied scores.

| ROC-AUC | Interpretation |
|---|---|
| 0.500 | Random ranking |
| 1.000 | Perfect ranking |

Higher ROC-AUC indicates better discrimination between claim and non-claim policies.

### PR-AUC

The area under the precision-recall curve summarizes the trade-off between precision and recall.

Precision measures how many predicted positive observations actually belong to the positive class.

Recall measures how many actual positive observations are successfully identified.

Precision-recall performance is particularly useful for our dataset because paid claims are relatively rare.

The expected precision level of random ranking is approximately 0.083, corresponding to the testing claim prevalence.

### Top-10% Claim Capture

This metric measures the percentage of all actual paid claims contained within the 10% of policies receiving the highest predicted risk scores.

The calculation is:

Top-10% Capture = Claims in Highest-Risk 10% / Total Actual Claims

Randomly selecting 10% of policies would be expected to capture approximately 10% of actual claims.

A higher capture rate demonstrates that the model can identify useful concentrations of claim risk.

## 2. Final Model Comparison

The following table presents the final results from our shared model evaluation.

| Evaluation Metric | Logistic Regression | Random Forest (Original Features) | Random Forest (Shared Features) | Random Baseline |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.778 | 0.773 | 0.781 | 0.500 |
| PR-AUC | 0.209 | 0.201 | 0.211 | 0.083 |
| Top-10% Claim Capture | 28.7% | 26.6% | 28.2% | 10.0% |

All three trained models performed considerably better than random selection.

Random Forest using the shared feature set achieved the highest ROC-AUC and PR-AUC.

However, Logistic Regression achieved the highest top-10% claim capture rate.

The differences between the final Logistic Regression and Random Forest models were relatively small.

## 3. ROC-AUC Comparison

The original Random Forest achieved a ROC-AUC of approximately 0.773 in the shared evaluation.

After using the same feature set as Logistic Regression, Random Forest achieved a ROC-AUC of 0.781.

The improvement was:

0.781 - 0.773 = 0.008

The final difference between Random Forest and Logistic Regression was:

0.781 - 0.778 = 0.003

These results suggest that improving the available predictors provided a larger performance improvement than switching between the two algorithms using the same features.

Although Random Forest achieved the highest ROC-AUC, its advantage over Logistic Regression was small.

No formal statistical equivalence or significance test was conducted to determine whether this difference was statistically meaningful.

## 4. Precision-Recall Performance

| Model | Reported PR-AUC |
|---|---:|
| Random Forest (Shared Features) | 0.211 |
| Logistic Regression | 0.209 |
| Random Forest (Original Features) | 0.201 |
| Random Baseline | 0.083 |

All trained models exceeded the random baseline.

Random Forest using the shared features achieved the highest reported precision-recall performance, although Logistic Regression performed very similarly.

These findings support the conclusion that both models contain useful information for identifying the minority claim class.

## 5. Cumulative Gains Analysis

To evaluate the practical usefulness of our models, we ranked the testing policies from highest to lowest predicted claim risk.

We then calculated the cumulative percentage of actual claims captured as progressively larger percentages of policies were reviewed.

| Percentage of Policies Reviewed | Logistic Regression | Random Forest (Shared Features) | Random Selection |
|---:|---:|---:|---:|
| 0% | 0% | 0% | 0% |
| 10% | 28.7% | 28.2% | 10% |
| 20% | 49.5% | 49.5% | 20% |
| 30% | 66.8% | 67.0% | 30% |
| 40% | 79.4% | 80.2% | 40% |
| 50% | 88.4% | 89.1% | 50% |
| 60% | 93.7% | 94.4% | 60% |
| 70% | 97.0% | 97.3% | 70% |
| 80% | 98.7% | 98.6% | 80% |
| 90% | 99.5% | 99.5% | 90% |
| 100% | 100% | 100% | 100% |

The cumulative gains curves for Logistic Regression and Random Forest were very similar.

Both models captured approximately half of all actual claims by reviewing only the highest-risk 20% of policies.

Additionally, both models captured approximately 80% of actual claims by reviewing approximately 40% of policies.

This demonstrates that both models provide useful risk rankings.

## 6. Lift Analysis

Lift measures how much better a model performs compared with random selection at a particular review percentage.

The calculation is:

Lift = Model Claim Capture / Expected Random Claim Capture

### Logistic Regression

28.7 / 10 = 2.87

### Random Forest (Original Features)

26.6 / 10 = 2.66

### Random Forest (Shared Features)

28.2 / 10 = 2.82

| Model | Lift at Top 10% |
|---|---:|
| Logistic Regression | 2.87 |
| Random Forest (Original Features) | 2.66 |
| Random Forest (Shared Features) | 2.82 |
| Random Selection | 1.00 |

Both final models captured almost three times as many claims as expected from random selection when reviewing the same percentage of policies.

This finding demonstrates the potential practical value of predictive modeling for prioritizing higher-risk insurance policies.

## 7. Logistic Regression Findings

Logistic Regression identified several predictors associated with increased or decreased claim odds.

| Predictor | Odds Ratio |
|---|---:|
| Taxi usage | 1.98 |
| Fare-paying passenger usage | 1.67 |
| Previous policy claim | 1.53 |
| Policy length (+1 standard deviation) | 1.40 |
| Vehicle age (+1 standard deviation) | 0.81 |
| Bus | 0.57 |
| Motorcycle | 0.15 |

Taxi usage was associated with approximately 98% higher claim odds compared with private usage.

Having a paid claim during the previous policy was associated with approximately 53% higher claim odds.

Longer policy duration was also associated with higher claim odds.

These results were obtained while accounting for other predictors included in the model.

The results describe associations rather than causal relationships.

## 8. Random Forest Feature Importance

Permutation importance was calculated using the original Random Forest model to determine which predictors contributed most to its ranking performance.

| Feature | Mean ROC-AUC Decrease |
|---|---:|
| Premium | 0.0842 |
| Insured value | 0.0348 |
| Vehicle type | 0.0243 |
| Vehicle manufacturer | 0.0119 |
| Vehicle age | 0.0116 |
| Vehicle usage | 0.0090 |
| Policy length | 0.0076 |
| Insurance type | 0.0045 |
| Policyholder sex category | 0.0041 |
| Policy start month | 0.0023 |

Premium was the most important predictor, followed by insured value and vehicle type.

This suggests that insurance pricing and vehicle characteristics contain useful information about paid claim risk.

One possible explanation is that premium already incorporates some of the insurer's existing assessment of risk.

However, the exact pricing methodology used by the insurance company was unavailable.

[View Feature Importance Graph](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_feature_importance.png)

## 9. Premium-Removal Experiment

To investigate whether Random Forest could predict claims without relying on insurance premium, we removed premium and retrained the original model.

| Metric | With Premium | Without Premium | Decrease |
|---|---:|---:|---:|
| ROC-AUC | 0.772491 | 0.763387 | 0.009104 |
| Average Precision | 0.198876 | 0.190655 | 0.008221 |

Although premium was the most important predictor, removing it produced a relatively small decrease in predictive performance after retraining.

This suggests that the remaining predictors contain substantial information about insurance claim risk.

The model may compensate for the missing premium information by learning alternative patterns involving insured value, vehicle type, vehicle usage, and other predictors.

This experiment was conducted using the original individual Random Forest pipeline rather than the final shared evaluation dataset.

[View Premium-Removal Comparison](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_premium_comparison.png)

## 10. Impact of Feature Engineering

One of the most important findings was the improvement in Random Forest performance when using the shared feature set.

| Metric | Original Features | Shared Features |
|---|---:|---:|
| ROC-AUC | 0.773 | 0.781 |
| PR-AUC | 0.201 | 0.211 |
| Top-10% Claim Capture | 26.6% | 28.2% |

The shared feature set included previous-policy claim history.

The improvement suggests that historical claim information and other feature engineering differences can provide useful predictive information.

However, since multiple aspects of the feature set changed, we cannot attribute the entire improvement exclusively to previous claim history.

These findings emphasize the importance of feature engineering rather than relying only on increasingly complex machine learning algorithms.

## 11. Did Random Forest Outperform Logistic Regression?

Random Forest using the shared features achieved slightly higher ROC-AUC and PR-AUC.

However, Logistic Regression achieved slightly higher top-10% claim capture.

| Comparison | Better Observed Result |
|---|---|
| ROC-AUC | Random Forest |
| PR-AUC | Random Forest |
| Top-10% Claim Capture | Logistic Regression |
| Direct interpretability | Logistic Regression |

Neither model demonstrated a substantial overall predictive advantage in our experiments.

Random Forest offers greater flexibility for learning nonlinear relationships and feature interactions.

However, Logistic Regression provides more straightforward interpretation through coefficients and odds ratios.

Given their similar observed performance, we preferred Logistic Regression for this particular application because of its interpretability.

This does not mean that Random Forest is generally inferior. Its usefulness depends on the dataset, available predictors, evaluation objective, and underlying relationships.

## 12. Individual Experiment Versus Shared Evaluation

Our original Random Forest development and final group comparison used slightly different preprocessing procedures.

| Characteristic | Individual RF Experiment | Final Shared Evaluation |
|---|---:|---:|
| Training Policies | 200,423 | 200,304 |
| Testing Policies | 317,637 | 317,518 |
| RF Original-Feature ROC-AUC | 0.772491 | 0.773 |
| RF Original-Feature Top-10% Capture | 26.20% | 26.6% |

The individual experiment was used for hyperparameter tuning, feature importance, decision tree visualization, and premium-removal analysis.

The final shared evaluation was used for the direct comparison between Logistic Regression and Random Forest.

Keeping these results separate ensures that differences in preprocessing and evaluation observations are properly documented.

## 13. Summary of Results

Our main findings were:

1. Both Logistic Regression and Random Forest performed substantially better than random selection.
2. Random Forest with shared features achieved the highest ROC-AUC of 0.781.
3. Logistic Regression achieved the highest top-10% claim capture rate of 28.7%.
4. Both final models captured approximately 28% of actual claims within the highest-risk 10% of policies.
5. Premium was the most important predictor in the original Random Forest model.
6. Removing premium reduced ROC-AUC only moderately after retraining.
7. Using the shared feature set improved Random Forest performance.
8. The observed predictive advantage of Random Forest over Logistic Regression was small.
9. Logistic Regression was preferred because it combined competitive predictive performance with greater interpretability.

Overall, our results demonstrate that historical vehicle insurance information can be used to meaningfully rank policies by paid claim risk.

---

[Previous: Random Forest](Random-Forest) | [Home](Home) | [Next: Discussion](Discussion)