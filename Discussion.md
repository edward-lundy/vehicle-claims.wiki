# Discussion

## Overview

The objective of our project was to investigate whether historical vehicle insurance information could be used to predict paid claim risk and determine which characteristics contributed most to predictive performance.

Our results demonstrate that both Logistic Regression and Random Forest can meaningfully distinguish between policies with and without paid claims.

Several important findings emerged regarding model complexity, feature engineering, insurance pricing, and the challenges of working with historical insurance data.

## 1. Model Complexity Versus Predictive Performance

We initially selected Random Forest because of its ability to capture nonlinear relationships and interactions between predictors.

We wanted to investigate whether this additional flexibility would provide a meaningful improvement over Logistic Regression.

When both models were evaluated using the same features and testing observations, their performance was very similar.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| ROC-AUC | 0.778 | 0.781 |
| PR-AUC | 0.209 | 0.211 |
| Top-10% Claim Capture | 28.7% | 28.2% |

Random Forest achieved a slightly higher ROC-AUC and PR-AUC, while Logistic Regression captured slightly more claims within the highest-risk 10% of policies.

These results suggest that increasing model complexity did not provide a substantial predictive improvement for our dataset.

Because Logistic Regression provides more directly interpretable coefficients and odds ratios, we preferred it for this particular application.

However, we did not conduct a formal statistical equivalence test, so our conclusion is based on the small observed differences in predictive performance.

## 2. Importance of Feature Engineering

One of the most important findings was that Random Forest improved when it was given the same feature set as Logistic Regression.

| Random Forest Configuration | ROC-AUC |
|---|---:|
| Original features | 0.773 |
| Shared features | 0.781 |

The improvement associated with changing the feature set was 0.008, compared with a difference of only 0.003 between the two algorithms using the same features.

This suggests that selecting informative predictors can be more beneficial than simply increasing model complexity.

The shared feature set included previous-policy claim history, which was not included in our original Random Forest experiment.

Logistic Regression also showed that a previous paid claim was associated with approximately 53% higher claim odds, holding other predictors constant.

However, because the shared feature set contained multiple differences, we cannot conclude that previous claim history alone caused the entire improvement.

## 3. Importance of Insurance Premium

Premium was the most important predictor in our original Random Forest model.

Randomly shuffling premium decreased ROC-AUC by approximately 0.0842, which was substantially larger than the decrease associated with any other individual predictor.

One possible explanation is that the insurer already considers several risk-related characteristics when determining insurance premiums.

As a result, premium may summarize information about vehicle characteristics, insurance coverage, usage, and the insurer's existing assessment of risk.

However, we do not have access to the insurer's exact pricing methodology.

Therefore, we cannot determine precisely which information is incorporated into premium.

## 4. Predicting Claims Without Premium

An important question was whether our model could still predict claims without relying on the insurance company's existing pricing information.

To investigate this question, we removed premium and retrained the original Random Forest.

| Experiment | ROC-AUC |
|---|---:|
| With premium | 0.772491 |
| Without premium | 0.763387 |

The decrease in ROC-AUC was approximately 0.0091.

Although premium was the most important predictor, removing it did not eliminate the model's predictive ability.

This suggests that other predictors contain substantial information about claim risk.

The relatively small decrease after retraining may also indicate that some predictors contain overlapping information.

This finding is particularly relevant if an insurer wants to estimate claim risk before determining the final premium.

## 5. Nonlinear Relationships and Interactions

Random Forest was selected partly because it can learn complex relationships that are not explicitly represented in an ordinary Logistic Regression model.

Our example decision tree demonstrated conditional relationships involving vehicle type and vehicle age.

For example, the tree evaluated motorcycle age after separating motorcycles from other vehicle types.

This illustrates how decision trees can apply different decision rules to different groups of observations.

However, these learned decision rules do not independently prove the existence of nonlinear relationships in the underlying population.

Furthermore, the similar performance of Random Forest and Logistic Regression suggests that the additional flexibility of Random Forest did not provide a substantial predictive advantage in our experiments.

A more detailed investigation using partial dependence plots, interaction terms, or other model interpretation techniques would help us better understand these relationships.

## 6. Practical Implications

Both final models demonstrated useful performance when ranking insurance policies by predicted claim risk.

Logistic Regression captured 28.7% of actual claims within the highest-risk 10% of policies.

Random Forest using the shared features captured 28.2% of actual claims within the highest-risk 10% of policies.

Random selection would be expected to capture approximately 10% of claims at the same review budget.

These findings suggest that predictive modeling could help insurance companies prioritize policies for additional review and risk assessment.

Potential applications include:

- Identifying higher-risk insurance policies.
- Prioritizing policies for underwriting review.
- Supporting insurance risk assessment.
- Investigating existing premium pricing strategies.
- Allocating limited review resources more efficiently.

However, predictive performance alone is not sufficient to justify implementing these models in a real insurance system.

Additional validation, probability calibration, fairness analysis, and economic evaluation would be necessary before deployment.

## 7. Project Limitations

### Class Imbalance

Only approximately 7.5% of the original policies resulted in paid claims.

Although we used evaluation metrics appropriate for imbalanced data, identifying rare claim outcomes remains challenging.

Both models performed better than random selection, but neither model perfectly distinguished claim policies from non-claim policies.

### Incomplete Claim Outcomes

The unusually low claim rate in 2018 suggested that some recent policies had incomplete outcomes.

We excluded 2018 policies and applied policy end-date restrictions to reduce this problem.

However, exact claim settlement dates were unavailable.

A policy may have ended before the evaluation cutoff while its claim payment was recorded afterward.

Therefore, we cannot completely rule out temporal leakage or incomplete outcome information.

### Selection Bias From Date Filtering

Requiring policies to end within their respective training, validation, and testing periods reduced the number of usable observations.

These restrictions may favor shorter-duration policies, especially in the validation dataset.

Consequently, the validation dataset may not fully represent the final testing population.

### Repeated Vehicles

Many vehicles appeared in multiple policy periods.

Although chronological splitting reduced the risk of training on future information, it did not completely eliminate repeated vehicles across the training and testing datasets.

Our evaluation therefore represents a mixture of previously observed and newly observed vehicles.

Future work could evaluate these two groups separately.

### Missing Previous Claim History

Previous-policy claim information is unavailable for vehicles appearing in the dataset for the first time.

As a result, the usefulness of historical claim information depends on whether the vehicle has an observed insurance history.

This may limit performance when predicting claims for newly insured vehicles.

### Data Quality

Several variables contained inconsistent, missing, or undocumented information.

Examples included vehicle seat numbers, carrying capacity, manufacturer labels, and EFFECTIVE_YR.

Excluding unreliable variables reduced potential problems but may also have removed information that could have been useful if more accurate records were available.

### Missing Claim Payment Values

Missing CLAIM_PAID values were treated as zero.

This assumes that missing claim payment information represents policies without recorded paid claims.

If some missing values instead represent incomplete or unavailable claim information, this assumption could introduce errors into the target variable.

### Limited Hyperparameter Tuning

Our Random Forest experiment tested only four hyperparameter configurations.

Although this allowed us to compare different model settings, a more extensive search could potentially identify configurations with better predictive performance.

### Validation Dataset Size

The Random Forest validation dataset contained 7,435 policies and consisted primarily of shorter-duration policies.

This may partially explain why validation ROC-AUC was higher than final testing ROC-AUC.

Multiple chronological validation periods would provide a more comprehensive assessment of model stability.

### Probability Calibration

Random Forest used balanced class weights to increase the influence of the minority claim class.

Although this can help the model learn useful patterns, the resulting risk scores may not directly represent accurate real-world claim probabilities.

Our project focused primarily on ranking performance rather than probability calibration.

### Generalizability

The dataset represents historical insurance records from one insurance company in Ethiopia between 2011 and 2018.

Insurance markets, vehicle characteristics, driving conditions, and pricing practices may differ across countries and time periods.

Therefore, our results should not automatically be generalized to other insurance companies or modern insurance markets.

### Causation

Our models identify predictive relationships and statistical associations.

They do not establish that individual variables directly cause insurance claims.

For example, premium being the most important predictor does not mean that increasing the premium causes a vehicle to experience more claims.

## 8. Ethical Considerations

Predictive insurance models can affect pricing, coverage, and customer treatment.

Some variables, including demographic characteristics, may raise fairness concerns.

Even when a variable improves predictive performance, its use may not be appropriate in a real insurance system.

Our project did not conduct a dedicated fairness analysis.

Before deploying a similar model, an insurance company should evaluate:

- Whether predictions are systematically different across demographic groups.
- Whether the selected predictors are appropriate and legally permissible.
- Whether the model creates unfair disadvantages for certain customers.
- Whether customers and decision-makers can understand the reasons behind predictions.
- Whether personal information is adequately protected.

The models developed in this project are intended for academic analysis rather than immediate commercial deployment.

## 9. Future Improvements

Several extensions could improve our analysis.

### Additional Hyperparameter Tuning

Test a wider range of tree depths, minimum leaf sizes, numbers of trees, and other Random Forest settings.

### Multiple Chronological Validation Periods

Evaluate models across several historical time periods instead of relying on a single validation cutoff.

### Probability Calibration

Investigate whether predicted probabilities correspond to observed claim frequencies.

Calibration curves and Brier scores could be used to evaluate this property.

### Nonlinear Relationship Analysis

Use partial dependence plots and interaction analysis to better understand how individual features influence predicted claim risk.

### Previous Claim History Experiment

Conduct a controlled feature-removal experiment focused specifically on previous claim history.

This would help isolate its contribution from other differences between the original and shared feature sets.

### Claim Severity Prediction

Our current project predicts whether a paid claim occurs.

Future research could investigate how much money the insurance company is expected to pay when a claim occurs.

Combining claim occurrence and claim severity models could provide a more complete assessment of expected insurance losses.

### Newer Insurance Records

Evaluate the models using more recent insurance data and fully observed policy outcomes.

This would help determine whether the relationships identified in our project remain useful over time.

### External Validation

Test the models on insurance data from different companies or geographical regions.

### Fairness Analysis

Investigate model performance across different customer and vehicle groups to identify potential disparities.

## 10. Lessons Learned

This project demonstrated several important data science principles.

First, data quality and preprocessing decisions can substantially influence the reliability of machine learning results.

Second, chronological evaluation is important when predicting future outcomes using historical records.

Third, accuracy can be misleading when the target variable is highly imbalanced.

Fourth, feature importance should not be confused with causation.

Fifth, more complex algorithms do not necessarily provide substantially better predictive performance.

Finally, informative features and careful experimental design can be more valuable than simply increasing model complexity.

## Summary

Our results suggest that historical vehicle insurance information can be used to identify policies with higher paid claim risk.

Both Logistic Regression and Random Forest provided useful predictions, with similar performance when using the same features.

Premium and previous claim history emerged as important sources of predictive information, although their exact individual contributions require further investigation.

Given the small observed performance differences between the final models, Logistic Regression offers a reasonable balance between predictive performance and interpretability.

Future research could improve these results through additional feature engineering, more extensive validation, improved data quality, probability calibration, and fairness evaluation.

---

[Previous: Results](Results) | [Home](Home) | [Next: Conclusion](Conclusion)