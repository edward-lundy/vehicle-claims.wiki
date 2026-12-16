# Random Forest

## Overview

Random Forest was selected as our second machine learning model to investigate whether a more flexible classification algorithm could improve insurance claim prediction compared with Logistic Regression.

Random Forest can capture nonlinear relationships and interactions between variables without requiring these relationships to be explicitly specified before training. For example, a decision tree can apply different vehicle age thresholds depending on the type of vehicle being insured.

The Random Forest development, hyperparameter tuning, feature importance analysis, and premium-removal experiment were conducted by Ziyad.

## 1. How Random Forest Works

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a final prediction.

Each decision tree is trained using a bootstrap sample of the training dataset. Bootstrap sampling randomly selects observations with replacement, meaning some observations may appear multiple times while others may not be selected.

At each split, the decision tree considers a random subset of available features. This introduces additional variation between the individual trees.

The final predicted claim risk score is calculated by averaging the predicted claim probabilities from all trees.

Combining multiple trees helps reduce the variance associated with individual decision trees and improves the stability of predictions.

## 2. Why We Selected Random Forest

We selected Random Forest for several reasons:

- It can capture nonlinear relationships.
- It can learn interactions between multiple predictors.
- It reduces the instability associated with individual decision trees.
- It does not require numerical feature standardization.
- It provides methods for analyzing feature importance.
- It supports class weighting for imbalanced datasets.

For our insurance dataset, we wanted to investigate whether the relationship between vehicle characteristics and claim risk changes depending on other policy characteristics.

For example, vehicle age may have a different relationship with claim risk for motorcycles than for automobiles. Random Forest can learn these conditional relationships through its decision tree splits.

Our main goal was to determine whether these advantages would produce better predictive performance than Logistic Regression.

## 3. Original Model Features

The original Random Forest model included the following predictors:

| Feature | Type |
|---|---|
| Premium | Numerical |
| Insured value | Numerical |
| Vehicle age | Numerical |
| Policy length | Numerical |
| Vehicle type | Categorical |
| Vehicle manufacturer | Categorical |
| Vehicle usage | Categorical |
| Insurance type | Categorical |
| Policyholder sex category | Categorical |
| Policy start month | Categorical |

Numerical missing values were imputed using the training median.

Categorical variables were converted into numerical indicators using one-hot encoding.

The original claim payment amount was excluded because it directly reveals the target outcome.

Previous claim history was not included in this original model. It was introduced through the shared feature set during the final group comparison.

## 4. Chronological Validation

To select appropriate Random Forest hyperparameters, we created a validation dataset from the later portion of our original training period.

The validation cutoff was July 1, 2013.

| Dataset | Number of Policies |
|---|---:|
| Hyperparameter training subset | 110,513 |
| Validation subset | 7,435 |

Training policies were required to begin and end before the validation cutoff.

Validation policies began on or after the cutoff and ended before the final testing period.

This approach allowed us to evaluate different model configurations without using the final testing dataset for hyperparameter selection.

The validation dataset consisted primarily of shorter-duration policies because of the policy end-date restrictions.

Policies overlapping the validation cutoff were excluded from this tuning experiment to reduce the possibility of using claim outcomes that would not have been known at the beginning of the validation period.

## 5. Hyperparameter Tuning

We investigated three important Random Forest hyperparameters.

### Number of Trees

The number of decision trees included in the forest.

Increasing the number of trees can improve prediction stability but also increases computational requirements.

### Maximum Depth

The maximum depth allowed for each decision tree.

Limiting tree depth helps control model complexity and reduce overfitting.

### Minimum Leaf Size

The minimum number of training observations required in a terminal leaf.

Larger minimum leaf sizes discourage the model from learning overly specific patterns based on very small groups of observations.

### Experimental Results

We tested four different hyperparameter configurations.

| Number of Trees | Maximum Depth | Minimum Leaf Size | Validation ROC-AUC | Average Precision |
|---:|---:|---:|---:|---:|
| 50 | 10 | 10 | 0.820111 | 0.216039 |
| 50 | 20 | 10 | 0.824841 | 0.212241 |
| 100 | 10 | 20 | 0.821568 | 0.216932 |
| 100 | 20 | 20 | 0.825071 | 0.212141 |

The configuration containing 100 trees, a maximum depth of 20, and a minimum leaf size of 20 achieved the highest validation ROC-AUC.

We selected this configuration because ROC-AUC was our primary hyperparameter selection metric.

Although two configurations achieved approximately 0.825 after rounding, the selected configuration had a slightly higher unrounded ROC-AUC.

The improvement was small, suggesting that several of the tested configurations performed similarly.

The configuration with the highest average precision was not the same as the configuration with the highest ROC-AUC. This illustrates how different evaluation metrics can favor different model settings.

## 6. Final Random Forest Configuration

The final configuration for the original Random Forest model was:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=20,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)
```

| Parameter | Selected Value |
|---|---|
| Number of trees | 100 |
| Maximum depth | 20 |
| Minimum samples per leaf | 20 |
| Class weighting | Balanced subsample |
| Random state | 42 |

Balanced subsample weighting was used because policies resulting in paid claims represented a relatively small proportion of the dataset.

This setting calculates class weights separately for each bootstrap sample, increasing the influence of the minority claim class.

The random state was fixed to improve reproducibility.

The n_jobs parameter was set to -1 to allow the model to use all available processor cores during training.

## 7. Original Random Forest Performance

After selecting the hyperparameters, we retrained the model using the complete prepared training dataset.

The original individual Random Forest experiment used the following observations:

| Dataset | Policies | Paid Claims |
|---|---:|---:|
| Training | 200,423 | 14,593 |
| Testing | 317,637 | 26,495 |

The model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Validation ROC-AUC | 0.825071 |
| Testing ROC-AUC | 0.772491 |
| Testing Average Precision | 0.198876 |
| Top-10% Claim Capture | 26.20% |

The original Random Forest identified approximately 26.20% of all actual claims by reviewing only the highest-risk 10% of testing policies.

This corresponds to approximately 6,942 of the 26,495 recorded paid claims.

These results demonstrate that the model provides useful risk ranking compared with random selection.

The validation ROC-AUC was higher than the testing ROC-AUC. Possible explanations include the smaller validation dataset, differences in policy duration, and changes in claim patterns across time.

The original experiment used slightly different preprocessing and dataset dimensions from the final shared group comparison.

## 8. ROC Curve

The Receiver Operating Characteristic curve evaluates the relationship between the true positive rate and false positive rate across different classification thresholds.

ROC-AUC summarizes the model's ability to rank claim policies above non-claim policies.

A random ranking has an expected ROC-AUC of 0.5, while perfect ranking has an ROC-AUC of 1.0.

Our original Random Forest achieved a testing ROC-AUC of approximately 0.7725, demonstrating substantially better discrimination than random ranking.

This means that a randomly selected policy with a paid claim has approximately a 77.25% chance of receiving a higher risk score than a randomly selected policy without a paid claim, with half credit for tied scores.

ROC-AUC was particularly useful because our objective was to rank policies by risk rather than classify every policy using a single decision threshold.

![Random Forest ROC Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_roc_curve.png?raw=true)

*Figure 1. ROC curve for the original Random Forest model, achieving a test ROC-AUC of 0.7725.*

## 9. Precision-Recall Analysis

Because paid claims are relatively rare, we also evaluated the model using precision-recall performance.

Precision measures the proportion of predicted positive observations that actually resulted in paid claims.

Recall measures the proportion of actual paid claims successfully identified by the model.

The original Random Forest achieved an average precision score of approximately 0.1989.

This exceeded the testing claim prevalence of approximately 0.0834, which represents the expected precision level of random ranking.

Precision-recall analysis was useful because a model can achieve high overall classification accuracy simply by predicting no claim for every policy.

Our average precision result demonstrates that the model contains useful information for identifying the minority claim class.

![Precision-Recall Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_pr_curve.png?raw=true)

*Figure 2. Precision-recall curve showing an average precision score of 0.1989.*

## 10. Permutation Feature Importance

To investigate which predictors contributed most to model performance, we calculated permutation feature importance.

Permutation importance works by randomly rearranging the values of one predictor across observations while keeping all other predictors unchanged.

For example, when evaluating premium, we randomly rearranged premium values among testing policies while leaving vehicle type, insured value, vehicle usage, and actual claim outcomes unchanged.

This disrupts the original relationship between premium and the other information associated with each policy.

The trained model is then evaluated again using the modified dataset without retraining.

If the model's ROC-AUC decreases substantially, the shuffled predictor is considered important to the model's predictive performance.

Our experiment used a random sample of 10,000 testing observations and five permutation repetitions per feature.

ROC-AUC was used as the scoring metric.

### Feature Importance Results

| Feature | Mean Decrease in ROC-AUC |
|---|---:|
| Premium | 0.084209 |
| Insured value | 0.034761 |
| Vehicle type | 0.024346 |
| Vehicle manufacturer | 0.011931 |
| Vehicle age | 0.011605 |
| Vehicle usage | 0.009008 |
| Policy length | 0.007640 |
| Insurance type | 0.004547 |
| Policyholder sex category | 0.004054 |
| Policy start month | 0.002308 |

Premium was the most important predictor, followed by insured value and vehicle type.

Randomly shuffling premium resulted in an average ROC-AUC decrease of approximately 0.0842.

This suggests that the trained Random Forest relied heavily on premium when ranking insurance claim risk.

One possible explanation is that the insurance premium already reflects information about the insurer's assessment of risk.

However, permutation importance does not establish causation or indicate whether increasing a predictor increases or decreases claim risk.

![Permutation Feature Importance](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_feature_importance.png?raw=true)

*Figure 3. Mean decrease in ROC-AUC after randomly shuffling each predictor. Premium was the most important feature, with a mean decrease of 0.0842.*

## 11. Why We Used Permutation Importance

Random Forest also provides a built-in impurity-based feature importance measure.

However, impurity-based importance can favor continuous predictors or categorical predictors with many possible splitting points.

This is relevant to our dataset because numerical variables such as premium and insured value have many possible values, while variables such as insurance type have fewer categories.

Permutation importance evaluates how disrupting a feature affects predictive performance on evaluation observations.

We therefore used permutation importance as our primary method of interpreting feature importance.

One limitation is that correlated predictors may contain overlapping information, which can affect the importance assigned to each individual feature.

## 12. Premium-Removal Experiment

Since premium was the most important predictor, we conducted an additional experiment to investigate how well Random Forest could perform without access to insurance pricing information.

We removed premium from the training and testing feature sets and retrained the model using the same selected hyperparameters.

This allowed us to investigate whether other vehicle and policy characteristics could provide useful predictions independently of the existing premium.

### Results

| Model | ROC-AUC | Average Precision |
|---|---:|---:|
| Random Forest with premium | 0.772491 | 0.198876 |
| Random Forest without premium | 0.763387 | 0.190655 |
| Decrease | 0.009104 | 0.008221 |

Removing premium reduced ROC-AUC by approximately 0.0091.

Although premium was the most important individual predictor, the model retained substantial predictive ability after it was removed.

This suggests that other variables, such as insured value, vehicle type, and vehicle usage, contain useful and potentially overlapping information about claim risk.

This experiment is relevant because a model intended to help determine insurance premiums may need to operate before the final premium has been established.

![Premium-Removal Experiment](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_premium_comparison.png?raw=true)

*Figure 4. Random Forest performance with and without premium. ROC-AUC decreased from 0.7725 to 0.7634 after retraining without premium.*

## 13. Permutation Importance Versus Feature Removal

An interesting finding was that shuffling premium caused a much larger performance decrease than completely removing premium and retraining the model.

| Experiment | ROC-AUC Decrease |
|---|---:|
| Shuffle premium in the trained model | 0.084209 |
| Remove premium and retrain | 0.009104 |

These experiments measure different things.

Permutation importance measures how much the existing trained model depends on a particular feature.

Feature removal measures how well a newly trained model can perform without that feature.

When premium was shuffled, the existing model could not adapt to the disrupted information.

When premium was removed and the model was retrained, it could learn alternative patterns using the remaining predictors.

For example, the retrained model could place greater emphasis on insured value, vehicle type, or vehicle usage instead of using premium.

This is a possible explanation for why the decrease in performance was smaller in the feature-removal experiment.

The two experiments also used different evaluation sample sizes, so their numerical decreases should not be interpreted as directly equivalent measurements.

## 14. Decision Tree Interpretation

To better understand how Random Forest makes predictions, we visualized an individual decision tree from the trained ensemble.

The visualization was limited to the first few levels to make the decision rules easier to interpret.

One example tree first separated motorcycle policies from other vehicle types.

For non-motorcycle policies, the next split examined whether the vehicle was a bus.

For motorcycle policies, the next split examined whether the vehicle age was less than or equal to 2.5 years.

This provides a specific example of how Random Forest can learn conditional relationships between predictors. Rather than applying the same vehicle age rule to every policy, this individual tree applies different decision rules depending on vehicle type.

An ordinary Logistic Regression model without interaction terms does not directly represent this type of conditional relationship between vehicle type and vehicle age.

However, an individual tree does not represent the complete Random Forest, and these decision rules do not independently establish nonlinear relationships in the underlying population.

The small performance difference between Random Forest and Logistic Regression also suggests that the additional flexibility did not provide a substantial predictive advantage in our experiments.

![Example Random Forest Decision Tree](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_example_tree.png?raw=true)

*Figure 5. An individual decision tree from the trained Random Forest, illustrating conditional splits involving vehicle type and vehicle age. Only the first few levels are displayed.*

## 15. Cumulative Gains Analysis

We also evaluated the practical usefulness of the original Random Forest using a cumulative gains curve.

The testing policies were ranked from highest to lowest predicted claim risk.

We then calculated the proportion of actual claims captured as progressively larger percentages of policies were reviewed.

The original model captured approximately 26.20% of all paid claims within the highest-risk 10% of policies.

Random selection would be expected to capture approximately 10% of claims at the same review budget.

This represents a lift of approximately:

26.20 / 10 = 2.62

In practical terms, reviewing approximately 31,764 of the highest-ranked testing policies would identify 6,942 actual paid claims.

This demonstrates that the model can concentrate claim risk within a relatively small portion of the testing dataset.

![Random Forest Cumulative Gains Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_gains_curve.png?raw=true)

*Figure 6. The original Random Forest captured 26.20% of actual claims within the highest-risk 10% of policies, compared with 10% expected from random selection.*

## 16. Final Shared Model Comparison

To make the comparison between Random Forest and Logistic Regression fairer, our group evaluated Random Forest using the same feature set and testing observations as Logistic Regression.

The shared feature set included previous-policy claim history.

The final comparison used 317,518 testing policies.

| Metric | RF Original Features | RF Shared Features | Logistic Regression |
|---|---:|---:|---:|
| ROC-AUC | 0.773 | 0.781 | 0.778 |
| PR-AUC | 0.201 | 0.211 | 0.209 |
| Top-10% Claim Capture | 26.6% | 28.2% | 28.7% |

Random Forest's ROC-AUC increased from approximately 0.773 to 0.781 when evaluated using the shared feature set.

This represents an improvement of:

0.781 - 0.773 = 0.008

The difference between Random Forest and Logistic Regression when using the same features was:

0.781 - 0.778 = 0.003

This suggests that feature selection provided a larger improvement in our experiments than switching between the two modeling algorithms.

Previous claim history and other differences in the shared features appear to provide useful predictive information.

Because the entire feature set changed, the improvement cannot be attributed exclusively to previous claim history.

The final Random Forest achieved slightly higher ROC-AUC and PR-AUC than Logistic Regression, while Logistic Regression achieved slightly higher top-10% claim capture.

The observed differences were small, indicating that the additional complexity of Random Forest did not produce a substantial predictive advantage in our experiments.

We did not conduct a formal statistical equivalence test.

Given the similar observed performance, Logistic Regression was preferred because its coefficients and odds ratios provide more directly interpretable results.

## 17. Limitations

Although Random Forest demonstrated useful predictive performance, several limitations remain:

- Only four hyperparameter configurations were tested.
- The validation dataset was relatively small.
- Policy end-date restrictions may favor shorter policies.
- Previous claim history is unavailable for vehicles appearing for the first time.
- Feature importance does not establish causal relationships.
- Correlated predictors may affect permutation importance.
- Exact claim settlement dates were unavailable.
- Balanced class weighting may affect probability calibration.
- The model is less directly interpretable than Logistic Regression.

The original Random Forest achieved a higher validation ROC-AUC than testing ROC-AUC. Because the validation dataset primarily contained shorter-duration policies, it may not have been fully representative of the testing population.

Additionally, while our example decision tree demonstrates conditional splitting, we did not conduct a dedicated analysis to establish the strength of nonlinear relationships across the dataset.

Future work could include additional hyperparameter configurations, multiple chronological validation periods, probability calibration, partial dependence plots, and more detailed interaction analysis.

A controlled experiment removing only previous claim history would also help determine how much that particular feature contributes to predictive performance.

## 18. Conclusion

Random Forest successfully identified useful patterns associated with vehicle insurance claim risk.

Premium, insured value, and vehicle type were the most important predictors in the original model.

The premium-removal experiment demonstrated that the model could still perform reasonably well without insurance premium information.

When evaluated using the same feature set as Logistic Regression, Random Forest achieved a ROC-AUC of 0.781 and captured 28.2% of actual claims within the highest-risk 10% of policies.

However, its predictive advantage over Logistic Regression was small.

Overall, our results suggest that informative features may be more important than increasing model complexity for this particular prediction problem.

Although Random Forest provided useful feature importance results and examples of conditional decision rules, Logistic Regression offered similar ranking performance with greater interpretability.

## Implementation

The original Random Forest notebook and experimental visualizations are available in the following branch:

- [Ziyad's Random Forest GitHub Branch](https://github.com/edward-lundy/vehicle-claims/tree/ziyad-random-forest)
- [Random Forest Notebook](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/random_forest.ipynb)

### Supporting Visualizations

- [ROC Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_roc_curve.png)
- [Precision-Recall Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_pr_curve.png)
- [Permutation Feature Importance](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_feature_importance.png)
- [Premium-Removal Experiment](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_premium_comparison.png)
- [Example Decision Tree](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_example_tree.png)
- [Cumulative Gains Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_gains_curve.png)

---

[Previous: Logistic Regression](Logistic-Regression) | [Home](Home) | [Next: Results](Results)