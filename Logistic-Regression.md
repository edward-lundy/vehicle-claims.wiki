# Logistic Regression

## Overview

Logistic Regression was selected as the first classification model for predicting whether a vehicle insurance policy would result in a paid claim.

One of the main reasons for selecting Logistic Regression was its interpretability. Unlike more complex machine learning models, Logistic Regression provides coefficients that can be converted into odds ratios to help explain the relationship between individual predictors and claim risk.

This makes it particularly useful in insurance applications, where understanding the factors associated with risk can be as important as predictive performance.

## 1. How Logistic Regression Works

Logistic Regression combines the predictor variables into a weighted score:

z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ

The score is then converted into a probability using the sigmoid function:

P(claim) = 1 / (1 + e^(-z))

The resulting probability is between zero and one.

Higher predicted probabilities indicate policies that the model considers more likely to result in a paid claim.

Our target variable has two possible outcomes:

- 0: No recorded paid claim.
- 1: A paid claim was recorded.

Although its name contains the word regression, Logistic Regression is used here as a binary classification algorithm.

## 2. Data Preparation

Before training the Logistic Regression model, several preprocessing steps were applied.

### Categorical Variables

Categorical variables were converted into dummy variables using reference categories.

For example, vehicle types such as buses and motorcycles were compared against automobiles.

This allows the model to estimate how different vehicle categories are associated with claim odds while accounting for the other predictors.

### Numerical Variables

Monetary variables, including premium and insured value, were logarithmically transformed and standardized.

Logarithmic transformations help reduce the influence of large numerical ranges, while standardization places numerical predictors on comparable scales.

The preprocessing parameters were learned using only the training dataset.

### Previous Claim History

The Logistic Regression model included information about whether a vehicle had a paid claim during its previous policy.

This feature was included to investigate whether historical claim behavior provides useful information about future claim risk.

### Separation

Small categorical groups containing no paid claims created potential separation problems.

Separation can cause ordinary Logistic Regression coefficients to become extremely large or prevent the model from obtaining finite coefficient estimates.

Our shared preprocessing removed the small problematic groups, which contained 64 policies in the training data

## 3. Model Training

The Logistic Regression model was fitted using a generalized linear model approach with a binomial outcome.

The chronological training and testing split was used to evaluate the model's ability to predict future insurance claims.

| Dataset | Policies | Claim Rate |
|---|---:|---:|
| Training | 200,304 | 7.3% |
| Testing | 317,518 | 8.3% |

Class weighting was also tested to determine whether giving greater importance to the minority claim class would improve predictive performance.

However, class weighting did not meaningfully change ROC-AUC, which remained approximately 0.778.

Therefore, the final Logistic Regression model did not use class weights.

## 4. Model Interpretation Using Odds Ratios

One of the main advantages of Logistic Regression is the ability to interpret its coefficients through odds ratios.

An odds ratio is calculated by exponentiating a model coefficient:

Odds Ratio = e^β

The interpretation is as follows:

- Odds ratio greater than 1: Higher claim odds.
- Odds ratio equal to 1: No change in claim odds.
- Odds ratio below 1: Lower claim odds.

These interpretations hold the other variables included in the model constant.

## 5. Logistic Regression Findings

The following table summarizes the odds ratios reported in our analysis.

| Predictor | Odds Ratio | Interpretation |
|---|---:|---|
| Taxi usage | 1.98 | 98% higher claim odds |
| Fare-paying passengers | 1.67 | 67% higher claim odds |
| Claim in previous policy | 1.53 | 53% higher claim odds |
| Policy length (+1 standard deviation) | 1.40 | 40% higher claim odds |
| Vehicle age (+1 standard deviation) | 0.81 | 19% lower claim odds |
| Bus | 0.57 | 43% lower claim odds |
| Motorcycle | 0.15 | 85% lower claim odds |

![Logistic Regression Odds Ratios](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/logit_odds_ratios.png?raw=true) 

Taxi and fare-paying passenger usage were compared against private usage. Bus and motorcycle vehicle types were compared against automobiles.

The reported coefficients for these predictors had p-values below 0.001.

These findings describe statistical associations rather than causal relationships.

Additionally, changes in odds should not be interpreted as equivalent changes in probability.

## 6. Previous Claim History

One of the important findings was the relationship between previous claims and future claim risk.

The odds ratio for a claim in the previous policy was approximately 1.53.

This indicates that vehicles with a previous paid claim had approximately 53% higher claim odds, holding the other modeled characteristics constant.

This finding suggests that historical claim information provides useful predictive information.

Previous claim history was also included in the shared feature set used for the final Random Forest comparison.

## 7. Vehicle Type and Confounding

An interesting finding involved the relationship between bus vehicle type and claim risk.

During exploratory data analysis, buses had the highest observed claim rate of approximately 11.84%.

However, the Logistic Regression model produced an adjusted odds ratio of approximately 0.57 for buses relative to automobiles.

At first, these findings appear contradictory.

One possible explanation is that many buses are used to transport fare-paying passengers. Fare-paying passenger usage is itself associated with increased claim odds.

Once the model accounts for vehicle usage and other characteristics, the remaining association between bus vehicle type and claim odds changes.

This illustrates the importance of considering multiple predictors simultaneously rather than relying exclusively on raw claim rates.

## 8. Model Performance

The final Logistic Regression model achieved the following results on the shared testing dataset:

| Evaluation Metric | Logistic Regression | Random Baseline |
|---|---:|---:|
| ROC-AUC | 0.778 | 0.500 |
| PR-AUC | 0.209 | 0.083 |
| Top-10% claim capture | 28.7% | 10.0% |

![Logistic Regression ROC Curve](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/roc_curve.png?raw=true)

![Logistic Regression Precision-Recall Curve](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/pr_curve.png?raw=true)

![Logistic Regression Cumulative Gain Chart](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/gain_chart.png?raw=true)

### ROC-AUC

The model achieved a ROC-AUC of 0.778, demonstrating useful discrimination between policies with and without paid claims.

This means that the model tends to assign higher risk scores to policies that actually resulted in claims.

### Precision-Recall Performance

The reported PR-AUC was 0.209, compared with a random baseline of approximately 0.083.

This indicates that the model provides useful predictive information for identifying the relatively rare claim class.

### Top-10% Claim Capture

The highest-risk 10% of policies identified by Logistic Regression contained approximately 28.7% of all actual paid-claim policies.

Compared with random selection, this represents a lift of:

28.7 / 10 = 2.87

Therefore, the model captured approximately 2.87 times as many claims as expected from random selection at the same review budget.

## 9. Advantages of Logistic Regression

- Provides interpretable coefficients and odds ratios.
- Allows us to examine the direction of associations.
- Achieved substantially better ranking performance than random selection.
- Requires less model complexity than Random Forest.
- Produces useful results for communicating insurance claim risk.

## 10. Limitations of Logistic Regression

- Models a linear relationship between the specified predictors and log-odds unless additional transformations or interaction terms are included.
- Can experience separation when certain categories contain only one outcome.
- Correlated predictors can make individual coefficients difficult to interpret.
- Historical associations do not establish causation.
- Repeated observations from the same vehicles may affect statistical inference.
- Previous claim history is unavailable for vehicles appearing for the first time.

## 11. Comparison with Random Forest

When both models were evaluated using the same features and testing observations, their predictive performance was very similar.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| ROC-AUC | 0.778 | 0.781 |
| PR-AUC | 0.209 | 0.211 |
| Top-10% claim capture | 28.7% | 28.2% |

Random Forest achieved slightly higher ROC-AUC and precision-recall performance, while Logistic Regression achieved slightly higher top-10% claim capture.

The differences were small.

Because Logistic Regression provides more interpretable results, it represents a reasonable preferred model for this particular insurance prediction problem.

## Summary

Logistic Regression successfully identified useful relationships between vehicle characteristics, policy information, previous claim history, and paid claim outcomes.

The model achieved a ROC-AUC of 0.778 and captured approximately 28.7% of all claims within the highest-risk 10% of policies.

Its combination of interpretability and predictive performance makes it a useful approach for insurance claim risk analysis.

## Code and Figures

- [Logistic Regression GitHub Branch](https://github.com/edward-lundy/vehicle-claims/tree/angel-logistic-regression)
- [Shared data loading, features, time split, and evaluation functions (utils.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/utils.py)
- [Logistic regression model and coefficient table (step3_logistic.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/step3_logistic.py)
- [Odds ratios and odds ratio chart (step4_odds.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/step4_odds.py)
- [Test-set evaluation: ROC-AUC, PR-AUC, top-10% capture, and charts (step5_evaluate.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/step5_evaluate.py)

Figures:

- [Odds Ratios](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/logit_odds_ratios.png)
- [ROC Curve](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/roc_curve.png)
- [Precision-Recall Curve](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/pr_curve.png)
- [Cumulative Gain Chart](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/gain_chart.png)

---

[Previous: Data Preprocessing](Data-Preprocessing) | [Home](Home) | [Next: Random Forest](Random-Forest)