# Data Preprocessing

## Overview

Before training our models, we cleaned and transformed the original insurance dataset to address data quality issues, reduce potential data leakage, and ensure a fair comparison between Logistic Regression and Random Forest.

Our preprocessing decisions were guided by the findings from our exploratory data analysis.

## 1. Duplicate Removal

The original dataset contained 198 exact duplicate records.

Duplicate observations can give certain policies unnecessary influence during model training. We removed exact duplicates to reduce this problem.

However, multiple insurance records belonging to the same vehicle were retained when they represented different policy periods.

## 2. Missing Values

Our shared data cleaning process removed approximately 200 records with missing values.

In the original Random Forest pipeline, we also used the following methods to handle missing predictor values:

- Numerical features were imputed using the median calculated from the training data.
- Missing categorical values were assigned an unknown category.

The median was selected because it is less sensitive to extreme values than the mean.

Missing claim payment amounts were treated as zero under the assumption that they represented policies without recorded paid claims.

## 3. Target Variable Creation

The original CLAIM_PAID variable contains the amount paid by the insurance company.

Since our objective was binary classification, we created a new target variable called HAS_CLAIM.

```python
df["HAS_CLAIM"] = (
    df["CLAIM_PAID"].fillna(0) > 0
).astype(int)
```

The resulting target has two possible values:

- 0: No recorded paid claim.
- 1: A positive claim payment was recorded.

The original claim payment amount was excluded from the predictor variables because including it would directly reveal the target.

## 4. Feature Selection

Several original variables were excluded from the modeling process because of unreliable values, unclear definitions, or potential leakage concerns.

| Variable | Reason for Exclusion |
|---|---|
| CLAIM_PAID | Directly reveals the target outcome |
| EFFECTIVE_YR | Meaning was not sufficiently documented |
| SEATS_NUM | Contains inconsistent or unreliable values |
| CARRYING_CAPACITY | Contains questionable values |
| OBJECT_ID | Used to identify repeated vehicles rather than as a direct predictor |

Excluding unreliable or inappropriate variables helped reduce unnecessary model complexity.

## 5. Feature Engineering

Feature engineering involves creating useful predictors from existing information.

### Vehicle Age

Instead of using the production year directly, we calculated the vehicle's age when its insurance policy began.

```python
df["VEHICLE_AGE"] = (
    df["INSR_BEGIN"].dt.year
    - pd.to_numeric(df["PROD_YEAR"], errors="coerce")
)
```

This provides a more meaningful measure of vehicle age because the same vehicle can appear in multiple policy years.

In the original Random Forest notebook, vehicle ages below zero or above 100 years were treated as missing values.

### Policy Length

We calculated the duration of each insurance policy in days.

```python
df["POLICY_LENGTH"] = (
    df["INSR_END"] - df["INSR_BEGIN"]
).dt.days + 1
```

Policy duration is useful because longer policies provide more time during which a claim could occur.

Nonpositive policy lengths were treated as invalid in the original Random Forest preprocessing.

For this feature to be appropriate at prediction time, the recorded policy duration should represent information available when the policy begins.

### Policy Start Month

The original Random Forest included the month in which the policy began.

```python
df["START_MONTH"] = df["INSR_BEGIN"].dt.month
```

This feature allows the model to investigate potential seasonal patterns in insurance claim risk.

### Previous Policy Claim

The shared modeling pipeline included information about whether the same vehicle had a paid claim during its previous policy.

Historical claim information may help predict future claim risk.

To avoid leakage, previous claim information should only be used when it would have been available before the current policy began.

Vehicles appearing for the first time do not have an observed previous-policy claim history.

This feature was not included in the original Random Forest experiment but was included in the final shared model comparison.

## 6. Categorical Variable Processing

The dataset contains categorical variables such as:

- Vehicle type
- Vehicle manufacturer
- Insurance type
- Vehicle usage
- Policyholder sex category

These variables were converted into numerical indicators using dummy encoding or one-hot encoding.

For example:

| Vehicle Type | Automobile | Bus | Motorcycle |
|---|---:|---:|---:|
| Automobile | 1 | 0 | 0 |
| Bus | 0 | 1 | 0 |
| Motorcycle | 0 | 0 | 1 |

This allows the machine learning models to process categorical information numerically.

Logistic Regression used reference categories to avoid redundant dummy variables.

The original Random Forest used scikit-learn's OneHotEncoder with handle_unknown="ignore" to accommodate categories not encountered during training.

### Manufacturer Grouping

The original dataset contained approximately 746 manufacturer labels, including rare categories and inconsistent spellings.

In our shared preprocessing pipeline, we retained the 30 most common manufacturer categories and grouped the remaining categories into an OTHER category.

The most common manufacturers were identified using only the training dataset to prevent information from the testing dataset from influencing preprocessing.

## 7. Numerical Transformations

For Logistic Regression, monetary variables such as premium and insured value were logarithmically transformed and standardized.

Logarithmic transformations help compress large numerical ranges, while standardization places numerical variables on comparable scales.

Standardization follows the formula:

z = (x - mean) / standard deviation

The mean and standard deviation were calculated using only the training dataset.

Random Forest generally does not require standardization because decision trees make predictions using feature thresholds rather than distances between observations.

Therefore, the original Random Forest pipeline retained the numerical features without standardizing them.

## 8. Chronological Training and Testing Split

Rather than randomly splitting the dataset, we separated the observations according to their policy dates.

This decision was particularly important because 84,341 vehicles appeared in both original data files.

A random split could allow later policy records to influence predictions for earlier policies, creating an unrealistic evaluation scenario.

Our chronological split allows the models to learn from historical policies and evaluate their performance on later observations.

### Final Shared Dataset

| Dataset | Period | Policies | Claim Rate |
|---|---|---:|---:|
| Training | July 2011 – June 2014 | 200,304 | 7.3% |
| Testing | July 2014 – December 2017 | 317,518 | 8.3% |
| Total | 2011–2017 | 517,822 | — |

The final shared dataset was used to compare both models on the same testing observations.

## 9. Policy End-Date Filtering

During the original Random Forest development, we discovered that 92,994 prepared training policies ended on or after the beginning of the testing period.

This created a potential temporal leakage problem because the complete claim outcomes of those policies might not have been known when the testing period began.

To address this issue, we applied the following restrictions:

- Training policies must end before July 1, 2014.
- Testing policies must end before January 1, 2018.

These restrictions ensure that retained policies end within their respective evaluation periods.

We also excluded policies beginning in 2018 because their observed claim rate was unusually low, potentially reflecting incomplete policy outcomes.

Although these decisions reduce temporal leakage and incomplete observations, exact claim settlement dates were unavailable. Therefore, delayed claim payments remain a limitation.

## 10. Zero-Claim Categories

Our exploratory analysis identified small categorical groups containing 64 policies and no paid claims.

These groups created potential separation problems for ordinary Logistic Regression.

Separation occurs when a predictor or combination of predictors perfectly distinguishes outcomes in the observed data, potentially causing logistic regression coefficient estimates to diverge.

The shared preprocessing procedure removed these small groups to address the fitting problem.

This decision also limits the representation of those categories in our final evaluation.

## 11. Class Imbalance

Only approximately 7.5% of the original policies resulted in paid claims.

The two models addressed this imbalance differently.

### Logistic Regression

Class weighting was tested, but it did not meaningfully improve ROC-AUC. Therefore, the final Logistic Regression model did not use class weights.

### Random Forest

The original Random Forest used balanced class weights:

```python
class_weight="balanced_subsample"
```

This increases the influence of the minority claim class during training, with weights calculated separately for each bootstrap sample.

Rather than relying on accuracy, both models were evaluated using ranking and precision-recall metrics appropriate for the imbalanced dataset.

## 12. Preventing Data Leakage

Throughout preprocessing, we aimed to ensure that the models only used information that would realistically be available at policy issuance.

Our main precautions included:

- Using chronological training and testing periods.
- Excluding the original claim payment amount from the predictors.
- Restricting policy end dates.
- Calculating preprocessing parameters using training data only.
- Selecting model hyperparameters using validation data rather than testing data.
- Constructing historical claim features with attention to prediction timing.
- Evaluating both models on the same final testing observations.

These precautions helped improve the reliability of our evaluation, although the absence of exact claim payment dates prevents us from ruling out every possible source of temporal leakage.

## Preprocessing Summary

| Problem | Preprocessing Decision |
|---|---|
| Duplicate records | Remove exact duplicates |
| Missing values | Removal or imputation, depending on the pipeline |
| Unreliable variables | Exclude unsuitable predictors |
| Raw production year | Calculate vehicle age |
| Insurance dates | Calculate policy length |
| Repeated vehicles | Use chronological splitting |
| Previous claim information | Include historical claim features in the shared pipeline |
| Hundreds of manufacturer labels | Retain top 30 makes and group others |
| Categorical variables | Apply numerical encoding |
| Large monetary ranges | Log transformation and standardization for Logistic Regression |
| Incomplete policies | Apply policy end-date restrictions |
| Zero-claim categories | Remove problematic small groups |
| Class imbalance | Balanced weighting for Random Forest and appropriate evaluation metrics |

Overall, our preprocessing pipeline was designed to produce meaningful predictors, reduce data quality issues, minimize potential leakage, and support a fair comparison between Logistic Regression and Random Forest.

---

[Previous: Exploratory Data Analysis](Exploratory-Data-Analysis) | [Home](Home) | [Next: Logistic Regression](Logistic-Regression)