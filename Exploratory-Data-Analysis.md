# Exploratory Data Analysis

## Overview

Before developing our machine learning models, we conducted Exploratory Data Analysis (EDA) to better understand the dataset, identify relationships between variables, and discover potential data quality issues.

Our analysis focused on claim frequency, vehicle characteristics, insurance coverage, repeated vehicles, and changes in claim rates over time.

## Class Imbalance

One of the most important findings was the imbalance between policies with and without paid claims.

| Claim Status | Percentage |
|---|---:|
| No paid claim | 92.5% |
| Paid claim | 7.5% |

Since most policies did not result in paid claims, classification accuracy alone would be misleading. A model that predicts no claim for every policy could achieve approximately 92.5% accuracy without identifying any actual claims.

This finding motivated our decision to evaluate the models using ROC-AUC, precision-recall performance, and top-10% claim capture.

## Claim Rate by Vehicle Type

We examined how the percentage of policies resulting in paid claims differed across vehicle categories.

| Vehicle Type | Claim Rate |
|---|---:|
| Bus | 11.84% |
| Station Wagon | 11.72% |
| Pick-up | 9.54% |
| Truck | 8.48% |
| Automobile | 7.60% |
| Special Construction | 6.91% |
| Tanker | 5.57% |
| Trailer | 4.64% |
| Tractor | 1.76% |
| Motorcycle | 0.66% |

Buses and station wagons had the highest observed claim rates, while motorcycles had the lowest.

The observed claim rate for buses was approximately 18 times higher than that of motorcycles.

These differences suggest that vehicle type contains useful information for predicting claim risk. However, these are unadjusted relationships and do not establish causation.

Other characteristics, such as vehicle usage, insured value, and policy duration, may help explain the differences between vehicle categories.

## Vehicle Usage

The dataset contains several vehicle usage categories, including:

- Private transportation
- Taxi services
- Fare-paying passenger transportation
- Cartage and goods transportation

Different vehicle usage categories may involve different levels of exposure to accidents and other insured losses.

For example, commercial vehicles may spend more time on the road than privately used vehicles. This provides a possible explanation for differences in claim risk, although driving exposure was not directly measured in our dataset.

Vehicle usage was therefore retained as a predictor in our modeling process.

## Insured Value and Insurance Coverage

Approximately 43% of the original policies had an insured value of zero, which our exploratory analysis associated with liability-only insurance coverage.

We observed a substantial difference in claim rates between policies with zero and positive insured values.

| Insured Value Group | Claim Rate |
|---|---:|
| Zero insured value | 2.2% |
| Positive insured value | 11.5% |

Policies with a positive insured value had a considerably higher observed paid claim rate.

This finding suggests that insured value and insurance coverage characteristics contain useful predictive information.

However, insured value and coverage type are related variables, meaning their individual contributions may be difficult to separate.

## Claim Rates Over Time

We examined claim rates across different years to identify potential changes in the dataset.

The claim rate in 2018 was approximately 3.5%, compared with approximately 8% in other years.

Because the dataset ends in June 2018, many recent policies may not have completed their coverage periods. Their eventual claim outcomes may therefore be missing from the dataset.

This creates a potential right-censoring problem, where the observation period ends before the complete outcome is known.

Based on this finding, we excluded 2018 policies and applied additional policy end-date restrictions during preprocessing.

## Repeated Vehicles

The original dataset contained 802,036 policy records representing 288,763 unique vehicles.

We identified 84,341 vehicles appearing in both original data files.

This indicates that many vehicles renewed their insurance coverage across multiple years.

Randomly splitting the data could allow later policy information to influence predictions for earlier policies. To reduce this risk, we selected a chronological training and testing split.

Repeated vehicle records also provided an opportunity to construct previous-policy claim history as a predictive feature in the shared modeling pipeline.

## Vehicle Manufacturer Categories

The original dataset contained approximately 746 distinct vehicle manufacturer labels.

Some labels contained inconsistent spellings, while others appeared very infrequently.

Including hundreds of manufacturer categories could increase model complexity and introduce unreliable patterns based on small groups.

Our shared preprocessing approach retained the 30 most common manufacturer categories from the training data and grouped the remaining categories into an OTHER category.

## Additional Data Quality Issues

During exploratory analysis, our group identified additional problems:

- 198 exact duplicate records.
- Approximately 200 records with missing values.
- Inconsistent vehicle seat numbers.
- Incorrect or unreliable carrying capacity values.
- An undocumented variable called EFFECTIVE_YR.
- Small categories containing no paid claims.

These findings influenced our decisions regarding duplicate removal, missing-value handling, feature selection, and categorical preprocessing.

## Nonlinear Relationships and Feature Interactions

One motivation for using Random Forest was its ability to capture nonlinear relationships and interactions between variables.

Our exploratory analysis revealed differences in claim rates across vehicle types and insurance coverage groups.

For example, vehicle type and vehicle usage may interact because the association between usage and claim risk could differ across vehicle categories.

However, differences in categorical claim rates alone do not establish nonlinear relationships.

Although our Random Forest learned conditional decision rules involving multiple predictors, we did not conduct a dedicated statistical analysis of nonlinear relationships or feature interactions.

Partial dependence plots and formal interaction analysis would be useful extensions of this project.

## Summary of Exploratory Findings

| Finding | Impact on Modeling |
|---|---|
| Only 7.5% of policies had paid claims | Use evaluation metrics appropriate for imbalanced data |
| Vehicle types have different claim rates | Retain vehicle type as a predictor |
| Zero and positive insured values have different claim rates | Investigate insured value and coverage characteristics |
| 2018 has an unusually low claim rate | Exclude potentially incomplete policies |
| 84,341 vehicles appear in both files | Use chronological splitting |
| 746 manufacturer labels | Reduce categorical complexity |
| Small groups contain no claims | Address logistic regression separation |
| Some variables contain unreliable values | Exclude unsuitable predictors |

Overall, exploratory data analysis helped us understand the characteristics of the insurance dataset and identify potential sources of misleading model performance.

These findings guided the preprocessing decisions and modeling techniques used in the remainder of the project.

---

[Previous: Dataset](Dataset) | [Home](Home) | [Next: Data Preprocessing](Data-Preprocessing)