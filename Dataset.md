# Dataset

## Data Source

The dataset used in this project contains historical motor insurance records from the Ethiopian Insurance Corporation. The data covers July 2011 through June 2018 and is publicly available on Kaggle under the name "Vehicle Insurance Data."

The same dataset was used in a 2023 research study by Terefe that investigated vehicle insurance claim size using tree-based machine learning methods.

Unlike the original study, our project focuses on predicting whether a policy results in a paid claim rather than predicting the amount paid.

## Dataset Overview

| Characteristic | Value |
|---|---:|
| Total policy records | 802,036 |
| Unique vehicles | 288,763 |
| Original variables | 16 |
| Policies with paid claims | Approximately 7.5% |
| Policies without paid claims | Approximately 92.5% |
| Time period | 2011–2018 |
| Vehicles appearing in both files | 84,341 |

Each row represents a vehicle insurance policy record. Since vehicles can renew their insurance policies, the same vehicle may appear multiple times throughout the dataset.

## Original Data Files

The dataset was provided in two separate files:

| Dataset | Time Period | Original Records |
|---|---|---:|
| First dataset | July 2011 – June 2014 | 293,537 |
| Second dataset | July 2014 – June 2018 | 508,499 |
| Total | 2011–2018 | 802,036 |

The chronological structure of these files allowed us to train our models on earlier insurance policies and evaluate their performance on later policies.

## Data Dictionary

The original dataset contains the following variables:

| Variable | Description |
|---|---|
| SEX | Recorded policyholder sex category |
| INSR_BEGIN | Insurance policy start date |
| INSR_END | Insurance policy end date |
| EFFECTIVE_YR | Undocumented year-related variable |
| INSR_TYPE | Type of insurance coverage |
| INSURED_VALUE | Value insured under the policy |
| PREMIUM | Amount charged for insurance |
| OBJECT_ID | Unique vehicle identifier |
| PROD_YEAR | Vehicle production year |
| SEATS_NUM | Number of vehicle seats |
| CARRYING_CAPACITY | Vehicle carrying capacity |
| TYPE_VEHICLE | Vehicle category |
| CCM_TON | Engine capacity or tonnage |
| MAKE | Vehicle manufacturer |
| USAGE | Purpose for which the vehicle is used |
| CLAIM_PAID | Recorded claim payment amount |

Not all original variables were included in our final models. Some were excluded because of inconsistent values, unclear definitions, or concerns about their suitability for prediction.

## Target Variable

The original CLAIM_PAID variable contains the amount paid by the insurance company.

Since our objective is to predict claim occurrence rather than claim size, we converted this variable into a binary classification target called HAS_CLAIM.

- HAS_CLAIM = 1 if the recorded claim payment is greater than zero.
- HAS_CLAIM = 0 otherwise.

Missing claim payment values were treated as zero under the assumption that they represent policies without recorded paid claims. This assumption is a limitation of our analysis.

## Class Distribution

The original dataset is highly imbalanced because only approximately 7.5% of policies resulted in paid claims.

| Class | Description | Percentage |
|---|---|---:|
| 0 | No paid claim | 92.5% |
| 1 | Paid claim | 7.5% |

This imbalance creates challenges for classification. A model that predicts no claim for every policy could achieve approximately 92.5% accuracy without identifying any actual claims.

For this reason, we prioritize ROC-AUC, precision-recall performance, and top-10% claim capture instead of relying on accuracy alone.

## Final Dataset After Preprocessing

After cleaning the dataset, excluding incomplete policy periods, and applying the shared preprocessing procedure, our final group comparison used the following datasets:

| Dataset | Time Period | Policies | Claim Rate |
|---|---|---:|---:|
| Training | July 2011 – June 2014 | 200,304 | 7.3% |
| Testing | July 2014 – December 2017 | 317,518 | 8.3% |
| Total | 2011–2017 | 517,822 | — |

Policies were also required to end within their respective periods to reduce potential temporal data leakage and incomplete claim outcomes.

## Dataset Strengths

- Contains real insurance records rather than simulated observations.
- Provides a large number of historical policies.
- Includes multiple years of insurance activity.
- Contains relevant vehicle, usage, and policy characteristics.
- Supports chronological training and testing.
- Has been used in previous academic research.

## Dataset Limitations

- Paid claims are relatively rare.
- Some vehicles appear multiple times.
- Vehicle manufacturer labels contain inconsistent spellings.
- Some variables contain missing or incorrect values.
- The meaning of EFFECTIVE_YR is not clearly documented.
- Some recent policies may have incomplete claim outcomes.
- Exact claim settlement dates are unavailable.
- The data represents one insurance company in Ethiopia, which may limit generalizability to other insurance markets.

These limitations motivated the cleaning, preprocessing, and evaluation decisions described in the following sections.

## References

- [Original Research Paper – Terefe (2023)](https://arxiv.org/abs/2302.10612)
- [Project GitHub Repository](https://github.com/edward-lundy/vehicle-claims)

---

[Previous: Introduction](Introduction) | [Home](Home) | [Next: Exploratory Data Analysis](Exploratory-Data-Analysis)