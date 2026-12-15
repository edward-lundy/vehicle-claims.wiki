# Vehicle Insurance Claim Prediction

## CSE 2600 – Introduction to Data Science and Engineering
University of Connecticut | Fall 2026

### Team Members
- Edward
- Angel
- Ziyad

## Project Overview

Our project investigates whether vehicle insurance policies can be ranked by their likelihood of resulting in a paid claim using information available when the policy begins.

We use historical motor insurance records from the Ethiopian Insurance Corporation and compare two machine learning approaches: Logistic Regression and Random Forest.

Our main objectives are to:

- Identify policies with higher predicted claim risk.
- Determine which vehicle and policy characteristics are most useful for prediction.
- Compare the predictive performance of Logistic Regression and Random Forest.
- Investigate the importance of insurance premium and previous claim history.

## Main Findings

Both models demonstrated useful predictive performance. When evaluated using the same features and testing observations, Logistic Regression achieved a ROC-AUC of 0.778, while Random Forest achieved a ROC-AUC of 0.781.

Both models captured approximately 28% of actual paid-claim policies within the highest-risk 10% of policies.

Premium, insured value, and vehicle type were the most important predictors in our original Random Forest experiment.

## Table of Contents

1. [Introduction](Introduction)
2. [Dataset](Dataset)
3. [Exploratory Data Analysis](Exploratory-Data-Analysis)
4. [Data Preprocessing](Data-Preprocessing)
5. [Logistic Regression](Logistic-Regression)
6. [Random Forest](Random-Forest)
7. [Results](Results)
8. [Discussion](Discussion)
9. [Conclusion](Conclusion)
10. [References](References)