# Introduction

## Background and Motivation

Insurance companies must determine how much to charge customers before knowing whether their policies will result in paid claims. Accurately identifying higher-risk policies can help insurance companies make more informed decisions about pricing and risk management.

Historical insurance records contain information about vehicles, their usage, insurance premiums, insured values, and previous claim outcomes. These characteristics can be used to identify patterns and develop predictive models.

## Research Question

Using only information available when a vehicle insurance policy begins, can we predict whether the policy will result in a paid claim, and which characteristics are most useful for predicting claim risk?

Our project focuses on predicting claim occurrence rather than the amount of money paid. Therefore, this is a binary classification problem with two possible outcomes:

- 0: The policy does not result in a paid claim.
- 1: The policy results in a paid claim.

## Project Objectives

The main objectives of our project are to:

1. Explore historical vehicle insurance data and identify patterns associated with paid claims.
2. Clean and preprocess the dataset to address missing values, inconsistent categories, class imbalance, and potential data leakage.
3. Develop Logistic Regression and Random Forest models to predict claim risk.
4. Evaluate both models using ROC-AUC, precision-recall performance, and top-10% claim capture.
5. Identify the most important predictors of insurance claims.
6. Investigate whether the additional flexibility of Random Forest provides a meaningful improvement over Logistic Regression.

## Modeling Approach

We selected Logistic Regression because it provides interpretable coefficients and odds ratios that help explain relationships between predictors and claim risk.

We selected Random Forest because it combines multiple decision trees and can capture nonlinear relationships and interactions between features.

By comparing these two models using the same testing observations and feature sets, we aim to determine whether a more complex machine learning algorithm provides a meaningful predictive advantage.

## Practical Significance

A successful predictive model could help insurance companies prioritize higher-risk policies rather than reviewing policies randomly. Our analysis also investigates whether insurance premium already contains useful information about the insurer's assessment of risk.

The results may help demonstrate the importance of feature selection, model interpretability, and appropriate evaluation methods when working with imbalanced insurance datasets.

---

[Home](Home) | [Next: Dataset](Dataset)