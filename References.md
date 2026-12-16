# References

## 1. Dataset

Terefe, E. (2023). Vehicle Insurance Data (Version 1). Mendeley Data.

DOI: 10.17632/34nfrk36dt.1

[Original Vehicle Insurance Dataset](https://data.mendeley.com/datasets/34nfrk36dt/1)

The dataset contains historical vehicle insurance records obtained from the Ethiopian Insurance Corporation between 2011 and 2018.

## 2. Original Research Paper

Terefe, E. M. (2023). Tree-Based Machine Learning Methods for Vehicle Insurance Claims Size Prediction. arXiv preprint arXiv:2302.10612.

[Research Paper](https://arxiv.org/abs/2302.10612)

[Full Research Paper PDF](https://arxiv.org/pdf/2302.10612)

The original research investigated tree-based machine learning methods for predicting insurance claim size.

Our project differs from the original research by focusing on binary classification, specifically whether an insurance policy results in a paid claim.

## 3. Python Libraries and Documentation

### Pandas

Used for data loading, cleaning, manipulation, feature engineering, and exploratory data analysis.

[Official Pandas Documentation](https://pandas.pydata.org/docs/)

### NumPy

Used for numerical calculations and array operations.

[Official NumPy Documentation](https://numpy.org/doc/)

### Scikit-learn

Used for machine learning, data preprocessing, Random Forest classification, model evaluation, and permutation importance.

[Official Scikit-learn Documentation](https://scikit-learn.org/stable/)

Relevant documentation:

- [Random Forest Classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
- [ROC-AUC Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
- [Average Precision Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
- [One-Hot Encoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)
- [Simple Imputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html)
- [Column Transformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
- [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
- [Standard Scaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

### Statsmodels

Used for Logistic Regression, generalized linear modeling, coefficient estimation, odds ratios, and statistical interpretation.

[Official Statsmodels Documentation](https://www.statsmodels.org/stable/)

### Matplotlib

Used to create visualizations, feature importance graphs, ROC curves, precision-recall curves, and cumulative gains curves.

[Official Matplotlib Documentation](https://matplotlib.org/stable/)

### Jupyter Notebook

Used to organize Python code, document experimental procedures, and display model results.

[Official Jupyter Documentation](https://docs.jupyter.org/)

## 4. Course Materials

University of Connecticut. (Fall 2026).

CSE 2600: Introduction to Data Science and Engineering.

Course concepts applied throughout this project included:

- Exploratory data analysis
- Data cleaning and preprocessing
- Binary classification
- Logistic Regression
- Decision trees
- Random Forest
- Bootstrap sampling
- Model validation
- Classification evaluation metrics
- Feature importance

## 5. Project Repository

The project source code, notebooks, data files, and supporting materials are maintained in our shared GitHub repository.

[Vehicle Insurance Claims Project Repository](https://github.com/edward-lundy/vehicle-claims)

### Random Forest Implementation

[Random Forest Development Branch](https://github.com/edward-lundy/vehicle-claims/tree/ziyad-random-forest)

[Random Forest Notebook](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/random_forest.ipynb)

### Supporting Random Forest Visualizations

- [ROC Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_roc_curve.png)
- [Precision-Recall Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_pr_curve.png)
- [Permutation Feature Importance](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_feature_importance.png)
- [Example Decision Tree](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_example_tree.png)
- [Cumulative Gains Curve](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_gains_curve.png)
- [Premium-Removal Experiment](https://github.com/edward-lundy/vehicle-claims/blob/ziyad-random-forest/rf_premium_comparison.png)

### Logistic Regression Implementation

[Logistic Regression Development Branch](https://github.com/edward-lundy/vehicle-claims/tree/angel-logistic-regression)

- [Shared data loading, features, time split, and evaluation functions (utils.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/utils.py)
- [Logistic regression model and coefficient table (step3_logistic.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/step3_logistic.py)
- [Odds ratio analysis (step4_odds.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/step4_odds.py)
- [Test-set evaluation (step5_evaluate.py)](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/step5_evaluate.py)

### Supporting Logistic Regression Visualizations

- [Odds Ratios](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/logit_odds_ratios.png)
- [ROC Curve](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/roc_curve.png)
- [Precision-Recall Curve](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/pr_curve.png)
- [Cumulative Gains Curve](https://github.com/edward-lundy/vehicle-claims/blob/angel-logistic-regression/plots/gain_chart.png)

## 6. Team Contributions

### Edward

- Dataset identification and preparation
- Data cleaning
- Exploratory data analysis
- Investigation of data quality issues
- Dataset visualization and interpretation

### Angel

- Shared preprocessing pipeline
- Logistic Regression implementation
- Odds ratio analysis
- Shared model evaluation
- Final model comparison

### Ziyad

- Random Forest development and implementation.
- Feature engineering, chronological validation, and hyperparameter tuning.
- Model evaluation using ROC-AUC, precision-recall, and cumulative gains analysis.
- Permutation feature importance and premium-removal experiment.
- Decision tree visualization, model comparison, and interpretation of results.

All team members contributed to the development, interpretation, and presentation of the final project.

---

[Previous: Conclusion](Conclusion) | [Home](Home)