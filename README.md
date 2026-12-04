# Chronic Kidney Disease Classification

This Jupyter notebook compares six classifiers for predicting chronic kidney disease (CKD) from tabular clinical data. It also evaluates hyperparameter tuning, soft voting, and stacking.

## Files

- [chronic_kidney_disease_classification.ipynb](chronic_kidney_disease_classification.ipynb) contains the data exploration, model training, and evaluation.
- [kidney_disease.csv](kidney_disease.csv) contains 400 records with 24 predictors, a record ID, and a binary target. After trimming label whitespace, 250 records are labeled CKD and 150 are labeled non-CKD. The predictors contain 1,012 missing values after normalizing blank and question-mark entries. The dataset is documented by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/336/chronic%2Bkidney%2Bdisease).

Download the CSV from [Chronic Kidney Disease on Kaggle](https://www.kaggle.com/datasets/mansoordaku/ckdisease?resource=download).

## Run locally

From the repository root, use Python 3.12 and install the notebook dependencies in a virtual environment.

```sh
python -m venv .venv
```

Activate it with `./.venv/Scripts/Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux, then run:

```sh
python -m pip install jupyterlab "pandas>=2.2" matplotlib "scikit-learn>=1.4" imbalanced-learn
python -m jupyter lab
```

Open the notebook and choose **Restart Kernel and Run All Cells**. Keep the CSV in the same directory as the notebook.

## Workflow

1. Normalize whitespace and missing-value markers, convert numeric columns, and check for duplicate records without using the ID.
2. Make a stratified 70% training, 15% validation, and 15% test split.
3. Compare logistic regression, decision tree, random forest, SVM, KNN, and gradient boosting. Tune the top baseline using three-fold training cross-validation, then compare it with voting and stacking.
4. Repeat the comparison on the same split using median imputation and one-hot encoding only. The full workflow also uses feature selection, scaling, and SMOTE. Each pipeline learns its preprocessing on the training data for each fit.
5. Rank models by validation F1, then recall and ROC-AUC. Evaluate each workflow’s winner on the held-out test set and report its confusion matrix and missed CKD cases.

The dataset and test split are small. The performance estimates apply to this experiment, and further validation would be needed for clinical use. Standard SMOTE in the full workflow can interpolate between ordinal-encoded categories.
