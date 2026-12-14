# Bank Customer Churn Prediction

## Overview

This project focuses on predicting whether a bank customer is likely to leave the bank using machine learning classification algorithms.

The objective is to identify customers who are at risk of churning by analysing customer demographics, account details, and banking activity.

## Dataset

The project uses the **Churn Modelling** dataset, containing 10,000 customer records and 14 columns.

The target variable is `Exited`:
- `0` – Customer will not exit.
- `1` – Customer will exit.

The dataset contains customer information such as credit score, geography, gender, age, tenure, account balance, number of products, credit card ownership, and activity status.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Joblib

## Project Workflow

1. **Data Understanding and Cleaning:** Examined dataset structure, missing values, duplicates, and unique values. Removed unnecessary columns such as RowNumber, CustomerId, and Surname.

2. **Exploratory Data Analysis (EDA):** Analysed customer demographics, age distribution, gender distribution, and target class distribution.

3. **Data Preprocessing:** Separated features and target variables and performed an 80:20 stratified train-test split.

4. **Feature Encoding:** Applied One-Hot Encoding to categorical features such as Gender and Geography.

5. **Handling Class Imbalance:** Used SMOTE (Synthetic Minority Over-sampling Technique) to balance the training dataset.

6. **Feature Selection:** Selected four features:
   - Age
   - Geography_Germany
   - IsActiveMember
   - Balance

7. **Baseline Model Building:** Trained and evaluated three classification models:
   - Decision Tree Classifier
   - Random Forest Classifier
   - XGBoost Classifier

8. **Model Comparison:** Compared models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

9. **Hyperparameter Tuning:** Applied RandomizedSearchCV with 5-fold cross-validation, using Recall as the scoring metric.

10. **Model Saving:** Saved the tuned XGBoost model using Joblib and demonstrated loading it for prediction.

## Model Performance

Baseline model comparison:

| Model | Accuracy | Recall | ROC-AUC |
|---|---:|---:|---:|
| Decision Tree | 73.35% | 55.53% | 0.6513 |
| Random Forest | 74.35% | 55.04% | 0.7409 |
| XGBoost | 78.65% | 58.23% | 0.7851 |

**XGBoost** achieved the best baseline performance and was selected for hyperparameter tuning.

### Hyperparameter Tuning Results

The tuned XGBoost model achieved:

- Accuracy: 77.00%
- Recall: 55.77%
- ROC-AUC: 0.7691

Hyperparameter tuning did not improve performance over the baseline XGBoost model in this experiment.

## Conclusion

This project demonstrates a machine learning workflow for predicting bank customer churn, covering exploratory data analysis, data preprocessing, class imbalance handling, feature selection, model comparison, and hyperparameter tuning.

XGBoost provided the best baseline results among the three evaluated classifiers. The project also demonstrates saving and loading a trained machine learning model for future predictions.
