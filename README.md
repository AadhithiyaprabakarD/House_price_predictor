# 🏠 House Price Predictor

An end-to-end machine learning project for predicting residential house sale prices using the Ames Housing dataset. The project covers exploratory data analysis, domain-aware preprocessing, model comparison, cross-validation, residual analysis, and an interactive Streamlit web application for real-time predictions.

---

## 📊 Overview

This project builds a regression model to predict `SalePrice` from property characteristics such as overall quality, living area, construction year, basement area, garage capacity, neighborhood, and kitchen quality.

Several regression algorithms were trained and evaluated, with the **Gradient Boosting Regressor** selected as the final model based on its performance on a held-out test set.

The trained model is deployed via an interactive **Streamlit** application, where users can input key house characteristics and receive an estimated sale price instantly.

### Final Model Performance

| Metric | Value |
|---|---:|
| MAE | **$14,637** |
| RMSE | **$25,274** |
| R² Score | **0.9203** |

---

## ✨ Features

- End-to-end machine learning pipeline
- Exploratory data analysis (EDA)
- Domain-aware missing-value handling
- Numerical and categorical feature preprocessing
- One-hot encoding of categorical variables
- Comparison of multiple regression algorithms
- Final model selection: Gradient Boosting
- Hyperparameter experimentation
- 5-fold cross-validation
- Residual and prediction-error analysis
- Interactive Streamlit web application
- CLI prediction script
- Saved trained model and preprocessing pipeline

---

## 📊 Dataset

This project uses the **Ames Housing dataset**, which contains detailed residential property records from Ames, Iowa.

### Dataset Dimensions

- **2,930 houses**
- **82 original columns** (81 features + 1 target)

After removing the identifier columns `Order` and `PID`:

- **79 features** total
  - **36 numerical features**
  - **43 categorical features**
- **1 target variable:** `SalePrice`

### Feature Categories

The dataset captures a wide range of property attributes, including:

- Overall house quality and condition
- Living area and lot size
- Basement characteristics
- Garage characteristics
- Neighborhood
- Kitchen quality
- Construction and remodeling year
- Bathroom counts
- Porches and decks
- Other structural and property details

---

## 🔎 Exploratory Data Analysis

The dataset was analyzed across several dimensions to guide preprocessing and modeling decisions.

### Areas Analyzed

- Missing values
- Duplicate records
- Numerical feature distributions
- Feature correlations
- Outliers
- Neighborhood-level price differences
- Kitchen quality vs. sale price
- Construction period vs. sale price
- Large-house price behavior
- Feature skewness
- Prediction residuals

### Key Findings

`Overall Qual` showed the strongest correlation with `SalePrice`:

```text
Correlation = 0.799
```