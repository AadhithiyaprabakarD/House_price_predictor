import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt

import joblib


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import cross_validate, KFold

from sklearn.compose import TransformedTargetRegressor

# Load dataset

df = pd.read_csv("data/AmesHousing.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# Separate features and target

X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# Remove identifier columns

X = X.drop(columns=["Order", "PID"])

print("\nShape after removing identifiers:", X.shape)

# Identify numerical and categorical features

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)

print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)

# ============================================================
# BUILD PREPROCESSING PIPELINE
# ============================================================

# Numerical preprocessing
numerical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)


# Categorical preprocessing
categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# FIT ON TRAINING DATA AND TRANSFORM
# ============================================================

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


print("\nProcessed training shape:",
      X_train_processed.shape)

print("Processed testing shape:",
      X_test_processed.shape)


# ============================================================
# TRAIN BASELINE MODEL - LINEAR REGRESSION
# ============================================================

model = LinearRegression()

model.fit(
    X_train_processed,
    y_train
)

print("\nLinear Regression model trained successfully!")

# ============================================================
# MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test_processed)

print("\nFirst 10 predictions:")
print(y_pred[:10])

# ============================================================
# MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)

print("\nModel Performance")
print("-----------------------------")
print(f"MAE :  {mae:.2f}")
print(f"RMSE:  {rmse:.2f}")
print(f"R²  :  {r2:.4f}")


# ============================================================
# RANDOM FOREST REGRESSION
# ============================================================

rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train_processed,
    y_train
)

print("\nRandom Forest model trained successfully!")


# Random Forest predictions

rf_pred = rf_model.predict(
    X_test_processed
)

# Random Forest evaluation

rf_mae = mean_absolute_error(
    y_test,
    rf_pred
)

rf_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        rf_pred
    )
)

rf_r2 = r2_score(
    y_test,
    rf_pred
)

print("\nRandom Forest Performance")
print("-----------------------------")
print(f"MAE :  {rf_mae:.2f}")
print(f"RMSE:  {rf_rmse:.2f}")
print(f"R²  :  {rf_r2:.4f}")

# ============================================================
# RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

feature_names = preprocessor.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 20 Important Features:")
print(
    feature_importance.head(20).to_string(index=False)
)

# ============================================================
# GRADIENT BOOSTING REGRESSION
# ============================================================

gb_model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

gb_model.fit(
    X_train_processed,
    y_train
)

print("\nGradient Boosting model trained successfully!")

# Gradient Boosting predictions

gb_pred = gb_model.predict(
    X_test_processed
)

# Gradient Boosting evaluation

gb_mae = mean_absolute_error(
    y_test,
    gb_pred
)

gb_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        gb_pred
    )
)

gb_r2 = r2_score(
    y_test,
    gb_pred
)

print("\nGradient Boosting Performance")
print("-----------------------------")
print(f"MAE :  {gb_mae:.2f}")
print(f"RMSE:  {gb_rmse:.2f}")
print(f"R²  :  {gb_r2:.4f}")

# ============================================================
# TUNED GRADIENT BOOSTING REGRESSION
# ============================================================

tuned_gb_model = GradientBoostingRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=3,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

tuned_gb_model.fit(
    X_train_processed,
    y_train
)

print("\nTuned Gradient Boosting model trained successfully!")

# ============================================================
# TUNED GRADIENT BOOSTING REGRESSION
# ============================================================

tuned_gb_model = GradientBoostingRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=3,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

tuned_gb_model.fit(
    X_train_processed,
    y_train
)

print("\nTuned Gradient Boosting model trained successfully!")

# Tuned Gradient Boosting predictions

tuned_gb_pred = tuned_gb_model.predict(
    X_test_processed
)

# ============================================================
# TUNED GRADIENT BOOSTING EVALUATION
# ============================================================

tuned_gb_mae = mean_absolute_error(
    y_test,
    tuned_gb_pred
)

tuned_gb_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        tuned_gb_pred
    )
)

tuned_gb_r2 = r2_score(
    y_test,
    tuned_gb_pred
)

print("\nTuned Gradient Boosting Performance")
print("--------------------------------------")
print(f"MAE :  {tuned_gb_mae:.2f}")
print(f"RMSE:  {tuned_gb_rmse:.2f}")
print(f"R²  :  {tuned_gb_r2:.4f}")

# ============================================================
# RESIDUAL ANALYSIS
# ============================================================

residuals = y_test - gb_pred

print("\nResidual Statistics")
print("-----------------------------")
print(f"Mean residual: {residuals.mean():.2f}")
print(f"Minimum residual: {residuals.min():.2f}")
print(f"Maximum residual: {residuals.max():.2f}")

# ============================================================
# LARGEST PREDICTION ERRORS
# ============================================================

error_analysis = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": gb_pred,
    "Residual": residuals.values
})

error_analysis["Absolute_Error"] = (
    error_analysis["Residual"].abs()
)

error_analysis = error_analysis.sort_values(
    by="Absolute_Error",
    ascending=False
)

print("\nTop 10 Largest Prediction Errors:")
print(
    error_analysis.head(10).to_string(index=False)
)

# ============================================================
# ACTUAL VS PREDICTED PRICES
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    gb_pred,
    alpha=0.6
)

# Perfect prediction line
min_price = min(y_test.min(), gb_pred.min())
max_price = max(y_test.max(), gb_pred.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--"
)

plt.xlabel("Actual Sale Price")
plt.ylabel("Predicted Sale Price")
plt.title("Actual vs Predicted House Prices")

plt.tight_layout()
plt.show()

# ============================================================
# RESIDUAL PLOT
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    gb_pred,
    residuals,
    alpha=0.6
)

# Zero-error reference line
plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Sale Price")
plt.ylabel("Residual")
plt.title("Residual Plot")

plt.tight_layout()
plt.show()

# ============================================================
# 5-FOLD CROSS-VALIDATION
# ============================================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = cross_validate(
    gb_model,
    X_train_processed,
    y_train,
    cv=cv,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    },
    n_jobs=-1
)

cv_mae = -cv_results["test_MAE"]
cv_rmse = -cv_results["test_RMSE"]
cv_r2 = cv_results["test_R2"]

print("\n5-Fold Cross-Validation Results")
print("--------------------------------")

print("MAE for each fold:")
print(cv_mae)

print("\nRMSE for each fold:")
print(cv_rmse)

print("\nR² for each fold:")
print(cv_r2)

print("\nAverage CV MAE :", cv_mae.mean())
print("Average CV RMSE:", cv_rmse.mean())
print("Average CV R²  :", cv_r2.mean())

print("\nStandard Deviation")
print("-----------------------------")
print("MAE std :", cv_mae.std())
print("RMSE std:", cv_rmse.std())
print("R² std  :", cv_r2.std())

# ============================================================
# CHECK SALE PRICE DISTRIBUTION ACROSS FOLDS
# ============================================================

for fold, (_, val_index) in enumerate(
    cv.split(X_train_processed, y_train),
    start=1
):
    fold_prices = y_train.iloc[val_index]

    print(f"\nFold {fold} SalePrice Statistics")
    print("--------------------------------")
    print(f"Count : {len(fold_prices)}")
    print(f"Mean  : {fold_prices.mean():.2f}")
    print(f"Median: {fold_prices.median():.2f}")
    print(f"Min   : {fold_prices.min():.2f}")
    print(f"Max   : {fold_prices.max():.2f}")


# ============================================================
# LOG-TARGET GRADIENT BOOSTING
# ============================================================

log_gb_model = TransformedTargetRegressor(
    regressor=GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),
    func=np.log1p,
    inverse_func=np.expm1
)

log_gb_model.fit(
    X_train_processed,
    y_train
)

print("\nLog-target Gradient Boosting model trained successfully!")


# ============================================================
# LOG-TARGET MODEL PREDICTIONS
# ============================================================

log_gb_pred = log_gb_model.predict(
    X_test_processed
)

print("\nFirst 10 log-target predictions:")
print(log_gb_pred[:10])

# ============================================================
# LOG-TARGET MODEL EVALUATION
# ============================================================

log_gb_mae = mean_absolute_error(
    y_test,
    log_gb_pred
)

log_gb_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        log_gb_pred
    )
)

log_gb_r2 = r2_score(
    y_test,
    log_gb_pred
)

print("\nLog-target Gradient Boosting Performance")
print("------------------------------------------")
print(f"MAE :  {log_gb_mae:.2f}")
print(f"RMSE:  {log_gb_rmse:.2f}")
print(f"R²  :  {log_gb_r2:.4f}")


# ============================================================
# 5-FOLD CROSS-VALIDATION - LOG-TARGET MODEL
# ============================================================

log_cv_results = cross_validate(
    log_gb_model,
    X_train_processed,
    y_train,
    cv=cv,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    },
    n_jobs=-1
)

log_cv_mae = -log_cv_results["test_MAE"]
log_cv_rmse = -log_cv_results["test_RMSE"]
log_cv_r2 = log_cv_results["test_R2"]

print("\n5-Fold CV - Log-target Gradient Boosting")
print("------------------------------------------")

print("MAE for each fold:")
print(log_cv_mae)

print("\nRMSE for each fold:")
print(log_cv_rmse)

print("\nR² for each fold:")
print(log_cv_r2)

print("\nAverage CV MAE :", log_cv_mae.mean())
print("Average CV RMSE:", log_cv_rmse.mean())
print("Average CV R²  :", log_cv_r2.mean())

print("\nStandard Deviation")
print("-----------------------------")
print("MAE std :", log_cv_mae.std())
print("RMSE std:", log_cv_rmse.std())
print("R² std  :", log_cv_r2.std())

# Save the original feature names
joblib.dump(
    X.columns.tolist(),
    "models/feature_names.pkl"
)

# ============================================================
# SAVE FINAL MODEL, PREPROCESSOR AND FEATURE NAMES
# ============================================================

import joblib

joblib.dump(
    gb_model,
    "models/house_price_model.pkl"
)

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

joblib.dump(
    X.columns.tolist(),
    "models/feature_names.pkl"
)

print("\nFinal model saved successfully!")
print("Preprocessor saved successfully!")
print("Feature names saved successfully!")