import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("data/AmesHousing.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# ============================================================
# 3. REMOVE IDENTIFIER COLUMNS
# ============================================================

X = X.drop(columns=["Order", "PID"])

print("\nShape after removing identifiers:", X.shape)


# ============================================================
# 4. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ============================================================

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

print("\nNumber of numerical features:", len(numerical_features))
print("Number of categorical features:", len(categorical_features))

print("\nCategorical features:")
print(list(categorical_features))


# ============================================================
# 5. INITIAL MISSING VALUE CHECK
# ============================================================

missing_values = X.isnull().sum()

missing_values = (
    missing_values[
        missing_values > 0
    ]
    .sort_values(ascending=False)
)

print("\nMissing values before preprocessing:")
print(missing_values)


# ============================================================
# 6. HANDLE STRUCTURAL CATEGORICAL MISSING VALUES
# ============================================================
# Missing means that the feature does not exist.
# Example: NaN in Pool QC means the house has no pool.

none_categories = [
    "Alley",
    "Mas Vnr Type",
    "Bsmt Qual",
    "Bsmt Cond",
    "Bsmt Exposure",
    "BsmtFin Type 1",
    "BsmtFin Type 2",
    "Fireplace Qu",
    "Garage Type",
    "Garage Finish",
    "Garage Qual",
    "Garage Cond",
    "Pool QC",
    "Fence",
    "Misc Feature"
]

for column in none_categories:
    X[column] = X[column].fillna("None")

print("\nStructural categorical missing values handled.")


# ============================================================
# 7. HANDLE REMAINING CATEGORICAL MISSING VALUES
# ============================================================
# For unknown categorical values, use the most common category.

for column in categorical_features:

    if X[column].isnull().sum() > 0:

        mode_value = X[column].mode()[0]

        X[column] = X[column].fillna(mode_value)

        print(
            f"{column}: missing values filled with '{mode_value}'"
        )


# Verify categorical missing values

remaining_categorical_missing = X[
    categorical_features
].isnull().sum()

remaining_categorical_missing = (
    remaining_categorical_missing[
        remaining_categorical_missing > 0
    ]
)

print("\nRemaining categorical missing values:")
print(remaining_categorical_missing)


# ============================================================
# 8. HANDLE MASONRY VENEER AREA
# ============================================================
# Missing means the house has no masonry veneer.

X["Mas Vnr Area"] = X["Mas Vnr Area"].fillna(0)

print(
    "\nMas Vnr Area missing values:",
    X["Mas Vnr Area"].isnull().sum()
)


# ============================================================
# 9. HANDLE BASEMENT NUMERICAL FEATURES
# ============================================================
# Missing means the house has no basement.

basement_numeric = [
    "BsmtFin SF 1",
    "BsmtFin SF 2",
    "Bsmt Unf SF",
    "Total Bsmt SF",
    "Bsmt Full Bath",
    "Bsmt Half Bath"
]

for column in basement_numeric:
    X[column] = X[column].fillna(0)

print("\nBasement numerical missing values handled.")

print("\nRemaining basement numerical missing values:")
print(X[basement_numeric].isnull().sum())


# ============================================================
# 10. HANDLE LOT FRONTAGE
# ============================================================
# Use neighborhood median.
# If neighborhood median is unavailable,
# use the global median.

neighborhood_median = (
    X.groupby("Neighborhood")["Lot Frontage"]
    .transform("median")
)

global_median = X["Lot Frontage"].median()

X["Lot Frontage"] = X["Lot Frontage"].fillna(
    neighborhood_median
)

X["Lot Frontage"] = X["Lot Frontage"].fillna(
    global_median
)

print(
    "\nGlobal Lot Frontage median:",
    global_median
)

print(
    "Remaining Lot Frontage missing values:",
    X["Lot Frontage"].isnull().sum()
)


# ============================================================
# 11. HANDLE GARAGE YEAR BUILT
# ============================================================
# If there is no garage:
#     Garage Yr Blt = 0
#
# If a garage exists but its year is missing:
#     use median year for that garage type.

no_garage = X["Garage Type"] == "None"

X.loc[
    no_garage & X["Garage Yr Blt"].isnull(),
    "Garage Yr Blt"
] = 0


for garage_type in X["Garage Type"].dropna().unique():

    mask = (
        (X["Garage Type"] == garage_type)
        & (X["Garage Yr Blt"].isnull())
    )

    if mask.any():

        garage_median = X.loc[
            X["Garage Type"] == garage_type,
            "Garage Yr Blt"
        ].median()

        X.loc[
            mask,
            "Garage Yr Blt"
        ] = garage_median


print(
    "\nRemaining Garage Yr Blt missing values:",
    X["Garage Yr Blt"].isnull().sum()
)


# ============================================================
# 12. HANDLE GARAGE CARS AND GARAGE AREA
# ============================================================
# If a garage exists but these values are missing,
# use the median for that garage type.

garage_numeric = [
    "Garage Cars",
    "Garage Area"
]

for column in garage_numeric:

    for garage_type in X["Garage Type"].dropna().unique():

        mask = (
            (X["Garage Type"] == garage_type)
            & (X[column].isnull())
        )

        if mask.any():

            garage_median = X.loc[
                X["Garage Type"] == garage_type,
                column
            ].median()

            X.loc[
                mask,
                column
            ] = garage_median


print(
    "\nRemaining Garage Cars missing values:",
    X["Garage Cars"].isnull().sum()
)

print(
    "Remaining Garage Area missing values:",
    X["Garage Area"].isnull().sum()
)


# ============================================================
# 13. FINAL NUMERICAL MISSING VALUE CHECK
# ============================================================

remaining_numerical_missing = (
    X[numerical_features].isnull().sum()
)

remaining_numerical_missing = (
    remaining_numerical_missing[
        remaining_numerical_missing > 0
    ]
)

print("\nFinal numerical missing values:")
print(remaining_numerical_missing)


# ============================================================
# 14. ONE-HOT ENCODING
# ============================================================

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)


# Apply encoder to categorical columns.
# Numerical columns are passed through unchanged.

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            encoder,
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ============================================================
# 15. TRANSFORM DATA
# ============================================================

X_transformed = preprocessor.fit_transform(X)

print("\nOriginal feature shape:", X.shape)

print(
    "Transformed feature shape:",
    X_transformed.shape
)


# ============================================================
# 16. GET FEATURE NAMES
# ============================================================

feature_names = (
    preprocessor.get_feature_names_out()
)

print(
    "\nNumber of features after encoding:"
)

print(len(feature_names))

print(
    "\nFirst 20 transformed feature names:"
)

print(feature_names[:20])