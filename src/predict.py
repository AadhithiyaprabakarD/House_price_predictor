import joblib
import pandas as pd


# ============================================================
# LOAD MODEL, PREPROCESSOR AND FEATURE NAMES
# ============================================================

model = joblib.load(
    "models/house_price_model.pkl"
)

preprocessor = joblib.load(
    "models/preprocessor.pkl"
)

feature_names = joblib.load(
    "models/feature_names.pkl"
)

print("House Price Prediction")
print("=" * 40)


# ============================================================
# GET USER INPUT
# ============================================================

overall_qual = int(
    input("Overall Quality (1-10): ")
)

gr_liv_area = float(
    input("Above Ground Living Area (sq ft): ")
)

year_built = int(
    input("Year Built: ")
)

year_remod = int(
    input("Year Remodeled: ")
)

total_bsmt_sf = float(
    input("Total Basement Area (sq ft): ")
)

first_flr_sf = float(
    input("First Floor Area (sq ft): ")
)

second_flr_sf = float(
    input("Second Floor Area (sq ft): ")
)

garage_cars = float(
    input("Garage Cars: ")
)

garage_area = float(
    input("Garage Area (sq ft): ")
)

full_bath = int(
    input("Full Bathrooms: ")
)

lot_area = float(
    input("Lot Area (sq ft): ")
)

neighborhood = input(
    "Neighborhood: "
)

kitchen_qual = input(
    "Kitchen Quality (Ex/Gd/TA/Fa): "
)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(
    "data/AmesHousing.csv"
)

X = df.drop(
    columns=["SalePrice", "Order", "PID"]
)


# ============================================================
# CREATE DATA-DRIVEN DEFAULT HOUSE
# ============================================================

# Start with one empty row containing all required features
house = pd.DataFrame(
    columns=feature_names
)


# Fill numerical features with training-data medians
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

for column in numerical_features:
    if column in house.columns:
        house.loc[0, column] = X[column].median()


# Fill categorical features with most frequent values
categorical_features = X.select_dtypes(
    include=["object"]
).columns

for column in categorical_features:
    if column in house.columns:
        house.loc[0, column] = X[column].mode()[0]

# ============================================================
# SET USER-PROVIDED FEATURES
# ============================================================

house["Overall Qual"] = overall_qual
house["Gr Liv Area"] = gr_liv_area
house["Year Built"] = year_built
house["Year Remod/Add"] = year_remod
house["Total Bsmt SF"] = total_bsmt_sf
house["1st Flr SF"] = first_flr_sf
house["2nd Flr SF"] = second_flr_sf
house["Garage Cars"] = garage_cars
house["Garage Area"] = garage_area
house["Full Bath"] = full_bath
house["Lot Area"] = lot_area
house["Neighborhood"] = neighborhood
house["Kitchen Qual"] = kitchen_qual


# ============================================================
# PREPROCESS INPUT
# ============================================================

house_processed = preprocessor.transform(
    house
)


# ============================================================
# PREDICT PRICE
# ============================================================

predicted_price = model.predict(
    house_processed
)[0]


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 40)
print("PREDICTION RESULT")
print("=" * 40)

print(
    f"Predicted House Price: "
    f"${predicted_price:,.2f}"
)

print("=" * 40)