import streamlit as st
import joblib
import pandas as pd


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD MODEL AND PREPROCESSOR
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

df = pd.read_csv(
    "data/AmesHousing.csv"
)

X = df.drop(
    columns=["SalePrice", "Order", "PID"]
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        margin-bottom: 25px;
    }

    .prediction-box {
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #ddd;
        margin-top: 20px;
    }

    .prediction-price {
        font-size: 42px;
        font-weight: 700;
    }

    .section-title {
        font-size: 24px;
        font-weight: 600;
        margin-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🏠 House Price Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Estimate residential property prices using a Gradient Boosting '
    'machine learning model trained on the Ames Housing dataset.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🤖 Model Information")

    st.write(
        "Gradient Boosting Regressor"
    )

    st.divider()

    st.metric(
        "R² Score",
        "0.9203"
    )

    st.metric(
        "MAE",
        "$14,637"
    )

    st.metric(
        "RMSE",
        "$25,274"
    )

    st.divider()

    st.caption(
        "The model was evaluated on a held-out test dataset."
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "R² Score",
        "0.9203",
        help="Proportion of SalePrice variation explained by the model."
    )

with col2:
    st.metric(
        "Mean Absolute Error",
        "$14.6K",
        help="Average absolute prediction error on the test set."
    )

with col3:
    st.metric(
        "RMSE",
        "$25.3K",
        help="Penalizes larger prediction errors more heavily."
    )


st.divider()


# ============================================================
# HOUSE DETAILS
# ============================================================

st.subheader("🏡 Property Details")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### 📐 Size & Layout")

    gr_liv_area = st.number_input(
        "Above Ground Living Area (sq ft)",
        min_value=300,
        max_value=6000,
        value=1500,
        step=50
    )

    lot_area = st.number_input(
        "Lot Area (sq ft)",
        min_value=500,
        max_value=100000,
        value=10000,
        step=500
    )

    first_flr_sf = st.number_input(
        "First Floor Area (sq ft)",
        min_value=300,
        max_value=4000,
        value=1000,
        step=50
    )

    second_flr_sf = st.number_input(
        "Second Floor Area (sq ft)",
        min_value=0,
        max_value=3000,
        value=500,
        step=50
    )

    total_bsmt_sf = st.number_input(
        "Total Basement Area (sq ft)",
        min_value=0,
        max_value=4000,
        value=1000,
        step=50
    )

with col2:

    st.markdown("### ⭐ Quality & Condition")

    overall_qual = st.slider(
        "Overall Quality",
        min_value=1,
        max_value=10,
        value=7,
        help="Overall material and finish quality."
    )

    kitchen_qual = st.selectbox(
        "Kitchen Quality",
        ["Ex", "Gd", "TA", "Fa", "Po"],
        index=1
    )

    full_bath = st.number_input(
        "Full Bathrooms",
        min_value=0,
        max_value=5,
        value=2,
        step=1
    )

    year_built = st.number_input(
        "Year Built",
        min_value=1872,
        max_value=2010,
        value=2000,
        step=1
    )

    year_remod = st.number_input(
        "Year Remodeled",
        min_value=1950,
        max_value=2010,
        value=2000,
        step=1
    )


st.subdivider = st.divider()


# ============================================================
# LOCATION & GARAGE
# ============================================================

st.subheader("📍 Location & Garage")

col1, col2 = st.columns(2)

with col1:

    neighborhood = st.selectbox(
        "Neighborhood",
        sorted(
            X["Neighborhood"]
            .dropna()
            .unique()
        )
    )

with col2:

    garage_cars = st.number_input(
        "Garage Capacity (cars)",
        min_value=0,
        max_value=5,
        value=2,
        step=1
    )

    garage_area = st.number_input(
        "Garage Area (sq ft)",
        min_value=0,
        max_value=1500,
        value=400,
        step=50
    )


st.divider()


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🏠 Predict House Price",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # --------------------------------------------------------
    # CREATE DEFAULT HOUSE
    # --------------------------------------------------------

    house = pd.DataFrame(
        columns=feature_names
    )

    house.loc[0] = 0

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns

    for column in numerical_features:

        if column in house.columns:
            house.loc[0, column] = X[column].median()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns

    for column in categorical_features:

        if column in house.columns:
            house.loc[0, column] = X[column].mode()[0]

    # --------------------------------------------------------
    # USER INPUTS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    house_processed = preprocessor.transform(
        house
    )

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    predicted_price = model.predict(
        house_processed
    )[0]

    # --------------------------------------------------------
    # DISPLAY RESULT
    # --------------------------------------------------------

    st.markdown(
        f"""
        <div class="prediction-box">

        <div>Estimated Sale Price</div>

        <div class="prediction-price">
        ${predicted_price:,.2f}
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.success(
        "Prediction generated "
    )

    st.warning(
        "This is an ML-based estimate, not a formal property valuation. "
        "Prediction accuracy can vary for unusual properties."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "House Price Prediction • Ames Housing Dataset • "
    "Gradient Boosting Regression"
)