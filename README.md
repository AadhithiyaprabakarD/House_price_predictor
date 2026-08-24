# 🏠 House Price Predictor

An end-to-end machine learning project for predicting residential house sale prices using the Ames Housing dataset.

🚀 **[Live Demo](https://housepricepredictor-bydapppkwn6kz5vfsappqmmc.streamlit.app/)**

The project covers exploratory data analysis, domain-aware preprocessing, model comparison, cross-validation, residual analysis, model persistence, and an interactive Streamlit web application for real-time predictions.

---

## 📊 Overview

This project builds a regression model to predict `SalePrice` from property characteristics such as overall quality, living area, construction year, basement area, garage capacity, neighborhood, and kitchen quality.

Several regression algorithms were trained and evaluated, with the **Gradient Boosting Regressor** selected as the final model based on its overall performance on a held-out test set.

The trained model is deployed through an interactive **Streamlit** application where users can enter key house characteristics and receive an estimated sale price.

### Final Model Performance

| Metric | Value |
|---|---:|
| MAE | **$14,637** |
| RMSE | **$25,274** |
| R² Score | **0.9203** |

---

## ✨ Features

- End-to-end machine learning pipeline
- Exploratory Data Analysis (EDA)
- Domain-aware missing-value handling
- Numerical and categorical feature preprocessing
- One-hot encoding of categorical variables
- Comparison of multiple regression algorithms
- Gradient Boosting model selection
- Hyperparameter experimentation
- 5-fold cross-validation
- Residual and prediction-error analysis
- Saved trained model and preprocessing pipeline
- Interactive Streamlit web application
- CLI prediction script

---

## 📊 Dataset

This project uses the **Ames Housing dataset**, which contains detailed residential property records from Ames, Iowa.

### Dataset Dimensions

- **2,930 houses**
- **82 original columns**
- **81 original features**
- **1 target variable:** `SalePrice`

After removing the identifier columns `Order` and `PID`:

- **79 features**
- **36 numerical features**
- **43 categorical features**

### Feature Categories

The dataset contains information about:

- Overall house quality and condition
- Living area and lot size
- Basement characteristics
- Garage characteristics
- Neighborhood
- Kitchen quality
- Construction and remodeling year
- Bathroom counts
- Porches and decks
- Exterior and structural characteristics
- Other property details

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
- Construction year vs. sale price
- Living area vs. sale price
- Feature skewness
- Prediction residuals

### Key Findings

`Overall Qual` showed the strongest correlation with `SalePrice`:

```text
Correlation = 0.799

Other highly correlated numerical features included:

Feature	Correlation with SalePrice
Overall Qual	0.799
Gr Liv Area	0.707
Garage Cars	0.648
Garage Area	0.640
Total Bsmt SF	0.632
1st Flr SF	0.622
Year Built	0.558

The target variable SalePrice was right-skewed:

SalePrice skewness = 1.7435

The analysis also identified several unusual properties and extreme sale prices that contributed to larger prediction errors.

🧹 Data Preprocessing

The preprocessing stage uses domain-aware rules rather than treating every missing value as a generic missing value.

Categorical Missing Values

Missing values were handled according to the meaning of each feature.

For example, missing values in features associated with:

Pool
Garage
Basement
Fireplace
Fence
Alley
Miscellaneous features

can indicate that the corresponding feature does not exist.

These cases were therefore represented using appropriate absence categories such as None.

The single missing Electrical value was filled with:

SBrkr

After preprocessing:

Remaining categorical missing values = 0
Numerical Missing Values

Numerical missing values were handled according to the structural meaning of each feature.

Examples include:

Basement numerical features
Garage-related numerical features
Masonry veneer area
Lot Frontage

Lot Frontage was primarily imputed using neighborhood-level medians. When neighborhood-specific information was unavailable, the global median was used.

The global Lot Frontage median was:

68.0

After preprocessing:

Remaining numerical missing values = 0
🔄 Feature Transformation

Numerical and categorical features were processed separately.

Categorical variables were converted into numerical representations using One-Hot Encoding.

Before encoding:

79 original features

The preprocessing pipeline transformed the features into a larger numerical feature space after encoding.

The saved preprocessing pipeline ensures that the same transformations used during training are also applied during prediction.

🤖 Machine Learning Models

Several regression algorithms were evaluated.

Models Tested
Linear Regression
Random Forest Regressor
Gradient Boosting Regressor
Tuned Gradient Boosting experiment
Log-target Gradient Boosting experiment
Test Set Comparison
Model	MAE	RMSE	R²
Linear Regression	$16,007	$29,615	0.8906
Random Forest	$15,662	$26,577	0.9119
Gradient Boosting	$14,637	$25,274	0.9203
Log-target Gradient Boosting	$14,361	$25,709	0.9176

The original Gradient Boosting model was selected as the final model because it achieved the strongest overall combination of RMSE and R² on the held-out test set.

🏆 Final Model

The final selected model is:

GradientBoostingRegressor
Test Set Performance
MAE  = $14,637.46
RMSE = $25,273.65
R²   = 0.9203
Interpretation

An MAE of approximately $14.6K means that the average absolute prediction error on the held-out test set was around $14,637.

This does not mean that every individual prediction will be within $14,637 of the actual price.

The RMSE is higher than the MAE because larger prediction errors are penalized more heavily.

The R² score of 0.9203 indicates that the model explains approximately 92% of the variation in SalePrice on the held-out test set.

🔬 5-Fold Cross-Validation

5-fold cross-validation was performed to evaluate model stability across different subsets of the data.

Gradient Boosting Cross-Validation
Average CV MAE  = $14,576
Average CV RMSE = $24,218
Average CV R²   = 0.8937
Standard Deviations
MAE std  = $1,499
RMSE std = $6,743
R² std   = 0.0629

The results indicate strong overall performance, although performance varies between folds because different folds contain different distributions of house prices and unusual properties.

📉 Residual Analysis

Residual analysis was performed to understand where the model makes larger prediction errors.

Most predictions were concentrated around the expected actual-price relationship, while larger errors appeared for some unusual properties and extreme price ranges.

One of the largest observed errors was:

Actual	Predicted	Absolute Error
$184,750	$471,699	$286,949

This demonstrates an important limitation of the model:

The model performs strongly for typical properties but can struggle with unusual properties and extreme observations.

🌐 Streamlit Application

The final model was integrated into an interactive Streamlit web application.

The application provides a user-friendly interface for entering important property characteristics.

User Inputs

The application currently accepts 13 key inputs:

Overall Quality
Above Ground Living Area
Year Built
Year Remodeled
Total Basement Area
First Floor Area
Second Floor Area
Garage Cars
Garage Area
Full Bathrooms
Lot Area
Neighborhood
Kitchen Quality

The remaining features are automatically initialized using training-dataset median values for numerical features and mode values for categorical features.

This allows users to generate predictions without manually entering all 79 original features.

Example Input
Overall Quality     = 8
Living Area         = 2,000 sq ft
Year Built          = 2005
Year Remodeled      = 2006
Basement Area       = 1,000 sq ft
First Floor Area    = 1,200 sq ft
Second Floor Area   = 800 sq ft
Garage Cars         = 2
Garage Area         = 500 sq ft
Full Bathrooms      = 2
Lot Area            = 10,000 sq ft
Neighborhood        = NoRidge
Kitchen Quality     = Gd

The application then generates an estimated sale price.

Note: The prediction is an ML-based estimate and not a formal property valuation. Accuracy may vary for unusual properties. Features not explicitly entered by the user are represented using dataset-derived default values.

🖥️ Application Preview

The project includes an interactive Streamlit interface for entering house characteristics and generating an estimated sale price.

Dashboard

Prediction Interface

🗂️ Project Structure
house-price-predictor/
│
├── data/
│   └── AmesHousing.csv
│
├── models/
│   ├── house_price_model.pkl
│   ├── preprocessor.pkl
│   └── feature_names.pkl
│
├── screenshots/
│   ├── dashboard.png
│   └── prediction.png
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── app.py
├── eda.py
├── requirements.txt
├── .gitignore
└── README.md
🧠 Tech Stack
Programming
Python 3
Data Processing
pandas
NumPy
Visualization
matplotlib
seaborn
Machine Learning
scikit-learn
Linear Regression
Random Forest
Gradient Boosting
ColumnTransformer
OneHotEncoder
5-Fold Cross-Validation
Model Persistence
joblib
Web Application
Streamlit
🚀 Getting Started
1. Clone the Repository
git clone https://github.com/AadhithiyaprabakarD/House_price_predictor.git

cd House_price_predictor
2. Create a Virtual Environment
python -m venv .venv

Activate it on Windows:

.venv\Scripts\activate
3. Install Dependencies
pip install -r requirements.txt
4. Add the Dataset

Place the Ames Housing dataset at:

data/AmesHousing.csv
5. Train the Model

If you want to retrain the model:

python src/train.py

The training process saves the trained model and preprocessing artifacts to:

models/
├── house_price_model.pkl
├── preprocessor.pkl
└── feature_names.pkl
6. Run the Streamlit Application
streamlit run app.py

Streamlit will provide a local URL, typically:

http://localhost:8501

Open the URL in your browser.

7. Run the CLI Predictor

The command-line prediction script can be run using:

python src/predict.py
🔍 How It Works
1. Data Loading

The Ames Housing dataset is loaded using pandas.

2. Exploratory Data Analysis

The dataset is analyzed for:

Missing values
Distributions
Correlations
Outliers
Skewness
Relationships between important features and SalePrice
3. Data Preprocessing

Domain-specific rules are used to handle missing values.

Numerical and categorical features are then processed separately.

4. Feature Encoding

Categorical features are transformed using One-Hot Encoding.

5. Train/Test Split

The dataset is divided into training and testing subsets:

80% → Training
20% → Testing
6. Model Training

Multiple regression algorithms are trained and evaluated using MAE, RMSE, and R².

7. Model Selection

Gradient Boosting achieved the strongest overall performance and was selected as the final model.

8. Cross-Validation

5-fold cross-validation is used to evaluate the stability of model performance.

9. Model Persistence

The trained model, preprocessing pipeline, and feature names are saved using joblib.

10. Deployment

The Streamlit application loads the saved model and preprocessing pipeline, processes user inputs, and generates an estimated sale price.

📈 Key EDA Insights
Overall Quality

Overall Qual showed the strongest relationship with SalePrice.

This indicates that overall material and finish quality is one of the most important factors associated with house prices in this dataset.

Living Area

Gr Liv Area showed a strong positive relationship with sale price.

Larger above-ground living areas generally correspond to higher sale prices, although unusual properties can deviate significantly from this pattern.

Neighborhood

Neighborhood has a substantial effect on house prices.

Different neighborhoods exhibit significantly different price distributions.

Kitchen Quality

Higher kitchen-quality ratings are generally associated with higher sale prices.

Construction Year

Later construction years generally correspond to higher sale prices, although construction year alone is not sufficient to explain the final sale price.

🛣️ Future Improvements

Potential improvements include:

More extensive hyperparameter optimization
Additional feature engineering
Total square footage features
House age at time of sale
Quality × size interaction features
Advanced boosting algorithms such as XGBoost, LightGBM, or CatBoost
Prediction intervals and uncertainty estimation
Improved handling of extreme observations
More comprehensive user inputs
Public deployment using Streamlit Community Cloud
Automated model retraining
Model monitoring
⚠️ Limitations

The model should be interpreted as a machine learning prediction system rather than a professional property valuation tool.

Important limitations include:

Some extreme properties are difficult to predict accurately.
Cross-validation performance varies between folds.
The Streamlit application collects 13 important features while using dataset-derived defaults for the remaining features.
Historical housing data may not represent current market conditions.
Actual property prices can depend on factors not captured by the dataset.
📄 License

This project is intended as an educational and portfolio machine learning project.

🙏 Acknowledgments

The Ames Housing dataset was originally developed by Dean De Cock.

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. Journal of Statistics Education, 19(3).

👨‍💻 Project

House Price Prediction using Machine Learning

An end-to-end regression project built with **Python, pandas, NumPy, scikit-learn, Gradient Boosting, and Streamlit.

