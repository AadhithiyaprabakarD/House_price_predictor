import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data/AmesHousing.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nNumber of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nDataset Information:")
df.info()

# Calculate missing values
missing_count = df.isnull().sum()

# Calculate missing percentage
missing_percentage = (missing_count / len(df)) * 100

# Create a summary table
missing_summary = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing Percentage": missing_percentage
})

# Keep only columns that contain missing values
missing_summary = missing_summary[
    missing_summary["Missing Count"] > 0
]

# Sort from most missing to least missing
missing_summary = missing_summary.sort_values(
    by="Missing Count",
    ascending=False
)

print("\nMissing Value Summary:")
print(missing_summary)

print("\nPool QC value counts:")
print(df["Pool QC"].value_counts(dropna=False))

print("\nMisc Feature value counts:")
print(df["Misc Feature"].value_counts(dropna=False))

print("\nAlley value counts:")
print(df["Alley"].value_counts(dropna=False))

print("\nFence value counts:")
print(df["Fence"].value_counts(dropna=False))

print("\nFireplace Qu value counts:")
print(df["Fireplace Qu"].value_counts(dropna=False))

print("\nMas Vnr Type value counts:")
print(df["Mas Vnr Type"].value_counts(dropna=False))


basement_columns = [
    "Bsmt Qual",
    "Bsmt Cond",
    "Bsmt Exposure",
    "BsmtFin Type 1",
    "BsmtFin Type 2",
    "BsmtFin SF 1",
    "BsmtFin SF 2",
    "Bsmt Unf SF",
    "Total Bsmt SF",
    "Bsmt Full Bath",
    "Bsmt Half Bath"
]

print("\nBasement Missing Values:")
print(df[basement_columns].isnull().sum())

garage_columns = [
    "Garage Type",
    "Garage Yr Blt",
    "Garage Finish",
    "Garage Cars",
    "Garage Area",
    "Garage Qual",
    "Garage Cond"
]

print("\nGarage Missing Values:")
print(df[garage_columns].isnull().sum())


print("\nRows with missing Garage Cars or Garage Area:")

garage_missing_rows = df[
    df["Garage Cars"].isnull() |
    df["Garage Area"].isnull()
]

print(
    garage_missing_rows[
        [
            "Garage Type",
            "Garage Yr Blt",
            "Garage Finish",
            "Garage Cars",
            "Garage Area",
            "Garage Qual",
            "Garage Cond",
            "SalePrice"
        ]
    ]
)


numerical_missing = df.select_dtypes(include="number").isnull().sum()

print("\nNumerical columns with missing values:")
print(numerical_missing[numerical_missing > 0])

print("\nLot Frontage statistics:")
print(df["Lot Frontage"].describe())

plt.figure(figsize=(10, 5))

plt.boxplot(df["Lot Frontage"].dropna())

plt.ylabel("Lot Frontage")
plt.title("Distribution of Lot Frontage")

plt.show()

Q1 = df["Lot Frontage"].quantile(0.25)
Q3 = df["Lot Frontage"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

outliers = df[
    (df["Lot Frontage"] < lower_bound) |
    (df["Lot Frontage"] > upper_bound)
]

print("Number of potential outliers:", len(outliers))


mas_vnr_missing = df[df["Mas Vnr Area"].isnull()]

print("Number of rows with missing Mas Vnr Area:",
      len(mas_vnr_missing))

print("\nMas Vnr Type for these rows:")
print(mas_vnr_missing["Mas Vnr Type"].value_counts(dropna=False))

basement_missing_rows = df[
    df["BsmtFin SF 1"].isnull() |
    df["BsmtFin SF 2"].isnull() |
    df["Bsmt Unf SF"].isnull() |
    df["Total Bsmt SF"].isnull() |
    df["Bsmt Full Bath"].isnull() |
    df["Bsmt Half Bath"].isnull()
]

print("Rows with missing basement numerical values:")

print(
    basement_missing_rows[
        [
            "Bsmt Qual",
            "Bsmt Cond",
            "Bsmt Exposure",
            "BsmtFin Type 1",
            "BsmtFin SF 1",
            "BsmtFin Type 2",
            "BsmtFin SF 2",
            "Bsmt Unf SF",
            "Total Bsmt SF",
            "Bsmt Full Bath",
            "Bsmt Half Bath",
            "SalePrice"
        ]
    ]
)


print("\nMissing Electrical row:")

electrical_missing = df[df["Electrical"].isnull()]

print(
    electrical_missing[
        [
            "Electrical",
            "Central Air",
            "Heating",
            "SalePrice"
        ]
    ]
)


print("\nDuplicate rows:", df.duplicated().sum())

print("\nUnique Order values:", df["Order"].nunique())

print("Unique PID values:", df["PID"].nunique())

#Actual EDA

print("\nSalePrice Statistics:")
print(df["SalePrice"].describe())

plt.figure(figsize=(10, 6))
plt.hist(df["SalePrice"], bins=50)
plt.xlabel("Sale Price")
plt.ylabel("Number of Houses")
plt.title("Distribution of Sale Prices")
plt.show()

plt.figure(figsize=(10, 5))
plt.boxplot(df["SalePrice"])
plt.ylabel("Sale Price")
plt.title("Boxplot of Sale Prices")
plt.show()

# Select numerical columns
numerical_columns = df.select_dtypes(include="number").columns

print("\nNumber of numerical columns:", len(numerical_columns))

# Calculate correlations with SalePrice
correlation_with_price = (
    df[numerical_columns]
    .corr()["SalePrice"]
    .sort_values(ascending=False)
)

print("\nCorrelation with SalePrice:")
print(correlation_with_price)

#Overall Quality vs Sale price 

plt.figure(figsize=(10, 6))

df.boxplot(
    column="SalePrice",
    by="Overall Qual"
)

plt.xlabel("Overall Quality")
plt.ylabel("Sale Price")
plt.title("Sale Price by Overall Quality")

plt.suptitle("")

plt.show()

#Gr liv area vs Sale price scatter plot comparison 

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Gr Liv Area"],
    df["SalePrice"],
    alpha=0.5
)

plt.xlabel("Above Ground Living Area (sq ft)")
plt.ylabel("Sale Price")
plt.title("Living Area vs Sale Price")

plt.show()

#Investigating the outliers 

large_houses = df[df["Gr Liv Area"] > 4000]

print("\nHouses with Gr Liv Area > 4000 sq ft:")
print(
    large_houses[
        [
            "Gr Liv Area",
            "Overall Qual",
            "Overall Cond",
            "Neighborhood",
            "Year Built",
            "SalePrice"
        ]
    ]
)


large_houses = df[df["Gr Liv Area"] > 4000].copy()

large_houses["Price_per_SqFt"] = (
    large_houses["SalePrice"] / large_houses["Gr Liv Area"]
)

print("\nLarge houses with price per square foot:")
print(
    large_houses[
        [
            "Gr Liv Area",
            "Neighborhood",
            "Overall Qual",
            "SalePrice",
            "Price_per_SqFt"
        ]
    ]
)

print("\nEdwards Neighborhood Statistics:")

edwards = df[df["Neighborhood"] == "Edwards"]

print(
    edwards[
        ["Gr Liv Area", "Overall Qual", "SalePrice"]
    ].describe()
)

#Comparing with the neighbourhood

print("\nAverage Sale Price by Neighborhood:")

neighborhood_price = (
    df.groupby("Neighborhood")["SalePrice"]
      .mean()
      .sort_values(ascending=False)
)

print(neighborhood_price)

plt.figure(figsize=(12, 8))

neighborhood_price.sort_values().plot(kind="barh")

plt.xlabel("Average Sale Price")
plt.ylabel("Neighborhood")
plt.title("Average Sale Price by Neighborhood")

plt.show()

neighborhood_counts = df["Neighborhood"].value_counts()

print("\nNumber of houses in each neighborhood:")
print(neighborhood_counts)

#Identifying by Kitchen Quality 

kitchen_price = (
    df.groupby("Kitchen Qual")["SalePrice"]
    .mean()
    .sort_values(ascending = False)
)


print("\nAverage Sale Price by Kitchen Quality:")
print(kitchen_price)

plt.figure(figsize=(8, 5))

kitchen_price.sort_values().plot(kind="barh")

plt.xlabel("Average Sale Price")
plt.ylabel("Kitchen Quality")
plt.title("Average Sale Price by Kitchen Quality")

plt.show()


#Year built vs Sale Price 

# Year Built vs SalePrice

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Year Built"],
    df["SalePrice"],
    alpha=0.5
)

plt.xlabel("Year Built")
plt.ylabel("Sale Price")
plt.title("Year Built vs Sale Price")

plt.show()

df["Year_Group"] = pd.cut(
    df["Year Built"],
    bins=[1871, 1899, 1909, 1919, 1929, 1939, 1949,
          1959, 1969, 1979, 1989, 1999, 2010],
    labels=[
        "1890s", "1900s", "1910s", "1920s", "1930s",
        "1940s", "1950s", "1960s", "1970s", "1980s",
        "1990s", "2000s"
    ]
)

year_group_price = (
    df.groupby("Year_Group", observed=False)["SalePrice"]
      .mean()
)

print("\nAverage Sale Price by Construction Period:")
print(year_group_price)

print("\nYear Built range:")
print("Minimum:", df["Year Built"].min())
print("Maximum:", df["Year Built"].max())

#Correlation matrix -> this is done for several multiple features which have positive relationship with the sale price in the house model

# Correlation matrix for numerical features

correlation_matrix = df[numerical_columns].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

#Visualizing using a heatmap using seaborn 

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Heatmap of Numerical Features")
plt.show()

#Numerical Feature distributions 
#Before we complete our EDA we want to transform the heavily skewed features for better efficiency 

# Check skewness of numerical features

skewness = df[numerical_columns].skew().sort_values(ascending=False)

print("\nSkewness of numerical features:")
print(skewness)

# Display highly skewed numerical features

highly_skewed = skewness[abs(skewness) > 1]

print("\nHighly skewed numerical features:")
print(highly_skewed)

print("\nSalePrice skewness:")
print(df["SalePrice"].skew())