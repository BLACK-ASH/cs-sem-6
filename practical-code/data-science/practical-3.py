import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

data = {
    "product": [
        "Apple_Juice",
        "Banana_Smoothie",
        "Orange_Jam",
        "Grape_Jelly",
        "Kiwi_Parfait",
        "Mango_Chutney",
        "Pineapple_Sorbet",
        "Strawberry_Yogurt",
        "Blueberry_Pie",
        "Cherry_Salsa",
    ],
    "category": [
        "Apple",
        "Banana",
        "Orange",
        "Grape",
        "Kiwi",
        "Mango",
        "Pineapple",
        "Strawberry",
        "Blueberry",
        "Cherry",
    ],
    "sales": [1200, 1700, 2200, 1400, 2000, 1000, 1500, 1800, 1300, 1600],
    "cost": [600, 850, 1100, 700, 1000, 500, 750, 900, 650, 800],
    "profit": [600, 850, 1100, 700, 1000, 500, 750, 900, 650, 800],
}

df = pd.DataFrame(data)
print(f"Original Dataset \n {df}")

numeric_columns = ["sales", "cost", "profit"]

scaler_standardization = StandardScaler()
scaler_normalization = MinMaxScaler()

df_scaled_standardized = pd.DataFrame(
    scaler_standardization.fit_transform(df[numeric_columns]), columns=numeric_columns
)
df_scaled_normalized = pd.DataFrame(
    scaler_normalization.fit_transform(df[numeric_columns]), columns=numeric_columns
)

df_scaled = pd.concat(
    [df_scaled_standardized, df.drop(numeric_columns, axis=1)], axis=1
)

print(f"Dataset after Feature Scaling \n {df_scaled}")

categorical_columns = ["product", "category"]

preprocessor = ColumnTransformer(
    transformers=[("categorical", OneHotEncoder(), categorical_columns)],
    remainder="passthrough",
)

df_dummified = pd.DataFrame(preprocessor.fit_transform(df))

print(f"Dataset after Feature Dummification \n {df_dummified}")
