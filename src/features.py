"""src/features.py

Feature engineering and preprocessing pipelines for the AIML Clickstream project.

Exposes:
- feature_engineer(df): returns df with derived features
- build_preprocessor(numeric_cols, categorical_cols): returns a sklearn ColumnTransformer
"""
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import pandas as pd
import numpy as np

def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from raw clickstream fields."""
    df = df.copy()
    # ensure required columns exist
    for col in ['visit_count', 'pages_viewed', 'avg_time_on_page']:
        if col not in df.columns:
            df[col] = 0
    # derived features
    df['pages_per_visit'] = df['pages_viewed'] / df['visit_count'].replace(0, 1)
    df['time_per_page'] = df['avg_time_on_page'] / df['pages_viewed'].replace(0, 1)
    # clip and fill
    df['pages_per_visit'].replace([np.inf, -np.inf], 0, inplace=True)
    df['time_per_page'].replace([np.inf, -np.inf], 0, inplace=True)
    df['pages_per_visit'].fillna(0, inplace=True)
    df['time_per_page'].fillna(0, inplace=True)
    return df

def build_preprocessor(numeric_cols, categorical_cols):
    """Return a ColumnTransformer that imputes/scales numeric and imputes/one-hot encodes categorical features."""
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols),
    ], remainder='drop')
    return preprocessor
