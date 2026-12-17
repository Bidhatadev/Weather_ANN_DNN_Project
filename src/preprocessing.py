from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "weatherAUS.csv"

TARGET = "RainTomorrow"
NUMERIC_FEATURES = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm", "Humidity9am",
    "Humidity3pm", "Pressure9am", "Pressure3pm", "Cloud9am",
    "Cloud3pm", "Temp9am", "Temp3pm", "Month"
]
CATEGORICAL_FEATURES = [
    "Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def load_and_prepare_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Put weatherAUS.csv inside the dataset folder."
        )

    df = pd.read_csv(DATA_PATH)
    required = ["Date", TARGET] + NUMERIC_FEATURES[:-1] + CATEGORICAL_FEATURES
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    # The target is unknown for rows where RainTomorrow is missing.
    df = df.dropna(subset=[TARGET]).copy()
    df["Month"] = pd.to_datetime(df["Date"], errors="coerce").dt.month
    df = df.dropna(subset=["Month"])
    X = df[FEATURES].copy()
    y = df[TARGET].map({"No": 0, "Yes": 1}).astype("int32")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ], remainder="drop")

    X_train = preprocessor.fit_transform(X_train).astype("float32")
    X_val = preprocessor.transform(X_val).astype("float32")
    X_test = preprocessor.transform(X_test).astype("float32")

    return (
        X_train, X_val, X_test,
        y_train.to_numpy(), y_val.to_numpy(), y_test.to_numpy(),
        preprocessor, df
    )
