"""
train.py — Model Training Script

Usage:
    python train.py

Steps:
    1. Load (or generate) dataset from dataset/car_data.csv
    2. Feature engineering & preprocessing
    3. Train Random Forest Regressor
    4. Evaluate: MAE, RMSE, R²
    5. Save model to model/model.pkl and encoder to model/encoder.pkl
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from utils import (
    BRANDS, MODELS_BY_BRAND, FUEL_TYPES, TRANSMISSIONS,
    CURRENT_YEAR, MIN_YEAR, MAX_YEAR, compute_age
)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR   = os.path.join(BASE_DIR, "model")
CSV_PATH    = os.path.join(DATASET_DIR, "car_data.csv")
MODEL_PATH  = os.path.join(MODEL_DIR, "model.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "encoder.pkl")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Synthetic Dataset ─────────────────────────────────────────────────────────

# Brand base prices (USD)
BRAND_BASE = {
    "Toyota": 22000, "Honda": 20000, "BMW": 45000, "Mercedes": 52000,
    "Ford": 25000, "Hyundai": 18000, "Volkswagen": 23000, "Audi": 42000,
    "Kia": 17000, "Nissan": 19000, "Chevrolet": 26000, "Mazda": 21000,
    "Subaru": 24000, "Jeep": 28000, "Lexus": 40000,
}

FUEL_PREMIUM = {"Petrol": 0, "Diesel": 1500, "Hybrid": 5000, "Electric": 12000}
TRANS_PREMIUM = {"Manual": 0, "Automatic": 2500}


def generate_synthetic_dataset(n: int = 1200) -> pd.DataFrame:
    print(f"  Generating synthetic dataset with {n} records...")
    rng = np.random.default_rng(42)

    rows = []
    for _ in range(n):
        brand = rng.choice(BRANDS)
        model = rng.choice(MODELS_BY_BRAND[brand])
        year  = int(rng.integers(MIN_YEAR, MAX_YEAR + 1))
        age   = CURRENT_YEAR - year

        fuel_type    = rng.choice(FUEL_TYPES, p=[0.50, 0.25, 0.15, 0.10])
        transmission = rng.choice(TRANSMISSIONS, p=[0.35, 0.65])

        # Engine size depends on fuel type
        if fuel_type == "Electric":
            engine_cc = 0
        else:
            engine_cc = int(rng.integers(1000, 5000))

        # Mileage: older cars have more km, with noise
        avg_km_per_year = rng.integers(8000, 20000)
        mileage = max(0, int(age * avg_km_per_year + rng.normal(0, 5000)))

        # Price formula
        base = BRAND_BASE[brand]
        depreciation = base * (0.12 * age)           # 12% per year
        mileage_penalty = mileage * 0.04             # $0.04 per km
        fuel_bonus   = FUEL_PREMIUM[fuel_type]
        trans_bonus  = TRANS_PREMIUM[transmission]
        engine_bonus = max(0, (engine_cc - 1500) * 3)
        noise        = rng.normal(0, base * 0.06)

        price = base - depreciation - mileage_penalty + fuel_bonus + trans_bonus + engine_bonus + noise
        price = max(1500, price)

        rows.append({
            "brand":        brand,
            "model":        model,
            "year":         year,
            "mileage":      mileage,
            "fuel_type":    fuel_type,
            "transmission": transmission,
            "engine_cc":    engine_cc,
            "price":        round(price, 2),
        })

    return pd.DataFrame(rows)


# ── Load Data ─────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    if os.path.exists(CSV_PATH):
        print(f"  Loading dataset from {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
    else:
        print("  No dataset found — generating synthetic data...")
        df = generate_synthetic_dataset(1200)
        df.to_csv(CSV_PATH, index=False)
        print(f"  Saved synthetic dataset to {CSV_PATH}")
    return df


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop rows with missing target
    df = df.dropna(subset=["price"])

    # Fill missing numerical values
    for col in ["mileage", "engine_cc"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    # Age feature
    df["age"] = df["year"].apply(compute_age)

    # Mileage per year
    df["mileage_per_year"] = df["mileage"] / df["age"].clip(lower=1)

    # Clip outliers
    df = df[df["price"] > 500]
    df = df[df["mileage"] >= 0]

    return df


# ── Build Pipeline ────────────────────────────────────────────────────────────

CATEGORICAL_FEATURES = ["brand", "model", "fuel_type", "transmission"]
NUMERICAL_FEATURES   = ["age", "mileage", "mileage_per_year", "engine_cc"]

def build_pipeline() -> Pipeline:
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", encoder, CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )

    regressor = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=3,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


# ── Train & Evaluate ──────────────────────────────────────────────────────────

def train():
    print("=" * 55)
    print("  Car Price Prediction — Model Training")
    print("=" * 55)

    # 1. Load data
    print("\n[1/4] Loading data...")
    df = load_data()
    print(f"  Dataset shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")

    # 2. Feature engineering
    print("\n[2/4] Engineering features...")
    df = engineer_features(df)
    print(f"  After cleaning: {df.shape}")

    X = df[CATEGORICAL_FEATURES + NUMERICAL_FEATURES]
    y = df["price"]

    # 3. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

    # 4. Build & train pipeline
    print("\n[3/4] Training Random Forest Regressor...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # 5. Evaluate
    print("\n[4/4] Evaluating model...")
    y_pred = pipeline.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print("\n  ┌─────────────────────────────────┐")
    print(f"  │  MAE  : ${mae:>10,.2f}           │")
    print(f"  │  RMSE : ${rmse:>10,.2f}           │")
    print(f"  │  R²   : {r2:>12.4f}            │")
    print("  └─────────────────────────────────┘")

    # 6. Save model
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n  Model saved  → {MODEL_PATH}")

    # Save encoder categories for the web form
    encoder_info = {
        "brands":        BRANDS,
        "models_by_brand": MODELS_BY_BRAND,
        "fuel_types":    FUEL_TYPES,
        "transmissions": TRANSMISSIONS,
        "min_year":      MIN_YEAR,
        "max_year":      MAX_YEAR,
    }
    joblib.dump(encoder_info, ENCODER_PATH)
    print(f"  Encoder saved → {ENCODER_PATH}")

    print("\n✅ Training complete! Run 'python app.py' to start the web app.\n")


if __name__ == "__main__":
    train()
