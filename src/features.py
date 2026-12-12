"""Data cleaning and feature engineering shared by training and the API.

Every transformation that the model depends on lives inside the sklearn
Pipeline (via `add_features`), so the API can accept raw customer records and
training/serving behaviour can never drift apart.
"""
import numpy as np
import pandas as pd

TARGET = "Churn"
ID_COLUMN = "customerID"

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges",
    # engineered
    "avg_monthly_spend", "charge_ratio", "num_services",
]

CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
    # engineered
    "tenure_group",
]

RAW_FEATURES = [
    c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
    if c not in {"avg_monthly_spend", "charge_ratio", "num_services", "tenure_group"}
]

TENURE_BINS = [-1, 12, 24, 48, 72, np.inf]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49-72m", "73m+"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning for the *training* dataset (not used at inference time)."""
    df = df.copy()
    df = df.drop(columns=[ID_COLUMN], errors="ignore").drop_duplicates()

    # Strip stray whitespace in text columns; blank strings become real NaNs
    for col in df.select_dtypes(include="object"):
        df[col] = df[col].str.strip().replace("", np.nan)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)  # treat 0/1 as categories

    df = df.dropna(subset=[TARGET])
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features. Safe to call on a single raw record."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    # 1. Tenure group: churn risk is highly non-linear in customer age
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS
    ).astype(object)

    # 2. Average monthly spend over the lifetime (falls back to current bill for new customers)
    lifetime_avg = df["TotalCharges"] / df["tenure"].replace(0, np.nan)
    df["avg_monthly_spend"] = lifetime_avg.fillna(df["MonthlyCharges"])

    # 3. Current bill vs. historical average: >1 signals a recent price increase
    df["charge_ratio"] = df["MonthlyCharges"] / df["avg_monthly_spend"].replace(0, np.nan)

    # 4. Number of add-on services subscribed
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)

    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
