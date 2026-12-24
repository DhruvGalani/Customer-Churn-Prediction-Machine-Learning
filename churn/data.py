"""Loading and cleaning the Telco Customer Churn dataset."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"

NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the model features, with consistent category values.

    TotalCharges is left out on purpose: it is roughly tenure x MonthlyCharges,
    so it adds almost no information, and it is blank for 11 new customers.
    """
    df = df.replace({"No internet service": "No", "No phone service": "No"})
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df = df.assign(SeniorCitizen=df["SeniorCitizen"].map({0: "No", 1: "Yes"}))
    return df[FEATURES]


def load(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(path)
    return clean(raw), (raw["Churn"] == "Yes").astype(int)
