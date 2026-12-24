"""Prediction, explanation and business logic shared by the app and the API."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, ROOT, clean

MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
TEST_PREDICTIONS_PATH = ROOT / "models" / "test_predictions.csv"


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    return joblib.load(MODEL_PATH)


def predict(customers: pd.DataFrame) -> np.ndarray:
    """Churn probability for each row."""
    return load_bundle()["pipeline"].predict_proba(clean(customers))[:, 1]


def explain(customer: pd.DataFrame) -> pd.Series:
    """SHAP values (in log-odds) for one customer, one value per feature.

    For a linear model, the SHAP value of a column is coef * (x - mean).
    One-hot columns are summed back to the feature they came from.
    tests/test_model.py checks this against the shap library.
    """
    bundle = load_bundle()
    prep, clf = bundle["pipeline"][:-1], bundle["pipeline"][-1]
    x = prep.transform(clean(customer))[0]
    values = clf.coef_[0] * (x - bundle["background_mean"])
    totals = pd.Series(values).groupby(np.array(bundle["column_feature"])).sum()
    return totals.reindex(FEATURES).sort_values(key=abs, ascending=False)


def break_even(offer_cost: float, save_rate: float, customer_value: float) -> float:
    """Lowest churn probability at which a retention offer pays for itself."""
    return min(offer_cost / (save_rate * customer_value), 1.0)


def campaign_result(y, prob, offer_cost, save_rate, customer_value, threshold) -> dict:
    """Expected result of sending the offer to everyone at or above the threshold."""
    y, contacted = np.asarray(y), np.asarray(prob) >= threshold
    churners = int(y[contacted].sum())
    return {
        "contacted": int(contacted.sum()),
        "churners_reached": churners,
        "net_benefit": churners * save_rate * customer_value - contacted.sum() * offer_cost,
    }
