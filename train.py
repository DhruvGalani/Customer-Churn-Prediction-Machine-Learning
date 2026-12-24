"""Compare models, train the final one and save it with its test results.

Run: python train.py
"""
import json

import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL, NUMERIC, load
from churn.model import METRICS_PATH, MODEL_PATH, TEST_PREDICTIONS_PATH, break_even

SEED = 42
FINAL_MODEL = "Logistic Regression"
# Example business assumptions, not real company figures.
ASSUMPTIONS = {"offer_cost": 50, "save_rate": 0.30, "customer_value": 600}

CANDIDATES = {
    "Baseline (always 'stays')": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(
        300, max_depth=10, min_samples_leaf=5, random_state=SEED),
    "Gradient Boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=150, max_leaf_nodes=8, random_state=SEED),
}


def build(model):
    return make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC),
            (OneHotEncoder(drop="if_binary", sparse_output=False), CATEGORICAL),
        ),
        model,
    )


def scores(y, prob, threshold):
    pred = prob >= threshold
    return {
        "threshold": round(threshold, 3),
        "accuracy": round(accuracy_score(y, pred), 3),
        "precision": round(precision_score(y, pred), 3),
        "recall": round(recall_score(y, pred), 3),
        "f1": round(f1_score(y, pred), 3),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def main():
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Models are compared on the training data only; the test set is used once, at the end.
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    comparison = {}
    for name, model in CANDIDATES.items():
        auc = cross_val_score(build(model), X_train, y_train, cv=folds, scoring="roc_auc")
        comparison[name] = {"cv_auc": round(auc.mean(), 3), "cv_auc_std": round(auc.std(), 3)}
        print(f"{name:28} CV ROC-AUC {auc.mean():.3f} +/- {auc.std():.3f}")

    pipeline = build(CANDIDATES[FINAL_MODEL]).fit(X_train, y_train)
    prob = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "model": FINAL_MODEL,
        "customers": len(X), "train": len(X_train), "test": len(X_test),
        "churn_rate": round(y.mean(), 3),
        "baseline_accuracy": round(1 - y_test.mean(), 3),
        "roc_auc": round(roc_auc_score(y_test, prob), 3),
        "brier": round(brier_score_loss(y_test, prob), 3),
        "comparison": comparison,
        "assumptions": ASSUMPTIONS,
        "default_threshold": scores(y_test, prob, 0.5),
        "business_threshold": scores(y_test, prob, break_even(**ASSUMPTIONS)),
    }

    prep = pipeline[:-1]
    names = prep.get_feature_names_out()
    column_feature = [n.split("__", 1)[1] for n in names]
    column_feature = [n if n in NUMERIC else n.split("_", 1)[0] for n in column_feature]
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline,
                 "background_mean": prep.transform(X_train).mean(axis=0),
                 "column_feature": column_feature}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    pd.DataFrame({"churn": y_test, "probability": prob.round(4)}).to_csv(
        TEST_PREDICTIONS_PATH, index=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "comparison"}, indent=2))


if __name__ == "__main__":
    main()
