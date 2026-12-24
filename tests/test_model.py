import json

import numpy as np
import pytest
import shap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from churn.data import FEATURES, load
from churn.model import METRICS_PATH, break_even, campaign_result, explain, load_bundle, predict


@pytest.fixture(scope="module")
def split():
    X, y = load()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def test_data_is_complete():
    X, y = load()
    assert len(X) == 7043 and list(X) == FEATURES
    assert not X.isna().any().any()
    assert set(y) == {0, 1}


def test_saved_model_reproduces_reported_auc(split):
    _, X_test, _, y_test = split
    reported = json.loads(METRICS_PATH.read_text())["roc_auc"]
    assert roc_auc_score(y_test, predict(X_test)) == pytest.approx(reported, abs=0.001)


def test_long_contract_lowers_risk(split):
    row = split[1].head(1)
    assert predict(row.assign(Contract="Two year")) < predict(row.assign(Contract="Month-to-month"))


def test_explanation_matches_shap_library(split):
    X_train, X_test, *_ = split
    bundle = load_bundle()
    prep, clf = bundle["pipeline"][:-1], bundle["pipeline"][-1]
    background = prep.transform(X_train)
    explainer = shap.LinearExplainer(clf, shap.maskers.Independent(background, len(background)))
    expected = explainer.shap_values(prep.transform(X_test.head(1)))[0]
    ours = explain(X_test.head(1))
    columns = np.array(bundle["column_feature"])
    for feature in FEATURES:
        assert ours[feature] == pytest.approx(expected[columns == feature].sum(), abs=1e-6)


def test_business_logic():
    assert break_even(50, 0.25, 400) == 0.5
    result = campaign_result([1, 0, 1], [0.9, 0.6, 0.1], 50, 0.25, 400, 0.5)
    assert result == {"contacted": 2, "churners_reached": 1, "net_benefit": 0}
