from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict():
    body = client.post("/predict", json={"tenure": 2, "Contract": "Month-to-month"}).json()
    assert 0 < body["churn_probability"] < 1
    assert len(body["top_factors"]) == 5


def test_invalid_input_is_rejected():
    assert client.post("/predict", json={"Contract": "Forever"}).status_code == 422
    assert client.post("/predict", json={"tenure": -1}).status_code == 422
