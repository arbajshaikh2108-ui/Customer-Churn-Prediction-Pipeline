import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.schemas import CustomerData

EXAMPLE = CustomerData.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # triggers lifespan -> loads model
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_probability_and_label(client):
    body = client.post("/predict", json=EXAMPLE).json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] in (0, 1)


def test_new_customer_without_total_charges(client):
    r = client.post("/predict", json={**EXAMPLE, "tenure": 0, "TotalCharges": None})
    assert r.status_code == 200


def test_invalid_input_rejected(client):
    assert client.post("/predict", json={**EXAMPLE, "Contract": "Weekly"}).status_code == 422
