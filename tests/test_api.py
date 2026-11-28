from fastapi.testclient import TestClient

from recommender.api import app

client = TestClient(app)


def test_recommend_ok():
    response = client.get("/recommend?watched=v1,v4&k=2")
    assert response.status_code == 200
    assert response.json() == {"recommendations": ["v5", "v2"], "unknown_ids": []}


def test_missing_watched():
    response = client.get("/recommend")
    assert response.status_code == 422


def test_invalid_k():
    response = client.get("/recommend?watched=v1&k=0")
    assert response.status_code == 422


def test_unknown_id_reported():
    response = client.get("/recommend?watched=v1,v99")
    assert response.status_code == 200
    assert response.json()["unknown_ids"] == ["v99"]


def test_spaces_after_commas():
    response = client.get("/recommend?watched=v1, v4&k=2")
    assert response.json() == {"recommendations": ["v5", "v2"], "unknown_ids": []}