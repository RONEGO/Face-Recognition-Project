from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from face_service.auth import AuthRepository
from face_service.main import app
from tests.mocks import AuthTokenMock


def test_info() -> None:
    with TestClient(app) as client:
        response = client.get("/info")

    assert response.status_code == 200
    assert response.json()["name"] == "Face Recognition"


def test_auth_failed(monkeypatch: MonkeyPatch) -> None:
    repository = AuthRepository(token=AuthTokenMock())
    monkeypatch.setattr("face_service.auth.auth_repository", repository)

    with TestClient(app) as client:
        response = client.post("/forward", json={"model_id": "dummy", "features": []})
        assert response.status_code == 401
        response = client.post(
            "/forward",
            headers={"Authorization": "Bearer unknown-token"},
            json={"model_id": "dummy", "features": []},
        )
        assert response.status_code == 401


def test_auth_success(monkeypatch: MonkeyPatch) -> None:
    repository = AuthRepository(token=AuthTokenMock())
    monkeypatch.setattr("face_service.auth.auth_repository", repository)

    with TestClient(app) as client:
        response = client.post(
            "/auth/register",
            json={"username": "student", "password": "test-password"},
        )
        assert response.status_code == 201

        response = client.post(
            "/auth/token",
            json={"username": "student", "password": "test-password"},
        )
        assert response.status_code == 200
        token = response.json()["access_token"]
        assert token == "student"

        response = client.post(
            "/forward",
            headers={"Authorization": f"Bearer {token}"},
            json={"model_id": "dummy", "features": []},
        )
        assert response.status_code == 200


def test_invalid_metric() -> None:
    with TestClient(app) as client:
        response = client.get("/models/compare", params={"metric": "unknown"})
        assert response.status_code == 422
