from fastapi.testclient import TestClient

from face_service.main import app


def test_info() -> None:
    with TestClient(app) as client:
        response = client.get("/info")

    assert response.status_code == 200
    assert response.json()["name"] == "Face Recognition"
