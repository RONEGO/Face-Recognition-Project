import base64
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from face_service.auth import AuthRepository, AuthToken
from face_service.main import app

SAMPLES = Path(__file__).resolve().parents[2] / "data_sample"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    repository = AuthRepository(token=AuthToken())
    monkeypatch.setattr("face_service.auth.auth_repository", repository)
    with TestClient(app) as http:
        credentials = {"username": "test-smallresnet", "password": "test-password"}
        assert http.post("/auth/register", json=credentials).status_code == 201
        token = http.post("/auth/token", json=credentials).json()["access_token"]
        http.headers["Authorization"] = f"Bearer {token}"
        yield http


# Expected CelebA IDs from the original notebook using the bundled checkpoint.
@pytest.mark.parametrize(
    ("photo", "identity"), [("037704.jpg", 4035), ("040732.jpg", 2046)]
)
def test_forward_matches_notebook(
    client: TestClient, photo: str, identity: int
) -> None:
    encoded = base64.b64encode((SAMPLES / photo).read_bytes()).decode("ascii")
    response = client.post(
        "/forward", json={"model_id": "smallresnet", "image_base64": encoded}
    )
    assert response.status_code == 200
    assert response.json() == {"model_id": "smallresnet", "identity": identity}


@pytest.mark.parametrize("encoded", ["!", "aGVsbG8="])
def test_invalid_image(client: TestClient, encoded: str) -> None:
    response = client.post(
        "/forward", json={"model_id": "smallresnet", "image_base64": encoded}
    )
    assert response.status_code == 422
