import base64
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from face_service.auth import AuthRepository, AuthToken
from face_service.main import app

SAMPLES = Path(__file__).resolve().parents[2] / "data_sample"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    repository = AuthRepository(token=AuthToken())
    monkeypatch.setattr("face_service.auth.auth_repository", repository)
    with TestClient(app) as http:
        credentials = {"username": "test-hog-logreg", "password": "test-password"}
        assert http.post("/auth/register", json=credentials).status_code == 201
        token = http.post("/auth/token", json=credentials).json()["access_token"]
        http.headers["Authorization"] = f"Bearer {token}"
        yield http


def test_info_lists_hog_logreg(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert {
        "id": "hog-logreg",
        "feature_names": [],
        "input_type": "image_base64",
    } in response.json()["models"]


# Expected CelebA IDs from baseline_ml.ipynb using the bundled joblib pipeline.
@pytest.mark.parametrize(
    ("photo", "identity"), [("037704.jpg", 8944), ("040732.jpg", 2758)]
)
def test_forward_matches_notebook(
    client: TestClient, photo: str, identity: int
) -> None:
    encoded = base64.b64encode((SAMPLES / photo).read_bytes()).decode("ascii")
    response = client.post(
        "/forward", json={"model_id": "hog-logreg", "image_base64": encoded}
    )
    assert response.status_code == 200
    assert response.json() == {"model_id": "hog-logreg", "identity": identity}


def test_forward_accepts_png(client: TestClient) -> None:
    buffer = BytesIO()
    with Image.open(SAMPLES / "037704.jpg") as image:
        image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    response = client.post(
        "/forward", json={"model_id": "hog-logreg", "image_base64": encoded}
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_id"] == "hog-logreg"
    assert isinstance(payload["identity"], int)


@pytest.mark.parametrize("encoded", ["!", "aGVsbG8="])
def test_invalid_image(client: TestClient, encoded: str) -> None:
    response = client.post(
        "/forward", json={"model_id": "hog-logreg", "image_base64": encoded}
    )
    assert response.status_code == 422


def test_wrong_request_type(client: TestClient) -> None:
    response = client.post("/forward", json={"model_id": "hog-logreg", "features": []})
    assert response.status_code == 422
