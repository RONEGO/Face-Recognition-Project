import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_bytes

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from face_service import auth
from face_service.db import Base, db_session
from face_service.main import app

RESULT = {
    "model": "test-net",
    "augmentation": "none",
    "macro_f1": 0.5,
    "accuracy": 0.6,
    "roc_auc": 0.7,
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    engine = create_engine(URL.create("sqlite", database=str(tmp_path / "test.db")))
    Base.metadata.create_all(engine)

    def session() -> Iterator[Session]:
        with Session(engine) as db:
            yield db

    monkeypatch.setitem(app.dependency_overrides, db_session, session)
    repository = auth.AuthRepository(token=auth.AuthToken())
    monkeypatch.setattr(auth, "auth_repository", repository)
    try:
        with TestClient(app) as http:
            credentials = {"username": "experiment-test", "password": "test-password"}
            assert http.post("/auth/register", json=credentials).status_code == 201
            token = http.post("/auth/token", json=credentials).json()["access_token"]
            http.headers["Authorization"] = f"Bearer {token}"
            yield http
    finally:
        engine.dispose()


def test_write_and_read(client: TestClient) -> None:
    response = client.post("/experiments", json=RESULT)
    assert response.status_code == 201
    record = response.json()
    assert record == {"id": 1, **RESULT}
    assert client.get("/experiments/1/metrics").json() == record
    assert client.get("/experiments/2/metrics").status_code == 404
    invalid = client.post("/experiments", json={**RESULT, "accuracy": 1.1})
    assert invalid.status_code == 422
    assert len(client.get("/experiments").json()) == 1


def test_unauthorized_write_keeps_data(client: TestClient) -> None:
    assert client.post("/experiments", json=RESULT).status_code == 201
    before = client.get("/experiments").json()
    valid = client.headers.pop("Authorization")
    assert client.post("/experiments", json=RESULT).status_code == 401

    claims = {"sub": "experiment-test", "exp": datetime.now(UTC) + timedelta(hours=1)}
    wrong_key = jwt.encode(claims, token_bytes(32), algorithm=auth.JWT_ALGORITHM)
    expired = jwt.encode(
        {**claims, "exp": datetime.now(UTC) - timedelta(minutes=1)},
        os.environ["JWT_SECRET"],
        algorithm=auth.JWT_ALGORITHM,
    )
    for token in ("invalid", wrong_key, expired):
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.post("/experiments", json=RESULT).status_code == 401

    client.headers["Authorization"] = valid
    assert client.get("/experiments").json() == before


def test_filtered_pages(client: TestClient) -> None:
    ids = []
    for model in ("A", "B", "A", "B", "A", "A"):
        response = client.post("/experiments", json={**RESULT, "model": model})
        assert response.status_code == 201
        if model == "A":
            ids.append(response.json()["id"])

    for offset in (0, 2, 4):
        page = client.get(
            "/experiments", params={"model": "A", "limit": 2, "offset": offset}
        )
        assert page.status_code == 200
        assert [row["id"] for row in page.json()] == ids[offset : offset + 2]
    assert client.get("/experiments", params={"model": "missing"}).json() == []
    for params in ({"limit": 0}, {"limit": -1}, {"offset": -1}):
        assert client.get("/experiments", params=params).status_code == 422
