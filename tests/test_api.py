import pytest
from fastapi.testclient import TestClient

from vic.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"


def test_inspect_returns_report(client, png_bytes):
    r = client.post("/inspect", files={"file": ("strip.png", png_bytes, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["report"]["severity"] in {"none", "minor", "major"}
    assert body["report"]["grounded"] is True


def test_inspect_rejects_non_images(client):
    r = client.post("/inspect", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422


def test_ask_returns_sources(client):
    r = client.post("/ask", json={"question": "descaler nozzles clogged", "k": 2})
    assert r.status_code == 200
    assert r.json()["results"][0]["source"].startswith("defects/rolled-in_scale.md")
