"""Monitoring API authentication and health checks."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

from fastapi.testclient import TestClient


def _load_app(tmp_path: Path, monkeypatch, token: str, allow_unauth: bool = False):
    db_path = tmp_path / "api.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("API_BEARER_TOKEN", token)
    monkeypatch.setenv("API_ALLOW_UNAUTHENTICATED", "true" if allow_unauth else "false")
    monkeypatch.setenv("METRICS_FILE", str(tmp_path / "metrics.json"))
    import api.server as server

    return importlib.reload(server).app


def test_health_is_public_and_hides_db_path(tmp_path, monkeypatch):
    app = _load_app(tmp_path, monkeypatch, token="secret-token")
    client = TestClient(app)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert "db_path" not in body


def test_protected_routes_require_bearer_token(tmp_path, monkeypatch):
    app = _load_app(tmp_path, monkeypatch, token="secret-token")
    client = TestClient(app)
    denied = client.get("/api/v1/summary")
    assert denied.status_code == 401

    wrong = client.get("/api/v1/summary", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401

    ok = client.get("/api/v1/summary", headers={"Authorization": "Bearer secret-token"})
    assert ok.status_code == 200
    assert "counts" in ok.json()


def test_missing_token_fails_closed_unless_explicitly_allowed(tmp_path, monkeypatch):
    locked = _load_app(tmp_path, monkeypatch, token="")
    client = TestClient(locked)
    assert client.get("/api/v1/leaders").status_code == 401

    opened = _load_app(tmp_path, monkeypatch, token="", allow_unauth=True)
    client = TestClient(opened)
    assert client.get("/api/v1/leaders").status_code == 200
