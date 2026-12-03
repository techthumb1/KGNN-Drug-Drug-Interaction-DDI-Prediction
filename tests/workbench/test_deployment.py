import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from workbench.api import create_app
from workbench.config import Settings
from workbench.storage import EvidenceStore, investigations, snapshots


def test_workbench_route_assets_health_and_revision(settings, tmp_path):
    ui = tmp_path / "ui"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text('<script src="/assets/app.js"></script>')
    (ui / "assets/app.js").write_text("console.log('test')")
    config = replace(settings, frontend_dir=ui, revision="test-revision", retention_days=30)
    with TestClient(create_app(config)) as client:
        assert client.get("/workbench").text == client.get("/").text
        assert client.get("/assets/app.js").status_code == 200
        health = client.get("/api/v1/health").json()
        assert health["revision"] == "test-revision" and health["retention_days"] == 30
        app = client.app
        app.state.store.ready = lambda: (_ for _ in ()).throw(RuntimeError("test failure"))
        assert client.get("/api/v1/health").status_code == 503


def test_retention_preserves_referenced_snapshot_and_removes_expired_cache(settings):
    store = EvidenceStore(settings.database_url)
    old = (datetime.now(UTC) - timedelta(days=31)).isoformat()
    fresh = datetime.now(UTC).isoformat()
    _, retained = store.put("keep", "test", "https://example.test/keep", b"retained")
    _, removed = store.put("remove", "test", "https://example.test/remove", b"removed")
    with store.engine.begin() as con:
        con.execute(snapshots.update().values(retrieved_at=old))
        for identifier, timestamp, ref in [("old", old, removed), ("new", fresh, retained)]:
            con.execute(
                investigations.insert().values(
                    id=identifier,
                    body=json.dumps({"created_at": timestamp, "sources": [ref.model_dump()]}),
                )
            )
    store.prune(30)
    assert store.investigation("old") is None
    assert store.investigation("new")
    assert store.snapshot(retained.id) == b"retained"
    assert store.snapshot(removed.id) is None
    assert store.get("remove", 100) is None
    with store.engine.connect() as con:
        assert len(con.execute(select(snapshots)).all()) == 1
    store.close()
    reopened = EvidenceStore(settings.database_url)
    assert reopened.investigation("new")
    assert reopened.snapshot(retained.id) == b"retained"
    reopened.close()


def test_environment_configures_capacity_and_retention(monkeypatch):
    monkeypatch.setenv("WORKBENCH_MAX_PARALLEL", "2")
    monkeypatch.setenv("WORKBENCH_RETENTION_DAYS", "30")
    assert Settings.from_env().max_parallel == 2
    assert Settings.from_env().retention_days == 30


def test_supervisor_stops_other_service_when_one_exits(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = (
        "import sys; from deployment.serve import supervise; "
        "raise SystemExit(supervise(["
        "([sys.executable, '-c', 'import time; time.sleep(60)'], {}),"
        "([sys.executable, '-c', 'raise SystemExit(7)'], {})]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=root, timeout=5, capture_output=True
    )
    assert result.returncode == 7
