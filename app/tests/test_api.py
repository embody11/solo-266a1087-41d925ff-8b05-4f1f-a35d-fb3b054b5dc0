"""End-to-end HTTP tests against the FastAPI app."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _settings(tmp_path, **overrides):
    defaults = dict(
        page_size=128,
        max_cached_pages=2,
        data_dir=str(tmp_path / "data"),
        write_delay_seconds=0.0,
        write_fail=False,
    )
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def client(tmp_path):
    app = create_app(_settings(tmp_path))
    with TestClient(app) as c:
        yield c, app


def test_health_and_missing_404(client):
    c, _ = client
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/pages/ghost").status_code == 404


def test_write_read_flush_cycle(client):
    c, _ = client
    r = c.put("/pages/p1", json={"text": "hello"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["revision"] == 1 and body["flushed_revision"] == 0

    r = c.get("/pages/p1")
    body = r.json()
    assert body["revision"] == 1 and body["flushed_revision"] == 0 and body["dirty"] is True
    assert body["text_utf8"] == "hello"

    r = c.post("/pages/p1/flush")
    body = r.json()
    assert body["newly_flushed_revision"] == 1 and body["dirty"] is False

    r = c.post("/pages/p1/flush")
    assert r.json()["newly_flushed_revision"] is None


def test_oversize_payload_rejected(client):
    c, _ = client
    payload = base64.b64encode(b"x" * 129).decode()
    r = c.put("/pages/big", json={"data_b64": payload})
    assert r.status_code == 413


def test_fault_toggle_flush_failure_and_replacement_failure(client):
    c, _ = client
    c.put("/pages/a", json={"text": "a1"})
    c.put("/pages/b", json={"text": "b1"})
    c.post("/pages/a/flush")
    c.post("/pages/b/flush")
    # Second, unflushed revisions so that every eviction must do a real write.
    c.put("/pages/a", json={"text": "a2"})
    c.put("/pages/b", json={"text": "b2"})

    # Make every disk write fail.
    r = c.post("/admin/faults", json={"fail": True})
    assert r.json()["fail"] is True

    # Flush of a fails with 507 and leaves the page dirty.
    r = c.post("/pages/a/flush")
    assert r.status_code == 507
    assert c.get("/pages/a").json()["dirty"] is True

    # Cache is full and both pages are dirty; replacement needs a flush that
    # fails with 503. 'b' is the LRU at this point.
    r = c.put("/pages/c", json={"text": "c"})
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert "replacement failed" in detail and "b" in detail
    # Victim's unflushed modification is preserved.
    assert c.get("/pages/b").json()["text_utf8"] == "b2"
    assert set(c.get("/stats").json()["cached_page_ids"]) == {"a", "b"}

    # Clear the fault and retry the replacement.
    c.post("/admin/faults", json={"fail": False})
    r = c.put("/pages/c", json={"text": "c"})
    assert r.status_code == 200
    stats = c.get("/stats").json()
    assert stats["cached_pages"] == 2 and "c" in stats["cached_page_ids"]
    evicted = "a" if "a" not in stats["cached_page_ids"] else "b"
    # The preserved revision of the evicted page reached disk.
    assert c.get(f"/pages/{evicted}").json()["text_utf8"] in {"a2", "b2"}


def test_restart_serves_last_flushed_revision(tmp_path):
    settings = _settings(tmp_path)

    app = create_app(settings)
    with TestClient(app) as c:
        c.put("/pages/p", json={"text": "v1"})
        c.post("/pages/p/flush")
        c.put("/pages/p", json={"text": "v2"})
        c.post("/pages/p/flush")
        c.put("/pages/p", json={"text": "v3-unflushed"})

    # Full process restart: brand new app instance over the same data dir.
    app2 = create_app(settings)
    with TestClient(app2) as c2:
        body = c2.get("/pages/p").json()
        assert body["text_utf8"] == "v2"
        assert body["revision"] == 2 and body["flushed_revision"] == 2
        assert c2.get("/pages/ghost").status_code == 404


# ---------------------------------------------------------------- slot claims


def test_claim_api_success_conflict_and_readback(client):
    c, _ = client
    c.put("/pages/bm", json={"text": ""})  # all-zero bitmap

    r = c.post("/pages/bm/claim", json={"slots": [0, 1, 9]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["claimed_slots"] == [0, 1, 9]
    assert body["revision"] == 2 and body["flushed_revision"] == 0
    assert body["dirty"] is True

    # Whole group rejected; the occupied slots are reported.
    r = c.post("/pages/bm/claim", json={"slots": [9, 10]})
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["error"] == "slot_conflict"
    assert detail["occupied_slots"] == [9]
    assert detail["requested_slots"] == [9, 10]

    # Nothing changed: revision and bits are untouched.
    view = c.get("/pages/bm").json()
    assert view["revision"] == 2
    data = base64.b64decode(view["data_b64"])
    assert data[0] == 0b0000_0011 and data[1] == 0b0000_0010  # slots 0,1 and 9

    # The claim is in memory only until the regular flush interface is used.
    r = c.post("/pages/bm/flush")
    assert r.json()["newly_flushed_revision"] == 2


def test_claim_api_errors(client):
    c, _ = client
    assert c.post("/pages/ghost/claim", json={"slots": [0]}).status_code == 404
    c.put("/pages/bm", json={"text": ""})
    # page_size=128 -> slots 0..1023
    assert c.post("/pages/bm/claim", json={"slots": [1024]}).status_code == 400
    assert c.post("/pages/bm/claim", json={"slots": [-1]}).status_code == 400
    assert c.post("/pages/bm/claim", json={"slots": []}).status_code == 422
    assert c.post("/pages/bm/claim", json={}).status_code == 422
    assert c.post("/pages/.hidden/claim", json={"slots": [0]}).status_code == 400


def test_claim_api_cold_page_conflict_and_eviction_failure(client):
    """Cache size is 2: evict the bitmap page, then check cold-claim paths."""
    c, _ = client
    c.put("/pages/bm", json={"text": ""})
    c.post("/pages/bm/claim", json={"slots": [0]})
    c.post("/pages/bm/flush")  # durable bitmap: slot 0 taken
    c.put("/pages/a", json={"text": "a"})
    c.put("/pages/b", json={"text": "b"})  # both dirty; 'bm' evicted
    assert "bm" not in c.get("/stats").json()["cached_page_ids"]

    # Break the disk: any eviction flush would now fail.
    c.post("/admin/faults", json={"fail": True})

    # Conflicting claim on the cold page: 409 straight away, no eviction.
    r = c.post("/pages/bm/claim", json={"slots": [0]})
    assert r.status_code == 409
    assert r.json()["detail"]["occupied_slots"] == [0]
    stats = c.get("/stats").json()
    assert set(stats["cached_page_ids"]) == {"a", "b"}
    assert stats["dirty_pages"] == 2

    # A conflicting claim on a CACHED page (cache full, disk broken) also
    # answers directly: text "a" is byte 0x61, so slot 0 is taken.
    r = c.post("/pages/a/claim", json={"slots": [0]})
    assert r.status_code == 409
    assert r.json()["detail"]["occupied_slots"] == [0]
    assert set(c.get("/stats").json()["cached_page_ids"]) == {"a", "b"}

    # Claiming a free slot needs room -> eviction flush fails -> 503.
    r = c.post("/pages/bm/claim", json={"slots": [1]})
    assert r.status_code == 503
    assert "claim failed" in r.json()["detail"]
    assert set(c.get("/stats").json()["cached_page_ids"]) == {"a", "b"}

    # Disk healthy again: the same claim succeeds and the bitmap has both bits.
    c.post("/admin/faults", json={"fail": False})
    r = c.post("/pages/bm/claim", json={"slots": [1]})
    assert r.status_code == 200, r.text
    assert r.json()["revision"] == 3
    data = base64.b64decode(c.get("/pages/bm").json()["data_b64"])
    assert data[0] == 0b0000_0011
