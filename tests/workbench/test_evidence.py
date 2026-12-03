import hashlib

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from workbench.api import create_app
from workbench.http import SourceClient, SourceError
from workbench.sources import ResolutionError, resolve_drug
from workbench.storage import EvidenceStore, snapshots


def test_api_round_trip(settings, source_transport):
    with TestClient(create_app(settings, source_transport)) as client:
        response = client.post("/api/v1/investigations", json={"drug_a": "alpha", "drug_b": "beta"})
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "partial"
        assert len(result["evidence"]) == 2
        assert result["evidence"][0]["source"]["version"] == "2"
        assert all(e["evidence_ids"] for e in result["edges"])
        assert not any("inhibits" in e["label"] for e in result["edges"])
        assert client.get("/api/v1/investigations/" + result["id"]).json() == result
        ref = result["evidence"][0]["source"]
        raw = client.get("/api/v1/sources/" + ref["id"])
        assert hashlib.sha256(raw.content).hexdigest() == ref["sha256"]
        assert raw.headers["x-content-type-options"] == "nosniff"
        assert client.get("/api/v1/models").json()["serving"] is None
        assert client.get("/api/v1/investigations/missing").status_code == 404


@pytest.mark.parametrize("name", ["ambiguous", "combination", "unknown"])
async def test_resolution_rejects_ambiguous_and_combination(settings, source_transport, name):
    store = EvidenceStore(settings.database_url)
    client = SourceClient(store, 86400, source_transport)
    try:
        with pytest.raises(ResolutionError):
            await resolve_drug(client, name)
    finally:
        await client.close()
        store.close()


def test_aliases_do_not_create_self_pair(settings, source_transport):
    with TestClient(create_app(settings, source_transport)) as client:
        response = client.post(
            "/api/v1/investigations", json={"drug_a": "alpha", "drug_b": "alias"}
        )
        assert response.status_code == 422
        assert "same ingredient" in response.json()["detail"]["message"]


def test_snapshot_is_immutable_and_corruption_is_detected(settings):
    store = EvidenceStore(settings.database_url)
    _, first = store.put("key", "test", "https://example.test", b"version one")
    _, again = store.put("key", "test", "https://example.test", b"version one")
    _, second = store.put("key", "test", "https://example.test", b"version two")
    assert first == again
    assert first.id != second.id
    assert store.snapshot(first.id) == b"version one"
    assert store.get("key", 60)[0] == b"version two"
    with store.engine.begin() as con:
        assert len(con.execute(select(snapshots)).all()) == 2
        con.execute(snapshots.update().where(snapshots.c.id == second.id).values(body=b"modified"))
    with pytest.raises(ValueError, match="integrity"):
        store.get("key", 60)
    store.close()


async def test_cache_avoids_second_network_call_and_blocks_unknown_host(settings):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    store = EvidenceStore(settings.database_url)
    client = SourceClient(store, 60, httpx.MockTransport(handle))
    try:
        a = await client.json("RxNorm", "https://rxnav.nlm.nih.gov/REST/test")
        b = await client.json("RxNorm", "https://rxnav.nlm.nih.gov/REST/test")
        assert a == b and len(requests) == 1
        with pytest.raises(SourceError, match="host"):
            await client.json("invalid", "http://127.0.0.1/private")
    finally:
        await client.close()
        store.close()


def test_unavailable_source_remains_explicit(settings, source_transport):
    original = source_transport.handler

    def handle(request):
        if request.url.host == "dailymed.nlm.nih.gov":
            return httpx.Response(403)
        return original(request)

    with TestClient(create_app(settings, httpx.MockTransport(handle))) as client:
        response = client.post("/api/v1/investigations", json={"drug_a": "alpha", "drug_b": "beta"})
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "partial"
        assert len([c for c in result["coverage"] if c["status"] == "unavailable"]) == 2
        assert not result["evidence"]
        assert "safe" not in result["statements"][0]["text"]


def test_compound_image_uses_bounded_source_and_rejects_non_images(settings):
    def handle(request):
        assert request.url.host == "pubchem.ncbi.nlm.nih.gov"
        return httpx.Response(200, content=b"not an image")

    with TestClient(create_app(settings, httpx.MockTransport(handle))) as client:
        assert client.get("/api/v1/compounds/1/image").status_code == 502
        assert client.get("/api/v1/compounds/0/image").status_code == 422


def test_nested_label_section_and_identity(settings):
    from workbench.contracts import Drug, SourceRef
    from workbench.sources import parse_label

    a = Drug(query="alpha", name="alpha", rxcui="1", normalized_from="alpha", sources=[])
    b = Drug(query="beta", name="beta", rxcui="2", normalized_from="beta", sources=[])
    ref = SourceRef(
        id="test",
        source="DailyMed",
        url="https://dailymed.nlm.nih.gov/label.xml",
        retrieved_at="test",
        sha256="test",
    )
    body = b"""<document xmlns="urn:hl7-org:v3"><setId root="label"/><versionNumber value="4"/>
    <section><code code="34073-7"/><component><section><title>Subsection</title>
    <text><paragraph>Test reference to beta.</paragraph></text></section></component></section></document>"""
    result = parse_label(body, ref, a, b, "Test label")
    assert len(result) == 1 and result[0].source.version == "4"
    with pytest.raises(SourceError, match="identity"):
        parse_label(body.replace(b'root="label"', b'root="different"'), ref, a, b, "Test label")
