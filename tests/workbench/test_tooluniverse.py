import httpx
import pytest


def test_tooluniverse_bridge_preserves_evidence_result():
    pytest.importorskip("tooluniverse")
    from workbench.tooluniverse_bridge import build_tool_universe

    def handle(request):
        assert request.url.path == "/api/v1/investigations"
        return httpx.Response(200, json={"id": "fixture", "evidence": [], "status": "partial"})

    universe = build_tool_universe(transport=httpx.MockTransport(handle))
    result = universe.run(
        {
            "name": "Investigate_drug_pair_evidence",
            "arguments": {"drug_a": "alpha", "drug_b": "beta"},
        },
        verbose=False,
    )
    assert result["id"] == "fixture"
    assert result["status"] == "partial"
