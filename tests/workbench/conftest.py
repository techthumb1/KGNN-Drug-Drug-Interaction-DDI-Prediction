"""Small invented records for contract tests; never demonstration or benchmark data."""

import json

import httpx
import pytest

from workbench.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(database_url=f"sqlite:///{tmp_path}/evidence.db", labels_per_drug=1)


@pytest.fixture
def source_transport():
    def handle(request):
        path = request.url.path
        if path.endswith("/rxcui.json"):
            ids = {
                "alpha": ["1"],
                "beta": ["2"],
                "alias": ["1"],
                "ambiguous": ["1", "2"],
                "combination": ["3"],
            }
            return httpx.Response(
                200, json={"idGroup": {"rxnormId": ids.get(request.url.params.get("name"), [])}}
            )
        if path.endswith("/properties.json"):
            i = path.split("/")[-2]
            return httpx.Response(
                200,
                json={
                    "properties": {
                        "rxcui": i,
                        "name": {"1": "alpha", "2": "beta", "3": "combo"}[i],
                        "tty": "IN" if i != "3" else "MIN",
                    }
                },
            )
        if path.endswith("/related.json"):
            return httpx.Response(
                200,
                json={
                    "relatedGroup": {
                        "conceptGroup": [
                            {
                                "conceptProperties": [
                                    {"rxcui": "1", "name": "alpha", "tty": "IN"},
                                    {"rxcui": "2", "name": "beta", "tty": "IN"},
                                ]
                            }
                        ]
                    }
                },
            )
        if path.endswith("/cids/JSON"):
            return httpx.Response(
                200, json={"IdentifierList": {"CID": [1 if "alpha" in path else 2]}}
            )
        if "/property/" in path:
            return httpx.Response(
                200,
                json={
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 1,
                                "SMILES": "CCO",
                                "InChIKey": "TEST-ONLY",
                                "MolecularFormula": "C2H6O",
                                "MolecularWeight": "46.07",
                            }
                        ]
                    }
                },
            )
        if path.endswith("/spls.json"):
            return httpx.Response(
                200,
                json={
                    "data": [{"setid": "test-label", "title": "Invented test label"}],
                    "metadata": {"total_elements": 7},
                },
            )
        if path.endswith(".xml"):
            return httpx.Response(
                200,
                content=b"""<document xmlns="urn:hl7-org:v3"><setId root="test-label"/>
              <versionNumber value="2"/><component><section><code code="34073-7"/><title>Interactions</title>
              <text><paragraph>Test record mentioning alpha and beta.</paragraph></text></section></component></document>""",
            )
        if path.endswith("/graphql"):
            body = json.loads(request.content)
            assert "queryString:" in body["query"]
            return httpx.Response(200, json={"data": {"search": {"hits": []}}})
        raise AssertionError(f"Unexpected source request: {request.url}")

    return httpx.MockTransport(handle)


@pytest.fixture
def research_payload():
    # Invented event classes verify training mechanics, not biomedical accuracy.
    return {
        "schema_version": 1,
        "task": "interaction_event",
        "evaluation": "pair_disjoint",
        "source": "invented unit test only",
        "license": "test fixture",
        "labels": ["fixture_a", "fixture_b"],
        "excluded_context_relations": ["test_ddi"],
        "drugs": {
            str(i): {
                "smiles": smiles,
                "source": "unit test",
                "context": [
                    {
                        "relation": "test_target",
                        "neighbor": "target_" + str(i % 2),
                        "neighbor_type": "protein",
                        "source": "invented unit test",
                    }
                ],
            }
            for i, smiles in enumerate(["CCO", "CCN", "CCC", "CCCC", "CC(=O)O", "c1ccccc1"])
        },
        "examples": [
            {"head": "0", "tail": "1", "label": 0, "split": "train"},
            {"head": "0", "tail": "2", "label": 1, "split": "train"},
            {"head": "1", "tail": "3", "label": 0, "split": "validation"},
            {"head": "2", "tail": "4", "label": 1, "split": "validation"},
            {"head": "0", "tail": "5", "label": 0, "split": "test"},
            {"head": "1", "tail": "5", "label": 1, "split": "test"},
        ],
    }
