import copy
import json

import pytest

from workbench.research.data import Dataset


def test_reverse_pair_cannot_cross_split(research_payload):
    research_payload["examples"][-1].update(head="1", tail="0")
    with pytest.raises(ValueError, match="reverse"):
        Dataset.model_validate(research_payload)


def test_cold_start_claim_requires_held_out_drugs(research_payload):
    research_payload["evaluation"] = "both_unseen"
    with pytest.raises(ValueError, match="both_unseen"):
        Dataset.model_validate(research_payload)


def test_target_and_drug_context_rejected(research_payload):
    research_payload["drugs"]["0"]["context"][0]["relation"] = "test_ddi"
    with pytest.raises(ValueError, match="Target-equivalent"):
        Dataset.model_validate(research_payload)
    research_payload["drugs"]["0"]["context"][0].update(relation="test_target", neighbor="1")
    with pytest.raises(ValueError, match="Drug–drug"):
        Dataset.model_validate(research_payload)


def test_heldout_context_does_not_fit_vocabulary(research_payload):
    research_payload["drugs"]["5"]["context"][0]["neighbor"] = "unseen_target"
    dataset = Dataset.model_validate(research_payload)
    _, neighbors = dataset.vocabulary()
    assert "unseen_target" not in neighbors


@pytest.mark.parametrize("mode", ["combined", "molecule", "context", "fingerprint"])
def test_real_training_path_creates_bound_unapproved_artifact(research_payload, tmp_path, mode):
    pytest.importorskip("torch_geometric")
    pytest.importorskip("rdkit")
    from workbench.research.train import train

    dataset = Dataset.model_validate(research_payload)
    report = train(dataset, tmp_path / mode, mode=mode, epochs=1)
    assert report["dataset_sha256"] == dataset.digest()
    assert report["serving_approved"] is False
    assert report["metrics"]["test"]["n"] == 2
    assert len(report["checkpoint_sha256"]) == 64
    assert json.loads((tmp_path / mode / "evaluation.json").read_text())["mode"] == mode


def test_multiple_cross_attention_keys_and_directional_features(research_payload):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    pytest.importorskip("rdkit")
    from workbench.research.multimodal import MolecularContextModel, prepare

    data = Dataset.model_validate(research_payload)
    features, _, rels, neighbors = prepare(data)
    model = MolecularContextModel(len(rels), len(neighbors), 2).eval()
    seen = []
    handle = model.cross.register_forward_pre_hook(
        lambda module, args: seen.append(args[1].shape[1])
    )
    with torch.inference_mode():
        forward = model(features["0"], features["1"])
        reverse = model(features["1"], features["0"])
    handle.remove()
    assert all(n >= 2 for n in seen)
    assert not torch.allclose(forward, reverse)


def test_invalid_smiles_does_not_silently_drop_drug(research_payload):
    pytest.importorskip("rdkit")
    pytest.importorskip("torch_geometric")
    from workbench.research.multimodal import prepare

    invalid = copy.deepcopy(research_payload)
    invalid["drugs"]["5"]["smiles"] = "not a molecule"
    with pytest.raises(ValueError, match="SMILES"):
        prepare(Dataset.model_validate(invalid))


def test_molecular_alias_cannot_hide_across_drug_ids(research_payload):
    pytest.importorskip("rdkit")
    pytest.importorskip("torch_geometric")
    from workbench.research.multimodal import prepare

    research_payload["drugs"]["5"]["smiles"] = "OCC"
    with pytest.raises(ValueError, match="same molecular identity"):
        prepare(Dataset.model_validate(research_payload))


def test_flock_export_uses_training_labels_only(research_payload):
    from workbench.research.prepare import export_flock

    data = Dataset.model_validate(research_payload)
    graph = export_flock(data)
    assert len(graph["queries"]) == 2
    ddi = [e for e in graph["context"] if graph["relation_names"][e[2]].startswith("event:")]
    assert len(ddi) == 2
    for query in graph["queries"]:
        assert not any({query["head"], query["tail"]} == {e[0], e[1]} for e in ddi)


def test_flock_masks_both_directions_of_entire_pair():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from workbench.research.flock import score

    observed = []

    class Model:
        def __call__(self, graph, batch):
            observed.append(graph.edge_index.tolist())
            return torch.tensor([[1.0, 1.0]])

    payload = {
        "num_nodes": 3,
        "num_relations": 2,
        "source": "invented fixture",
        "context": [[0, 1, 0], [1, 0, 1], [0, 2, 0]],
        "queries": [{"head": 0, "tail": 1, "relations": [0, 1], "answer": 1}],
    }
    result = score(Model(), payload)
    assert result[0]["masked_edges"] == 2
    assert observed[0] == [[0, 2], [2, 0]]
    assert result[0]["rank"] == 1.5
