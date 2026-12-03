"""Import explicit source CSVs and export the audited relation-ranking comparison."""

import argparse
import csv
import json
from pathlib import Path

from workbench.research.data import Dataset


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def import_csv(drugs_path, events_path, context_path, metadata_path):
    metadata = json.loads(Path(metadata_path).read_text())
    drug_rows = read_csv(drugs_path)
    if len({d["drug_id"] for d in drug_rows}) != len(drug_rows):
        raise ValueError("Duplicate drug IDs; resolve mappings before importing")
    drugs = {
        d["drug_id"]: {"smiles": d["smiles"], "source": d["source"], "context": []}
        for d in drug_rows
    }
    for edge in read_csv(context_path):
        drugs[edge["drug_id"]]["context"].append(
            {key: edge[key] for key in ("relation", "neighbor", "neighbor_type", "source")}
        )
    rows = read_csv(events_path)
    labels = metadata["labels"]
    examples = [
        {
            "head": e["head"],
            "tail": e["tail"],
            "label": labels.index(e["label"]),
            "split": e["split"],
        }
        for e in rows
    ]
    return Dataset.model_validate({**metadata, "drugs": drugs, "examples": examples})


def export_flock(dataset, split="test"):
    drugs = sorted(dataset.drugs)
    neighbors = sorted(
        {(e.neighbor_type, e.neighbor) for d in dataset.drugs.values() for e in d.context}
    )
    nodes = ["drug:" + d for d in drugs] + [
        f"{kind}:{identifier}" for kind, identifier in neighbors
    ]
    if len(nodes) != len(set(nodes)):
        raise ValueError("Typed node IDs collide")
    node_ids = {node: i for i, node in enumerate(nodes)}
    context_relations = sorted({e.relation for d in dataset.drugs.values() for e in d.context})
    relation_names = ["context:" + r for r in context_relations] + [
        "event:" + r for r in dataset.labels
    ]
    relation_ids = {r: i for i, r in enumerate(relation_names)}
    graph = set()
    for identifier, drug in dataset.drugs.items():
        for edge in drug.context:
            graph.add(
                (
                    node_ids["drug:" + identifier],
                    node_ids[f"{edge.neighbor_type}:{edge.neighbor}"],
                    relation_ids["context:" + edge.relation],
                )
            )
    for example in dataset.examples:
        if example.split == "train":
            graph.add(
                (
                    node_ids["drug:" + example.head],
                    node_ids["drug:" + example.tail],
                    len(context_relations) + example.label,
                )
            )
    candidates = list(range(len(context_relations), len(relation_names)))
    queries = [
        {
            "head": node_ids["drug:" + e.head],
            "tail": node_ids["drug:" + e.tail],
            "relations": candidates,
            "answer": len(context_relations) + e.label,
        }
        for e in dataset.examples
        if e.split == split
    ]
    return {
        "source": dataset.source,
        "dataset_sha256": dataset.digest(),
        "evaluation": dataset.evaluation,
        "num_nodes": len(nodes),
        "num_relations": len(relation_names),
        "context": sorted(graph),
        "queries": queries,
        "node_names": nodes,
        "relation_names": relation_names,
        "context_policy": "non-DDI context for all supplied drugs plus training event edges; "
        "query pairs removed at inference; held-out non-DDI context is available at query time",
        "comparison_note": "Flock receives training DDI edges; the multimodal context does not. "
        "This compares complete systems, not an identical-context architecture ablation.",
    }


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    convert = sub.add_parser("import")
    for name in ("drugs", "events", "context", "metadata", "output"):
        convert.add_argument("--" + name, required=True, type=Path)
    flock = sub.add_parser("flock")
    flock.add_argument("dataset", type=Path)
    flock.add_argument("--split", choices=["validation", "test"], default="test")
    flock.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "import":
        result = import_csv(args.drugs, args.events, args.context, args.metadata).model_dump()
    else:
        result = export_flock(Dataset.read(args.dataset), args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote audited {args.command} data to {args.output}")


if __name__ == "__main__":
    main()
