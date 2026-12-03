"""Run the pinned official Flock relation model in its own Python process.

Input is explicit h,t,r triples with a declared forward relation vocabulary.
All relations between query endpoints are masked in both directions before scoring.
"""

import argparse
import hashlib
import importlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

COMMIT = "f35103d25a78bdf4075de5c673a51de4979aa4d7"
CHECKPOINT = "d26a5e9ac2f1c9fa137347b6ba1d4ca995c2d7fa158e900cfb2eaaf59f4ba842"
REPOSITORY = "https://github.com/jw9730/flock"


def load_model(upstream, samples=16, walks=16):
    upstream = Path(upstream).resolve()
    actual = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if actual != COMMIT or dirty.strip():
        raise ValueError("Flock checkout must be clean and match the pinned commit")
    path = upstream / "checkpoints/flock_relation.pth"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Flock checkpoint hash mismatch")
    if "flock" in sys.modules:
        raise RuntimeError(
            "Run this adapter in a fresh process to avoid entity/relation import collisions"
        )
    sys.path.insert(0, str(upstream / "src_relation"))
    module = importlib.import_module("flock.models")
    config = dict(
        verbose=False,
        test_samples=samples,
        walk_num=walks,
        walk_len=128,
        record_neighbors=False,
        refinements=6,
        attention_scatter=True,
        attention_scatter_n_heads=4,
        additive_refinement=True,
        embed_only_first_refinement=False,
        embedding_tying_across_refinements=False,
        parameter_tying_across_refinements=False,
        net="gru",
        hidden_dim=64,
        n_layers=1,
        dtype="float32",
    )
    model = module.Flock(config)
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True
    )
    model.eval()
    return model


def score(model, payload, seed=42):
    nodes, relations = payload["num_nodes"], payload["num_relations"]
    if nodes < 2 or relations < 1 or not payload.get("source"):
        raise ValueError("Declare graph dimensions and source provenance")
    triples = torch.tensor(payload["context"], dtype=torch.long).reshape(-1, 3)
    if not len(triples):
        raise ValueError("Flock requires a nonempty observed context graph")
    if (triples < 0).any() or (triples[:, :2] >= nodes).any() or (triples[:, 2] >= relations).any():
        raise ValueError("Context IDs exceed the declared vocabulary")
    results = []
    for query in payload["queries"]:
        h, t = query["head"], query["tail"]
        candidates = query["relations"]
        if not (0 <= h < nodes and 0 <= t < nodes and h != t):
            raise ValueError("Invalid query endpoints")
        if (
            not candidates
            or len(candidates) != len(set(candidates))
            or any(r < 0 or r >= relations for r in candidates)
        ):
            raise ValueError("Invalid or duplicate relation candidates")
        # Mask the complete pair, including other relation types and reverse records.
        mask = ~(
            ((triples[:, 0] == h) & (triples[:, 1] == t))
            | ((triples[:, 0] == t) & (triples[:, 1] == h))
        )
        context = triples[mask]
        if not len(context):
            raise ValueError("Query has no context after masking the pair")
        direct = context[:, :2].T
        graph = Data(
            edge_index=torch.cat([direct, direct.flip(0)], dim=1),
            edge_type=torch.cat([context[:, 2], context[:, 2] + relations]),
            num_nodes=nodes,
            num_relations=torch.tensor(relations * 2),
        )
        batch = torch.tensor([[[h, t, r] for r in candidates]], dtype=torch.long)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = model(graph, batch)[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Flock produced non-finite scores")
        result = {
            "head": h,
            "tail": t,
            "relations": candidates,
            "logits": logits.tolist(),
            "masked_edges": int((~mask).sum()),
            "seconds": time.perf_counter() - started,
        }
        if "answer" in query:
            if query["answer"] not in candidates:
                raise ValueError("Answer missing from candidate relations")
            true = logits[candidates.index(query["answer"])]
            # Average rank for ties; candidates must already be filtered by the evaluation exporter.
            rank = 1 + (logits > true).sum().item() + ((logits == true).sum().item() - 1) / 2
            result["rank"] = rank
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--walks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.samples, args.walks) < 1:
        parser.error("Walks and ensemble samples must be positive")
    torch.set_num_threads(2)
    payload = json.loads(args.graph.read_text())
    model = load_model(args.upstream, args.samples, args.walks)
    results = score(model, payload, args.seed)
    report = {
        "model": "Flock relation checkpoint",
        "upstream_commit": COMMIT,
        "checkpoint_sha256": CHECKPOINT,
        "input_sha256": hashlib.sha256(args.graph.read_bytes()).hexdigest(),
        "seed": args.seed,
        "samples": args.samples,
        "walks": args.walks,
        "results": results,
        "serving_approved": False,
        "source": payload["source"],
        "protocol": "relation ranking; both directions of each query pair removed; supplied candidates",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({"queries": len(results), "output": str(args.output), "serving_approved": False})
    )


if __name__ == "__main__":
    main()
