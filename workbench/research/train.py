"""Train event classification; never interpret class scores as interaction probability."""

import argparse
import copy
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss

from workbench.research.data import Dataset
from workbench.research.multimodal import FingerprintBaseline, MolecularContextModel, prepare


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


def metrics(logits, examples, label_count):
    probabilities = torch.stack(logits).softmax(-1).cpu().numpy()
    labels = np.array([e.label for e in examples])
    predicted = probabilities.argmax(-1)
    return {
        "n": len(examples),
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(
            f1_score(
                labels, predicted, labels=list(range(label_count)), average="macro", zero_division=0
            )
        ),
        "log_loss": float(log_loss(labels, probabilities, labels=list(range(label_count)))),
    }


def train(dataset, output, mode="combined", epochs=50, seed=42, device="cpu"):
    seed_everything(seed)
    features, fingerprints, relations, neighbors = prepare(dataset, device)
    if mode == "fingerprint":
        model = FingerprintBaseline(len(dataset.labels)).to(device)
        features = fingerprints
    else:
        model = MolecularContextModel(
            len(relations), len(neighbors), len(dataset.labels), mode=mode
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    splits = {
        s: [e for e in dataset.examples if e.split == s] for s in ("train", "validation", "test")
    }
    best, best_state, history = float("inf"), None, []
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        examples = list(splits["train"])
        random.shuffle(examples)
        loss_total = 0.0
        for start in range(0, len(examples), 16):
            batch = examples[start : start + 16]
            optimizer.zero_grad()
            logits = torch.stack([model(features[e.head], features[e.tail]) for e in batch])
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor([e.label for e in batch], device=device)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += loss.item() * len(batch)
        model.eval()
        with torch.inference_mode():
            validation = metrics(
                [model(features[e.head], features[e.tail]) for e in splits["validation"]],
                splits["validation"],
                len(dataset.labels),
            )
        history.append({"epoch": epoch + 1, "train_loss": loss_total / len(examples), **validation})
        if validation["log_loss"] < best:
            best, best_state = validation["log_loss"], copy.deepcopy(model.state_dict())
    if best_state is None:
        raise ValueError("At least one training epoch is required")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        report = {
            s: metrics(
                [model(features[e.head], features[e.tail]) for e in splits[s]],
                splits[s],
                len(dataset.labels),
            )
            for s in ("validation", "test")
        }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "model.pt"
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in best_state.items()},
            "mode": mode,
            "labels": dataset.labels,
            "relations": relations,
            "neighbors": neighbors,
            "dataset_sha256": dataset.digest(),
        },
        artifact,
    )
    manifest = {
        "schema_version": 1,
        "candidate": "fingerprint_mlp" if mode == "fingerprint" else "csk_inspired_variant",
        "implementation": "independent; not an official CSK-DDI reproduction",
        "mode": mode,
        "task": dataset.task,
        "evaluation": dataset.evaluation,
        "seed": seed,
        "epochs": epochs,
        "dataset_sha256": dataset.digest(),
        "checkpoint_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "source": dataset.source,
        "license": dataset.license,
        "seconds": time.perf_counter() - started,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "metrics": report,
        "history": history,
        "serving_approved": False,
        "limitations": [
            "Event classification conditional on supplied interaction records; not occurrence prediction.",
            "Drug identities and pair inverses are audited; molecular-scaffold and temporal splits are not implemented.",
            "Input source completeness and target-equivalent relation declarations require dataset review.",
        ],
    }
    (output / "evaluation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--mode", choices=["combined", "molecule", "context", "fingerprint"], default="combined"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = train(
        Dataset.read(args.dataset), args.output, args.mode, args.epochs, args.seed, args.device
    )
    print(
        json.dumps(
            {k: result[k] for k in ("candidate", "mode", "metrics", "serving_approved")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
