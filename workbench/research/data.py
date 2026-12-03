import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class ContextEdge(BaseModel):
    relation: str
    neighbor: str
    neighbor_type: str
    source: str


class ResearchDrug(BaseModel):
    smiles: str
    source: str
    context: list[ContextEdge] = []


class Example(BaseModel):
    head: str
    tail: str
    label: int = Field(ge=0)
    split: str


class Dataset(BaseModel):
    schema_version: int = 1
    task: str = "interaction_event"
    evaluation: str
    source: str
    license: str
    labels: list[str]
    excluded_context_relations: list[str]
    drugs: dict[str, ResearchDrug]
    examples: list[Example]

    @model_validator(mode="after")
    def audit(self):
        if self.schema_version != 1 or self.task != "interaction_event":
            raise ValueError(
                "Only schema 1, single-label interaction-event classification is supported"
            )
        if self.evaluation not in {"pair_disjoint", "one_unseen", "both_unseen"}:
            raise ValueError("Specify pair_disjoint, one_unseen or both_unseen evaluation")
        if not self.source.strip() or not self.license.strip() or len(self.labels) < 2:
            raise ValueError("Dataset source, license and at least two event labels are required")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Label names must be unique")
        if not self.excluded_context_relations:
            raise ValueError("Declare target and equivalent DDI relations excluded from context")
        groups, directed_labels, exact = {}, {}, set()
        entities = {split: set() for split in ("train", "validation", "test")}
        for e in self.examples:
            if e.split not in entities or e.head not in self.drugs or e.tail not in self.drugs:
                raise ValueError("Unknown split or drug ID")
            if e.head == e.tail or e.label >= len(self.labels):
                raise ValueError("Invalid pair or label index")
            pair = tuple(sorted((e.head, e.tail)))
            if pair in groups and groups[pair] != e.split:
                raise ValueError("A pair or its reverse occurs in multiple splits")
            groups[pair] = e.split
            directed = (e.head, e.tail)
            if directed in directed_labels and directed_labels[directed] != e.label:
                raise ValueError(
                    "Multiple event labels for a directed pair require a multilabel task"
                )
            directed_labels[directed] = e.label
            if (e.head, e.tail, e.label) in exact:
                raise ValueError("Duplicate example")
            exact.add((e.head, e.tail, e.label))
            entities[e.split].update((e.head, e.tail))
        if any(not value for value in entities.values()):
            raise ValueError("Train, validation and test examples are all required")
        if {e.label for e in self.examples if e.split == "train"} != set(range(len(self.labels))):
            raise ValueError("Every target label must occur in training")
        for d in self.drugs.values():
            if not d.source.strip():
                raise ValueError("Each molecule requires source provenance")
            for edge in d.context:
                if edge.neighbor in self.drugs or edge.neighbor_type.casefold() in {
                    "drug",
                    "compound",
                }:
                    raise ValueError("Drug–drug context is excluded from the multimodal experiment")
                if edge.relation in self.excluded_context_relations or not edge.source.strip():
                    raise ValueError("Target-equivalent context or missing edge provenance")
        if self.evaluation != "pair_disjoint":
            train = entities["train"]
            unseen = {}
            for split in ("validation", "test"):
                expected = 1 if self.evaluation == "one_unseen" else 2
                for e in (x for x in self.examples if x.split == split):
                    if sum(x not in train for x in (e.head, e.tail)) != expected:
                        raise ValueError(f"{split} does not satisfy {self.evaluation}")
                unseen[split] = entities[split] - train
            if unseen["validation"] & unseen["test"]:
                raise ValueError("Validation and test share held-out drug identities")
        return self

    @classmethod
    def read(cls, path):
        return cls.model_validate_json(Path(path).read_text())

    def digest(self):
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()

    def vocabulary(self):
        training = {i for e in self.examples if e.split == "train" for i in (e.head, e.tail)}
        relations = sorted({e.relation for d in training for e in self.drugs[d].context})
        neighbors = sorted(
            {f"{e.neighbor_type}:{e.neighbor}" for d in training for e in self.drugs[d].context}
        )
        return (
            {x: i + 1 for i, x in enumerate(relations)},
            {x: i + 1 for i, x in enumerate(neighbors)},
        )
