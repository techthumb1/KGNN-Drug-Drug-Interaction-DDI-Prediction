from typing import Literal

from pydantic import BaseModel, Field


class PairRequest(BaseModel):
    drug_a: str = Field(min_length=2, max_length=120)
    drug_b: str = Field(min_length=2, max_length=120)


class SourceRef(BaseModel):
    id: str
    source: str
    url: str
    retrieved_at: str
    sha256: str
    version: str | None = None


class Compound(BaseModel):
    cid: int
    smiles: str
    inchikey: str
    formula: str
    molecular_weight: str
    image_url: str
    source: SourceRef


class Drug(BaseModel):
    query: str
    name: str
    rxcui: str
    normalized_from: str
    sources: list[SourceRef]
    compound: Compound | None = None


class Evidence(BaseModel):
    id: str
    kind: Literal["label_passage", "target_mechanism"]
    drug_rxcui: str
    title: str
    section: str
    text: str
    source: SourceRef
    counterpart_mentioned: bool = False
    target_id: str | None = None
    target_symbol: str | None = None


class Coverage(BaseModel):
    source: str
    drug: str
    status: Literal["available", "partial", "unavailable", "not_found"]
    retrieved: int = 0
    total_available: int | None = None
    detail: str


class GraphNode(BaseModel):
    id: str
    label: str
    kind: Literal["drug", "evidence", "target"]
    evidence_ids: list[str] = []


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    label: str
    evidence_ids: list[str]


class Statement(BaseModel):
    text: str
    evidence_ids: list[str]


class Investigation(BaseModel):
    id: str
    created_at: str
    status: Literal["complete", "partial"]
    drugs: list[Drug]
    statements: list[Statement]
    evidence: list[Evidence]
    coverage: list[Coverage]
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    synthesis_method: str = "Deterministic retrieval with linked source passages"
    prediction_status: str = "No validated workbench predictor is installed."
    scope: str = (
        "Ingredient-level research. Label coverage is bounded and may vary by product and version. "
        "No matching passage does not establish that a pair is safe."
    )
