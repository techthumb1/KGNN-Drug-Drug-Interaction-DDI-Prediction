export type SourceRef = {
  id: string;
  source: string;
  url: string;
  retrieved_at: string;
  sha256: string;
  version: string | null;
};
export type Drug = {
  query: string;
  name: string;
  rxcui: string;
  normalized_from: string;
  compound: {
    cid: number;
    smiles: string;
    inchikey: string;
    formula: string;
    molecular_weight: string;
    image_url: string;
    source: SourceRef;
  } | null;
};
export type Evidence = {
  id: string;
  kind: "label_passage" | "target_mechanism";
  drug_rxcui: string;
  title: string;
  section: string;
  text: string;
  source: SourceRef;
  counterpart_mentioned: boolean;
  target_symbol: string | null;
};
export type Investigation = {
  id: string;
  created_at: string;
  status: string;
  drugs: Drug[];
  statements: { text: string; evidence_ids: string[] }[];
  evidence: Evidence[];
  coverage: {
    source: string;
    drug: string;
    status: string;
    retrieved: number;
    total_available: number | null;
    detail: string;
  }[];
  nodes: { id: string; label: string; kind: string; evidence_ids: string[] }[];
  edges: {
    id: string;
    source: string;
    target: string;
    label: string;
    evidence_ids: string[];
  }[];
  scope: string;
  synthesis_method: string;
  prediction_status: string;
};
