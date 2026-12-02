import type { Evidence, Investigation, SourceRef } from "./types";

export type GraphInput = Pick<Investigation, "nodes" | "edges"> & {
  evidence: (Pick<Evidence, "id" | "kind" | "drug_rxcui"> & {
    source: Pick<SourceRef, "id" | "version">;
  })[];
};

export function graphData(run: GraphInput) {
  const nodes = run.nodes
    .filter((n) => n.kind !== "evidence")
    .map((n) => ({ ...n }));
  const mapping = new Map<string, string>();
  const groups = new Map<
    string,
    { id: string; label: string; kind: string; evidence_ids: string[] }
  >();
  for (const e of run.evidence.filter((e) => e.kind === "label_passage")) {
    const id = `label:${e.drug_rxcui}:${e.source.id}`;
    const group = groups.get(id) || {
      id,
      label: `Label v${e.source.version ?? "unknown"}`,
      kind: "evidence",
      evidence_ids: [],
    };
    group.evidence_ids.push(e.id);
    groups.set(id, group);
    mapping.set(`evidence:${e.id}`, id);
  }
  nodes.push(
    ...[...groups.values()].map((n) => ({
      ...n,
      label: `${n.label}\n${n.evidence_ids.length} passages`,
    })),
  );
  const edges = new Map<string, Investigation["edges"][number]>();
  for (const e of run.edges) {
    const source = mapping.get(e.source) || e.source,
      target = mapping.get(e.target) || e.target;
    const key = JSON.stringify([source, target, e.label]);
    const edge = edges.get(key) || {
      ...e,
      id: `edge:${edges.size}`,
      source,
      target,
      evidence_ids: [],
    };
    edge.evidence_ids = [...new Set([...edge.evidence_ids, ...e.evidence_ids])];
    edges.set(key, edge);
  }
  return { nodes, edges: [...edges.values()] };
}
