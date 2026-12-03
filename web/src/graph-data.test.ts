import { expect, it } from "vitest";
import { graphData, type GraphInput } from "./graph-data";

it("collapses passages by document while retaining every citation on both connections", () => {
  const run: GraphInput = {
    nodes: [
      { id: "drug:1", kind: "drug", label: "fixture", evidence_ids: [] },
      {
        id: "evidence:a",
        kind: "evidence",
        label: "fixture a",
        evidence_ids: ["a"],
      },
      {
        id: "evidence:b",
        kind: "evidence",
        label: "fixture b",
        evidence_ids: ["b"],
      },
    ],
    evidence: [
      {
        id: "a",
        kind: "label_passage",
        drug_rxcui: "1",
        source: { id: "source", version: "2" },
      },
      {
        id: "b",
        kind: "label_passage",
        drug_rxcui: "1",
        source: { id: "source", version: "2" },
      },
    ],
    edges: [
      {
        id: "a",
        source: "drug:1",
        target: "evidence:a",
        label: "label passage",
        evidence_ids: ["a"],
      },
      {
        id: "b",
        source: "drug:1",
        target: "evidence:b",
        label: "label passage",
        evidence_ids: ["b"],
      },
    ],
  };
  const graph = graphData(run);
  expect(graph.nodes).toHaveLength(2);
  expect(graph.edges).toHaveLength(1);
  expect(graph.edges[0].evidence_ids).toEqual(["a", "b"]);
  expect(graph.nodes.find((n) => n.kind === "evidence")?.evidence_ids).toEqual([
    "a",
    "b",
  ]);
  expect(run.edges[0].evidence_ids).toEqual(["a"]);
});
