import { useEffect, useRef } from "react";
import cytoscape from "cytoscape";
import type { Investigation } from "./types";
import { graphData } from "./graph-data";

export function EvidenceGraph({
  run,
  onSelect,
}: {
  run: Investigation;
  onSelect: (ids: string[]) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const graph = graphData(run);
    const cy = cytoscape({
      container: ref.current,
      elements: [
        ...graph.nodes.map((n) => ({ data: n })),
        ...graph.edges.map((e) => ({ data: e })),
      ],
      layout: {
        name: "circle",
        animate: false,
        padding: 45,
        nodeDimensionsIncludeLabels: true,
      },
      style: [
        {
          selector: "node",
          style: {
            label: "data(label)",
            "font-family": "system-ui",
            "font-size": 11,
            color: "#233e43",
            "text-wrap": "wrap",
            "text-max-width": "90px",
            "text-valign": "bottom",
            "text-margin-y": 8,
            "background-color": "#d0dddc",
            width: 24,
            height: 24,
          },
        },
        {
          selector: 'node[kind = "drug"]',
          style: {
            "background-color": "#167c77",
            width: 42,
            height: 42,
            "font-weight": 700,
          },
        },
        {
          selector: 'node[kind = "target"]',
          style: {
            "background-color": "#c6954f",
            shape: "diamond",
            width: 32,
            height: 32,
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.2,
            "line-color": "#b6c8c6",
            "target-arrow-color": "#b6c8c6",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
          },
        },
        {
          selector: ":selected",
          style: {
            "border-width": 3,
            "border-color": "#132f36",
            "line-color": "#167c77",
          },
        },
      ],
      minZoom: 0.35,
      maxZoom: 2,
    });
    cy.on("tap", "node, edge", (e) =>
      onSelect(e.target.data("evidence_ids") || []),
    );
    const observer = new ResizeObserver(() => {
      cy.resize();
      cy.fit(undefined, 35);
    });
    observer.observe(ref.current);
    return () => {
      observer.disconnect();
      cy.destroy();
    };
  }, [run, onSelect]);
  return (
    <div
      ref={ref}
      className="graph"
      role="img"
      aria-label="Source-linked evidence graph. The relationship list below provides keyboard access."
    />
  );
}
