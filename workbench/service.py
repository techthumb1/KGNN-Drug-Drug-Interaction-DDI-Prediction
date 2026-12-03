import asyncio
import uuid

from workbench import sources
from workbench.contracts import Coverage, GraphEdge, GraphNode, Investigation, Statement
from workbench.storage import now


class InvestigationService:
    def __init__(self, client, store, settings):
        self.client, self.store, self.settings = client, store, settings

    async def investigate(self, drug_a: str, drug_b: str):
        drugs = await asyncio.gather(
            sources.resolve_drug(self.client, drug_a), sources.resolve_drug(self.client, drug_b)
        )
        if drugs[0].rxcui == drugs[1].rxcui:
            raise sources.ResolutionError("Both names resolve to the same ingredient.")
        evidence, coverage = [], []

        async def enrich(drug, other):
            results = await asyncio.gather(
                sources.compound(self.client, drug),
                sources.labels(self.client, drug, other, self.settings.labels_per_drug),
                sources.targets(self.client, drug),
                return_exceptions=True,
            )
            for name, result in zip(["PubChem", "DailyMed", "Open Targets"], results, strict=True):
                if isinstance(result, BaseException):
                    coverage.append(
                        Coverage(
                            source=name,
                            drug=drug.name,
                            status="unavailable",
                            detail=f"{name} could not supply usable records in this run.",
                        )
                    )
                elif name == "PubChem":
                    drug.compound = result
                    coverage.append(
                        Coverage(
                            source=name,
                            drug=drug.name,
                            status="available",
                            retrieved=1,
                            total_available=1,
                            detail="Unique compound match for the normalized ingredient.",
                        )
                    )
                else:
                    evidence.extend(result[0])
                    coverage.append(result[1])

        await asyncio.gather(enrich(drugs[0], drugs[1]), enrich(drugs[1], drugs[0]))
        evidence = sorted(
            {e.id: e for e in evidence}.values(), key=lambda e: (e.kind, e.title, e.id)
        )
        statements, nodes, edges = [], {}, []
        for drug in drugs:
            node_id = "rxnorm:" + drug.rxcui
            nodes[node_id] = GraphNode(id=node_id, label=drug.name, kind="drug")
            matches = [
                e for e in evidence if e.drug_rxcui == drug.rxcui and e.counterpart_mentioned
            ]
            if matches:
                statements.append(
                    Statement(
                        text=f"Retrieved {len(matches)} label passages for {drug.name} "
                        "that name the other ingredient. Review the source wording and label version below.",
                        evidence_ids=[e.id for e in matches],
                    )
                )
        for e in evidence:
            owner = "rxnorm:" + e.drug_rxcui
            if e.kind == "label_passage":
                eid = "evidence:" + e.id
                nodes[eid] = GraphNode(
                    id=eid, label=e.section, kind="evidence", evidence_ids=[e.id]
                )
                edges.append(
                    GraphEdge(
                        id=e.id + ":label",
                        source=owner,
                        target=eid,
                        label="label passage",
                        evidence_ids=[e.id],
                    )
                )
                other = next(d for d in drugs if d.rxcui != e.drug_rxcui)
                edges.append(
                    GraphEdge(
                        id=e.id + ":mention",
                        source=eid,
                        target="rxnorm:" + other.rxcui,
                        label="mentions ingredient",
                        evidence_ids=[e.id],
                    )
                )
            else:
                target = "ensembl:" + e.target_id
                if target not in nodes:
                    nodes[target] = GraphNode(id=target, label=e.target_symbol, kind="target")
                nodes[target].evidence_ids.append(e.id)
                edges.append(
                    GraphEdge(
                        id=e.id + ":target",
                        source=owner,
                        target=target,
                        label="recorded mechanism target",
                        evidence_ids=[e.id],
                    )
                )
        if not statements:
            statements.append(
                Statement(
                    text="No counterpart-naming passages were retrieved within this label search. "
                    "Review coverage before drawing any conclusion.",
                    evidence_ids=[],
                )
            )
        investigation = Investigation(
            id=str(uuid.uuid4()),
            created_at=now(),
            drugs=drugs,
            status="partial"
            if any(c.status in ("partial", "unavailable") for c in coverage)
            else "complete",
            evidence=evidence,
            coverage=sorted(coverage, key=lambda c: (c.drug, c.source)),
            statements=statements,
            nodes=list(nodes.values()),
            edges=edges,
        )
        await asyncio.to_thread(self.store.save_investigation, investigation)
        return investigation
