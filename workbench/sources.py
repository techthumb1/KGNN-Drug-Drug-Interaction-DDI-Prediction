import asyncio
import hashlib
import re
from urllib.parse import quote

from defusedxml import ElementTree

from workbench.contracts import Compound, Coverage, Drug, Evidence
from workbench.http import SourceClient, SourceError

RX = "https://rxnav.nlm.nih.gov/REST"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
DAILYMED = "https://dailymed.nlm.nih.gov/dailymed"
OT = "https://api.platform.opentargets.org/api/v4/graphql"
NS = {"s": "urn:hl7-org:v3"}
SECTIONS = {"34073-7", "34070-3", "43685-7", "34066-1", "34090-1", "43679-0", "43681-6", "43682-4"}


class ResolutionError(Exception):
    def __init__(self, message, candidates=None):
        super().__init__(message)
        self.candidates = candidates or []


def normalized(text):
    return " ".join(text.casefold().split())


async def resolve_drug(client: SourceClient, query: str):
    query = " ".join(query.split())
    data, ref = await client.json(
        "RxNorm", RX + "/rxcui.json", params={"name": query, "search": "2"}
    )
    ids = data.get("idGroup", {}).get("rxnormId", [])
    if len(ids) != 1:
        raise ResolutionError("Enter an unambiguous drug or single-ingredient product name.", ids)
    data, props_ref = await client.json("RxNorm", f"{RX}/rxcui/{ids[0]}/properties.json")
    props = data.get("properties")
    if not props:
        raise ResolutionError("RxNorm did not return an active concept for this name.")
    sources = [ref, props_ref]
    if props["tty"] == "IN":
        ingredient = props
    else:
        data, ingredient_ref = await client.json(
            "RxNorm", f"{RX}/rxcui/{ids[0]}/related.json", params={"tty": "IN"}
        )
        sources.append(ingredient_ref)
        ingredients = {
            p["rxcui"]: p
            for g in data.get("relatedGroup", {}).get("conceptGroup", [])
            for p in g.get("conceptProperties", [])
            if p.get("tty") == "IN"
        }
        if len(ingredients) != 1:
            raise ResolutionError(
                "This entry does not resolve to one ingredient; use individual ingredient names.",
                [p["name"] for p in ingredients.values()],
            )
        ingredient = next(iter(ingredients.values()))
    return Drug(
        query=query,
        name=ingredient["name"],
        rxcui=ingredient["rxcui"],
        normalized_from=props["name"],
        sources=sources,
    )


async def compound(client: SourceClient, drug: Drug):
    data, _ = await client.json(
        "PubChem", f"{PUBCHEM}/compound/name/{quote(drug.name, safe='')}/cids/JSON"
    )
    ids = data.get("IdentifierList", {}).get("CID", [])
    if len(ids) != 1:
        raise SourceError("PubChem did not return a unique compound for the normalized ingredient")
    fields = "IsomericSMILES,InChIKey,MolecularFormula,MolecularWeight"
    data, ref = await client.json(
        "PubChem", f"{PUBCHEM}/compound/cid/{ids[0]}/property/{fields}/JSON"
    )
    p = data["PropertyTable"]["Properties"][0]
    smiles = p.get("SMILES", p.get("IsomericSMILES"))
    if not smiles:
        raise SourceError("PubChem did not return stereochemical SMILES")
    return Compound(
        cid=p["CID"],
        smiles=smiles,
        inchikey=p["InChIKey"],
        formula=p["MolecularFormula"],
        molecular_weight=str(p["MolecularWeight"]),
        source=ref,
        image_url=f"{PUBCHEM}/compound/cid/{p['CID']}/PNG?image_size=large",
    )


def parse_label(body: bytes, ref, owner: Drug, counterpart: Drug, title: str):
    root = ElementTree.fromstring(body)
    set_id, version = root.find("s:setId", NS), root.find("s:versionNumber", NS)
    if set_id is None or version is None:
        raise SourceError("DailyMed label lacks its set ID or version")
    expected_set = ref.url.rsplit("/", 1)[-1].removesuffix(".xml")
    if set_id.get("root") != expected_set or not (version.get("value") or "").isdigit():
        raise SourceError("DailyMed label identity or version could not be verified")
    label_ref = ref.model_copy(
        update={
            "version": version.get("value"),
            "url": f"{DAILYMED}/drugInfo.cfm?setid={set_id.get('root')}",
        }
    )
    pattern = re.compile(r"(?<!\w)" + re.escape(counterpart.name) + r"(?!\w)", re.IGNORECASE)
    evidence, seen = [], set()
    parents = {child: parent for parent in root.iter() for child in parent}
    for section in root.findall(".//s:section", NS):
        code = section.find("s:code", NS)
        ancestor = section
        in_scope = False
        while ancestor is not None:
            ancestor_code = ancestor.find("s:code", NS)
            if ancestor_code is not None and ancestor_code.get("code") in SECTIONS:
                in_scope = True
                break
            ancestor = parents.get(ancestor)
        if not in_scope:
            continue
        title_node, text_node = section.find("s:title", NS), section.find("s:text", NS)
        if text_node is None:
            continue
        section_name = (
            " ".join(" ".join(title_node.itertext()).split())
            if title_node is not None
            else code.get("displayName", "Label")
            if code is not None
            else "Label"
        )
        # Top-level blocks preserve list/table context and avoid counting nested paragraphs twice.
        blocks = list(text_node) or [text_node]
        for block in blocks:
            text = " ".join(" ".join(block.itertext()).split())
            if not pattern.search(text) or text in seen:
                continue
            seen.add(text)
            # Keep the exact normalized source block; never synthesize an interaction from keywords.
            identifier = hashlib.sha256(
                (ref.id + owner.rxcui + section_name + text).encode()
            ).hexdigest()[:24]
            evidence.append(
                Evidence(
                    id=identifier,
                    kind="label_passage",
                    drug_rxcui=owner.rxcui,
                    title=title,
                    section=section_name,
                    text=text,
                    source=label_ref,
                    counterpart_mentioned=True,
                )
            )
    return evidence


async def labels(client: SourceClient, owner: Drug, counterpart: Drug, limit: int):
    data, _ = await client.json(
        "DailyMed",
        f"{DAILYMED}/services/v2/spls.json",
        params={"drug_name": owner.name, "pagesize": limit},
    )
    hits = data.get("data", [])[:limit]
    total = int(data.get("metadata", {}).get("total_elements", len(hits)))

    async def get(hit):
        body, ref = await client.fetch(
            "DailyMed", f"{DAILYMED}/services/v2/spls/{hit['setid']}.xml"
        )
        return parse_label(body, ref, owner, counterpart, hit["title"])

    results = await asyncio.gather(*(get(h) for h in hits), return_exceptions=True)
    evidence = [e for result in results if isinstance(result, list) for e in result]
    failed = sum(isinstance(result, BaseException) for result in results)
    status = "not_found" if not hits else "partial" if failed or total > len(hits) else "available"
    detail = (
        f"Searched {len(hits) - failed} of {total} label records for the counterpart ingredient; "
        "class-only statements and other products may not be retrieved."
    )
    if failed:
        detail += f" {failed} selected labels could not be read."
    return evidence, Coverage(
        source="DailyMed",
        drug=owner.name,
        status=status,
        retrieved=len(hits) - failed,
        total_available=total,
        detail=detail,
    )


async def targets(client: SourceClient, drug: Drug):
    query = """query($name: String!) {
      search(queryString: $name, entityNames: [\"drug\"], page: {index: 0, size: 10}) {
        hits { id name entity }
      }
    }"""
    data, _ = await client.json(
        "Open Targets", OT, payload={"query": query, "variables": {"name": drug.name}}
    )
    if data.get("errors"):
        raise SourceError("Open Targets rejected the drug lookup")
    hits = [
        h for h in data["data"]["search"]["hits"] if normalized(h["name"]) == normalized(drug.name)
    ]
    if len(hits) != 1:
        return [], Coverage(
            source="Open Targets",
            drug=drug.name,
            status="not_found",
            detail="No unique exact-name drug match; no target association was inferred.",
        )
    query = """query($id: String!) {
      drug(chemblId: $id) { id name mechanismsOfAction {
        rows { mechanismOfAction actionType targets { id approvedSymbol } }
      } }
    }"""
    data, ref = await client.json(
        "Open Targets", OT, payload={"query": query, "variables": {"id": hits[0]["id"]}}
    )
    if data.get("errors") or not data.get("data", {}).get("drug"):
        raise SourceError("Open Targets did not return mechanism records")
    ref = ref.model_copy(update={"url": f"https://platform.opentargets.org/drug/{hits[0]['id']}"})
    rows = (data["data"]["drug"].get("mechanismsOfAction") or {}).get("rows", [])
    evidence = []
    for row in rows:
        for target in row.get("targets", []):
            identifier = hashlib.sha256(
                (ref.id + target["id"] + row["mechanismOfAction"]).encode()
            ).hexdigest()[:24]
            evidence.append(
                Evidence(
                    id=identifier,
                    kind="target_mechanism",
                    drug_rxcui=drug.rxcui,
                    title=f"{drug.name}: {row['actionType']}",
                    section="Mechanism of action",
                    text=row["mechanismOfAction"],
                    target_id=target["id"],
                    target_symbol=target["approvedSymbol"],
                    source=ref,
                )
            )
    return evidence, Coverage(
        source="Open Targets",
        drug=drug.name,
        status="available" if rows else "not_found",
        retrieved=len(rows),
        total_available=len(rows),
        detail="Recorded drug mechanisms; these do not by themselves establish a pair interaction.",
    )
