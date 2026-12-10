"""Build a DDI event dataset for workbench.research from a DrugBank slim export.

DrugBank states interactions as sentences, while the research contract in
workbench/research/data.py wants one categorical event per directed pair. This
script performs that conversion and nothing else: it reads the parsed export,
assigns an event label by matching sentence templates, resolves the partner
name to a DrugBank ID, splits the pairs under a declared evaluation mode, and
writes the four files that `workbench.research.prepare import` consumes.

Licensing note: DrugBank academic data is CC BY-NC 4.0. Keep the generated
dataset out of the public repository and cite DrugBank in any write-up.

Steps (run in order; each writes files the next one reads):

    python build_ddi_dataset.py label    --slim backend/drugbank_data/drugbank_slim.json \
                                         --links backend/drugbank_data/drugbank_all_drug_links.csv \
                                         --out data/labeled_pairs.csv --report data/unmatched.csv
    python build_ddi_dataset.py split    --pairs data/labeled_pairs.csv \
                                         --evaluation one_unseen --out data/events.csv
    python build_ddi_dataset.py molecules --events data/events.csv \
                                         --links backend/drugbank_data/drugbank_all_drug_links.csv \
                                         --out data/drugs.csv --cache data/smiles_cache.json
    python build_ddi_dataset.py context  --events data/events.csv --out data/context.csv
    python build_ddi_dataset.py metadata --pairs data/labeled_pairs.csv \
                                         --evaluation one_unseen --release 5.1.13 \
                                         --out data/metadata.json
"""

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# --------------------------------------------------------------------------- labeling

# Two placeholders stand in for the drug names before matching, so a template
# can say which slot causes the effect and which one receives it.
OWNER, PARTNER = "§1§", "§2§"
SLOT = r"§[12]§"

# Mechanism words are collapsed onto a stable label name. Anything appearing in
# a "risk or severity of X" or "X activities" sentence is collapsed by default,
# because those slots carry hundreds of distinct effect words and would leave a
# label set too sparse for macro-F1 to mean anything. Pass --granular to keep them.
MECHANISMS = {
    "metabolism": "metabolism",
    "serum concentration": "serum_concentration",
    "absorption": "absorption",
    "bioavailability": "bioavailability",
    "protein binding": "protein_binding",
    "excretion": "excretion",
    "therapeutic efficacy": "therapeutic_efficacy",
    "central nervous system depressant (cns depressant)": "cns_depression",
}
DIRECTIONS = {"increase": "increase", "increased": "increase",
              "decrease": "decrease", "decreased": "decrease", "reduced": "decrease"}

# Ordered: the first template that matches wins, so specific patterns precede
# general ones. `affected` receives the effect and `precipitant` causes it;
# a template with `symmetric` describes a joint risk with no direction.
TEMPLATES = [
    dict(
        name="active_metabolite",
        pattern=rf"^the serum concentration of (?:the active metabolites|.{{1,70}}?, an active metabolite)"
                rf" of (?P<affected>{SLOT}) can be (?P<direction>increased|decreased|reduced)"
                rf" when(?: {SLOT})?(?: is)?(?: used)?(?: in combination with| combined with)"
                rf" (?P<precipitant>{SLOT})(?: resulting in .+)?\.?$",
        mechanism="active_metabolite_concentration",
    ),
    dict(
        name="absorption_phrase",
        pattern=rf"^(?P<precipitant>{SLOT}) can cause an? (?P<direction>decrease|increase)"
                rf" in the absorption of (?P<affected>{SLOT}) resulting in an? \w+ serum"
                rf" concentration and potentially a(?:n)? [\w ]+\.?$",
        mechanism="absorption",
    ),
    dict(
        name="mechanism_of",
        pattern=rf"^the (?P<mechanism>.+?) of (?P<affected>{SLOT}) can be"
                rf" (?P<direction>increased|decreased|reduced) when(?: it is)?(?: used)?"
                rf"(?: in combination with| combined with) (?P<precipitant>{SLOT})\.?$",
    ),
    dict(
        name="excretion_rate",
        pattern=rf"^(?P<precipitant>{SLOT}) may (?P<direction>increase|decrease) the excretion rate of"
                rf" (?P<affected>{SLOT}) which could result in a (?:lower|higher) serum level"
                rf"(?: and potentially a reduction in efficacy)?\.?$",
        mechanism="excretion",
    ),
    dict(
        name="activities",
        pattern=rf"^(?P<precipitant>{SLOT}) may (?P<direction>increase|decrease) the"
                rf" (?P<effect>.+?) activities of (?P<affected>{SLOT})\.?$",
        mechanism="activity",
        collapses="effect",
    ),
    dict(
        name="hypersensitivity",
        pattern=rf"^the risk of a hypersensitivity reaction to (?P<affected>{SLOT}) is"
                rf" (?P<direction>increased|decreased) when(?: it is)?"
                rf"(?: in combination with| combined with) (?P<precipitant>{SLOT})\.?$",
        mechanism="hypersensitivity_risk",
    ),
    dict(
        name="diagnostic_agent",
        pattern=rf"^(?P<precipitant>{SLOT}) may (?P<direction>increase|decrease) effectiveness of"
                rf" (?P<affected>{SLOT}) as a diagnostic agent\.?$",
        mechanism="diagnostic_effectiveness",
    ),
    dict(
        name="risk_or_severity",
        pattern=rf"^the risk or severity of (?P<effect>.+?) can be"
                rf" (?P<direction>increased|decreased) when (?P<left>{SLOT}) is"
                rf" combined with (?P<right>{SLOT})\.?$",
        mechanism="adverse_effect_risk",
        collapses="effect",
        symmetric=True,
    ),
]

LOOSE = rf"(?:{SLOT}|[^,.;]{{1,45}}?)"

for template in TEMPLATES:
    template["regex"] = re.compile(template["pattern"], re.IGNORECASE)
    # The same template with either slot allowed to be a literal drug name.
    template["loose"] = re.compile(template["pattern"].replace(SLOT, LOOSE), re.IGNORECASE)


def normalize(description, owner_name, partner_name):
    """Replace both drug names with slot markers, longest name first."""
    text = " ".join(description.split())
    for name, token in sorted(
        ((owner_name, OWNER), (partner_name, PARTNER)), key=lambda x: -len(x[0])
    ):
        if not name:
            continue
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", token, text, flags=re.IGNORECASE)
    return text


def classify(description, owner_name, partner_name, granular=False):
    """Return (precipitant_slot, affected_slot, label, symmetric) or None."""
    text = normalize(description, owner_name, partner_name)
    # DrugBank sometimes writes a synonym of the partner ("Rifampicin" where the
    # record says "Rifampin"), so the partner marker is missing. The record still
    # names the partner, and a template anchored end to end pins which slot it is,
    # so the loose pass accepts a literal name in the slot the marker should fill.
    loose = PARTNER not in text
    if OWNER not in text:
        return None  # without the owner there is nothing to anchor direction on
    for template in TEMPLATES:
        match = (template["loose"] if loose else template["regex"]).match(text)
        if not match:
            continue
        groups = match.groupdict()
        direction = DIRECTIONS.get(groups["direction"].casefold())
        if direction is None:
            return None

        mechanism = template.get("mechanism")
        if mechanism is None:
            raw = groups.get("mechanism", "").casefold().strip()
            mechanism = MECHANISMS.get(raw)
            if mechanism is None:
                return None  # an unrecognized mechanism is reported, not guessed
        elif granular and template.get("collapses"):
            detail = re.sub(r"[^a-z0-9]+", "_", groups[template["collapses"]].casefold()).strip("_")
            mechanism = f"{mechanism}__{detail}" if detail else mechanism

        label = f"{mechanism}_{direction}"
        if template.get("symmetric"):
            return None, None, label, True
        return groups["precipitant"], groups["affected"], label, False
    return None


def iter_records(path, chunk=1 << 22):
    """Yield records from a JSON array too large to hold in memory at once."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as handle:
        buffer, started = "", False
        while True:
            block = handle.read(chunk)
            if not block and not buffer.strip():
                return
            buffer += block
            if not started:
                opening = buffer.find("[")
                if opening < 0:
                    continue
                buffer, started = buffer[opening + 1:], True
            while True:
                stripped = buffer.lstrip()
                offset = len(buffer) - len(stripped)
                if not stripped or stripped[0] == "]":
                    buffer = stripped
                    break
                if stripped[0] == ",":
                    buffer = stripped[1:]
                    continue
                try:
                    record, end = decoder.raw_decode(stripped)
                except ValueError:
                    break  # record straddles the chunk boundary; read more
                buffer = buffer[offset + end:]
                yield record
            if not block:
                return


def index_from_records(path):
    """Name to DrugBank ID, and DrugBank ID to PubChem CID, from the export."""
    by_name, cid = {}, {}
    for entry in iter_records(path):
        identifier = (entry.get("drugbank_id") or "").strip().upper()
        name = (entry.get("name") or "").strip()
        if not identifier or not name:
            continue
        by_name.setdefault(name.casefold(), identifier)
        raw = entry.get("pubchem")
        if raw not in (None, ""):
            cid[identifier] = str(raw).strip()
    return by_name, cid


def read_links(path):
    """DrugBank ID, name and PubChem CID from drugbank_all_drug_links.csv."""
    by_name, cid = {}, {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            identifier = (row.get("DrugBank ID") or "").strip().upper()
            name = (row.get("Name") or "").strip()
            if not identifier or not name:
                continue
            by_name.setdefault(name.casefold(), identifier)
            raw = (row.get("PubChem Compound ID") or "").strip()
            if raw:
                cid[identifier] = str(int(float(raw)))
    return by_name, cid


def command_label(args):
    if args.links and Path(args.links).is_file():
        by_name, _ = read_links(args.links)
    else:
        print("No links CSV; building the name index from the export itself.")
        by_name, _ = index_from_records(args.slim)
    print(f"Name index: {len(by_name):,} drugs")
    records = iter_records(args.slim)

    directed, unmatched, stats = defaultdict(set), [], Counter()
    patterns = Counter()
    for entry in records:
        owner = (entry.get("drugbank_id") or "").strip().upper()
        owner_name = (entry.get("name") or "").strip()
        if not owner or not owner_name:
            continue
        for interaction in entry.get("interactions") or []:
            partner_name = (interaction.get("name") or "").strip()
            description = (interaction.get("description") or "").strip()
            partner = by_name.get(partner_name.casefold())
            if not partner or partner == owner or not description:
                stats["unresolved_partner"] += 1
                continue
            stats["interactions"] += 1

            result = classify(description, owner_name, partner_name, args.granular)
            if result is None:
                stats["unmatched"] += 1
                patterns[normalize(description, owner_name, partner_name)] += 1
                if len(unmatched) < args.report_limit:
                    unmatched.append((owner, partner, description))
                continue
            precipitant, affected, label, symmetric = result
            if symmetric:
                head, tail = sorted((owner, partner))
            else:
                # A slot holding the owner marker is the owner; anything else is
                # the partner, whose identity comes from the record, not the text.
                head = owner if precipitant.strip() == OWNER else partner
                tail = owner if affected.strip() == OWNER else partner
                if head == tail:
                    stats["ambiguous_slots"] += 1
                    continue
            directed[(head, tail)].add(label)
            stats["labeled"] += 1

    # The contract rejects a directed pair carrying two labels, so a conflicted
    # pair is dropped rather than resolved by picking one.
    pairs, conflicts = {}, 0
    for pair, labels in directed.items():
        if len(labels) == 1:
            pairs[pair] = next(iter(labels))
        else:
            conflicts += 1
    stats["conflicting_pairs"] = conflicts

    counts = Counter(pairs.values())
    kept = {label for label, n in counts.items() if n >= args.min_pairs}
    pairs = {pair: label for pair, label in pairs.items() if label in kept}
    stats["dropped_rare_labels"] = len(counts) - len(kept)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["head", "tail", "label"])
        for (head, tail), label in sorted(pairs.items()):
            writer.writerow([head, tail, label])

    if args.report:
        with open(args.report, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["head", "tail", "description"])
            writer.writerows(unmatched)

    # Distinct sentence shapes, drug names already replaced by slot markers. A few
    # hundred thousand unmatched sentences usually collapse to a handful of these,
    # and each one is either a template to add or a sentence that carries no event.
    summary = Path(args.report).with_name("unmatched_patterns.csv") if args.report else None
    if summary:
        with open(summary, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["count", "pattern"])
            for pattern, n in patterns.most_common():
                writer.writerow([n, pattern.replace(OWNER, "{A}").replace(PARTNER, "{B}")])

    print(f"Interactions read:      {stats['interactions']:,}")
    print(f"Partners unresolved:    {stats['unresolved_partner']:,}")
    print(f"Sentences labeled:      {stats['labeled']:,}")
    print(f"Sentences unmatched:    {stats['unmatched']:,}  -> {args.report or 'not written'}")
    print(f"Ambiguous slots:        {stats['ambiguous_slots']:,} (dropped)")
    print(f"Conflicting pairs:      {stats['conflicting_pairs']:,} (dropped)")
    print(f"Labels below --min-pairs {args.min_pairs}: {stats['dropped_rare_labels']} (dropped)")
    print(f"Directed pairs written: {len(pairs):,} across {len(kept)} labels -> {args.out}")
    if stats["unmatched"]:
        share = stats["unmatched"] / max(stats["interactions"], 1)
        print(f"\n{share:.1%} of sentences fell through, in {len(patterns):,} distinct shapes.")
        print(f"Distinct shapes written to {summary}; the 15 most common:\n")
        for pattern, n in patterns.most_common(15):
            shape = pattern.replace(OWNER, "{A}").replace(PARTNER, "{B}")
            print(f"  {n:>8,}  {shape[:150]}")


# --------------------------------------------------------------------------- splitting

def read_pairs(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return [(r["head"], r["tail"], r["label"]) for r in csv.DictReader(handle)]


def split_pair_disjoint(rows, rng, ratios):
    groups = defaultdict(list)
    for head, tail, label in rows:
        groups[tuple(sorted((head, tail)))].append((head, tail, label))
    keys = sorted(groups)
    rng.shuffle(keys)
    n_val = int(len(keys) * ratios[1])
    n_test = int(len(keys) * ratios[2])
    assignment = {}
    for i, key in enumerate(keys):
        assignment[key] = "validation" if i < n_val else "test" if i < n_val + n_test else "train"
    return [(h, t, l, assignment[tuple(sorted((h, t)))]) for h, t, l in rows]


def split_unseen(rows, rng, ratios, expected):
    """Hold out whole drug identities, one or both endpoints per evaluation pair."""
    drugs = sorted({d for head, tail, _ in rows for d in (head, tail)})
    rng.shuffle(drugs)
    n_val = max(int(len(drugs) * ratios[1]), 1)
    n_test = max(int(len(drugs) * ratios[2]), 1)
    held_val = set(drugs[:n_val])
    held_test = set(drugs[n_val:n_val + n_test])
    held = held_val | held_test

    train = [(h, t, l) for h, t, l in rows if h not in held and t not in held]
    train_drugs = {d for h, t, _ in train for d in (h, t)}

    def pick(pool):
        out = []
        for head, tail, label in rows:
            marked = [d in pool for d in (head, tail)]
            if sum(marked) != expected:
                continue
            # every endpoint that is not held out must actually occur in training
            if any(d not in pool and d not in train_drugs for d in (head, tail)):
                continue
            # an endpoint held out for the other split would break disjointness
            if any(d in held and d not in pool for d in (head, tail)):
                continue
            out.append((head, tail, label))
        return out

    validation, test = pick(held_val), pick(held_test)
    return ([(h, t, l, "train") for h, t, l in train]
            + [(h, t, l, "validation") for h, t, l in validation]
            + [(h, t, l, "test") for h, t, l in test])


def command_split(args):
    rows = read_pairs(args.pairs)
    if args.require_molecules:
        # The molecular modes need a structure for both endpoints. Biologics carry
        # no SMILES, so their pairs cannot enter this dataset at all.
        with open(args.require_molecules, newline="", encoding="utf-8") as handle:
            have = {row["drug_id"] for row in csv.DictReader(handle)}
        before = len(rows)
        rows = [r for r in rows if r[0] in have and r[1] in have]
        print(f"Kept {len(rows):,} of {before:,} pairs with a structure for both drugs")
    if args.require_context:
        with open(args.require_context, newline="", encoding="utf-8") as handle:
            have = {row["drug_id"] for row in csv.DictReader(handle)}
        before = len(rows)
        rows = [r for r in rows if r[0] in have and r[1] in have]
        print(f"Kept {len(rows):,} of {before:,} pairs with graph context for both drugs")
    if args.min_pairs:
        # Rarity is judged after filtering, since a label common in the full export
        # can be vanishing once pairs without a structure or context are removed.
        counts = Counter(label for *_, label in rows)
        keep = {label for label, n in counts.items() if n >= args.min_pairs}
        dropped = len(counts) - len(keep)
        rows = [r for r in rows if r[2] in keep]
        if dropped:
            print(f"Dropped {dropped} label(s) under --min-pairs {args.min_pairs}; "
                  f"{len(rows):,} pairs across {len(keep)} labels remain")
    if not rows:
        sys.exit("No pairs survived filtering.")
    ratios = (1 - args.validation - args.test, args.validation, args.test)
    rng = random.Random(args.seed)

    if args.evaluation == "pair_disjoint":
        split = split_pair_disjoint(rows, rng, ratios)
    else:
        expected = 1 if args.evaluation == "one_unseen" else 2
        split = split_unseen(rows, rng, ratios, expected)

    by_split = Counter(s for *_, s in split)
    train_labels = {l for _, _, l, s in split if s == "train"}
    all_labels = {l for _, _, l, _ in split}
    missing = all_labels - train_labels

    # Every label must occur in training, so labels absent there are removed
    # from the dataset entirely rather than left to fail validation on import.
    if missing:
        split = [row for row in split if row[2] not in missing]
        print(f"Removed {len(missing)} label(s) absent from training: {sorted(missing)}")

    if not all(by_split.get(s) for s in ("train", "validation", "test")):
        sys.exit(f"A split came out empty: {dict(by_split)}. Lower --validation/--test or reseed.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["head", "tail", "label", "split"])
        writer.writerows(sorted(split, key=lambda r: (r[3], r[0], r[1])))

    print(f"Evaluation mode: {args.evaluation} (seed {args.seed})")
    for name in ("train", "validation", "test"):
        rows_in = [r for r in split if r[3] == name]
        print(f"  {name:<11} {len(rows_in):>7,} examples, {len({r[2] for r in rows_in})} labels")
    print(f"Written -> {args.out}")


# --------------------------------------------------------------------------- molecules

def command_molecules(args):
    import urllib.request

    with open(args.events, newline="", encoding="utf-8") as handle:
        wanted = {d for row in csv.DictReader(handle) for d in (row["head"], row["tail"])}
    if args.links and Path(args.links).is_file():
        _, to_cid = read_links(args.links)
    else:
        _, to_cid = index_from_records(args.slim)

    cache_path = Path(args.cache)
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    pending = sorted({to_cid[d] for d in wanted if d in to_cid and to_cid[d] not in cache})
    print(f"{len(wanted):,} drugs, {len(pending):,} CIDs to fetch from PubChem")

    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid"
    for start in range(0, len(pending), args.batch):
        chunk = pending[start:start + args.batch]
        url = f"{base}/{','.join(chunk)}/property/IsomericSMILES,CanonicalSMILES/JSON"
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = json.load(response)
        except Exception as error:  # noqa: BLE001 - report and continue
            print(f"  batch at {start} failed: {error}")
            time.sleep(2)
            continue
        for item in payload["PropertyTable"]["Properties"]:
            smiles = item.get("SMILES") or item.get("IsomericSMILES") or item.get("CanonicalSMILES")
            if smiles:
                cache[str(item["CID"])] = smiles
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=0, sort_keys=True))
        print(f"  cached {len(cache):,}")
        time.sleep(args.delay)  # PubChem asks for no more than five requests a second

    rows, missing = [], []
    for drug in sorted(wanted):
        smiles = cache.get(to_cid.get(drug, ""))
        if smiles:
            rows.append([drug, smiles, f"PubChem CID {to_cid[drug]}"])
        else:
            missing.append(drug)

    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["drug_id", "smiles", "source"])
        writer.writerows(rows)
    print(f"{len(rows):,} molecules written -> {args.out}")
    if missing:
        print(f"{len(missing):,} drugs have no SMILES; drop their pairs from events.csv first:")
        print("  " + ", ".join(missing[:12]) + (" …" if len(missing) > 12 else ""))


# --------------------------------------------------------------------------- context

def command_context(args):
    """Non-drug BioKG neighbours for each drug, which is the only context the
    multimodal model may see. BioKG names its drug entities by PubChem CID, so
    the join runs DrugBank ID -> CID -> BioKG index."""
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr  # noqa: PLC0415
    from torch_geometric.data.storage import GlobalStorage  # noqa: PLC0415

    # PyTorch 2.6 defaults torch.load to weights_only; PyG's own cache needs these.
    torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
    from ogb.linkproppred import PygLinkPropPredDataset  # noqa: PLC0415

    with open(args.events, newline="", encoding="utf-8") as handle:
        wanted = {d for row in csv.DictReader(handle) for d in (row["head"], row["tail"])}

    _, to_cid = index_from_records(args.slim)
    dataset = PygLinkPropPredDataset(name="ogbl-biokg", root=args.root)
    graph = dataset[0]

    mapping = Path(args.mapping) if args.mapping else next(
        iter(sorted(Path(dataset.root).glob("**/mapping/*drug*entidx2name*"))), None
    )
    if mapping is None or not mapping.is_file():
        sys.exit(f"No drug index mapping under {dataset.root}; pass --mapping.")
    frame = pd.read_csv(mapping)
    idx_col = "ent idx" if "ent idx" in frame.columns else frame.columns[0]
    name_col = "ent name" if "ent name" in frame.columns else frame.columns[1]

    # "CID000000001" -> "1", matching the CID the DrugBank export carries.
    cid_to_index = {}
    for _, row in frame.iterrows():
        name = str(row[name_col]).strip()
        digits = name[3:] if name.upper().startswith("CID") else name
        if digits.isdigit():
            cid_to_index[str(int(digits))] = int(row[idx_col])

    index_to_drug = {}
    for drug in wanted:
        index = cid_to_index.get(to_cid.get(drug, ""))
        if index is not None:
            index_to_drug.setdefault(index, drug)
    print(f"{len(wanted):,} drugs in events; {len(index_to_drug):,} map into BioKG via PubChem CID")

    rows, excluded, covered = 0, [], set()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["drug_id", "relation", "neighbor", "neighbor_type", "source"])
        for (source_type, relation, target_type), edges in graph.edge_index_dict.items():
            if source_type == "drug" and target_type == "drug":
                excluded.append(relation)  # drug-drug context would leak the target
                continue
            if "drug" not in (source_type, target_type):
                continue
            left, right = edges[0].tolist(), edges[1].tolist()
            drug_first = source_type == "drug"
            neighbor_type = target_type if drug_first else source_type
            for a, b in zip(left, right, strict=True):
                index, neighbor = (a, b) if drug_first else (b, a)
                drug = index_to_drug.get(index)
                if drug is None:
                    continue
                writer.writerow([drug, relation, f"{neighbor_type}:{neighbor}",
                                 neighbor_type, "OGB ogbl-biokg"])
                rows += 1
                covered.add(drug)

    excluded_path = Path(args.out).with_name("excluded_relations.json")
    excluded_path.write_text(json.dumps(sorted(set(excluded)), indent=2))
    print(f"{rows:,} context edges for {len(covered):,} drugs -> {args.out}")
    print(f"{len(set(excluded))} drug-drug relations skipped -> {excluded_path}")


# --------------------------------------------------------------------------- metadata

def command_metadata(args):
    with open(args.pairs, newline="", encoding="utf-8") as handle:
        labels = sorted({row["label"] for row in csv.DictReader(handle)})
    if args.excluded_file:
        excluded = json.loads(Path(args.excluded_file).read_text())
        if not excluded:
            sys.exit(f"{args.excluded_file} is empty; the contract needs at least one relation.")
    else:
        excluded = args.excluded
    metadata = {
        "schema_version": 1,
        "task": "interaction_event",
        "evaluation": args.evaluation,
        "source": f"DrugBank {args.release} interaction descriptions; "
                  "OGB ogbl-biokg training split for context; PubChem for structures",
        "license": args.license,
        "labels": labels,
        "excluded_context_relations": excluded,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(metadata, indent=2))
    print(f"{len(labels)} labels -> {args.out}")
    print(f"{len(excluded)} excluded context relations declared.")
    print("Those are the literal drug-drug relations. A non-drug-drug relation that happens "
          "to encode the same outcome still needs your eye; no check can spot that.")


# --------------------------------------------------------------------------- cli

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("label", help="DrugBank sentences to one event label per directed pair")
    p.add_argument("--slim", default="backend/drugbank_data/drugbank_slim.json")
    p.add_argument("--links", default="backend/drugbank_data/drugbank_all_drug_links.csv")
    p.add_argument("--out", default="data/labeled_pairs.csv")
    p.add_argument("--report", default="data/unmatched.csv")
    p.add_argument("--report-limit", type=int, default=5000,
                   help="rows kept in the full report; the pattern summary is always complete")
    p.add_argument("--min-pairs", type=int, default=50)
    p.add_argument("--granular", action="store_true", help="keep the effect word in the label")
    p.set_defaults(func=command_label)

    p = sub.add_parser("split", help="assign splits under a declared evaluation mode")
    p.add_argument("--pairs", default="data/labeled_pairs.csv")
    p.add_argument("--out", default="data/events.csv")
    p.add_argument("--evaluation", choices=["pair_disjoint", "one_unseen", "both_unseen"], required=True)
    p.add_argument("--validation", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--require-molecules", default=None,
                   help="drugs.csv; keep only pairs where both drugs have a structure")
    p.add_argument("--min-pairs", type=int, default=0,
                   help="drop labels with fewer pairs than this, after the filters above")
    p.add_argument("--require-context", default=None,
                   help="context.csv; keep only pairs where both drugs have graph context")
    p.set_defaults(func=command_split)

    p = sub.add_parser("molecules", help="SMILES for every drug in events.csv")
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--slim", default="backend/drugbank_data/drugbank_slim.json")
    p.add_argument("--links", default="backend/drugbank_data/drugbank_all_drug_links.csv")
    p.add_argument("--out", default="data/drugs.csv")
    p.add_argument("--cache", default="data/smiles_cache.json")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--delay", type=float, default=0.25)
    p.set_defaults(func=command_molecules)

    p = sub.add_parser("context", help="non-drug BioKG neighbors for each drug")
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--out", default="data/context.csv")
    p.add_argument("--slim", default="backend/drugbank_data/drugbank_slim.json")
    p.add_argument("--root", default="data/ogb", help="where ogbl-biokg is or should be downloaded")
    p.add_argument("--mapping", default=None,
                   help="ogbl-biokg drug_entidx2name.csv.gz; defaults to the dataset root")
    p.set_defaults(func=command_context)

    p = sub.add_parser("metadata", help="dataset metadata including the label order")
    p.add_argument("--pairs", default="data/labeled_pairs.csv")
    p.add_argument("--out", default="data/metadata.json")
    p.add_argument("--evaluation", choices=["pair_disjoint", "one_unseen", "both_unseen"], required=True)
    p.add_argument("--release", required=True, help="DrugBank release version, e.g. 5.1.13")
    p.add_argument("--license", default="CC BY-NC 4.0")
    p.add_argument("--excluded-file", default="data/excluded_relations.json",
                   help="written by the context step; the drug-drug relations it skipped")
    p.add_argument("--excluded", nargs="+", default=["drug-drug"],
                   help="used only when --excluded-file is unset")
    p.set_defaults(func=command_metadata)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
