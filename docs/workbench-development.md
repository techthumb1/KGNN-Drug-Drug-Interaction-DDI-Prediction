# Biomedical research workbench

Development started December 1, 2026, following **Biomedical-Research-and-Series-Direction.docx**. This increment implements the evidence workflow, an independently written CSK-inspired modeling path and an adapter for the official Flock relation checkpoint. It does not establish a new winning DDI predictor.

## Implemented paths

| Path | Implemented | Current boundary |
| --- | --- | --- |
| Evidence workbench | FastAPI API, React/TypeScript interface, Cytoscape graph, RxNorm normalization, PubChem structures, DailyMed passages, Open Targets mechanisms, persistent source snapshots, JSON export | Bounded ingredient-level retrieval; no generative medical interpretation |
| Multimodal experiment | Molecular GINE messages, BRICS motif fingerprints, non-DDI context tokens and multi-key cross-attention; fingerprint, molecule-only and context-only comparisons | Independent CSK-inspired variant, not an official CSK-DDI reproduction; no biomedical benchmark completed for this implementation |
| Structural challenger | Official Flock relation model at a pinned commit, checkpoint verification, pair masking, supplied-candidate ranking and deterministic seed control | Compatibility checked on a small invented graph; biomedical performance and unseen-drug generalization remain unmeasured |
| ToolUniverse integration | Optional registered tool invoking the same bounded investigation API | A callable evidence tool, not an autonomous agent or LLM-generated answer |
| Existing BioKG app | Prior Flask application and its evaluated R-GCN, TRIX/ULTRA comparisons, DrugBank integration and explanation artifacts retained | Separate runtime and evaluation; its PGExplainer artifact is not reused for the new models |

The implementation uses current, locked dependencies available in December 2026. There is no claim to a finalized “2027 standard.” [RxNav announces a documentation website change for February 10, 2027](https://www.lhncbc.nlm.nih.gov/RxNav/index.html); that announcement does not establish a change to its REST API base URL.

## Run the workbench

Use Python 3.12 and Node.js 24. Install [uv](https://docs.astral.sh/uv/) if needed, then run these commands from the repository root:

```bash
uv sync --frozen --python 3.12
npm --prefix web ci
npm --prefix web run build
uv run --frozen uvicorn workbench.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Select the **simvastatin + clarithromycin** example and run the investigation. The example performs real source lookups; it does not load canned results. First retrieval requires network access. Subsequent identical requests reuse verified source snapshots for 24 hours by default.

For frontend development, run `npm --prefix web run dev` alongside the API. Vite proxies `/api` to port 8000. Building the frontend makes it available directly from FastAPI, keeping production requests on the same origin.

The previous application still starts with `python run.py` in its existing dependency environment. Keep the two Python environments separate: the legacy application pins NumPy 1.26.4, while the workbench research extra uses NumPy 2.5.5. The unified Fly image preserves separate interpreters and serves the workbench at `/workbench`; see [deployment and recovery](workbench-deployment.md).

### PostgreSQL and containers

Local development defaults to SQLite under ignored `.workbench/`. The same storage layer supports PostgreSQL through SQLAlchemy and psycopg. To run the dedicated application and PostgreSQL 18 locally:

```bash
export WORKBENCH_DB_PASSWORD="$(openssl rand -hex 24)"
docker compose -f compose.workbench.yml up --build
```

The application binds to localhost on port 8000; PostgreSQL is not exposed to the host. Source snapshots and investigation records persist in the named PostgreSQL volume. The new container installs only serving dependencies, runs as a non-root user and does not download a graph dataset or model checkpoint at startup. Model experiments remain offline.

For an existing PostgreSQL service, set `WORKBENCH_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DATABASE`. URL-encode reserved characters in credentials. Supported settings also include `WORKBENCH_CACHE_SECONDS`, `WORKBENCH_LABELS_PER_DRUG` (1–5) and `WORKBENCH_FRONTEND_DIR`.

## Source handling

RxNorm must resolve a query to one ingredient. Multiple candidate concepts, combination products and a pair of aliases resolving to the same ingredient are rejected. This is ingredient-level normalization; dose, formulation and patient characteristics are outside this investigation.

PubChem supplies a unique CID, stereochemical SMILES, InChIKey, formula and molecular weight. An ambiguous compound match remains unavailable. Open Targets requires an exact drug-name match and returns its recorded mechanism targets; those edges are separate from label references.

DailyMed retrieves up to three label records per ingredient by default, then searches interaction, contraindication, warning and pharmacology sections for the counterpart's ingredient name. Subsections inherit their parent section's scope when their own code is absent or generic. Full normalized source blocks are retained, including table context. Class-only mentions, synonyms not matching the normalized ingredient and unselected product labels may be missed. The coverage table reports the selected and total label counts, along with failed requests. A label passage can name an ingredient without establishing an interaction.

Raw responses are stored by content hash; completed investigations retain the source references they used. Re-fetching a changed label creates a new snapshot rather than overwriting earlier evidence. Each label passage records the actual XML version. The source website may subsequently display a newer label, so the interface also exposes the retrieved raw source download. Cache reads and snapshot downloads verify SHA-256 integrity.

Molecular images are fetched through the API and cached after their PNG signature is checked. The visual graph groups passages by source document while its accessible relationship list and evidence cards retain individual citations.

Source failure is explicit. It does not become a negative interaction finding, guessed target or substituted model score. The graph's label edges mean “label passage” and “mentions ingredient”; only recorded Open Targets mechanisms produce target edges. The retrieval summary counts and links passages without generating additional medical claims.

### API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/health` | Serving status and prediction availability |
| `POST /api/v1/investigations` | Submit `{"drug_a":"simvastatin","drug_b":"clarithromycin"}` |
| `GET /api/v1/investigations/{id}` | Retrieve the saved investigation |
| `GET /api/v1/sources/{sha256_id}` | Download an immutable raw response |
| `GET /api/v1/compounds/{cid}/image` | Fetch a verified, cached PubChem PNG |
| `GET /api/v1/models` | Distinguish research candidates from serving availability |
| `GET /docs` | Generated API documentation |

No patient data is required. Drug names are sent to the named public services. This research demo has no accounts; saved investigations and snapshots are accessible to users who know their identifiers. Enter medication names only. The hosted deployment adds request and concurrency limits, persistent storage, 30-day investigation retention and daily volume snapshots. Local retention remains disabled unless `WORKBENCH_RETENTION_DAYS` is set.

### ToolUniverse

```bash
uv sync --frozen --extra tools
uv run --frozen --extra tools python -m workbench.tooluniverse_bridge simvastatin clarithromycin
```

Run the API first. This registers only `Investigate_drug_pair_evidence`, which returns the investigation's evidence IDs, coverage and provenance. It does not load the unrestricted ToolUniverse catalog or require an LLM API key. See the official [custom-tool documentation](https://zitniklab.hms.harvard.edu/ToolUniverse/en/expand_tooluniverse/quick_start.html).

## Multimodal experiments

The [CSK-DDI paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13755760/) motivates combining molecular structures, substructures and knowledge-graph context. Its [official implementation](https://github.com/cgwcbz2/CSK-DDI) was inspected at commit `3c380010f25aa350339fb135fa388200612977e5`. Its environment includes older, platform-specific dependency paths, and no root license was identified during review. The new code is independently written and does not copy that implementation.

This variant uses three GINE layers to build atom representations, chirality-aware Morgan fingerprints for BRICS fragments and train-fitted embeddings for typed non-DDI context. Atom queries attend over fragment and context tokens before producing an ordered drug-pair representation. This differs from the official architecture and must be reported as **CSK-inspired**, never as a reproduced CSK-DDI result. Attention weights are not exposed as biological explanations.

Inputs are explicit JSON or CSV exports, not scraped or inferred interaction labels. Each drug and context edge requires provenance. The contract supports one event label per directed pair; it rejects multilabel pairs instead of silently choosing a label. Event classification assumes an interaction record is supplied and does not estimate whether an arbitrary pair interacts.

CSV headers:

| File | Required columns |
| --- | --- |
| Molecules | `drug_id,smiles,source` |
| Events | `head,tail,label,split` |
| Non-DDI context | `drug_id,relation,neighbor,neighbor_type,source` |

Use `train`, `validation` and `test` in the split column. The metadata JSON supplies `schema_version: 1`, `task: "interaction_event"`, `evaluation`, `source`, `license`, the ordered `labels` array and `excluded_context_relations`. The latter lists all target-equivalent DDI relations removed from context. Review that declaration against the source graph; automated checks cannot recognize undeclared semantic equivalents.

`scripts/build_ddi_dataset.py` produces those four files from a DrugBank export, since DrugBank
states interactions as sentences while this contract needs one categorical event per directed pair.
It matches ordered sentence templates, takes direction from which drug name fills which slot, drops
any directed pair carrying two labels rather than choosing one, and writes every unmatched sentence
to a report for review. The context step skips drug-drug edges and records the relations it skipped
so `excluded_context_relations` is derived from the graph rather than typed by hand.

```bash
python scripts/build_ddi_dataset.py label --min-pairs 50
python scripts/build_ddi_dataset.py split --evaluation one_unseen
python scripts/build_ddi_dataset.py molecules
python scripts/build_ddi_dataset.py context
python scripts/build_ddi_dataset.py metadata --evaluation one_unseen --release 5.1.13
```

Review `data/unmatched.csv` before trusting the output. DrugBank academic data is CC BY-NC 4.0, so
the generated files stay out of this repository and any write-up cites Knox C, Wilson M, Klinger CM,
et al. DrugBank 6.0: the DrugBank Knowledgebase for 2024. Nucleic Acids Res. 2024;52(D1):D1265-D1275.

```bash
uv sync --frozen --extra research
uv run --frozen --extra research python -m workbench.research.prepare import \
  --drugs data/molecules.csv --events data/events.csv --context data/non_ddi_context.csv \
  --metadata data/metadata.json --output data/audited_dataset.json

uv run --frozen --extra research python -m workbench.research.train data/audited_dataset.json \
  --mode combined --epochs 50 --seed 42 --output research-runs/combined-seed42
```

Repeat with `--mode fingerprint`, `molecule` and `context`, using identical splits and multiple recorded seeds. The context-only comparison is a separate restricted model, not a post-hoc removal of molecules from a trained combined model. Validation log loss selects the checkpoint; test accuracy, macro-F1 and log loss are computed afterward. Output manifests bind weights to dataset hashes, label mappings, seed, configuration and dependency versions. Every artifact starts with `serving_approved: false`; the workbench has no endpoint that promotes it automatically.

Pair groups include reversed pairs. `one_unseen` requires exactly one endpoint absent from training for each held-out example; `both_unseen` requires both. Validation and test must not share held-out drug IDs. Canonically identical molecular structures under multiple IDs are rejected during preparation. These checks do not substitute for scaffold splits, salt/parent identity review, temporal evaluation or independently verified negative labels. Those evaluations remain future work.

## Flock comparison

The adapter uses the [official Flock repository](https://github.com/jw9730/flock) at commit `f35103d25a78bdf4075de5c673a51de4979aa4d7`. It requires a clean tracked checkout and verifies the relation checkpoint SHA-256:

`d26a5e9ac2f1c9fa137347b6ba1d4ca995c2d7fa158e900cfb2eaaf59f4ba842`

```bash
git clone https://github.com/jw9730/flock.git ../flock
git -C ../flock checkout f35103d25a78bdf4075de5c673a51de4979aa4d7
uv sync --frozen --extra research
CC=gcc CXX=g++ uv pip install --python .venv/bin/python ../flock/graph-walker

.venv/bin/python -m workbench.research.prepare flock data/audited_dataset.json \
  --split test --output research-runs/flock-input.json
.venv/bin/python -m workbench.research.flock research-runs/flock-input.json \
  --upstream ../flock --output research-runs/flock-results.json
```

The official walker requires a C++ compiler. The supplied `CC`/`CXX` values are for Linux with GCC; use an installed compiler on other platforms. Install the walker after `uv sync`, which otherwise removes packages outside the lockfile. Each Flock invocation runs in its own process to avoid collisions with the upstream entity-model package of the same name.

Default inference uses 16 walks and 16 ensemble samples, with the checkpoint's 128-step walks and six refinement rounds. A reduced `--walks 2 --samples 1` run is suitable for compatibility checking and must not be presented as the default evaluation. Both directions of every query pair are removed from context, across all relations. Candidate relations and optional known answers are explicit; tied scores use average rank. The adapter does not infer missing negatives or claim a standard filtered protocol without the appropriate candidate export.

The dataset exporter gives Flock non-DDI context plus training DDI edges, while the multimodal context excludes drug–drug edges. Comparing these runs is a comparison of complete systems with different available graph inputs. It is not an identical-context architecture ablation. A biomedical benchmark must report this distinction and the candidate set alongside any MRR or event-classification metric; unlike metrics must not be placed in a single winner column.

## Validation and remaining work

[Validation record and actual interface screenshot](workbench-validation.md).

```bash
uv sync --frozen --all-extras
.venv/bin/python -m pytest -q
.venv/bin/ruff check workbench tests/workbench
npm --prefix web run build
npm --prefix web run test:e2e
```

Playwright requires its Chromium installation (`cd web && npx playwright install chromium`). `PLAYWRIGHT_CHROMIUM_EXECUTABLE` can select an already installed browser. Set `WORKBENCH_LIVE_E2E=1` to include the real-source browser check; CI's default tests do not depend on external biomedical service availability. `WORKBENCH_TEST_DATABASE_URL` enables the PostgreSQL round-trip test, and CI supplies a dedicated PostgreSQL service.

Unit fixtures are deliberately invented and are never used as demo records or published biomedical performance results. Real-source retrieval has been checked using simvastatin and clarithromycin. The official Flock checkpoint passed a CPU forward and repeatability check, and all four multimodal training modes completed small contract tests. These checks establish implementation compatibility, not predictive usefulness.

Next, freeze the licensed, source-reviewed biomedical training snapshot; run the declared splits and modality comparisons; measure runtime and uncertainty; and evaluate model-specific explanations before enabling a predictor. A reviewed benchmark must precede articles describing new predictive results as completed. The original two published articles can remain, with an update linking to the workbench.
