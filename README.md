# Biomedical Research Workbench and BioKG Demo

![Biomedical Research Workbench — conceptual biomedical network artwork](public/workbench-cover-titled.png)

*Conceptual illustration; not model results or a molecular diagram.*

Explore drug-label evidence, molecular structures and recorded targets, with links back to the source records.

[Open the workbench](https://kgnn-drug-drug-interaction-ddi-prediction-falling-sunset-9369.fly.dev/workbench) · [BioKG graph and predictions](https://kgnn-drug-drug-interaction-ddi-prediction-falling-sunset-9369.fly.dev/)

## What you can explore

- Investigate two medications using RxNorm, PubChem, Open Targets and selected DailyMed labels; inspect evidence connections and export the retrieved records.
- Search the original medication catalog, check recorded DrugBank interactions and explore BioKG training-graph neighborhoods.
- Inspect experimental R-GCN/DistMult scores and their explanations for supported BioKG entities.

This is a research demonstration, not a clinical decision tool. Source coverage is incomplete, and model scores are not calibrated clinical probabilities. Hosted investigations are accessible by record ID and retained for 30 days; enter medication names only and export records you want to keep.

## Model research

The workbench does not serve a new predictor. CSK-inspired multimodal experiments and the pinned official Flock checkpoint adapter are research candidates; compatibility checks do not establish biomedical performance. Earlier TRIX and ULTRA comparisons remain documented alongside the R-GCN baseline.

## Run locally

```bash
uv sync --frozen --python 3.12
npm --prefix web ci
npm --prefix web run build
uv run --frozen uvicorn workbench.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and try simvastatin + clarithromycin. Medication suggestions use the original application's `/drugs/search` service in the unified deployment; a standalone workbench accepts typed names when that service is absent.

## Article series

How this project was built, in six parts:

1. [Introduction to Knowledge Graphs in Drug Discovery](https://medium.com/@robinsonjason761/part-1-introduction-to-knowledge-graphs-in-drug-discovery-534990eb0f49?sharedUserId=robinsonjason761)
2. [Building a Biomedical Knowledge Graph for Drug Discovery](https://medium.com/@robinsonjason761/2-building-a-biomedical-knowledge-graph-for-drug-discovery-aeaef8bd1f30?sharedUserId=robinsonjason761)
3. [Modeling Drugs with Molecules and Graphs](https://medium.com/@robinsonjason761/part-3-modeling-drugs-with-molecules-and-graphs-88c28e369d1e?sharedUserId=robinsonjason761)
4. [Tracing Biomedical Evidence](https://medium.com/@robinsonjason761/part-4-tracing-biomedical-evidence-702c4be2a626?sharedUserId=robinsonjason761)
5. [Building the Research Workbench](https://medium.com/@robinsonjason761/part-5-building-the-research-workbench-263ccd74f35b?sharedUserId=robinsonjason761)
6. [Evaluating the New Drug Models](https://medium.com/@robinsonjason761/part-6-evaluating-the-new-drug-models-072ca0b66e87?sharedUserId=robinsonjason761)

## Documentation

- [Workbench development and experiments](docs/workbench-development.md)
- [BioKG evaluation](docs/biokg-model-evaluation.md)
- [Validation record](docs/workbench-validation.md)
- [Deployment and recovery](docs/workbench-deployment.md)
- [Original implementation reference](docs/biokg-technical-reference.md)
