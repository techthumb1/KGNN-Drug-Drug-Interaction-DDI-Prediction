# Workbench validation

Recorded December 1, 2026. These are implementation checks, not a biomedical model benchmark.

| Check | Local result |
| --- | --- |
| Python workbench contracts, source handling, training modes and ToolUniverse bridge | 24 passed |
| PostgreSQL-specific round trip | Skipped locally; dedicated CI service configured |
| Existing BioKG Python regression suite | 41 passed in its separate legacy dependency environment |
| Frontend graph citation-preservation test | 1 passed |
| TypeScript check and production build | Passed |
| Browser: input validation, mobile layout, real-source investigation, image loading and export | 3 passed |
| Ruff lint/format, dependency compatibility and lockfile check | Passed |
| Official Flock relation checkpoint | CPU forward check passed; repeated seeded scores matched on an invented four-node graph |
| New Docker image | CI build and health check configured; Docker unavailable in the local execution environment |

The real-source investigation used simvastatin and clarithromycin. RxNorm resolved ingredients 36567 and 21212, while PubChem returned CIDs 54454 and 84029. The bounded DailyMed search read three labels per ingredient and retrieved 18 counterpart-naming passages. Open Targets supplied the recorded HMGCR mechanism for simvastatin. The result retained source hashes and label versions, reported partial label coverage and produced no model prediction.

Chromium was supplied through a temporary `@sparticuz/chromium` 158.0.0 installation for local browser verification because the Playwright browser download was unavailable in this environment. It is not a runtime or repository dependency. CI uses Playwright's own browser installation. SQLite was exercised locally; PostgreSQL and container checks are tracked separately so their status cannot be mistaken for local validation.

![Actual evidence graph from the local workbench](../public/workbench-evidence-graph.png)

The screenshot groups passages by their retrieved DailyMed label document. Connections labeled as mentions trace source text; they are not inferred biological mechanisms. The full evidence export retains the individual passages and source records.

Full biomedical training, repeated-seed comparisons, unseen-drug evaluation, calibration and model-specific explanation validation have not been completed for the new predictors. The deployed BioKG model's earlier results remain in [biokg-model-evaluation.md](biokg-model-evaluation.md) and should not be attributed to these new implementations.
