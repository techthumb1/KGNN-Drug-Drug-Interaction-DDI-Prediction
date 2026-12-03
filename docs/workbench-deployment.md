# Workbench hosting and recovery

The production Dockerfile builds both applications. Nginx listens on port 8080 and forwards existing paths to Flask on 8081, while `/workbench`, `/api/v1/`, `/assets/`, `/docs` and `/openapi.json` reach FastAPI on 8000. Python 3.11 and its legacy dependencies remain separate from the locked Python 3.12 workbench environment. The workbench process runs as UID 10001 and receives no Flask secret or DrugBank download credentials.

`deployment/serve.py` forwards shutdown signals and terminates the container if either service or the gateway exits. Fly health checks cover both services; the FastAPI health endpoint also checks database access and returns the image's `APP_REVISION`. `deployment/verify_public.py` checks both interfaces, assets, API schema, legacy model readiness and that revision after deployment.

## Persistent evidence

One machine in `dfw` mounts the encrypted `workbench_data` volume at `/data`. SQLite lives in `/data/workbench/evidence.db`; its parent directory belongs to the workbench user and has mode 0700. The deployment workflow maintains one machine, because independent SQLite replicas would give inconsistent saved investigations. This is a small research demo with potential downtime during host failures or deployment, not an HA service. Move to shared PostgreSQL before increasing the machine count.

Fly takes daily snapshots, retained for 14 days. These are disaster-recovery snapshots, not a guarantee that the latest writes are backed up. Investigation records expire after 30 days; cleanup runs hourly and preserves sources referenced by remaining investigations. Previously taken volume snapshots may retain expired records until their own 14-day expiration. Users can export evidence JSON while their record is available. Source cache reuse remains 24 hours.

The API allows two concurrent investigations, each with a 180-second deadline. The gateway additionally limits investigation POSTs to 30 per minute globally, with a burst of four, and request bodies to 16 KB. This public demo accepts medication names, not patient records. There are no accounts: anyone possessing a saved record ID can retrieve it. API and gateway access logging are disabled to avoid logging drug names and record identifiers.

## Release and recovery

The workbench workflow builds and smoke-tests the same production Dockerfile in addition to its standalone container. Merge only after the workbench and legacy regression checks pass. A push to `main` runs Fly Deploy using the existing `FLY_API_TOKEN` secret, provisions the evidence volume if missing, and verifies the public release.

For inspection, use `flyctl status`, `flyctl checks list`, `flyctl volumes list` and `flyctl logs --no-tail`. Source failures remain visible in per-source coverage; they must not be converted to a negative interaction finding.

For database recovery, list snapshots with `flyctl volumes snapshots list VOLUME_ID`, create a replacement volume with `flyctl volumes create workbench_data --snapshot-id SNAPSHOT_ID --region dfw`, and restore it to a replacement machine using the Fly volume recovery procedure. Keep the existing volume until the recovered investigation and its source hashes are verified. Do not attach two writable independent copies behind the same public API.

To roll back application code, revert the release commit and deploy through the same workflow, retaining the volume. A legacy-only image cannot serve the workbench even if its `/healthz` is green; this was the reason the previous merged workbench code was not visible publicly.
