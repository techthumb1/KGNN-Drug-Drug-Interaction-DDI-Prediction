import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from workbench.config import Settings
from workbench.contracts import Investigation, PairRequest
from workbench.http import SourceClient, SourceError
from workbench.service import InvestigationService
from workbench.sources import PUBCHEM, ResolutionError
from workbench.storage import EvidenceStore

logger = logging.getLogger(__name__)


def create_app(settings=None, transport=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        store = EvidenceStore(settings.database_url)
        client = SourceClient(store, settings.cache_seconds, transport)
        app.state.store = store
        app.state.service = InvestigationService(client, store, settings)
        app.state.active = 0
        app.state.cleaning = False

        async def maintenance():
            while True:
                try:
                    if app.state.active == 0:
                        app.state.cleaning = True
                        await asyncio.to_thread(store.prune, settings.retention_days)
                except Exception:
                    logger.exception("Evidence retention cleanup failed")
                finally:
                    app.state.cleaning = False
                await asyncio.sleep(3600)

        cleanup = asyncio.create_task(maintenance()) if settings.retention_days else None
        try:
            yield
        finally:
            if cleanup:
                cleanup.cancel()
                with suppress(asyncio.CancelledError):
                    await cleanup
            await client.close()
            store.close()

    app = FastAPI(title="Biomedical Research Workbench", version="0.1.0", lifespan=lifespan)

    @app.get("/api/v1/health")
    async def health():
        try:
            await asyncio.to_thread(app.state.store.ready)
        except Exception as error:
            raise HTTPException(503, "Evidence storage is unavailable") from error
        return {
            "status": "ok",
            "version": "0.1.0",
            "prediction": "not_validated",
            "evidence": "live_sources_with_snapshot_cache",
            "revision": settings.revision,
            "retention_days": settings.retention_days,
        }

    @app.post("/api/v1/investigations", response_model=Investigation)
    async def investigate(pair: PairRequest):
        if app.state.cleaning or app.state.active >= settings.max_parallel:
            raise HTTPException(429, "Investigation capacity is busy. Retry shortly.")
        app.state.active += 1
        try:
            async with asyncio.timeout(180):
                return await app.state.service.investigate(pair.drug_a, pair.drug_b)
        except TimeoutError as error:
            raise HTTPException(504, "Sources took too long to respond. Retry shortly.") from error
        except ResolutionError as error:
            raise HTTPException(
                422, {"message": str(error), "candidates": error.candidates}
            ) from error
        except SourceError as error:
            raise HTTPException(503, str(error)) from error
        except Exception as error:
            logger.exception("Investigation failed")
            raise HTTPException(500, "The investigation could not be completed.") from error
        finally:
            app.state.active -= 1

    @app.get("/api/v1/investigations/{identifier}", response_model=Investigation)
    async def saved(identifier: str):
        record = await asyncio.to_thread(app.state.store.investigation, identifier)
        if not record:
            raise HTTPException(404, "Investigation not found")
        return record

    @app.get("/api/v1/models")
    async def models():
        return {
            "serving": None,
            "candidates": [
                {
                    "id": "csk-inspired",
                    "role": "molecule and graph experiment",
                    "status": "research_only",
                },
                {"id": "flock", "role": "structural challenger", "status": "research_only"},
            ],
            "legacy": "The BioKG application retains its evaluated R-GCN predictor.",
        }

    @app.get("/api/v1/sources/{identifier}")
    async def source_snapshot(identifier: str):
        if len(identifier) != 64 or any(c not in "0123456789abcdef" for c in identifier):
            raise HTTPException(404, "Source snapshot not found")
        body = await asyncio.to_thread(app.state.store.snapshot, identifier)
        if body is None:
            raise HTTPException(404, "Source snapshot not found")
        return Response(
            body,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{identifier}.source"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/v1/compounds/{cid}/image")
    async def compound_image(cid: int):
        if not 0 < cid < 10**12:
            raise HTTPException(422, "Invalid PubChem CID")
        try:
            body, ref = await app.state.service.client.fetch(
                "PubChem", f"{PUBCHEM}/compound/cid/{cid}/PNG", params={"image_size": "large"}
            )
        except SourceError as error:
            raise HTTPException(503, "Compound image is unavailable") from error
        if not body.startswith(b"\x89PNG\r\n\x1a\n"):
            raise HTTPException(502, "PubChem did not return a PNG image")
        return Response(
            body,
            media_type="image/png",
            headers={
                "Cache-Control": "public, max-age=86400",
                "ETag": f'"{ref.sha256}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    if settings.frontend_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=settings.frontend_dir / "assets"), name="assets")

        @app.get("/")
        @app.get("/workbench")
        async def index():
            return FileResponse(settings.frontend_dir / "index.html")

    return app


app = create_app()
