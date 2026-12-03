import asyncio
import hashlib
import json

import httpx

from workbench.storage import EvidenceStore

ALLOWED_HOSTS = {
    "rxnav.nlm.nih.gov",
    "pubchem.ncbi.nlm.nih.gov",
    "dailymed.nlm.nih.gov",
    "api.platform.opentargets.org",
}


class SourceError(Exception):
    pass


class SourceClient:
    def __init__(self, store: EvidenceStore, ttl: int, transport=None):
        self.store, self.ttl = store, ttl
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(25, connect=10),
            transport=transport,
            headers={"User-Agent": "BioKG-Research-Workbench/0.1 (source-backed research)"},
        )
        self.limit = asyncio.Semaphore(4)

    async def fetch(self, source: str, url: str, params=None, payload=None):
        if httpx.URL(url).host not in ALLOWED_HOSTS or not url.startswith("https://"):
            raise SourceError("Source host is not allowed")
        key = hashlib.sha256(
            json.dumps([url, params, payload], sort_keys=True).encode()
        ).hexdigest()
        cached = await asyncio.to_thread(self.store.get, key, self.ttl)
        if cached:
            return cached
        async with self.limit:
            for attempt in range(3):
                try:
                    async with self.client.stream(
                        "POST" if payload else "GET", url, params=params, json=payload
                    ) as response:
                        if response.status_code in (429, 502, 503, 504) and attempt < 2:
                            await asyncio.sleep(0.5 * 2**attempt)
                            continue
                        response.raise_for_status()
                        chunks, size = [], 0
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > 12_000_000:
                                raise SourceError(f"{source} response exceeded the size limit")
                            chunks.append(chunk)
                        return await asyncio.to_thread(
                            self.store.put, key, source, str(response.url), b"".join(chunks)
                        )
                except httpx.HTTPStatusError as error:
                    raise SourceError(
                        f"{source} returned HTTP {error.response.status_code}"
                    ) from error
                except httpx.TransportError as error:
                    if attempt == 2:
                        raise SourceError(f"{source} could not be reached") from error
                    await asyncio.sleep(0.5 * 2**attempt)
        raise SourceError(f"{source} did not return a response")

    async def json(self, source: str, url: str, **kwargs):
        body, ref = await self.fetch(source, url, **kwargs)
        try:
            return json.loads(body), ref
        except (ValueError, UnicodeError) as error:
            raise SourceError(f"{source} returned invalid JSON") from error

    async def close(self):
        await self.client.aclose()
