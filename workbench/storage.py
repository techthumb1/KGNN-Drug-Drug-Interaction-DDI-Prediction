"""Immutable, content-addressed source snapshots and durable investigation exports."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import Column, LargeBinary, MetaData, String, Table, Text, create_engine, select
from sqlalchemy.exc import IntegrityError

from workbench.contracts import SourceRef

metadata = MetaData()
snapshots = Table(
    "source_snapshots",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("source", String(64), nullable=False),
    Column("url", Text, nullable=False),
    Column("retrieved_at", String(40), nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("body", LargeBinary, nullable=False),
)
cache = Table(
    "request_cache",
    metadata,
    Column("key", String(64), primary_key=True),
    Column("snapshot_id", String(64), nullable=False),
    Column("checked_at", String(40), nullable=False),
)
investigations = Table(
    "investigations",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("body", Text, nullable=False),
)


def now():
    return datetime.now(UTC).isoformat()


class EvidenceStore:
    def __init__(self, database_url: str):
        if database_url.startswith("sqlite:///") and ":memory:" not in database_url:
            Path(database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(database_url, pool_pre_ping=True)
        metadata.create_all(self.engine)

    def get(self, key: str, ttl: int):
        with self.engine.connect() as con:
            hit = con.execute(select(cache).where(cache.c.key == key)).mappings().first()
            if (
                not hit
                or (datetime.now(UTC) - datetime.fromisoformat(hit["checked_at"])).total_seconds()
                > ttl
            ):
                return None
            row = (
                con.execute(select(snapshots).where(snapshots.c.id == hit["snapshot_id"]))
                .mappings()
                .one()
            )
            if hashlib.sha256(row["body"]).hexdigest() != row["sha256"]:
                raise ValueError("Cached evidence failed its integrity check")
            ref = SourceRef(**{k: row[k] for k in SourceRef.model_fields if k in row})
            return row["body"], ref

    def put(self, key: str, source: str, url: str, body: bytes):
        digest = hashlib.sha256(body).hexdigest()
        identifier = hashlib.sha256((source + url + digest).encode()).hexdigest()
        timestamp = now()
        values = dict(
            id=identifier, source=source, url=url, retrieved_at=timestamp, sha256=digest, body=body
        )
        # Separate transactions let concurrent identical fetches retain the first immutable snapshot.
        try:
            with self.engine.begin() as con:
                con.execute(snapshots.insert().values(**values))
        except IntegrityError:
            pass
        with self.engine.begin() as con:
            existing = (
                con.execute(select(snapshots).where(snapshots.c.id == identifier)).mappings().one()
            )
            ref = SourceRef(**{k: existing[k] for k in SourceRef.model_fields if k in existing})
            updated = con.execute(
                cache.update()
                .where(cache.c.key == key)
                .values(snapshot_id=identifier, checked_at=timestamp)
            )
        if not updated.rowcount:
            try:
                with self.engine.begin() as con:
                    con.execute(
                        cache.insert().values(key=key, snapshot_id=identifier, checked_at=timestamp)
                    )
            except IntegrityError:
                with self.engine.begin() as con:
                    con.execute(
                        cache.update()
                        .where(cache.c.key == key)
                        .values(snapshot_id=identifier, checked_at=timestamp)
                    )
        return body, ref

    def save_investigation(self, investigation):
        with self.engine.begin() as con:
            con.execute(
                investigations.insert().values(
                    id=investigation.id, body=investigation.model_dump_json()
                )
            )

    def investigation(self, identifier: str):
        with self.engine.connect() as con:
            result = con.execute(
                select(investigations.c.body).where(investigations.c.id == identifier)
            ).scalar_one_or_none()
        return json.loads(result) if result else None

    def snapshot(self, identifier: str):
        with self.engine.connect() as con:
            row = (
                con.execute(select(snapshots).where(snapshots.c.id == identifier))
                .mappings()
                .first()
            )
        if row is None:
            return None
        if hashlib.sha256(row["body"]).hexdigest() != row["sha256"]:
            raise ValueError("Source snapshot failed its integrity check")
        return row["body"]

    def close(self):
        self.engine.dispose()

    def ready(self):
        with self.engine.connect() as con:
            con.execute(select(investigations.c.id).limit(1))

    def prune(self, retention_days: int):
        """Expire old investigations, retaining every snapshot used by surviving records."""
        if retention_days <= 0:
            return
        cutoff = (datetime.now(UTC) - timedelta(days=retention_days)).isoformat()
        protected = set()

        def collect(value):
            if isinstance(value, dict):
                if "sha256" in value and "id" in value:
                    protected.add(value["id"])
                for child in value.values():
                    collect(child)
            elif isinstance(value, list):
                for child in value:
                    collect(child)

        with self.engine.begin() as con:
            expired = []
            for row in con.execute(select(investigations)).mappings():
                record = json.loads(row["body"])
                if record["created_at"] < cutoff:
                    expired.append(row["id"])
                else:
                    collect(record)
            old_snapshots = [
                row.id
                for row in con.execute(
                    select(snapshots.c.id).where(snapshots.c.retrieved_at < cutoff)
                )
                if row.id not in protected
            ]
            for start in range(0, len(expired), 400):
                con.execute(
                    investigations.delete().where(
                        investigations.c.id.in_(expired[start : start + 400])
                    )
                )
            for start in range(0, len(old_snapshots), 400):
                ids = old_snapshots[start : start + 400]
                con.execute(cache.delete().where(cache.c.snapshot_id.in_(ids)))
                con.execute(snapshots.delete().where(snapshots.c.id.in_(ids)))
