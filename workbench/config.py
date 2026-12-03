import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///.workbench/evidence.db"
    cache_seconds: int = 86400
    labels_per_drug: int = 3
    max_parallel: int = 4
    retention_days: int = 0
    revision: str = "development"
    frontend_dir: Path = Path("web/dist")

    @classmethod
    def from_env(cls):
        return cls(
            database_url=os.getenv("WORKBENCH_DATABASE_URL", cls.database_url),
            cache_seconds=int(os.getenv("WORKBENCH_CACHE_SECONDS", "86400")),
            labels_per_drug=max(1, min(5, int(os.getenv("WORKBENCH_LABELS_PER_DRUG", "3")))),
            max_parallel=max(1, min(8, int(os.getenv("WORKBENCH_MAX_PARALLEL", "4")))),
            retention_days=max(0, int(os.getenv("WORKBENCH_RETENTION_DAYS", "0"))),
            revision=os.getenv("APP_REVISION", "development"),
            frontend_dir=Path(os.getenv("WORKBENCH_FRONTEND_DIR", "web/dist")),
        )
