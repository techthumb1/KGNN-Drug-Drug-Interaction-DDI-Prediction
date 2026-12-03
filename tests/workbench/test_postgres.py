import os
import uuid

import pytest

from workbench.storage import EvidenceStore


@pytest.mark.skipif(
    not os.getenv("WORKBENCH_TEST_DATABASE_URL"), reason="PostgreSQL integration opt-in"
)
def test_postgresql_snapshot_roundtrip():
    store = EvidenceStore(os.environ["WORKBENCH_TEST_DATABASE_URL"])
    key = str(uuid.uuid4())
    _, ref = store.put(key, "integration-test", "https://example.test/" + key, b"test snapshot")
    assert store.get(key, 60)[0] == b"test snapshot"
    assert store.snapshot(ref.id) == b"test snapshot"
    store.close()
