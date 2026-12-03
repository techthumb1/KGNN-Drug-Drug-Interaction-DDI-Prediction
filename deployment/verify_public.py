"""Verify both interfaces and their assets on the exact released revision."""

import argparse
import json
import re
import time
import urllib.error
import urllib.request


def verify(base, revision=None):
    def get(path):
        with urllib.request.urlopen(base.rstrip("/") + path, timeout=30) as response:
            return response.read()

    old = json.loads(get("/healthz"))
    assert old["predictions"] == "ready", old
    assert old["graph_explanations"] == "pgexplainer", old
    assert old["model_optimizer_steps"] == 1000, old
    health = json.loads(get("/api/v1/health"))
    assert health["status"] == "ok" and health["prediction"] == "not_validated", health
    if revision:
        assert health["revision"] == revision, health
    assert json.loads(get("/api/v1/models"))["serving"] is None
    homepage = get("/").decode()
    assert "<title>BioKG Research Demo</title>" in homepage
    assert 'href="/workbench"' in homepage
    ui = get("/workbench").decode()
    assert "Biomedical Research Workbench" in ui
    assets = re.findall(r'(?:src|href)="(/assets/[^\"]+)"', ui)
    assert assets, "The workbench has no built assets"
    for asset in assets:
        assert get(asset), f"Empty UI asset: {asset}"
    assert "/api/v1/investigations" in json.loads(get("/openapi.json"))["paths"]
    print("Legacy predictor, workbench API, interface, assets and release revision verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("--revision")
    parser.add_argument("--attempts", type=int, default=18)
    args = parser.parse_args()
    for attempt in range(args.attempts):
        try:
            verify(args.base, args.revision)
            break
        except (AssertionError, OSError, ValueError) as error:
            if attempt == args.attempts - 1:
                raise
            print(f"Readiness attempt {attempt + 1}: {error}", flush=True)
            time.sleep(10)
