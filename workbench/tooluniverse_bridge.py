"""Optional ToolUniverse access to the same bounded, provenance-preserving API.

This registers a single read-only research capability, not a general autonomous
agent or unrestricted tool catalog. No language model is needed to invoke it.
"""

import argparse
import json

import httpx


def build_tool_universe(base_url="http://127.0.0.1:8000", transport=None):
    from tooluniverse import ToolUniverse
    from tooluniverse.base_tool import BaseTool

    config = {
        "name": "Investigate_drug_pair_evidence",
        "description": "Retrieve ingredient identities, structures, targets and cited label passages. "
        "Returns explicit source coverage. Does not recommend treatment or predict safety.",
        "parameter": {
            "type": "object",
            "properties": {
                "drug_a": {"type": "string", "description": "First drug or ingredient name"},
                "drug_b": {"type": "string", "description": "Second drug or ingredient name"},
            },
            "required": ["drug_a", "drug_b"],
            "additionalProperties": False,
        },
    }

    class EvidenceTool(BaseTool):
        def run(self, arguments):
            from workbench.contracts import PairRequest

            pair = PairRequest.model_validate(arguments)
            with httpx.Client(base_url=base_url, transport=transport, timeout=180) as client:
                response = client.post("/api/v1/investigations", json=pair.model_dump())
                response.raise_for_status()
                return response.json()

    universe = ToolUniverse(
        tool_files={}, keep_default_tools=False, load_workspace=False, log_level="ERROR"
    )
    universe.register_custom_tool(EvidenceTool, tool_config=config, instantiate=True)
    return universe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("drug_a")
    parser.add_argument("drug_b")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    result = build_tool_universe(args.api).run(
        {
            "name": "Investigate_drug_pair_evidence",
            "arguments": {"drug_a": args.drug_a, "drug_b": args.drug_b},
        },
        verbose=False,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
