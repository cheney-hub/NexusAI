"""Control a real VLA service from a NexusAI graph.

Start the official OpenVLA REST server first (see its repository), then::

    python examples/openvla_http.py \
        --endpoint http://127.0.0.1:8000/act \
        --instruction "pick up the fork" \
        --unnorm-key bridge_orig \
        --observation-json '{"image": [[0, 0, 0]]}'

No model weights are bundled. This example talks to a service that exposes
``{"image": ..., "instruction": ..., "unnorm_key": ...} -> {"action": ...}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import FunctionNode, Graph, HTTPVLAModel, VLARegistry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="NexusAI REST VLA adapter demo")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/act")
    parser.add_argument("--instruction", default="pick up the fork")
    parser.add_argument("--unnorm-key", default=None)
    parser.add_argument(
        "--observation-json",
        default='{"image": [[0, 0, 0]]}',
        help="JSON object sent to the inference endpoint",
    )
    args = parser.parse_args()

    observation = json.loads(args.observation_json)
    model = HTTPVLAModel(
        args.endpoint,
        instruction=args.instruction,
        unnorm_key=args.unnorm_key,
    )
    vla = VLARegistry()
    vla.register("openvla-http", lambda: model)

    graph = Graph("vla-http")
    graph.add_node(
        FunctionNode(lambda value: vla.load("openvla-http").infer(value), name="policy")
    )
    graph.connect("observation", "policy", key="value")
    graph.validate({"observation": observation})
    print(json.dumps(graph.run({"observation": observation}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
