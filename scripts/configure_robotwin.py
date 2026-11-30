"""Create a local runtime config without editing frozen experiment templates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--agentic-root", type=Path, required=True)
    parser.add_argument("--simulation-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    agentic = args.agentic_root.resolve()
    if not (agentic / "third_party/RoboTwin").is_dir():
        parser.error("agentic-root must contain third_party/RoboTwin")
    if not args.simulation_python.is_file():
        parser.error("simulation-python does not exist")
    config = json.loads(args.template.read_text())
    config.update(agentic_root=str(agentic),
                  simulation_python=str(args.simulation_python.absolute()),
                  training_python=sys.executable, lerobot_source="third_party/lerobot/src")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
