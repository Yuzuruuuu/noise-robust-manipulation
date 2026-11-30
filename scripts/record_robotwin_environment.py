"""Freeze package versions before a paired baseline evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    code = ('import importlib.metadata as m,json; '
            'print(json.dumps({d.metadata["Name"]:d.version for d in m.distributions()}))')
    packages = {
        name: json.loads(subprocess.check_output([str(python), "-c", code], text=True))
        for name, python in [("policy", sys.executable), ("robotwin", args.simulation_python)]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if json.loads(args.output.read_text()) != packages:
            raise RuntimeError("Package versions changed since baseline admission")
    else:
        with args.output.open("x") as stream:
            json.dump(packages, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
