"""Run source audits, ten LeRobot imports, and every retained CPU test suite."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("pusht_lowrank", "pusht_stablevla", "robotwin")
CORE_IMPORTS = (
    "lerobot", "lerobot.configs.train", "lerobot.configs.types",
    "lerobot.datasets.factory", "lerobot.datasets.lerobot_dataset",
    "lerobot.policies.dinoact.configuration_dinoact",
    "lerobot.policies.dinoact.modeling_dinoact", "lerobot.policies.factory",
    "lerobot.processor", "lerobot.utils.constants",
)
EXCLUDED = {".git", ".venv", "__pycache__", "cache", "data", "results", "build"}


def source_files():
    for directory, children, names in os.walk(ROOT):
        children[:] = sorted(name for name in children
                             if (name not in EXCLUDED or (name == "data" and "fixtures" in Path(directory).parts))
                             and not name.endswith(".egg-info"))
        for name in sorted(names):
            yield Path(directory) / name


def audit_sources() -> dict:
    # Concatenation prevents the scanner's own denylist from becoming a match.
    forbidden = re.compile("|".join([
        "x2" + "robot", "dev" + "box", "ai" + "cp", "ssh" + r"\s+-p",
        "306" + "54", "315" + "63", "rt" + "302", "rt" + "303", "axis-" + "5090",
        "/home/" + "limx", "/home/" + "xr-e954", "/mn" + "t/", "/root/" + "workspace",
        "oli_" + "roddy", "oli_" + "wbt", "teleop" + "02", "dad" + "03", "Mv" + "Import",
        r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}",
    ]))
    # API function identifiers and CSS class names are not credential values.
    secrets = re.compile(r"\b(?:h[f]_[A-Za-z0-9]{30,}|gh[p]_[A-Za-z0-9]{30,}|"
                         r"s[k]-(?:proj-)?[A-Za-z0-9_-]{32,})\b")
    old_paths = re.compile(r"exp[./](?:low_rank_exp|low_rank_robotwin|stablevla|baseline_act)|"
                           "scripts/" + r"lerobot(?:/|[\s\"\'])")
    counts = {"python": 0, "json": 0, "files": 0}
    issues = []
    for path in source_files():
        relative = str(path.relative_to(ROOT))
        counts["files"] += 1
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if path.suffix == ".py":
            tree = ast.parse(text, filename=relative)
            if relative.startswith("experiments/") and "vendor" not in path.parts:
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level and node.module:
                        base = path.parent
                        for _ in range(node.level - 1):
                            base = base.parent
                        target = base.joinpath(*node.module.split("."))
                        if not target.is_dir() and not target.with_suffix(".py").is_file():
                            issues.append(f"{relative}: unresolved relative module {node.module}")
            counts["python"] += 1
        elif path.suffix == ".json":
            json.loads(text)
            counts["json"] += 1
        for label, pattern in [("private reference", forbidden), ("credential", secrets),
                               ("old import/path", old_paths)]:
            if pattern.search(relative) or pattern.search(text):
                issues.append(f"{relative}: {label}")
    if issues:
        raise ValueError("Source audit failed:\n" + "\n".join(issues))
    return {**counts, "private_references": 0, "credentials": 0, "old_paths": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = ROOT / "results/validation" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    lines = ["# Release validation", "", f"Python: {sys.version.split()[0]}", ""]
    failed = False
    try:
        counts = audit_sources()
        lines.append(f"Source audit: PASS — {json.dumps(counts, sort_keys=True)}")
    except Exception as error:
        failed = True
        lines.append(f"Source audit: FAIL — {error}")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", SDL_VIDEODRIVER="dummy",
                       SDL_AUDIODRIVER="dummy", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    commands = []
    if not args.static_only:
        code = "import importlib; " + "; ".join(
            f"importlib.import_module({name!r})" for name in CORE_IMPORTS)
        commands.append(("imports", [sys.executable, "-c", code]))
        for name in EXPERIMENTS:
            commands.append((name, [sys.executable, "-m", "unittest", "discover", "-s",
                                    f"experiments/{name}/tests", "-t", ".", "-v"]))
    for name, command in commands:
        folder = destination / name
        folder.mkdir()
        with (folder / "output.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        passed = result.returncode == 0
        failed |= not passed
        output = (folder / "output.log").read_text()
        summary = re.findall(r"Ran \d+ tests? in [^\n]+", output)
        skipped = re.findall(r"OK \(skipped=\d+\)", output)
        summary.extend(skipped)
        lines.append(f"{name}: {'PASS' if passed else 'FAIL'} " + "; ".join(summary))
        print(lines[-1], flush=True)
    lines += ["", "No trained-policy evaluation was executed by this CPU validation command.",
              "", f"Overall: {'FAIL' if failed else 'PASS'}", ""]
    (destination / "summary.md").write_text("\n".join(lines))
    print(destination / "summary.md")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
