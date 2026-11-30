"""Download the pinned DINOv3 snapshot and verify every declared SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(directory: Path, files: dict) -> dict[str, str]:
    """Reject missing, truncated, modified, or out-of-directory assets."""
    checked = {}
    for name, expected in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"Asset escapes its directory: {name}")
        if not re.fullmatch(r"[0-9a-f]{64}", expected["sha256"]):
            raise ValueError(f"Invalid SHA-256 for {name}")
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Size mismatch: {name}")
        actual = sha256(path)
        if actual != expected["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
        checked[name] = actual
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/dinov3_assets.json")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if not re.fullmatch(r"[0-9a-f]{40}", manifest["revision"]):
        parser.error("A full immutable model revision is required")
    directory = (ROOT / manifest["local_path"]).resolve()
    if not directory.is_relative_to((ROOT / "cache").resolve()):
        parser.error("Model destination must be inside the repository cache directory")
    if not {"config.json", "model.safetensors"} <= manifest["files"].keys():
        parser.error("The manifest must pin both model configuration and weights")
    for name in manifest["files"]:
        if not (directory / name).resolve().is_relative_to(directory):
            parser.error(f"Asset escapes its directory: {name}")
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=manifest["model_id"],
            revision=manifest["revision"],
            local_dir=directory,
            allow_patterns=list(manifest["files"]),
        )
    checked = verify(directory, manifest["files"])
    print(json.dumps({"status": "verified", "revision": manifest["revision"],
                      "files": checked}, indent=2))


if __name__ == "__main__":
    main()
