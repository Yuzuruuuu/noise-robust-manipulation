"""仅获取 place_empty_cup 所需两个 base0 资产，固定 revision 并记录 CRC/SHA256。"""

import argparse
import hashlib
import json
from pathlib import Path

from .protocol import EXP, ROOT, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=EXP / "configs/assets.json")
    args = parser.parse_args()
    from remotezip import RemoteZip
    agentic = (ROOT / read_config("experiment.json")["agentic_root"]).resolve()
    versions = json.loads((agentic / "configs/sim/robotwin/versions.json").read_text())
    assets = agentic / "third_party/RoboTwin/assets"
    members = [f"objects/{obj}/{name}" for obj in ("019_coaster", "021_cup")
               for name in ("model_data0.json", "points_info.json", "collision/base0.glb", "visual/base0.glb")]
    old = json.loads(args.manifest.read_text()) if args.manifest.exists() else None
    if old and (old["revision"] != versions["assets_revision"] or [m["path"] for m in old["members"]] != members):
        raise ValueError("Asset lock differs from this task/version")
    expected = {m["path"]: m["sha256"] for m in old["members"]} if old else {}
    url = (f"https://huggingface.co/datasets/{versions['assets_repo']}/resolve/"
           f"{versions['assets_revision']}/objects.zip")
    records = []
    with RemoteZip(url, timeout=90) as archive:
        for member in members:
            info = archive.getinfo(member)
            path = assets / member
            data = path.read_bytes() if path.exists() else archive.read(member)
            digest = hashlib.sha256(data).hexdigest()
            import zlib
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                raise ValueError(f"Asset CRC/size mismatch: {member}")
            if member in expected and expected[member] != digest:
                raise ValueError(f"Asset SHA256 mismatch: {member}")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".partial")
                temporary.write_bytes(data)
                temporary.replace(path)
            records.append({"path": member, "bytes": len(data), "crc32": info.CRC, "sha256": digest})
            print(f"Verified {member} ({len(data)} bytes)", flush=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({"repository": versions["assets_repo"],
                                       "revision": versions["assets_revision"],
                                       "members": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
