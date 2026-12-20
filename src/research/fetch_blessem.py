"""Fetch the fixed publisher version; promote files only after checksum checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

FILES = (
    {"role": "mask", "name": "ortho_blessem_20210718_mask_v.01.24.tif", "bytes": 22068867,
     "publisher_md5": "cd03051c6a641a83ecdff921f6f4a415", "sequence": 2},
    {"role": "rgb", "name": "ortho_blessem_20210718_rgb_v.01.24.tif", "bytes": 3194910271,
     "publisher_md5": "6cfc870bdad39b30ba911f4a6657e913", "sequence": 3},
)


def verify_file(path, expected):
    path = Path(path)
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Incomplete publisher file: {path.name}")
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest() != expected["publisher_md5"]:
        raise ValueError(f"Publisher checksum does not match: {path.name}")
    return {"sha256": sha.hexdigest(), "publisher_md5_verified": True, "bytes": path.stat().st_size}


def fetch(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for item in FILES:
        path = output / item["name"]
        url = f"https://fordatis.fraunhofer.de/bitstream/fordatis/379/{item['sequence']}/{item['name']}"
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".downloading")
            # Publisher bitstream endpoints ignore byte ranges. Keep incomplete
            # files visibly incomplete and restart a failed whole-file request.
            subprocess.run(["curl", "--fail", "--location", "--connect-timeout", "20",
                            "--max-time", "1200", "--speed-limit", "1024", "--speed-time", "120",
                            "--retry", "2", "--retry-delay", "2", "--show-error",
                            "--output", str(partial), url], check=True)
            check = verify_file(partial, item)
            partial.rename(path)
        else:
            check = verify_file(path, item)
        records.append({**item, **check, "path": str(path), "url": url,
                        "verified_at": datetime.now(timezone.utc).isoformat()})
        print(f"Verified publisher bytes: {item['name']}", flush=True)
    manifest = {"dataset": "BlessemFlood21", "version": "v.01.24", "files": records,
                "publisher": "https://fordatis.fraunhofer.de/handle/fordatis/379",
                "checksum_metadata": "https://fordatis.fraunhofer.de/rest/items/6af44adb-be0e-4ac9-b83a-c8b634761aee/bitstreams",
                "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"}
    (output / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fetch(args.output)


if __name__ == "__main__":
    main()
