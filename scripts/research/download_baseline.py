"""Retrieve only the published image model from a pinned author's archive.

No downloaded Python is executed. Range lengths, ZIP CRC and output length
are checked. The unchanged original pickle is preserved for provenance.
"""
import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "a0b9c2de193de188434220949f10da84e61844cb"
URL = f"https://huggingface.co/xmlyqing00/V-FloodNet/resolve/{REVISION}/records.zip"


def read_range(start, size):
    # The query prevents a CDN from reusing an earlier, different byte range.
    req = Request(f"{URL}?range_start={start}",
                  headers={"Range": f"bytes={start}-{start + size - 1}"})
    with urlopen(req, timeout=45) as response:
        expected = f"bytes {start}-{start + size - 1}/803205769"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise RuntimeError("Server did not honor the requested bounded byte range")
        data = response.read(size + 1)
    if len(data) != size:
        raise RuntimeError("Incomplete range")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    entry = {"name": "records/link_efficientb4_model.pth", "method": 8,
             "crc": 283290354, "compressed_size": 66882082,
             "size": 72294975, "offset": 365991501}
    header = read_range(entry["offset"], 30)
    signature, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack("<4s5H3I2H", header)
    if signature != b"PK\x03\x04" or method != 8 or flags & 1:
        raise RuntimeError("Unexpected/encrypted ZIP member")
    member_name = read_range(entry["offset"] + 30, name_len).decode()
    if member_name != entry["name"]:
        raise RuntimeError("ZIP member name differs from central directory")
    start = entry["offset"] + 30 + name_len + extra_len
    compressed = read_range(start, entry["compressed_size"])
    payload = zlib.decompress(compressed, -15)
    if len(payload) != entry["size"] or zlib.crc32(payload) != entry["crc"]:
        raise RuntimeError("ZIP member integrity check failed")
    expected_hash = "ab073b386a30375e0947246dbfcbab5b23197056d8918841f6b7e2764add7440"
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise RuntimeError("Published model bytes differ from the audited checkpoint")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "link_efficientb4_model.original.pth"
    with checkpoint.open("xb") as stream:
        stream.write(payload)
    manifest = {"repository": "xmlyqing00/V-FloodNet", "revision": REVISION,
                "archive_url": URL, "archive_member": entry,
                "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
                "checkpoint_bytes": len(payload), "weights_modified": False,
                "role": "External, frame-wise RGB water segmentation benchmark; not a YOLO before/after control",
                "paper": "https://doi.org/10.1016/j.envsoft.2022.105586",
                "usage": "Paper states code is open-source for academic research; no general redistribution license in repository."}
    (out / "download-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
