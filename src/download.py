import hashlib
import json
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CHUNK_SIZE = 1024 * 1024


def check_sha256(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data_manifest.json").read_text(encoding="utf-8"))
    print("openFDA export:", manifest["export_date"])

    for part in manifest["partitions"]:
        path = RAW_DIR / part["name"]
        if path.exists():
            check_sha256(path, part["sha256"])
            print("Verified:", path.name)
            continue

        print("Downloading:", path.name)
        tmp = path.with_suffix(".zip.part")
        try:
            with requests.get(part["url"], stream=True, timeout=120) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                        f.write(chunk)
            check_sha256(tmp, part["sha256"])
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
