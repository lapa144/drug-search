from pathlib import Path
from zipfile import is_zipfile

import requests


URL = "https://api.fda.gov/download.json"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
N_PARTS = 2


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    parts = response.json()["results"]["drug"]["label"]["partitions"]

    for part in parts[:N_PARTS]:
        url = part["file"]
        path = RAW_DIR / url.split("/")[-1]
        if is_zipfile(path):
            print("Already downloaded:", path.name)
            continue

        print("Downloading:", path.name)
        tmp = path.with_suffix(".zip.part")
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)

        if not is_zipfile(tmp):
            raise ValueError(f"Invalid ZIP: {path.name}")
        tmp.replace(path)


if __name__ == "__main__":
    main()
