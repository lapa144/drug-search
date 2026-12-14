import json
from pathlib import Path
from zipfile import ZipFile


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SECTIONS = [
    "indications_and_usage",
    "warnings",
    "adverse_reactions",
    "drug_interactions",
    "dosage_and_administration",
    "purpose",
    "do_not_use",
    "ask_doctor",
    "stop_use",
    "when_using",
]


def parse_label(label):
    openfda = label.get("openfda", {})
    text = []
    for section in SECTIONS:
        text.extend(label.get(section, []))

    return {
        "set_id": label["set_id"],
        "brand_name": ", ".join(openfda.get("brand_name", [])),
        "generic_name": ", ".join(openfda.get("generic_name", [])),
        "text": " ".join(text),
    }


def iter_documents():
    for path in sorted(RAW_DIR.glob("drug-label-*.json.zip")):
        with ZipFile(path) as archive, archive.open(path.stem) as f:
            for label in json.load(f)["results"]:
                yield parse_label(label)


if __name__ == "__main__":
    total = 0
    missing_brand = 0
    for doc in iter_documents():
        total += 1
        if not doc["brand_name"].strip():
            missing_brand += 1

    print("Parsed labels:", total)
    print("Without brand_name:", missing_brand)
