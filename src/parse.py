import json
import re
from pathlib import Path
from textwrap import shorten
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CORPUS_PATH = RAW_DIR.parent / "corpus.jsonl"
MIN_DOCS = 5000
MIN_WORDS = 20
# В угловых скобках встречаются и обычные фразы.
TAGS = re.compile(r"</?(?:p|span|em|html|text|content|contentstyleCode)\b[^<>]*>")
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


def name_from_spl(label):
    # После названия часто идёт состав в верхнем регистре.
    words = []
    for word in " ".join(label.get("spl_product_data_elements", [])).split():
        if word.isupper():
            break
        words.append(word)

    name = " ".join(words).rstrip(" -,")
    if len(words) > 6 or sum(c.isalpha() for c in name) < 3:
        return ""

    panel = " ".join(label.get("package_label_principal_display_panel", []))
    if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", panel, re.IGNORECASE):
        return ""
    # Например, "Ibuprofen Ibuprofen".
    return re.sub(r"^(.+) \1$", r"\1", name, flags=re.IGNORECASE)


def parse_label(label):
    openfda = label.get("openfda", {})
    brand = ", ".join(openfda.get("brand_name", [])).strip()
    generic = ", ".join(openfda.get("generic_name", [])).strip()
    text = []
    for section in SECTIONS:
        text.extend(label.get(section, []))

    return {
        "set_id": label["set_id"],
        "brand_name": brand,
        "generic_name": generic,
        "display_name": brand or generic or name_from_spl(label),
        "text": " ".join(text),
    }


def iter_documents():
    manifest = json.loads((ROOT / "data_manifest.json").read_text(encoding="utf-8"))
    for part in manifest["partitions"]:
        path = RAW_DIR / part["name"]
        with ZipFile(path) as archive, archive.open(path.stem) as f:
            for label in json.load(f)["results"]:
                yield parse_label(label)


def clean_documents(docs):
    seen = set()
    for doc in docs:
        if not doc["display_name"]:
            continue
        text = TAGS.sub(" ", doc["text"])
        words = text.split()
        if len(words) < MIN_WORDS or doc["set_id"] in seen:
            continue

        seen.add(doc["set_id"])
        doc["text"] = " ".join(words)
        yield doc


if __name__ == "__main__":
    total = 0
    total_words = 0
    missing_brand = 0
    from_spl = 0
    tmp = CORPUS_PATH.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8") as f:
        for doc in clean_documents(iter_documents()):
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            total += 1
            total_words += len(doc["text"].split())
            if total == 1:
                example = {**doc, "text": shorten(doc["text"], width=200)}
            if not doc["brand_name"]:
                missing_brand += 1
                if not doc["generic_name"]:
                    from_spl += 1

    if total < MIN_DOCS:
        tmp.unlink()
        raise ValueError(f"Expected at least {MIN_DOCS} documents, got {total}")
    tmp.replace(CORPUS_PATH)

    print("Clean documents:", total)
    print(f"Average length: {total_words / total:.1f} words")
    print("Without brand_name:", missing_brand)
    print("Names from SPL:", from_spl)
    print("Example:", json.dumps(example, ensure_ascii=False, indent=2))
