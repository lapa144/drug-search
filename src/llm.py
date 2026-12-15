import hashlib
import json
import os

import requests

from .embed import SEED
from .index import DATA_DIR


MODEL = "qwen2.5:7b-instruct"
HOST = os.environ.get("OLLAMA_HOST", "localhost:11434")
URL = HOST if "://" in HOST else f"http://{HOST}"
CACHE_PATH = DATA_DIR / "llm_cache.jsonl"
OPTIONS = {"temperature": 0, "seed": SEED, "num_ctx": 4096}


class LLM:
    """Локальная модель через Ollama. Ответы кэшируем по модели, промпту и параметрам."""

    def __init__(self, model=MODEL, cache_path=CACHE_PATH):
        self.model = model
        self.cache_path = cache_path
        self.cache = {}
        if cache_path.exists():
            with cache_path.open(encoding="utf-8") as f:
                for row in map(json.loads, f):
                    self.cache[row["key"]] = row["text"]

    def chat(self, system, prompt, max_tokens=300):
        options = {**OPTIONS, "num_predict": max_tokens}
        key = json.dumps([self.model, system, prompt, options], ensure_ascii=False)
        key = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if key in self.cache:
            return self.cache[key]
        response = requests.post(f"{URL}/api/chat", timeout=600, json={
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": options,
        })
        response.raise_for_status()
        text = response.json()["message"]["content"].strip()
        self.cache[key] = text
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
        return text


def model_digest(model=MODEL):
    response = requests.get(f"{URL}/api/tags", timeout=30)
    response.raise_for_status()
    for row in response.json()["models"]:
        if row["name"] == model:
            return row["digest"]
    raise ValueError(f"Run `ollama pull {model}` first")
