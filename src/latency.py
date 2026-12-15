import csv
import platform
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from .embed import read_queries
from .index import DATA_DIR
from .pipeline import Pipeline


def main():
    queries = read_queries()
    start = perf_counter()
    pipe = Pipeline()
    setup = perf_counter() - start
    pipe.search(next(iter(queries.values())))  # Один прогрев вне измерений.
    rows = []
    for repeat in range(1, 4):
        for qid, query in queries.items():
            timings = {}
            pipe.search(query, timings=timings)
            rows.append({"repeat": repeat, "qid": qid, **timings})
    with (DATA_DIR / "latency.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print("# Время поиска\n")
    print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
          f"PyTorch {torch.__version__}, BGE и MiniLM на {pipe.encoder.device} "
          f"и {pipe.reranker.device} соответственно.\n")
    print(f"Загрузка индекса, кэша, фрагментов и моделей заняла {setup:.2f} с.")
    print("Она и один прогрев исключены из замеров. На каждый запрос заново считаем вектор BGE.")
    print(f"Три последовательных прохода по {len(queries)} запросам, всего {len(rows)} замеров.\n")
    print("| Этап | Среднее, мс | Медиана, мс | p95, мс |")
    print("| --- | ---: | ---: | ---: |")
    for stage in timings:
        values = [r[stage] * 1000 for r in rows]
        print(f"| {stage} | {mean(values):.2f} | {median(values):.2f} | "
              f"{np.percentile(values, 95):.2f} |")
    print("\nСортировка входит в соответствующую ступень. Dense включает косинус и максимум "
          "по фрагментам. MiniLM оценивает 100 пар батчами по 32 и формирует ответ.")
    print("Время каждого запроса в секундах записано в `data/latency.tsv`. "
          "p95 — время, в которое укладывается 95% измерений.")


if __name__ == "__main__":
    main()
