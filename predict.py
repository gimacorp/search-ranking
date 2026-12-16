"""Обучить модели на train и записать прогноз в порядке sample_submission.csv."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from features import read_searches
from model import make_features, rank

KEYS = ["search_id", "item_id"]


def csv_path(directory: Path, name: str) -> Path:
    for suffix in (".csv", ".csv.gz"):
        path = directory / (name + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f"В {directory} нужен {name}.csv или {name}.csv.gz")


def align(template: pl.DataFrame, keys: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    if template.height != keys.height or len(scores) != keys.height:
        raise ValueError("Число прогнозов, показов и строк в шаблоне должно совпадать")
    predicted = keys.select(KEYS).with_columns(pl.Series("score", scores))
    answer = template.select(KEYS).join(
        predicted, on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if answer["score"].null_count() or not answer["score"].is_finite().all():
        raise ValueError("Пропущенная пара или некорректный score")
    return answer


def generate(data_dir: Path, output: Path, threads: int, mode="batch", past_output=None):
    batch = mode == "batch"
    if past_output and (not batch or output.resolve() == past_output.resolve()):
        raise ValueError("Для --past-output нужен режим batch и отдельный путь")
    train_path = csv_path(data_dir, "train")
    test_path = csv_path(data_dir, "test")
    sample_path = csv_path(data_dir, "sample_submission")
    template = pl.read_csv(sample_path, columns=KEYS, schema_overrides={k: pl.String for k in KEYS})
    print("Подготовка обучающей выборки", flush=True)
    train = read_searches(train_path, train=True, batch=batch)
    features = make_features(train)
    labels = train.select("search_id", "target")
    del train
    print(f"Обучающих строк {features.height}, признаков {features.width}", flush=True)
    test = read_searches(test_path, train=False, batch=batch)
    candidates = make_features(test)
    keys = test.select(KEYS)
    del test
    scores = rank(labels, features, candidates, keys["search_id"], threads)

    def write(name, path):
        answer = align(template, keys, scores[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        answer.write_csv(path)
        print(f"{path} — {answer.height} пар, {answer['search_id'].n_unique()} выдач")

    write(mode, output)
    if past_output:
        write("past", past_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output/submission.csv"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--mode", choices=["batch", "past"], default="batch",
                        help="Весь день или только предыдущие показы")
    parser.add_argument("--past-output", type=Path, help="Дополнительный CSV для режима past")
    args = parser.parse_args()
    generate(args.data_dir, args.output, args.threads, args.mode, args.past_output)
