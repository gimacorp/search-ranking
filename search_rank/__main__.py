"""Ранжирование объявлений в поиске. Временная проверка и прогноз."""

import argparse
from pathlib import Path

import polars as pl

from search_rank.baseline import rank
from search_rank.data import prepare
from search_rank.submission import KEYS, align, csv_path
from search_rank.validation import validate


def main():
    parser = argparse.ArgumentParser(prog="python -m search_rank", description=__doc__)
    parser.add_argument("command", choices=["predict", "validate", "stress"],
                        help="predict — обучение и CSV, validate — проверка по дням, "
                             "stress — проверка с разреженной историей")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Каталог CSV или CSV.GZ (по умолчанию data/)")
    parser.add_argument("--out", type=Path, default=Path("output"),
                        help="Результаты и отчёты (по умолчанию output/)")
    parser.add_argument("--cache", type=Path, default=Path("cache"),
                        help="Кэш текстовых признаков (по умолчанию cache/)")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu",
                        help="Устройство текстовых моделей (по умолчанию cpu)")
    parser.add_argument("--threads", type=int, default=5,
                        help="Потоки CatBoost, до трёх для нейросетей (по умолчанию 5)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")
    args.out.mkdir(exist_ok=True, parents=True)
    options = {"cache": args.cache, "device": args.device}
    stress = args.command == "stress"
    train = prepare(csv_path(args.data_dir, "train"), labeled=True,
                    sparse_day=4 if stress else None, **options)
    if args.command != "predict":
        report = validate(train, args.threads, (4,) if stress else (2, 3, 4))
        report.write_csv(args.out / ("stress.csv" if stress else "validation.csv"))
        print(report.write_csv(float_precision=7))
        return
    test = prepare(csv_path(args.data_dir, "test"), labeled=False, **options)
    scores = rank(train, test, args.threads)["V4"]
    template = pl.read_csv(
        csv_path(args.data_dir, "sample_submission"),
        columns=KEYS, schema_overrides={k: pl.String for k in KEYS},
    )
    answer = align(template, test.keys, scores)
    path = args.out / "submission.csv"
    answer.write_csv(path)
    print(f"{path}, пар {answer.height}, выдач {answer['search_id'].n_unique()}")


if __name__ == "__main__":
    main()
