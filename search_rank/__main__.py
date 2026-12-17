"""Ранжирование объявлений в поиске. Временная проверка и прогноз."""

import argparse
from pathlib import Path

import polars as pl

from search_rank.data import prepare
from search_rank.ensemble import predict
from search_rank.market import title_vectors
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
    parser.add_argument("--stress-day", type=int, choices=[2, 3, 4], default=4,
                        help="День с разреженной историей для команды stress")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")
    args.out.mkdir(exist_ok=True, parents=True)
    options = {"cache": args.cache, "device": args.device}
    train_path = csv_path(args.data_dir, "train")
    stress = args.command == "stress"
    train = prepare(train_path, labeled=True,
                    sparse_day=args.stress_day if stress else None, **options)
    if args.command != "predict":
        vectors = title_vectors(train_path, train.keys, by_day=True, **options)
        report = validate(train, vectors, args.threads, (args.stress_day,) if stress else (2, 3, 4))
        report.write_csv(args.out / (f"stress-{args.stress_day}.csv" if stress else "validation.csv"))
        print(report.write_csv(float_precision=7))
        return

    test_path = csv_path(args.data_dir, "test")
    test = prepare(test_path, labeled=False, **options)
    scores = predict(train, test, train_path, test_path, options, args.threads)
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
