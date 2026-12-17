"""Независимая проверка порядка объявлений после упаковки официальным скриптом."""

import argparse
import base64
import hashlib
import zlib
from pathlib import Path

import numpy as np
import polars as pl

from search_rank.submission import KEYS, csv_path


def check_top10(answer: pl.DataFrame, packed: str) -> int:
    """Восстанавливаем позиции из текста и сверяем с прямой сортировкой CSV."""
    header, identifier, payload = packed.splitlines()
    if header != "BOOTCAMP-TOP10-1":
        raise ValueError("Неизвестный формат ответа")
    ordered = answer.sort(KEYS)
    digest = hashlib.sha256()
    for search, item in ordered.select(KEYS).iter_rows():
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode())
    if identifier != digest.hexdigest():
        raise ValueError("Текст упакован для другого набора пар")

    # После сортировки по ключам стабильная сортировка сохраняет порядок item_id при равенстве.
    lengths = ordered["search_id"].rle().struct.field("len").to_numpy()
    largest = lengths.max()
    dtype = "u1" if largest <= 256 else "<u2" if largest <= 65536 else "<u4"
    indices = np.frombuffer(zlib.decompress(base64.b64decode(payload, validate=True)), dtype=dtype)
    if len(indices) != np.minimum(lengths, 10).sum():
        raise ValueError("Неверное число позиций в ответе")
    scores = ordered["score"].to_numpy()
    start = pos = 0
    for length in lengths.tolist():
        expected = np.argsort(-scores[start:start + length], kind="stable")[:10]
        if not np.array_equal(expected, indices[pos:pos + len(expected)]):
            raise ValueError(f"Расхождение топ-10 в выдаче {ordered['search_id'][start]}")
        start += length
        pos += len(expected)
    return pos


def verify(data: Path, out: Path):
    schema = {name: pl.String for name in KEYS}
    test = pl.read_csv(csv_path(data, "test"), columns=KEYS, schema_overrides=schema).select(KEYS)
    sample = pl.read_csv(csv_path(data, "sample_submission"), columns=KEYS, schema_overrides=schema)
    answer = pl.read_csv(out / "submission.csv", schema_overrides={**schema, "score": pl.Float64})
    if answer.columns != [*KEYS, "score"] or not answer.select(KEYS).equals(sample.select(KEYS)):
        raise ValueError("Проверьте колонки ответа и порядок пар в шаблоне")
    if test.is_empty() or test.is_duplicated().any() or not test.sort(KEYS).equals(answer.select(KEYS).sort(KEYS)):
        raise ValueError("Проверьте состав и уникальность пар в тесте и ответе")
    if answer["score"].null_count() or not answer["score"].is_finite().all():
        raise ValueError("Для каждой пары требуется конечный скор")
    total = check_top10(answer, (out / "submission-top10.txt").read_text(encoding="ascii"))
    print(f"Проверено пар {len(test)}, выдач {test['search_id'].n_unique()}, позиций {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    verify(args.data_dir, args.out)
