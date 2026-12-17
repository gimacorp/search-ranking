"""Распределение цены по заголовку. Обучение только на размеченном прошлом."""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from search_rank.language import codes
from search_rank.listwise import sizes
from search_rank.submission import KEYS

# Число классов в задачах цены, возраста, относительного pctr, ранга цены и действия.
HEADS = (33, 10, 14, 11, 3)
WEIGHTS = (1.0, 0.2, 0.5, 0.3, 0.5)
BINS = np.arange(HEADS[0]) / 2


def title_vectors(path: Path, keys, cache: Path, device: str, *, by_day: bool):
    """Повторно используем тот же кэш USER2, что и в основном ранжировщике."""
    raw = pl.read_csv(
        path, columns=[*KEYS, "day", "query", "title"],
        schema_overrides={k: pl.String for k in [*KEYS, "query", "title"]},
    )
    fields = ["day", *KEYS]
    raw = raw.join(keys.select(fields), on=fields, how="semi").sort(fields)
    if not raw.select(fields).equals(keys.select(fields)):
        raise ValueError("Заголовки и ключи выдач рассинхронизированы")
    chunks = raw.partition_by("day", maintain_order=True) if by_day else [raw]
    result = torch.empty((len(keys), 384), dtype=torch.float16)
    start = 0
    for part in chunks:
        _, _, vectors, idx, _ = codes(part, cache, device)
        for offset in range(0, len(part), 32768):
            block = torch.from_numpy(vectors[idx[offset:offset + 32768]])
            result[start:start + len(block)] = block
            start += len(block)
    return result


def targets(train):
    f = train.features
    price = f["price"].log1p().to_numpy()
    age = f["item_age_days"].log1p().to_numpy()
    y = train.keys["target"].to_numpy()
    labels = [
        np.round(price * 2).clip(0, 32),
        np.round(age).clip(0, 9),
        np.round(f["ctr_z"].to_numpy() * 2 + 6).clip(0, 13),
        np.round(f["price_rank"].to_numpy() * 10),
        np.where(y == 3, 2, np.where(y == 1, 1, 0)),
    ]
    return [torch.tensor(a, dtype=torch.long) for a in labels]


def new_model():
    return nn.Sequential(
        nn.Linear(384, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25),
        nn.Linear(256, 192), nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.20),
        nn.Linear(192, sum(HEADS)),
    )


def price_distribution(train, train_vectors, candidate_vectors, threads):
    """Пять задач используют общее представление. Для ранжирования берём только цену."""
    n = len(train.keys)
    if n < 2 or n != len(train_vectors):
        raise ValueError("Проверьте число обучающих заголовков")
    torch.set_num_threads(min(threads, 3))
    labels = targets(train)
    total = np.zeros((len(candidate_vectors), HEADS[0]), np.float32)
    count = 0
    for seed in (42, 179):
        print(f"Модель цены, seed {seed}", flush=True)
        torch.manual_seed(seed)
        net = new_model()
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for epoch in range(10):
            net.train()
            if epoch == 7:
                opt.param_groups[0]["lr"] = 0.001
            # Для BatchNorm нужно минимум два примера в последнем батче.
            batches = list(torch.randperm(n).split(2048))
            if len(batches[-1]) == 1:
                batches[-2:] = [torch.cat(batches[-2:])]
            for index in batches:
                heads = net(train_vectors[index].float() * 19).split(HEADS, dim=1)
                loss = sum(F.cross_entropy(h, y[index]) * w
                           for h, y, w in zip(heads, labels, WEIGHTS))
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in (3, 6, 9):
                net.eval()
                with torch.inference_mode():
                    for offset in range(0, len(candidate_vectors), 4096):
                        batch = candidate_vectors[offset:offset + 4096]
                        pred = net(batch.float() * 19)[:, :HEADS[0]].softmax(1)
                        total[offset:offset + len(batch)] += pred.numpy()
                count += 1
    return total / count


def price_adjustment(prob, price, groups):
    """Учитываем разброс цены для данного заголовка и положение внутри выдачи."""
    value = np.log1p(np.asarray(price, dtype=np.float64))
    if prob.shape != (len(value), len(BINS)) or len(groups) != len(value):
        raise ValueError("Несовпадение числа цен, предсказаний и строк выдач")
    mean = prob @ BINS
    sd = np.sqrt(np.maximum(prob @ BINS**2 - mean**2, 0.01))
    error = (value - mean) / sd
    percentile = np.sum(prob * (BINS <= value[:, None]), axis=1)
    lengths = sizes(groups)
    starts = lengths.cumsum() - lengths

    def average(x):
        return np.repeat(np.add.reduceat(x, starts) / lengths, lengths)

    centered = error - average(error)
    z = centered / (np.sqrt(average(centered**2)) + 0.02)
    return -0.025 * z - 0.10 * percentile
