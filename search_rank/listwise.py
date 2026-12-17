"""Обучение на целых выдачах с весами target / IDCG@10."""

import numpy as np
import polars as pl
import torch
from torch import nn

from search_rank.metrics import ideal_dcg


def _columns(train: pl.DataFrame, candidates: pl.DataFrame):
    """Параметры масштаба и набор категорий оцениваются только на train."""
    for name in train.columns:
        sample = train[name].to_numpy()
        values = np.concatenate([sample, candidates[name].to_numpy()])
        if name == "category":
            for code in np.unique(sample):
                yield 2.0 * (values == code)
            continue
        valid = sample != -999
        missing = values == -999
        if not valid.all():
            yield 2.0 * missing
        if not valid.any():
            continue
        grid = np.quantile(sample[valid], np.linspace(0, 1, 201))
        if grid[0] == grid[-1]:
            continue
        # Средний ранг для одинаковых значений.
        rank = grid.searchsorted(values, "left") + grid.searchsorted(values, "right")
        yield np.where(missing, 0, 1.6 * (rank / len(grid) - 1))
        if len(np.unique(grid)) > 15:
            scaled = np.log1p(values.clip(min=0)) if grid[0] >= 0 and grid[-1] > 30 else values
            observed = scaled[:len(sample)][valid]
            z = (scaled - observed.mean()) / (observed.std() + 1e-6)
            yield np.where(missing, 0, z.clip(-4, 4))


def normalize(train, candidates):
    if train.columns != candidates.columns:
        raise ValueError("Разный порядок признаков")
    columns = [col.astype(np.float32, copy=False) for col in _columns(train, candidates)]
    return torch.from_numpy(np.stack(columns, axis=1))


class SearchNet(nn.Module):
    """Сравниваем представление каждого объявления со средним по выдаче."""

    def __init__(self, width, hidden=64):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.score = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(2 * hidden, hidden), nn.SiLU(),
            nn.Dropout(0.25), nn.Linear(hidden, 1),
        )

    def forward(self, x, mask):
        z = self.encode(x)
        real = mask.unsqueeze(-1)
        center = (z * real).sum(1, keepdim=True) / real.sum(1, keepdim=True)
        logits = self.score(torch.cat([z, z - center], dim=2))
        return logits.squeeze(-1).masked_fill(~mask, -1e5)


def sizes(groups):
    return groups.rle().struct.field("len").to_numpy().astype(np.int64)


def list_weights(target, lengths):
    starts = lengths.cumsum() - lengths
    ideal = ideal_dcg(
        np.add.reduceat(target > 0, starts), np.add.reduceat(target == 3, starts)
    )
    if (ideal <= 0).any():
        raise ValueError("Для обучения нужны выдачи с действиями")
    return torch.tensor(target / np.repeat(ideal, lengths), dtype=torch.float32)


def batches(lengths, rng=None, size=128):
    """Близкие по длине выдачи требуют меньше дополнения до прямоугольника."""
    starts = lengths.cumsum() - lengths
    if rng is None:
        order = np.argsort(lengths, kind="stable")
    else:
        order = np.concatenate([
            rng.permutation(np.flatnonzero(lengths == n)) for n in np.unique(lengths)
        ])
    parts = [order[i:i + size] for i in range(0, len(order), size)]
    if rng is not None:
        rng.shuffle(parts)
    for ids in parts:
        rank = np.arange(lengths[ids].max())
        mask = rank[None, :] < lengths[ids, None]
        index = starts[ids, None] + rank[None, :]
        index[~mask] = 0
        yield torch.from_numpy(index), torch.from_numpy(mask)


def fit_listwise(x, rows, groups, threads):
    torch.set_num_threads(min(threads, 3))
    train, test = x[:len(rows)], x[len(rows):]
    lengths = sizes(rows["search_id"])
    weight = list_weights(rows["target"].to_numpy(), lengths)
    predict_batches = list(batches(sizes(groups)))
    predictions = []
    for seed in (42, 63):
        print(f"SearchNet, seed {seed}", flush=True)
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        net = SearchNet(x.size(1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03)
        for epoch in range(6):
            net.train()
            for index, mask in batches(lengths, rng):
                log_probs = net(train[index], mask).log_softmax(1)
                loss = -(log_probs * weight[index] * mask).sum(1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            # Усредняем прогнозы со второй по шестую эпоху.
            if epoch:
                net.eval()
                with torch.inference_mode():
                    pred = torch.empty(len(test))
                    for index, mask in predict_batches:
                        pred[index[mask]] = net(test[index], mask)[mask]
                    predictions.append(pred.numpy())
    return np.mean(predictions, axis=0)
