"""Сеть для оценки спроса на группы похожих предложений внутри одной выдачи."""

import numpy as np
import torch
from torch import nn

from search_rank.listwise import batches, list_weights, sizes


class IntentNet(nn.Module):
    """По две головы для ценовой, текстовой и совместной близости."""

    def __init__(self, width: int, hidden: int = 64):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.votes = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 6))
        self.out = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(2 * hidden + 12, hidden), nn.SiLU(),
            nn.Dropout(0.25), nn.Linear(hidden, 1),
        )

    def forward(self, x, mask, log_price, titles):
        real = mask.unsqueeze(-1)
        total = real.sum(1, keepdim=True)

        def center(a):
            return a - (a * real).sum(1, keepdim=True) / total

        z = self.encode(x)
        w = self.votes(z).masked_fill(~real, -1e5).softmax(dim=1)
        price = torch.exp(-torch.abs(log_price[:, :, None] - log_price[:, None, :]))
        # Для каждого товара суммируем голоса, взвешенные по близости.
        kernels = (price, titles, price * titles)
        support = torch.cat([k @ a for k, a in zip(kernels, w.split(2, dim=2))], dim=2)
        relative = center(support)
        scale = ((relative.square() * real).sum(1, keepdim=True) / total + 0.001).sqrt()
        logits = self.out(torch.cat([z, center(z), 4 * relative, relative / scale], dim=2))
        return logits.squeeze(-1).masked_fill(~mask, -1e5)


def fit_intent(x, train, candidates, threads, *, independent=False):
    """Обучение на целых выдачах. Параметры масштабирования x оценены на train."""
    torch.set_num_threads(min(threads, 3))
    lengths = sizes(train.keys["search_id"])
    weights = list_weights(train.keys["target"].to_numpy(), lengths)
    predict_batches = list(batches(sizes(candidates.keys["search_id"])))

    def inputs(data, matrix):
        # Сохраняем точность преобразования из исходных экспериментов.
        raw = data.features["price"]
        if independent:
            log_price = raw.log1p().to_numpy()
        else:
            log_price = np.log1p(raw.to_numpy().astype(np.float64))
        price = torch.tensor(log_price, dtype=torch.float32)
        similarity = torch.from_numpy(data.similarity)

        def get_batch(index, mask):
            n = index.shape[1]
            return matrix[index], mask, price[index], similarity[:, :n][index]
        return get_batch

    learn = inputs(train, x[:len(train.keys)])
    predict = inputs(candidates, x[len(train.keys):])
    predictions = []
    seeds = (381, 58) if independent else (42, 63)
    decay = 0.04 if independent else 0.03
    name = "IntentNet без pctr" if independent else "IntentNet"
    for seed in seeds:
        print(f"{name}, seed {seed}", flush=True)
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        net = IntentNet(x.size(1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=decay)
        for epoch in range(6):
            net.train()
            if independent and epoch == 4:
                optimizer.param_groups[0]["lr"] = 0.001
            for index, mask in batches(lengths, rng):
                log_probs = net(*learn(index, mask)).log_softmax(1)
                loss = -(log_probs * weights[index] * mask).sum(1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch:
                net.eval()
                with torch.inference_mode():
                    pred = torch.empty(len(candidates.keys))
                    for index, mask in predict_batches:
                        pred[index[mask]] = net(*predict(index, mask))[mask]
                    predictions.append(pred.numpy())
    return np.mean(predictions, axis=0)
