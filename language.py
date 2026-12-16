"""Локальное кодирование текстов. По сети загружаются только веса и токенизаторы."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import polars as pl
import torch

ENCODER = ("deepvk/USER2-small", "23f65b34cf7632032061f5cc66c14714e6d4cee4")
RERANKER = ("ARGA100/ru-reranker-modernbert-small", "8d4ea05d7c793bc812879ca18e7e310ac4cb228f")


@lru_cache(maxsize=2)
def load_model(pair: bool, device: str):
    from transformers import (
        AutoModel, AutoModelForSequenceClassification,
        AutoTokenizer, PreTrainedTokenizerFast,
    )

    source, revision = RERANKER if pair else ENCODER
    tokenizer = PreTrainedTokenizerFast if pair else AutoTokenizer
    architecture = AutoModelForSequenceClassification if pair else AutoModel
    tok = tokenizer.from_pretrained(source, revision=revision)
    net = architecture.from_pretrained(
        source, revision=revision, use_safetensors=True, reference_compile=False,
        attn_implementation="sdpa",
    ).eval().to(device)
    if device in ("mps", "cuda"):
        net = net.half()
    return tok, net


@torch.inference_mode()
def encode(texts, device):
    """Близкие длины в батче экономят время при обработке коротких запросов."""
    pair = texts.width == 2
    tok, net = load_model(pair, device)
    result = np.empty(len(texts) if pair else (len(texts), 384), dtype=np.float32)
    for start in range(0, len(texts), 32768):
        batch = texts.slice(start, 32768)
        tokens = tok(
            *(column.to_list() for column in batch),
            truncation=True, max_length=60 if pair else 48, return_attention_mask=False,
        )["input_ids"]
        order = np.argsort(list(map(len, tokens)), kind="stable")
        for i in range(0, len(order), 512):
            ids = order[i:i + 512]
            pad = np.full((len(ids), len(tokens[ids[-1]])), tok.pad_token_id, np.int64)
            for j, key in enumerate(ids):
                pad[j, :len(tokens[key])] = tokens[key]
            inputs = torch.from_numpy(pad).to(device)
            mask = (inputs != tok.pad_token_id).long()
            out = net(input_ids=inputs, attention_mask=mask)
            if pair:
                values = out.logits.float().view(-1)
            else:
                summed = (out.last_hidden_state.float() * mask.unsqueeze(-1)).sum(1)
                values = torch.nn.functional.normalize(summed, dim=1)
            result[start + ids] = values.cpu().numpy()
        print(f"Текстов обработано {start + len(batch)} из {len(texts)}", flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Получены некорректные оценки текстовой модели")
    return result


def cache_path(df, directory: Path):
    """Идентификатор зависит от порядка текстов и версий моделей."""
    digest = sha256((ENCODER[1] + RERANKER[1] + "v1").encode())
    digest.update(df.select("query", "title").fill_null("").hash_rows().to_numpy().tobytes())
    return directory / digest.hexdigest()


def codes(df: pl.DataFrame, directory: Path, device: str):
    pairs = df.select("query", "title").fill_null("")
    cache = cache_path(pairs, directory)
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, prefix in [("query", "search_query: "), ("title", "search_document: ")]:
        keys = pairs.select(name).unique(maintain_order=True).with_row_index("idx")
        path = cache / (name + ".npy")
        if not path.exists():
            texts = keys.select(prefix + pl.col(name).str.to_lowercase())
            np.save(path, encode(texts, device).astype(np.float16))
        values = np.load(path, mmap_mode="r")
        if values.shape != (len(keys), 384):
            raise ValueError(f"Проверьте кэш {path}")
        indices = pairs.select(name).join(keys, on=name, how="left", maintain_order="left")
        parts.extend([values, indices["idx"].to_numpy()])
    path = cache / "scores.npy"
    if not path.exists():
        unique = pairs.unique(maintain_order=True)
        raw = encode(unique, device)
        order = pairs.join(
            unique.with_row_index("idx"), on=pairs.columns, how="left", maintain_order="left"
        )
        np.save(path, raw[order["idx"].to_numpy()])
    logits = np.load(path)
    if logits.shape != (len(df),):
        raise ValueError(f"Проверьте кэш {path}")
    return *parts, logits
