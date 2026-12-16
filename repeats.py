"""Пакетное сравнение соседних показов одного объявления в пределах дня."""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from daily import CONTEXT, ITEM
from model import training_weights


def pair_context(df: pl.DataFrame) -> pl.DataFrame:
    """Сравниваем изменение pctr с изменениями у общих кандидатов двух выдач.

    Следующий показ доступен только для офлайн-оценки готовой выгрузки.
    При совпадении времени порядок задаёт search_id, интервал равен нулю.
    """
    c = pl.col
    g, age = "search_id", "item_age_days"
    rows = df.select(*ITEM, g, age, "pctr", "query", *CONTEXT).with_row_index("row")
    repeated = (
        rows.filter(pl.struct(ITEM).is_duplicated())
        .sort(*ITEM, age, g)
        .with_columns(profile=pl.struct(CONTEXT).hash())
    )
    result = rows.select("row", g)
    for step, prefix in [(-1, "next_"), (1, "prior_")]:
        def neighbor(col):
            return c(col).shift(step).over(ITEM)

        pairs = repeated.select(
            "row", g, "pctr",
            other=neighbor(g),
            diff=neighbor("pctr") - c("pctr"),
            gap=(neighbor(age) - c(age)).abs() * 86400,
            same_query=neighbor("query") == c("query"),
            same_context=neighbor("profile") == c("profile"),
        ).filter(c("other").is_not_null())
        keys = [g, "other"]
        d = c("diff")
        stats = pairs.select(
            "row", "gap", "same_context", "same_query", "diff",
            ratio=d / (c("pctr") + 0.001),
            common=pl.len().over(keys),
            centered=d - d.median().over(keys),
            scaled=d / (d.std(ddof=0).over(keys) + 0.0001),
            peak=d - d.max().over(keys),
            rank=d.rank("average", descending=True).over(keys),
            avg=d.mean().over(keys),
            std=d.std(ddof=0).over(keys),
        ).select("row", pl.exclude("row").name.prefix(prefix))
        result = result.join(stats, on="row", how="left", maintain_order="left")
    return result.select(
        pl.exclude("row", g),
        pair_share=c("next_gap").is_not_null().mean().over(g),
        pair_high=c("next_diff").max().over(g),
    ).cast(pl.Float32).fill_null(-999)


def expert_features(features: pl.DataFrame, groups: pl.Series):
    c = pl.col
    d = c("next_diff")
    return features.select(
        "^next_.*$", "^prior_.*$", "pair_share", "pair_high",
        "ctr_mean", "ctr_sd", "pctr", "ctr_z", "ctr_rank", "age_rank",
        "user_item_views_7d", "user_logcat_views_7d", "size", "price_delta",
        "price_rank", "soft_f1_z", "soft_idf_z", "prev_share", "prev_pctr_shift",
        "user_price_distance", "cost_concentrated",
        magnitude=d.abs(),
        ratio_abs=c("next_ratio").abs(),
        prior_abs=c("prior_diff").abs(),
        abs_rank=d.replace(-999.0, 0.0).abs().rank(descending=True).over(groups),
        trend=pl.when((c("prior_gap") >= 0) & (c("next_gap") >= 0))
            .then(d - c("prior_diff")).otherwise(-999),
        larger=pl.max_horizontal(d, c("prior_diff")),
        other_pctr=pl.when(c("next_gap") >= 0).then(c("pctr") + d).otherwise(-999),
        max_abs=d.replace(-999.0, 0.0).abs().max().over(groups),
        similar=(c("next_same_context") > 0) & (c("next_gap") < 3600),
    ).cast(pl.Float32)


def repeat_logits(labels, train, test, groups, threads):
    """Обучаем только на повторах из последних дней с близким распределением pctr."""
    train_mask = train["day_count"] > 1
    test_mask = test["day_count"] > 1
    result = np.zeros(len(test))
    if not test_mask.any():
        return result
    a = expert_features(train, labels["search_id"]).filter(train_mask).to_numpy()
    b = expert_features(test, groups).filter(test_mask).to_numpy()
    y = (labels["target"].filter(train_mask).to_numpy() > 0).astype(np.int32)
    # IDCG считаем по всем кандидатам выдачи до отбора повторов.
    weights = training_weights(labels)[train_mask.to_numpy()]
    for seed, depth in [(42, 5), (179, 6)]:
        model = CatBoostClassifier(
            loss_function="Logloss", iterations=180, depth=depth, learning_rate=0.11,
            l2_leaf_reg=2, border_count=128, random_seed=seed, thread_count=threads,
            allow_writing_files=False, verbose=False,
        )
        model.fit(a, y, sample_weight=weights)
        result[test_mask.to_numpy()] += 0.5 * model.predict(
            b, prediction_type="RawFormulaVal", thread_count=threads
        )
    return result
