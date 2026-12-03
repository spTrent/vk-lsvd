from collections.abc import Mapping

import numpy as np
import pandas as pd


POSITIVE_WEIGHTS = {
    "above_mean_watchtime": 1,
    "like": 3,
    "bookmark": 5,
    "share": 5,
    "open_comments": 1,
    "click_on_author": 1,
}
HARD_NEGATIVE_SCORE = -5


def _validate_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: str) -> None:
    for column in columns:
        if column not in frame.columns:
            raise ValueError(f"В {source} отсутствует столбец {column}.")
        if frame[column].isna().any():
            raise ValueError(f"В {source} столбец {column} содержит пропуски.")


def _validate_watchtime(frame: pd.DataFrame, source: str) -> None:
    _validate_columns(frame, ("timespent",), source)
    watchtime = frame["timespent"]
    if (
        not pd.api.types.is_numeric_dtype(watchtime)
        or pd.api.types.is_complex_dtype(watchtime)
        or not np.isfinite(watchtime).all()
        or watchtime.lt(0).any()
    ):
        raise ValueError(f"В {source} столбец timespent должен содержать конечные неотрицательные числа.")


def _positive_scores(
    train: pd.DataFrame, interactions: pd.DataFrame, weights: Mapping[str, float]
) -> pd.Series:
    reactions = tuple(column for column in weights if column != "above_mean_watchtime")
    _validate_columns(interactions, ("user_id", *reactions), "interactions")
    _validate_watchtime(interactions, "interactions")
    if train is not interactions:
        _validate_columns(train, ("user_id",), "train")
        _validate_watchtime(train, "train")
    if train.empty:
        raise ValueError("В train должна быть история для расчёта среднего времени просмотра.")

    averages = train.groupby("user_id", observed=True, sort=False)["timespent"].mean()
    user_averages = interactions["user_id"].map(averages).fillna(train["timespent"].mean())
    scores = interactions["timespent"].gt(user_averages).astype(int) * weights["above_mean_watchtime"]
    for column in reactions:
        _validate_reaction(interactions, column)
        scores += weights[column] * interactions[column].astype(int)
    return scores


def _validate_reaction(interactions: pd.DataFrame, column: str) -> None:
    if not interactions[column].isin([0, 1]).all():
        raise ValueError(f"В interactions столбец {column} должен содержать только 0 и 1.")


def get_relevance(train: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    _validate_columns(interactions, ("item_id", "dislike"), "interactions")
    _validate_reaction(interactions, "dislike")
    scores = _positive_scores(train, interactions, POSITIVE_WEIGHTS).mask(
        interactions["dislike"].astype(bool), HARD_NEGATIVE_SCORE
    )
    result = interactions.copy()
    result["relevance_score"] = scores
    result["relevance_binary"] = scores.gt(0).astype(int)
    result["relevance_graded"] = scores.clip(lower=0)
    return result
