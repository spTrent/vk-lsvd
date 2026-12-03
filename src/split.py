import tomllib
from pathlib import Path

import numpy as np
import pandas as pd


def split_by_user(interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разбивает историю каждого пользователя на train и val.

    Долю val и начальное состояние генератора задаёт pyproject.toml.
    Размер val округляется до ближайшего целого, при равенстве вверх.
    Если у пользователя от двух строк, в каждой части остаётся хотя бы
    одна строка. Единственная строка пользователя попадает в train.

    Args:
        interactions: Таблица взаимодействий со столбцом user_id.

    Returns:
        Пара таблиц (train, val) в исходном порядке строк.

    Raises:
        ValueError: Если столбец user_id отсутствует, повторяется или содержит
            пропуски либо доля validation_fraction вне интервала (0, 1).
    """
    if "user_id" not in interactions.columns:
        raise ValueError("Отсутствует обязательный столбец user_id.")
    users = interactions["user_id"]
    if isinstance(users, pd.DataFrame):
        raise ValueError("Столбец user_id должен встречаться ровно один раз.")
    if users.isna().any():
        raise ValueError("Столбец user_id содержит пропуски.")

    config_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)["tool"]["vk-recsys-collaborative"]["split"]
    validation_fraction = config["validation_fraction"]
    if not 0 < validation_fraction < 1:
        raise ValueError("Параметр validation_fraction должен быть между 0 и 1.")

    generator = np.random.default_rng(config["random_seed"])
    shuffled_positions = generator.permutation(len(interactions))
    shuffled_users = users.iloc[shuffled_positions].reset_index(drop=True)
    by_user = shuffled_users.groupby(shuffled_users, sort=False, observed=True)
    user_sizes = by_user.transform("size").to_numpy()
    validation_sizes = np.floor(user_sizes * validation_fraction + 0.5).astype(int)
    validation_sizes = np.minimum(np.maximum(validation_sizes, 1), user_sizes - 1)

    validation_positions = shuffled_positions[by_user.cumcount().to_numpy() < validation_sizes]
    validation_mask = np.zeros(len(interactions), dtype=bool)
    validation_mask[validation_positions] = True
    return interactions.iloc[~validation_mask], interactions.iloc[validation_mask]
