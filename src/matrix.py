from collections.abc import Hashable, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, issparse, sparray, spmatrix
from sklearn.preprocessing import normalize

from src.models.baselines import get_interaction_weights


IndexMapping = Mapping[Hashable, int]
ForwardMapping = dict[Hashable, int]
ReverseMapping = dict[int, Hashable]
WeightParameter = float | Mapping[str, float]
NORMALIZED_WEIGHTINGS = {
    "user_normalized_watchtime": ("user_id",),
    "item_normalized_watchtime": ("item_id",),
    "user_item_normalized_watchtime": ("user_id", "item_id"),
}
BINARY_WEIGHTINGS = {"binary", "relevance_binary"}
WEIGHTINGS = BINARY_WEIGHTINGS | {
    "watchtime", "log_watchtime", "positive", "combined", "relevance_graded",
} | NORMALIZED_WEIGHTINGS.keys()


def _column(train: pd.DataFrame, name: str) -> pd.Series:
    if name not in train.columns:
        raise ValueError(f"В train отсутствует столбец {name}.")
    values = train[name]
    if isinstance(values, pd.DataFrame):
        raise ValueError(f"Столбец {name} должен встречаться ровно один раз.")
    if values.isna().any():
        raise ValueError(f"Столбец {name} содержит пропуски.")
    return values


def create_mappings(
    train: pd.DataFrame,
) -> tuple[ForwardMapping, ForwardMapping, ReverseMapping, ReverseMapping]:
    users = sorted(_column(train, "user_id").unique().tolist())
    items = sorted(_column(train, "item_id").unique().tolist())
    idx_to_user = dict(enumerate(users))
    idx_to_item = dict(enumerate(items))
    user_to_idx = {user_id: idx for idx, user_id in idx_to_user.items()}
    item_to_idx = {item_id: idx for idx, item_id in idx_to_item.items()}
    return user_to_idx, item_to_idx, idx_to_user, idx_to_item


def _encode_ids(train: pd.DataFrame, column: str, mapping: IndexMapping) -> NDArray[np.intp]:
    indices = mapping.values()
    if any(
        isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer))
        for idx in indices
    ) or set(indices) != set(range(len(mapping))):
        raise ValueError(f"Индексы для {column} должны быть целыми и последовательными, начиная с 0.")
    ids = _column(train, column)
    encoded = ids.map(dict(mapping))
    unknown = encoded.isna()
    if unknown.any():
        examples = ids.loc[unknown].unique()[:5].tolist()
        raise ValueError(f"В отображении отсутствуют {column}: {examples}.")
    return encoded.to_numpy(dtype=np.intp)


def _safe_divide(
    numerator: NDArray[np.float64] | float, denominator: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.divide(numerator, denominator, out=np.zeros_like(denominator), where=denominator > 0)


def _normalized_watchtime(train: pd.DataFrame, weighting: str) -> NDArray[np.float64]:
    watchtime = get_interaction_weights(train, "watchtime").astype(np.float64)
    mean_times = [
        watchtime.groupby(_column(train, column), sort=False, observed=True).transform("mean").to_numpy()
        for column in NORMALIZED_WEIGHTINGS[weighting]
    ]
    weights = _safe_divide(watchtime.to_numpy(), mean_times[0])
    if len(mean_times) == 2:
        weights *= _safe_divide(float(watchtime.mean()), mean_times[1])
    return weights


def _combined_coefficients(weight_params: Mapping[str, WeightParameter]) -> Mapping[str, float]:
    if "coefficients" not in weight_params:
        coefficients = weight_params
    else:
        coefficients = weight_params["coefficients"]
        if len(weight_params) != 1 or not isinstance(coefficients, Mapping):
            raise ValueError("Передайте коэффициенты combined одним словарём или отдельными аргументами.")
    numeric_coefficients: dict[str, float] = {}
    for name, value in coefficients.items():
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"Коэффициент {name} должен быть числом.")
        numeric_coefficients[name] = float(value)
    return numeric_coefficients


def _validate_weights(weights: NDArray[np.floating]) -> None:
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Веса взаимодействий должны быть конечными и неотрицательными.")


def _build_csr(
    train: pd.DataFrame,
    user_to_idx: IndexMapping,
    item_to_idx: IndexMapping,
    weights: NDArray[np.floating],
    binary: bool,
) -> csr_matrix:
    rows = _encode_ids(train, "user_id", user_to_idx)
    columns = _encode_ids(train, "item_id", item_to_idx)
    shape = (len(user_to_idx), len(item_to_idx))
    if (weights > np.finfo(np.float32).max).any():
        raise ValueError("Вес взаимодействия превышает диапазон float32.")
    matrix = csr_matrix((weights.astype(np.float32, copy=False), (rows, columns)), shape=shape)
    matrix.eliminate_zeros()
    if binary:
        matrix.data.fill(1)
    elif not np.isfinite(matrix.data).all():
        raise ValueError("Сумма весов одной пары user-item превышает диапазон float32.")
    return matrix


def build_interaction_matrix(
    train: pd.DataFrame,
    user_to_idx: IndexMapping,
    item_to_idx: IndexMapping,
    weighting: str = "binary",
    exclude_dislikes: bool = False,
    **weight_params: WeightParameter,
) -> csr_matrix:
    if weighting not in WEIGHTINGS:
        raise ValueError(f"Неизвестный способ взвешивания: {weighting}.")
    if weight_params and weighting != "combined":
        raise ValueError("Дополнительные коэффициенты поддерживаются только для combined.")

    if weighting in NORMALIZED_WEIGHTINGS:
        weights = _normalized_watchtime(train, weighting)
    else:
        coefficients = _combined_coefficients(weight_params) if weight_params else None
        weights = get_interaction_weights(train, weighting, coefficients).to_numpy(dtype=np.float64)
    _validate_weights(weights)

    if exclude_dislikes:
        dislikes = _column(train, "dislike")
        if not dislikes.isin([0, 1]).all():
            raise ValueError("Столбец dislike должен содержать только 0 и 1.")
        weights = np.where(dislikes.to_numpy(dtype=bool), 0.0, weights)
    return _build_csr(train, user_to_idx, item_to_idx, weights, weighting in BINARY_WEIGHTINGS)


def build_seen_matrix(
    train: pd.DataFrame, user_to_idx: IndexMapping, item_to_idx: IndexMapping
) -> csr_matrix:
    return _build_csr(train, user_to_idx, item_to_idx, np.ones(len(train), dtype=np.float32), True)


def normalize_matrix(matrix: spmatrix | sparray, norm: str = "l2", axis: int = 1) -> csr_matrix:
    if norm not in ("l1", "l2"):
        raise ValueError("norm должен быть l1 или l2.")
    if axis not in (0, 1):
        raise ValueError("axis должен быть 0 для столбцов или 1 для строк.")
    if not issparse(matrix) or np.issubdtype(matrix.dtype, np.complexfloating):
        raise ValueError("Для нормализации нужна разреженная матрица с действительными весами.")
    result = csr_matrix(matrix, dtype=np.float64, copy=True)
    _validate_weights(result.data)
    result.sum_duplicates()
    if result.nnz:
        result = normalize(result, norm=norm, axis=axis, copy=False).tocsr()
    result = result.astype(np.float32)
    result.eliminate_zeros()
    return result
