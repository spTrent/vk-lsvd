from collections.abc import Hashable, Iterable, Iterator, Mapping
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, vstack

from src.matrix import normalize_matrix
from src.models.item_knn import (
    _binary_matrix,
    _cosine_product,
    _divide_scores,
    _interaction_matrix,
    _jaccard_from_counts,
    _pearson_blocks,
    _positive_integer,
    _recommend_knn,
    _top_neighbor_rows,
    apply_shrinkage,
)


def user_similarity_blocks(
    matrix: csr_matrix,
    similarity: str = "cosine",
    batch_size: int = 256,
    *,
    with_intersections: bool = False,
) -> Iterator[tuple[int, csr_matrix, csr_matrix | None]]:
    _positive_integer(batch_size, "batch_size")
    matrix = _interaction_matrix(matrix)
    if similarity == "pearson":
        yield from _pearson_blocks(matrix.T.tocsr(), batch_size)
        return
    if similarity not in ("cosine", "jaccard"):
        raise ValueError(f"Неизвестная метрика сходства: {similarity}.")

    if similarity == "cosine":
        normalized = normalize_matrix(matrix, norm="l2", axis=1)
        normalized_transposed = normalized.T.tocsr()
    if similarity == "jaccard" or with_intersections:
        binary = _binary_matrix(matrix)
        binary_transposed = binary.T.tocsr()
        counts = np.diff(binary.indptr)

    for start in range(0, matrix.shape[0], batch_size):
        selection = slice(start, start + batch_size)
        intersection = None
        if similarity == "jaccard" or with_intersections:
            intersection = binary[selection] @ binary_transposed
        if similarity == "cosine":
            scores = _cosine_product(normalized[selection], normalized_transposed)
        else:
            scores = _jaccard_from_counts(intersection, counts[selection], counts)
        yield start, scores, intersection


def _user_order(user_count: int, idx_to_user: Mapping[int, Hashable] | None) -> NDArray[np.intp]:
    if idx_to_user is None:
        return np.arange(user_count, dtype=np.intp)
    if idx_to_user.keys() != set(range(user_count)) or len(set(idx_to_user.values())) != user_count:
        raise ValueError("idx_to_user должен однозначно сопоставлять каждую строку с user_id.")
    order = np.empty(user_count, dtype=np.intp)
    order[sorted(range(user_count), key=idx_to_user.__getitem__)] = np.arange(user_count)
    return order


def fit_user_knn_grid(
    matrix: csr_matrix,
    similarity: str,
    parameters: Iterable[tuple[int, float]],
    batch_size: int = 256,
    *,
    idx_to_user: Mapping[int, Hashable] | None = None,
) -> tuple[dict[tuple[int, float], csr_matrix], dict[tuple[int, float], float]]:
    configurations = list(dict.fromkeys(parameters))
    if not configurations:
        raise ValueError("Нужна хотя бы одна пара n_neighbors и shrinkage.")
    groups: dict[float, list[int]] = {}
    for neighbors, shrinkage in configurations:
        _positive_integer(neighbors, "n_neighbors")
        if not np.isfinite(shrinkage) or shrinkage < 0:
            raise ValueError("shrinkage должен быть конечным неотрицательным числом.")
        groups.setdefault(shrinkage, []).append(neighbors)

    started = perf_counter()
    order = _user_order(matrix.shape[0], idx_to_user)
    blocks = user_similarity_blocks(matrix, similarity, batch_size, with_intersections=any(groups))
    shared_time = perf_counter() - started
    elapsed = dict.fromkeys(configurations, 0.0)
    selected: dict[tuple[int, float], list[csr_matrix]] = {key: [] for key in configurations}
    started = perf_counter()
    for start, raw, intersection in blocks:
        shared_time += perf_counter() - started
        for shrinkage, neighbors_list in groups.items():
            started = perf_counter()
            adjusted = apply_shrinkage(raw, intersection, shrinkage) if shrinkage else raw
            adjustment_time = perf_counter() - started
            for neighbors in neighbors_list:
                started = perf_counter()
                key = (neighbors, shrinkage)
                selected[key].append(_top_neighbor_rows(adjusted, start, neighbors, order))
                elapsed[key] += adjustment_time + perf_counter() - started
        started = perf_counter()
    shared_time += perf_counter() - started

    fitted: dict[tuple[int, float], csr_matrix] = {}
    for key, row_blocks in selected.items():
        started = perf_counter()
        fitted[key] = vstack(row_blocks, format="csr") if row_blocks else csr_matrix((0, 0), dtype=np.float32)
        fitted[key].sort_indices()
        row_blocks.clear()
        elapsed[key] += shared_time + perf_counter() - started
    return fitted, elapsed


def fit_user_knn(
    matrix: csr_matrix,
    similarity: str = "cosine",
    n_neighbors: int = 100,
    shrinkage: float = 0,
    batch_size: int = 256,
    *,
    idx_to_user: Mapping[int, Hashable] | None = None,
) -> csr_matrix:
    key = (n_neighbors, shrinkage)
    models, _ = fit_user_knn_grid(matrix, similarity, [key], batch_size, idx_to_user=idx_to_user)
    return models[key]


def _score_user_block(
    matrix: csr_matrix,
    similarity_matrix: csr_matrix,
    binary: csr_matrix | None,
) -> csr_matrix:
    scores = (similarity_matrix @ matrix).tocsr().astype(np.float32, copy=False)
    if binary is not None:
        scores = _divide_scores(scores, (similarity_matrix @ binary).tocsr())
    scores.eliminate_zeros()
    return scores


def score_users(
    matrix: csr_matrix, similarity_matrix: csr_matrix, normalize_scores: bool = False
) -> csr_matrix:
    binary = _binary_matrix(matrix) if normalize_scores else None
    return _score_user_block(matrix, similarity_matrix, binary)


def recommend_user_knn(
    matrix: csr_matrix,
    similarity_matrix: csr_matrix,
    seen_matrix: csr_matrix,
    user_ids: Iterable[Hashable],
    user_to_idx: Mapping[Hashable, int],
    idx_to_item: Mapping[int, Hashable],
    k: int = 10,
    normalize_scores: bool = False,
    batch_size: int = 256,
    fallback_items: Iterable[Hashable] | None = None,
    *,
    include_user_counts: bool = False,
) -> pd.DataFrame:
    matrix = _interaction_matrix(matrix)
    similarity_matrix = _interaction_matrix(similarity_matrix)
    seen_matrix = _interaction_matrix(seen_matrix)
    user_count = matrix.shape[0]
    if seen_matrix.shape != matrix.shape or similarity_matrix.shape != (user_count, user_count):
        raise ValueError("Размерности matrix, similarity_matrix и seen_matrix несовместимы.")

    binary = _binary_matrix(matrix) if normalize_scores else None
    has_history = np.diff(matrix.indptr) > 0

    def score_batch(rows: NDArray[np.intp]) -> csr_matrix:
        similarities = similarity_matrix[rows]
        if not has_history[rows].all():
            similarities = similarities.multiply(has_history[rows, None]).tocsr()
        return _score_user_block(matrix, similarities, binary)

    return _recommend_knn(
        score_batch, seen_matrix, user_ids, user_to_idx, idx_to_item,
        k, batch_size, fallback_items, include_user_counts,
    )
