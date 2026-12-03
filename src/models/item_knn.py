from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, issparse, spmatrix, vstack

from src.matrix import normalize_matrix


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} должен быть положительным целым числом.")


def _interaction_matrix(matrix: csr_matrix) -> csr_matrix:
    if not issparse(matrix) or np.iscomplexobj(matrix):
        raise ValueError("matrix должна быть разреженной матрицей действительных весов.")
    matrix = csr_matrix(matrix, copy=False)
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Веса взаимодействий должны быть конечными и неотрицательными.")
    if not matrix.has_canonical_format or np.any(matrix.data == 0):
        matrix = matrix.copy()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
    return matrix


def _binary_matrix(matrix: csr_matrix) -> csr_matrix:
    binary = matrix.copy()
    binary.sum_duplicates()
    binary.eliminate_zeros()
    binary.data = np.ones(binary.nnz, dtype=np.float32)
    return binary


def item_cooccurrence(matrix: csr_matrix) -> csr_matrix:
    binary = _binary_matrix(_interaction_matrix(matrix))
    return (binary.T @ binary).tocsr()


def cosine_similarity(matrix: csr_matrix) -> csr_matrix:
    normalized = normalize_matrix(_interaction_matrix(matrix), norm="l2", axis=0)
    return _cosine_product(normalized.T, normalized)


def _cosine_product(left: spmatrix, right: spmatrix) -> csr_matrix:
    similarity = (left @ right).tocsr()
    np.clip(similarity.data, 0, 1, out=similarity.data)
    similarity.eliminate_zeros()
    return similarity


def jaccard_similarity(matrix: csr_matrix, *, intersection: csr_matrix | None = None) -> csr_matrix:
    if intersection is None:
        intersection = item_cooccurrence(matrix)
    popularity = intersection.diagonal()
    return _jaccard_from_counts(intersection, popularity, popularity)


def _jaccard_from_counts(
    intersection: csr_matrix, row_counts: NDArray[np.number], column_counts: NDArray[np.number]
) -> csr_matrix:
    pairs = intersection.astype(np.float32, copy=False).tocoo(copy=True)
    union = row_counts[pairs.row] + column_counts[pairs.col] - pairs.data
    pairs.data = np.divide(pairs.data, union, out=np.zeros_like(pairs.data), where=union > 0)
    similarity = pairs.tocsr()
    similarity.eliminate_zeros()
    return similarity


def pearson_similarity(matrix: csr_matrix, *, block_size: int = 256) -> csr_matrix:
    _positive_integer(block_size, "block_size")
    matrix = _interaction_matrix(matrix)
    item_count = matrix.shape[1]
    if matrix.nnz == 0:
        return csr_matrix((item_count, item_count), dtype=np.float32)

    return vstack([similarity for _, similarity, _ in _pearson_blocks(matrix, block_size)], format="csr")


def _pearson_blocks(
    matrix: csr_matrix, block_size: int
) -> Iterator[tuple[int, csr_matrix, csr_matrix]]:
    item_count = matrix.shape[1]
    binary = _binary_matrix(matrix).astype(np.float64).tocsr()
    values = matrix.astype(np.float64).tocsc()
    counts = np.diff(values.indptr)
    totals = np.asarray(values.sum(axis=0)).ravel()
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    values.data -= np.repeat(means, counts)
    values = values.tocsr()
    squares = values.power(2)
    binary_rows = binary.T.tocsr()
    value_rows = values.T.tocsr()
    square_rows = squares.T.tocsr()
    tolerance = 16 * np.finfo(np.float64).eps

    for start in range(0, item_count, block_size):
        selection = slice(start, start + block_size)
        value_block = value_rows[selection]
        binary_block = binary_rows[selection]
        intersection = binary_block @ binary
        common = intersection.toarray()
        sum_left = (value_block @ binary).toarray()
        sum_right = (binary_block @ values).toarray()
        second_left = (square_rows[selection] @ binary).toarray() * common
        second_right = (binary_block @ squares).toarray() * common
        variance_left = second_left - np.square(sum_left)
        variance_right = second_right - np.square(sum_right)
        valid = (common >= 2) & (variance_left > tolerance * second_left) & (
            variance_right > tolerance * second_right
        )
        denominator = np.sqrt(np.maximum(variance_left, 0) * np.maximum(variance_right, 0))
        numerator = common * (value_block @ values).toarray() - sum_left * sum_right
        correlation = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=valid)
        np.clip(correlation, -1, 1, out=correlation)
        yield start, csr_matrix(correlation.astype(np.float32)), intersection


def apply_shrinkage(similarity: csr_matrix, intersection: csr_matrix, shrinkage: float) -> csr_matrix:
    if not np.isfinite(shrinkage) or shrinkage < 0:
        raise ValueError("shrinkage должен быть конечным неотрицательным числом.")
    if similarity.shape != intersection.shape:
        raise ValueError("Матрицы сходства и числа общих взаимодействий должны иметь одинаковый размер.")
    if shrinkage == 0:
        return similarity
    factors = intersection.astype(np.float32, copy=True)
    factors.data = (factors.data / (factors.data.astype(np.float64) + shrinkage)).astype(np.float32)
    adjusted = similarity.multiply(factors).tocsr()
    adjusted.eliminate_zeros()
    return adjusted


def _top_positions(
    scores: NDArray[np.floating], tie_order: NDArray[np.integer], limit: int
) -> NDArray[np.intp]:
    if len(scores) <= limit:
        return np.lexsort((tie_order, -scores))
    cutoff_index = len(scores) - limit
    cutoff = np.partition(scores, cutoff_index)[cutoff_index]
    higher = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)
    remaining = limit - len(higher)
    if len(tied) > remaining:
        tied = tied[np.argsort(tie_order[tied])[:remaining]]
    selected = np.concatenate((higher, tied))
    return selected[np.lexsort((tie_order[selected], -scores[selected]))]


def keep_top_neighbors(similarity: csr_matrix, n_neighbors: int = 100) -> csr_matrix:
    _positive_integer(n_neighbors, "n_neighbors")
    if not issparse(similarity) or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("similarity должна быть квадратной разреженной матрицей.")
    rows = csr_matrix(similarity.T)
    if np.iscomplexobj(rows) or not np.isfinite(rows.data).all():
        raise ValueError("Сходство должно содержать конечные действительные значения.")
    if not rows.has_canonical_format:
        rows = rows.copy()
        rows.sum_duplicates()
    return _top_neighbor_rows(rows, 0, n_neighbors, np.arange(rows.shape[1])).T.tocsr()


def _top_neighbor_rows(
    rows: csr_matrix, first_target: int, n_neighbors: int, tie_order: NDArray[np.integer]
) -> csr_matrix:
    column_indices: list[NDArray[np.integer]] = []
    values: list[NDArray[np.floating]] = []
    offsets = [0]
    for row in range(rows.shape[0]):
        start, stop = rows.indptr[row:row + 2]
        indices = rows.indices[start:stop]
        scores = rows.data[start:stop]
        eligible = (indices != first_target + row) & (scores > 0)
        indices, scores = indices[eligible], scores[eligible]
        order = _top_positions(scores, tie_order[indices], n_neighbors)
        column_indices.append(indices[order])
        values.append(scores[order])
        offsets.append(offsets[-1] + len(order))
    if not values:
        return csr_matrix(rows.shape, dtype=np.float32)
    result = csr_matrix(
        (np.concatenate(values).astype(np.float32), np.concatenate(column_indices), offsets),
        shape=rows.shape,
    )
    result.eliminate_zeros()
    return result


def fit_item_knn(
    matrix: csr_matrix, similarity: str = "cosine", n_neighbors: int = 100, shrinkage: float = 0
) -> csr_matrix:
    _positive_integer(n_neighbors, "n_neighbors")
    if not np.isfinite(shrinkage) or shrinkage < 0:
        raise ValueError("shrinkage должен быть конечным неотрицательным числом.")
    functions = {"cosine": cosine_similarity, "jaccard": jaccard_similarity, "pearson": pearson_similarity}
    if similarity not in functions:
        raise ValueError(f"Неизвестная метрика сходства: {similarity}.")
    intersection = item_cooccurrence(matrix) if shrinkage or similarity == "jaccard" else None
    if similarity == "jaccard":
        raw = jaccard_similarity(matrix, intersection=intersection)
    else:
        raw = functions[similarity](matrix)
    raw.setdiag(0)
    raw.eliminate_zeros()
    if shrinkage:
        raw = apply_shrinkage(raw, intersection, shrinkage)
    return keep_top_neighbors(raw, n_neighbors)


def score_items(
    matrix: csr_matrix, similarity_matrix: csr_matrix, normalize_scores: bool = False
) -> csr_matrix:
    scores = (matrix @ similarity_matrix).tocsr().astype(np.float32, copy=False)
    if normalize_scores:
        denominator = (_binary_matrix(matrix) @ similarity_matrix).tocsr()
        scores = _divide_scores(scores, denominator)
    scores.eliminate_zeros()
    return scores


def _divide_scores(scores: csr_matrix, denominator: csr_matrix) -> csr_matrix:
    denominator.eliminate_zeros()
    scores.sort_indices()
    denominator.sort_indices()
    if np.array_equal(scores.indptr, denominator.indptr) and np.array_equal(scores.indices, denominator.indices):
        scores.data /= denominator.data
        return scores
    denominator = denominator.astype(np.float64)
    denominator.data = 1 / denominator.data
    return scores.multiply(denominator).tocsr().astype(np.float32)


def recommend_item_knn(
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
    item_count = matrix.shape[1]
    if seen_matrix.shape != matrix.shape or similarity_matrix.shape != (item_count, item_count):
        raise ValueError("Размерности matrix, similarity_matrix и seen_matrix несовместимы.")

    def score_batch(rows: NDArray[np.intp]) -> csr_matrix:
        return score_items(matrix[rows], similarity_matrix, normalize_scores)

    return _recommend_knn(
        score_batch, seen_matrix, user_ids, user_to_idx, idx_to_item,
        k, batch_size, fallback_items, include_user_counts,
    )


def _recommend_knn(
    score_batch: Callable[[NDArray[np.intp]], csr_matrix],
    seen_matrix: csr_matrix,
    user_ids: Iterable[Hashable],
    user_to_idx: Mapping[Hashable, int],
    idx_to_item: Mapping[int, Hashable],
    k: int,
    batch_size: int,
    fallback_items: Iterable[Hashable] | None,
    include_user_counts: bool,
) -> pd.DataFrame:
    _positive_integer(k, "k")
    _positive_integer(batch_size, "batch_size")
    user_count, item_count = seen_matrix.shape
    if idx_to_item.keys() != set(range(item_count)) or len(set(idx_to_item.values())) != item_count:
        raise ValueError("idx_to_item должен однозначно сопоставлять каждый столбец с item_id.")

    item_ids = [idx_to_item[index] for index in range(item_count)]
    item_to_idx = {item_id: index for index, item_id in enumerate(item_ids)}
    original_order = np.empty(item_count, dtype=np.intp)
    original_order[sorted(range(item_count), key=item_ids.__getitem__)] = np.arange(item_count)
    fallback_ids = () if fallback_items is None else dict.fromkeys(fallback_items)
    if any(item_id not in item_to_idx for item_id in fallback_ids):
        raise ValueError("fallback_items содержит item_id вне обучающего каталога.")
    fallback = np.array([item_to_idx[item_id] for item_id in fallback_ids], dtype=np.intp)

    users = list(dict.fromkeys(user_ids))
    user_positions = np.array([user_to_idx.get(user_id, -1) for user_id in users], dtype=np.intp)
    if any(user_id in user_to_idx and user_to_idx[user_id] < 0 for user_id in users) or (
        user_positions >= user_count
    ).any():
        raise ValueError("user_to_idx содержит индекс за пределами обучающей матрицы.")
    marks = np.full(item_count, -1, dtype=np.intp)
    recommended_users: list[Hashable] = []
    recommended_items: list[Hashable] = []
    recommendations_by_user: dict[Hashable, tuple[int, int]] = {}

    for start in range(0, len(users), batch_size):
        stop = min(start + batch_size, len(users))
        batch_rows = user_positions[start:stop]
        scores = score_batch(batch_rows[batch_rows >= 0])
        if not np.isfinite(scores.data).all():
            raise ValueError("Скоры рекомендаций должны быть конечными.")
        score_row = 0
        for offset, row in enumerate(batch_rows, start=start):
            user_id = users[offset]
            direct_items = np.empty(0, dtype=np.intp)
            if row >= 0:
                seen_start, seen_stop = seen_matrix.indptr[row:row + 2]
                marks[seen_matrix.indices[seen_start:seen_stop]] = offset
                score_start, score_stop = scores.indptr[score_row:score_row + 2]
                columns = scores.indices[score_start:score_stop]
                values = scores.data[score_start:score_stop]
                eligible = (marks[columns] != offset) & (values > 0)
                columns, values = columns[eligible], values[eligible]
                order = _top_positions(values, original_order[columns], k)
                direct_items = columns[order]
                marks[direct_items] = offset
                score_row += 1

            remaining = k - len(direct_items)
            extra_items = fallback[marks[fallback] != offset][:remaining] if remaining else fallback[:0]
            selected = np.concatenate((direct_items, extra_items))
            recommended_users.extend([user_id] * len(selected))
            recommended_items.extend(item_ids[index] for index in selected)
            recommendations_by_user[user_id] = (len(direct_items), len(extra_items))

    result = pd.DataFrame({"user_id": recommended_users, "recs": recommended_items})
    fallback_count = sum(extra for _, extra in recommendations_by_user.values())
    result.attrs["fallback_users"] = sum(extra > 0 for _, extra in recommendations_by_user.values())
    result.attrs["fallback_recommendations"] = fallback_count
    result.attrs["fallback_share"] = fallback_count / len(result) if len(result) else 0.0
    if include_user_counts:
        result.attrs["recommendation_counts"] = recommendations_by_user
    return result
