import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.matrix import (
    build_interaction_matrix,
    build_seen_matrix,
    create_mappings,
    normalize_matrix,
)


def interaction_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": [20, 10, 10, 30, 30],
        "item_id": [300, 100, 200, 100, 300],
        "timespent": [0, 2, 6, 4, 0],
        "like": [False, True, False, False, False],
        "share": [False, False, True, False, False],
        "bookmark": [False, False, True, False, False],
        "click_on_author": [False, False, False, True, False],
        "open_comments": [False, False, False, True, False],
        "dislike": [True, False, False, False, False],
    }, index=[3, 1, 1, 0, 5])


def expected_weights() -> dict[str, list[float]]:
    return {
        "binary": [1, 1, 1, 1, 1],
        "watchtime": [0, 2, 6, 4, 0],
        "log_watchtime": [0, np.log(3), np.log(7), np.log(5), 0],
        "user_normalized_watchtime": [0, 0.5, 1.5, 2, 0],
        "item_normalized_watchtime": [0, 2 / 3, 1, 4 / 3, 0],
        "user_item_normalized_watchtime": [0, 0.4, 0.6, 1.6, 0],
        "positive": [0, 1, 2, 0, 0],
        "combined": [1, 4 + 0.5 * np.log(3), 11 + 0.5 * np.log(7), 3 + 0.5 * np.log(5), 1],
        "relevance_binary": [0, 1, 1, 1, 0],
        "relevance_graded": [0, 3, 11, 3, 0],
    }


class MatrixTests(unittest.TestCase):
    def test_mappings_are_sorted_and_reproducible(self) -> None:
        train = interaction_frame()
        expected = (
            {10: 0, 20: 1, 30: 2},
            {100: 0, 200: 1, 300: 2},
            {0: 10, 1: 20, 2: 30},
            {0: 100, 1: 200, 2: 300},
        )
        self.assertEqual(create_mappings(train), expected)
        self.assertEqual(create_mappings(train.sample(frac=1, random_state=42)), expected)

    def test_all_weightings_are_float32_csr_and_keep_the_same_dimensions(self) -> None:
        train = interaction_frame()
        source = train.copy(deep=True)
        users, items, _, _ = create_mappings(train)
        rows = train["user_id"].map(users).to_numpy()
        columns = train["item_id"].map(items).to_numpy()
        for weighting, expected in expected_weights().items():
            with self.subTest(weighting=weighting):
                matrix = build_interaction_matrix(train, users, items, weighting)
                self.assertIsInstance(matrix, csr_matrix)
                self.assertEqual(matrix.dtype, np.dtype("float32"))
                self.assertEqual(matrix.shape, (3, 3))
                self.assertEqual(matrix.nnz, np.count_nonzero(expected))
                self.assertTrue(np.all(np.isfinite(matrix.data) & (matrix.data > 0)))
                np.testing.assert_allclose(np.asarray(matrix[rows, columns]).ravel(), expected)
        pd.testing.assert_frame_equal(train, source)

    def test_combined_accepts_custom_coefficients(self) -> None:
        train = interaction_frame()
        users, items, _, _ = create_mappings(train)
        direct = build_interaction_matrix(train, users, items, "combined", like=10, log_watchtime=0)
        nested = build_interaction_matrix(
            train, users, items, "combined", coefficients={"like": 10, "log_watchtime": 0}
        )
        self.assertEqual(direct[users[10], items[100]], 11)
        self.assertEqual(direct[users[30], items[100]], 3)
        self.assertEqual((direct != nested).nnz, 0)

    def test_exclude_dislikes_in_every_weighting_and_keeps_training_means(self) -> None:
        train = interaction_frame().reset_index(drop=True)
        train.loc[0, ["timespent", "like", "share", "bookmark"]] = [5, True, True, True]
        extra = train.iloc[[4]].assign(user_id=20, item_id=200, timespent=3)
        train = pd.concat([train, extra], ignore_index=True)
        users, items, _, _ = create_mappings(train)
        disliked_row = users[20]
        disliked_column = items[300]
        for weighting in expected_weights():
            with self.subTest(weighting=weighting):
                all_interactions = build_interaction_matrix(train, users, items, weighting)
                filtered = build_interaction_matrix(train, users, items, weighting, exclude_dislikes=True)
                self.assertEqual(filtered.shape, all_interactions.shape)
                self.assertEqual(filtered[disliked_row, disliked_column], 0)
                difference = all_interactions - filtered
                if weighting in ("relevance_binary", "relevance_graded"):
                    self.assertEqual(difference.nnz, 0)
                else:
                    self.assertGreater(all_interactions[disliked_row, disliked_column], 0)
                    self.assertEqual(difference.nnz, 1)
                    self.assertAlmostEqual(
                        float(difference[disliked_row, disliked_column]),
                        float(all_interactions[disliked_row, disliked_column]),
                    )
                if weighting == "user_normalized_watchtime":
                    self.assertAlmostEqual(filtered[users[20], items[200]], 3 / 4)

    def test_repeated_pairs_are_binarized_or_summed(self) -> None:
        train = interaction_frame().iloc[[1, 1, 1]].reset_index(drop=True)
        train.loc[2, ["timespent", "dislike"]] = [6, True]
        users, items, _, _ = create_mappings(train)
        self.assertEqual(build_interaction_matrix(train, users, items)[0, 0], 1)
        self.assertEqual(build_interaction_matrix(train, users, items, "watchtime")[0, 0], 10)
        self.assertEqual(build_interaction_matrix(train, users, items, "watchtime", True)[0, 0], 4)
        self.assertEqual(build_interaction_matrix(train, users, items, "relevance_binary")[0, 0], 1)
        self.assertEqual(build_interaction_matrix(train, users, items, "relevance_graded")[0, 0], 6)
        seen = build_seen_matrix(train, users, items)
        self.assertEqual(seen.nnz, 1)
        np.testing.assert_array_equal(seen.data, [1])

    def test_seen_matrix_retains_negative_and_zero_relevance_pairs(self) -> None:
        train = interaction_frame()
        users, items, _, _ = create_mappings(train)
        seen = build_seen_matrix(train, users, items)
        relevance = build_interaction_matrix(train, users, items, "relevance_graded")
        self.assertEqual(seen.shape, relevance.shape)
        self.assertEqual(seen.nnz, len(train))
        self.assertEqual(seen.dtype, np.dtype("float32"))
        self.assertIsInstance(seen, csr_matrix)
        for user_id in (20, 30):
            self.assertEqual(seen[users[user_id], items[300]], 1)
            self.assertEqual(relevance[users[user_id], items[300]], 0)

    def test_unused_indices_and_completely_zero_matrices_are_retained(self) -> None:
        train = interaction_frame().assign(like=False, share=False, bookmark=False)
        users, items, _, _ = create_mappings(train)
        users[40] = len(users)
        items[400] = len(items)
        matrix = build_interaction_matrix(train, users, items, "positive")
        self.assertEqual(matrix.nnz, 0)
        self.assertEqual(matrix.shape, (4, 4))
        for axis in (0, 1):
            normalized = normalize_matrix(matrix, axis=axis)
            self.assertEqual(normalized.shape, (4, 4))
            self.assertEqual(normalized.nnz, 0)
        empty = build_seen_matrix(train.iloc[:0], {}, {})
        self.assertEqual(normalize_matrix(empty).shape, (0, 0))

    def test_unknown_identifiers_and_invalid_mappings_raise(self) -> None:
        train = interaction_frame()
        users, items, _, _ = create_mappings(train)
        with self.assertRaisesRegex(ValueError, "user_id.*30"):
            build_interaction_matrix(train, {10: 0, 20: 1}, items)
        with self.assertRaisesRegex(ValueError, "item_id.*300"):
            build_seen_matrix(train, users, {100: 0, 200: 1})
        with self.assertRaisesRegex(ValueError, "user_id.*последовательными"):
            build_seen_matrix(train, {10: 0, 20: 1, 30: 1}, items)

    def test_invalid_weights_are_rejected(self) -> None:
        train = interaction_frame()
        users, items, _, _ = create_mappings(train)
        for value in (np.nan, np.inf, -1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "timespent"):
                build_interaction_matrix(train.assign(timespent=value), users, items, "watchtime")
        with self.assertRaisesRegex(ValueError, "неотрицательными"):
            build_interaction_matrix(train, users, items, "combined", base=-100)

    def test_l1_and_l2_normalization_for_rows_and_columns(self) -> None:
        rows, columns = ([0, 0, 1, 1, 2], [0, 1, 0, 2, 3])
        values = [3, 4, 2, 1, 0]
        source = csr_matrix((values, (rows, columns)), shape=(4, 5), dtype=np.float32)
        original = source.copy()
        expectations = {
            ("l1", 1): [3 / 7, 4 / 7, 2 / 3, 1 / 3, 0],
            ("l2", 1): [3 / 5, 4 / 5, 2 / np.sqrt(5), 1 / np.sqrt(5), 0],
            ("l1", 0): [3 / 5, 1, 2 / 5, 1, 0],
            ("l2", 0): [3 / np.sqrt(13), 1, 2 / np.sqrt(13), 1, 0],
        }
        for (norm, axis), expected in expectations.items():
            with self.subTest(norm=norm, axis=axis):
                result = normalize_matrix(source, norm, axis)
                np.testing.assert_allclose(np.asarray(result[rows, columns]).ravel(), expected)
                self.assertEqual(result.shape, (4, 5))
                self.assertEqual(result.nnz, 4)
                self.assertIsInstance(result, csr_matrix)
                self.assertEqual(result.dtype, np.dtype("float32"))
                self.assertEqual(result.getrow(3).nnz, 0)
                self.assertEqual(result.getcol(4).nnz, 0)
        np.testing.assert_array_equal(source.data, original.data)
        np.testing.assert_array_equal(source.indices, original.indices)
        np.testing.assert_array_equal(source.indptr, original.indptr)
