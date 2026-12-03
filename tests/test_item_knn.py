import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.matrix import build_interaction_matrix, build_seen_matrix, create_mappings
from src.models import item_knn


class ItemKNNTests(unittest.TestCase):
    def test_cosine_jaccard_and_shrinkage_manual_example(self) -> None:
        matrix = csr_matrix([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 0]])
        cosine = item_knn.cosine_similarity(matrix)
        jaccard = item_knn.jaccard_similarity(matrix)
        self.assertAlmostEqual(float(cosine[0, 1]), 2 / 3)
        self.assertAlmostEqual(float(jaccard[0, 1]), 0.5)
        self.assertEqual(cosine.getcol(3).nnz, 0)
        self.assertEqual(jaccard.getcol(3).nnz, 0)
        intersection = item_knn.item_cooccurrence(matrix)
        self.assertEqual(intersection[0, 1], 2)
        integer_counts = item_knn.jaccard_similarity(matrix, intersection=intersection.astype(int))
        self.assertEqual((jaccard != integer_counts).nnz, 0)
        self.assertEqual((cosine != item_knn.apply_shrinkage(cosine, intersection, 0)).nnz, 0)
        self.assertAlmostEqual(float(item_knn.fit_item_knn(matrix, shrinkage=2)[0, 1]), 1 / 3)

    def test_jaccard_uses_support_and_cosine_uses_weights(self) -> None:
        matrix = csr_matrix([[10, 1], [1, 15], [2, 0]], dtype=np.float32)
        binary = csr_matrix([[1, 1], [1, 1], [1, 0]], dtype=np.float32)
        self.assertEqual(
            (item_knn.jaccard_similarity(matrix) != item_knn.jaccard_similarity(binary)).nnz, 0
        )
        self.assertNotAlmostEqual(
            item_knn.cosine_similarity(matrix)[0, 1], item_knn.cosine_similarity(binary)[0, 1],
        )

    def test_pearson_uses_only_common_audience_and_preserves_negative_correlations(self) -> None:
        matrix = csr_matrix([
            [1, 2, 4], [2, 4, 3], [3, 6, 2], [4, 8, 1], [5, 0, 0], [0, 20, 10],
        ], dtype=np.float32)
        correlation = item_knn.pearson_similarity(matrix, block_size=2)
        self.assertAlmostEqual(float(correlation[0, 1]), 1)
        self.assertAlmostEqual(float(correlation[0, 2]), -1)
        self.assertAlmostEqual(float(correlation[2, 0]), -1)
        fitted = item_knn.fit_item_knn(matrix, "pearson")
        self.assertEqual(fitted[0, 2], 0)
        self.assertEqual(fitted[0, 1], 1)
        np.testing.assert_array_equal(fitted.diagonal(), np.zeros(3))

    def test_pearson_returns_zero_for_constant_values_and_single_cooccurrence(self) -> None:
        matrix = csr_matrix([[1, 8, 0], [1, 4, 0], [1, 10, 2], [0, 0, 3]])
        correlation = item_knn.pearson_similarity(matrix)
        self.assertEqual(correlation[0, 1], 0)
        self.assertEqual(correlation[1, 2], 0)
        self.assertTrue(np.isfinite(correlation.data).all())

    def test_neighborhood_is_truncated_by_column_with_deterministic_ties(self) -> None:
        raw = csr_matrix([
            [1, 0.6, 0.9, -0.5],
            [0.6, 1, 0.9, 0],
            [0.9, 0.9, 1, 0.7],
            [-0.5, 0, 0.7, 1],
        ], dtype=np.float32)
        neighbors = item_knn.keep_top_neighbors(raw, n_neighbors=1)
        self.assertIsInstance(neighbors, csr_matrix)
        self.assertEqual(neighbors.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(neighbors.getnnz(axis=0), [1, 1, 1, 1])
        np.testing.assert_array_equal(neighbors.diagonal(), np.zeros(4))
        self.assertAlmostEqual(float(neighbors[0, 2]), 0.9)
        self.assertAlmostEqual(float(neighbors[2, 1]), 0.9)
        self.assertEqual(neighbors[1, 2], 0)
        self.assertTrue((neighbors.data > 0).all())

    def test_predictions_have_correct_orientation_and_denominator(self) -> None:
        matrix = csr_matrix([[2, 4, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32)
        similarity = csr_matrix(
            ([0.5, 0.25, 1.0, 0.75], ([0, 1, 3, 2], [2, 2, 2, 0])), shape=(5, 5),
        )
        scores = item_knn.score_items(matrix, similarity)
        normalized = item_knn.score_items(matrix, similarity, normalize_scores=True)
        self.assertAlmostEqual(float(scores[0, 2]), 2)
        self.assertAlmostEqual(float(normalized[0, 2]), 8 / 3, places=6)
        self.assertEqual(normalized[0, 0], 0)
        self.assertEqual(normalized.getrow(1).nnz, 0)
        self.assertEqual(normalized.getcol(4).nnz, 0)
        self.assertTrue(np.isfinite(normalized.data).all())

    def test_normalizing_scores_changes_ranking_and_ignores_zero_weight_seen_items(self) -> None:
        matrix = csr_matrix([[2, 4, 0, 0, 0]], dtype=np.float32)
        seen = csr_matrix([[1, 1, 0, 1, 0]], dtype=np.float32)
        similarity = csr_matrix(
            ([0.5, 0.25, 1, 0.45], ([0, 1, 3, 1], [2, 2, 2, 4])), shape=(5, 5),
        )
        common = (matrix, similarity, seen, ["user"], {"user": 0}, dict(enumerate([10, 20, 30, 40, 50])))
        self.assertEqual(item_knn.recommend_item_knn(*common, k=2)["recs"].tolist(), [30, 50])
        self.assertEqual(
            item_knn.recommend_item_knn(*common, k=2, normalize_scores=True)["recs"].tolist(), [50, 30]
        )

    def test_seen_history_filters_dislikes_and_zero_relevance_including_fallback(self) -> None:
        train = pd.DataFrame({
            "user_id": [10, 10, 10, 20, 20, 30],
            "item_id": [100, 200, 300, 400, 500, 300],
            "timespent": [20, 10, 15, 5, 5, 5],
            "like": [True, False, False, True, True, False],
            "share": False, "bookmark": False, "open_comments": False, "click_on_author": False,
            "dislike": [False, True, False, False, False, False],
        })
        users, items, _, idx_to_item = create_mappings(train)
        matrix = build_interaction_matrix(train, users, items, "relevance_binary")
        seen = build_seen_matrix(train, users, items)
        similarity = csr_matrix(
            ([0.9, 0.8, 0.7], ([0, 0, 0], [1, 2, 4])), shape=(5, 5),
        )
        recs = item_knn.recommend_item_knn(
            matrix, similarity, seen, [10, 30, 99, 10], users, idx_to_item, k=3,
            fallback_items=[200, 300, 500, 500, 400, 100], batch_size=2, include_user_counts=True,
        )
        self.assertEqual(
            recs.groupby("user_id")["recs"].agg(list).to_dict(),
            {10: [500, 400], 30: [200, 500, 400], 99: [200, 300, 500]},
        )
        self.assertFalse(recs.duplicated().any())
        self.assertEqual(recs.attrs["recommendation_counts"][10], (1, 1))
        self.assertEqual(recs.attrs["fallback_users"], 3)
        self.assertAlmostEqual(recs.attrs["fallback_share"], 7 / 8)

    def test_top_k_resolves_ties_by_original_ids_and_respects_k(self) -> None:
        matrix = csr_matrix([[1, 0, 0, 0]], dtype=np.float32)
        similarity = csr_matrix(([0.5] * 3, ([0, 0, 0], [1, 2, 3])), shape=(4, 4))
        args = (matrix, similarity, matrix, [11], {11: 0}, {0: 90, 1: 50, 2: 20, 3: 30})
        self.assertEqual(item_knn.recommend_item_knn(*args, k=1)["recs"].tolist(), [20])
        self.assertEqual(item_knn.recommend_item_knn(*args, k=10)["recs"].tolist(), [20, 30, 50])

    def test_sparse_operations_preserve_the_input_matrices(self) -> None:
        matrix = csr_matrix([[1, 2, 0], [3, 4, 1]], dtype=np.float32)
        seen = csr_matrix([[1, 1, 0], [1, 1, 1]], dtype=np.float32)
        original_matrix = matrix.copy()
        original_seen = seen.copy()
        for method in ("cosine", "jaccard", "pearson"):
            similarity = item_knn.fit_item_knn(matrix, method, n_neighbors=2, shrinkage=10)
            original_similarity = similarity.copy()
            item_knn.recommend_item_knn(
                matrix, similarity, seen, [1, 2], {1: 0, 2: 1}, {0: 10, 1: 20, 2: 30},
                normalize_scores=True, fallback_items=[10, 20, 30],
            )
            self.assertEqual((original_similarity != similarity).nnz, 0)
        self.assertEqual((original_matrix != matrix).nnz, 0)
        self.assertEqual((original_seen != seen).nnz, 0)

    def test_invalid_matrix_weights_and_parameters_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "конечными"):
            item_knn.cosine_similarity(csr_matrix([[np.inf]]))
        with self.assertRaisesRegex(ValueError, "shrinkage"):
            item_knn.fit_item_knn(csr_matrix([[1]]), shrinkage=-1)
        with self.assertRaisesRegex(ValueError, "n_neighbors"):
            item_knn.keep_top_neighbors(csr_matrix([[1]]), n_neighbors=0)
