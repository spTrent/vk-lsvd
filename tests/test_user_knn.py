import math
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from src.matrix import build_interaction_matrix, build_seen_matrix, create_mappings
from src.models import item_knn, user_knn


def example_matrix() -> csr_matrix:
    return csr_matrix([[1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 0, 1]], dtype=np.float32)


class UserKNNTests(unittest.TestCase):
    def test_manual_example_and_orientation(self) -> None:
        matrix = example_matrix()
        cosine = user_knn.fit_user_knn(matrix, "cosine", 2, batch_size=1)
        jaccard = user_knn.fit_user_knn(matrix, "jaccard", 2, batch_size=2)
        self.assertAlmostEqual(float(cosine[0, 1]), 2 / math.sqrt(6), places=6)
        self.assertAlmostEqual(float(cosine[0, 2]), 0.5)
        self.assertAlmostEqual(float(jaccard[0, 1]), 2 / 3)
        self.assertAlmostEqual(float(jaccard[0, 2]), 1 / 3)
        scores = user_knn.score_users(matrix, cosine)
        self.assertAlmostEqual(float(scores[0, 2]), 2 / math.sqrt(6), places=6)
        self.assertAlmostEqual(float(scores[0, 3]), 0.5)
        result = user_knn.recommend_user_knn(
            matrix, cosine, matrix, [11], {11: 0}, dict(enumerate([100, 200, 300, 400])), k=2,
        )
        self.assertEqual(result["recs"].tolist(), [300, 400])

    def test_similarity_blocks_match_item_formulas_on_transposed_matrix(self) -> None:
        matrix = csr_matrix([
            [1, 2, 3, 0, 9], [3, 6, 9, 0, 0], [3, 2, 1, 1, 0], [0, 0, 5, 0, 0], [0, 0, 0, 0, 0],
        ], dtype=np.float32)
        functions = {
            "cosine": item_knn.cosine_similarity,
            "jaccard": item_knn.jaccard_similarity,
            "pearson": item_knn.pearson_similarity,
        }
        intersection = item_knn.item_cooccurrence(matrix.T.tocsr())
        for similarity, function in functions.items():
            with self.subTest(similarity=similarity):
                blocks = list(user_knn.user_similarity_blocks(matrix, similarity, 2, with_intersections=True))
                raw = vstack([values for _, values, _ in blocks], format="csr")
                counts = vstack([counts for _, _, counts in blocks], format="csr")
                np.testing.assert_allclose(raw.toarray(), function(matrix.T.tocsr()).toarray(), atol=1e-6)
                self.assertEqual((counts != intersection).nnz, 0)
                self.assertTrue(np.isfinite(raw.data).all())

        positive, negative = raw[0, 1], raw[0, 2]
        self.assertAlmostEqual(float(positive), 1)
        self.assertAlmostEqual(float(negative), -1)
        self.assertEqual(raw[0, 3], 0)
        fitted = user_knn.fit_user_knn(matrix, "pearson", 3, 0, 2)
        self.assertEqual(fitted[0, 2], 0)
        self.assertEqual(fitted[0, 1], 1)

    def test_shrinkage_and_neighbors_are_applied_to_rows(self) -> None:
        matrix = example_matrix()
        full = user_knn.fit_user_knn(matrix, "cosine", 2, shrinkage=2, batch_size=2)
        self.assertAlmostEqual(float(full[0, 1]), 1 / math.sqrt(6), places=6)
        self.assertAlmostEqual(float(full[0, 2]), 1 / 6, places=6)
        top = user_knn.fit_user_knn(matrix, "cosine", 1, shrinkage=2, batch_size=2)
        self.assertIsInstance(top, csr_matrix)
        self.assertEqual(top.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(top.diagonal(), np.zeros(3))
        np.testing.assert_array_equal(top.getnnz(axis=1), [1, 1, 1])
        self.assertEqual(top[0, 2], 0)
        self.assertGreater(top[2, 0], 0)

    def test_ties_use_original_user_ids(self) -> None:
        matrix = csr_matrix(np.ones((3, 2), dtype=np.float32))
        neighbors = user_knn.fit_user_knn(
            matrix, n_neighbors=1, batch_size=1, idx_to_user={0: 90, 1: 50, 2: 10},
        )
        self.assertEqual(neighbors[0, 1], 0)
        self.assertAlmostEqual(float(neighbors[0, 2]), 1, places=6)

    def test_simultaneous_configurations_match_separate_fits(self) -> None:
        matrix = example_matrix()
        keys = [(1, 0), (2, 0), (1, 10), (2, 10)]
        fitted, timings = user_knn.fit_user_knn_grid(matrix, "jaccard", keys, batch_size=1)
        for neighbors, shrinkage in keys:
            expected = user_knn.fit_user_knn(matrix, "jaccard", neighbors, shrinkage, batch_size=3)
            self.assertEqual((fitted[neighbors, shrinkage] != expected).nnz, 0)
            self.assertGreaterEqual(timings[neighbors, shrinkage], 0)

    def test_normalized_scores_use_only_neighbors_with_positive_item_weight(self) -> None:
        matrix = csr_matrix([[1, 0, 0], [0, 2, 0], [0, 4, 8]], dtype=np.float32)
        similarity = csr_matrix(([0.5, 0.25], ([0, 0], [1, 2])), shape=(3, 3))
        scores = user_knn.score_users(matrix, similarity)
        normalized = user_knn.score_users(matrix, similarity, normalize_scores=True)
        self.assertAlmostEqual(float(scores[0, 1]), 2)
        self.assertAlmostEqual(float(normalized[0, 1]), 8 / 3, places=6)
        self.assertAlmostEqual(float(normalized[0, 2]), 8)
        self.assertEqual(normalized[0, 0], 0)
        self.assertEqual(normalized.getrow(2).nnz, 0)
        binary = example_matrix()
        normalized_binary = user_knn.score_users(
            binary, user_knn.fit_user_knn(binary), normalize_scores=True,
        )
        np.testing.assert_array_equal(normalized_binary.data, np.ones(normalized_binary.nnz))

    def test_fallback_keeps_viewed_dislikes_and_zero_relevance_filtered(self) -> None:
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
        similarity = csr_matrix(([1, 1], ([0, 2], [1, 1])), shape=(3, 3))
        recs = user_knn.recommend_user_knn(
            matrix, similarity, seen, [10, 20, 30, 99, 10], users, idx_to_item, k=3,
            fallback_items=[200, 300, 500, 500, 400, 100], batch_size=2, include_user_counts=True,
        )
        self.assertEqual(recs.groupby("user_id")["recs"].agg(list).to_dict(), {
            10: [400, 500], 20: [200, 300, 100], 30: [200, 500, 400], 99: [200, 300, 500],
        })
        self.assertFalse(recs.duplicated().any())
        self.assertEqual(recs.attrs["recommendation_counts"], {10: (2, 0), 20: (0, 3), 30: (0, 3), 99: (0, 3)})
        self.assertEqual(recs.attrs["fallback_users"], 3)

    def test_prediction_ties_use_original_item_ids(self) -> None:
        matrix = csr_matrix([[1, 0, 0], [0, 1, 1]], dtype=np.float32)
        similarity = csr_matrix(([0.5], ([0], [1])), shape=(2, 2))
        recs = user_knn.recommend_user_knn(
            matrix, similarity, matrix, [10], {10: 0}, {0: 90, 1: 40, 2: 30}, k=1,
        )
        self.assertEqual(recs["recs"].tolist(), [30])

    def test_input_matrices_are_preserved(self) -> None:
        matrix = example_matrix()
        seen = (matrix > 0).astype(np.float32)
        original_matrix, original_seen = matrix.copy(), seen.copy()
        similarity = user_knn.fit_user_knn(matrix, "jaccard", 2, 10)
        original_similarity = similarity.copy()
        user_knn.recommend_user_knn(
            matrix, similarity, seen, [1, 2, 3], {1: 0, 2: 1, 3: 2},
            {0: 10, 1: 20, 2: 30, 3: 40}, normalize_scores=True, fallback_items=[10, 20, 30, 40],
        )
        self.assertEqual((original_matrix != matrix).nnz, 0)
        self.assertEqual((original_seen != seen).nnz, 0)
        self.assertEqual((original_similarity != similarity).nnz, 0)
