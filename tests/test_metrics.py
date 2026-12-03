import math
import unittest

import pandas as pd

from src import metrics


def recommendations(rows: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "recs"])


def interactions(rows: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "item_id"]).assign(
        relevance_binary=1, relevance_graded=1
    )


class RankingTests(unittest.TestCase):
    def test_manual_example(self) -> None:
        recs = recommendations([(1, 20), (1, 30), (1, 10)])
        truth = interactions([(1, 10), (1, 20), (1, 30), (1, 40)]).assign(
            relevance_binary=[1, 1, 0, 0], relevance_graded=[5, 1, 0, 0],
        )
        cases = (
            (metrics.precision_at_k, 2 / 3),
            (metrics.recall_at_k, 1),
            (metrics.hit_rate_at_k, 1),
            (metrics.average_precision_at_k, 5 / 6),
            (metrics.mean_average_precision_at_k, 5 / 6),
            (metrics.dcg_at_k, 3.5),
            (metrics.ndcg_at_k, 3.5 / (5 + 1 / math.log2(3))),
            (metrics.reciprocal_rank_at_k, 1),
            (metrics.mean_reciprocal_rank_at_k, 1),
        )
        for calculate, expected in cases:
            with self.subTest(metric=calculate.__name__):
                self.assertAlmostEqual(calculate(recs, truth, k=3), expected)

    def test_ideal_ranking(self) -> None:
        recs = recommendations([(1, 20), (1, 10), (1, 30)])
        truth = interactions([(1, 10), (1, 20), (1, 30)]).assign(relevance_graded=[3, 5, 1])
        result = metrics.evaluate(recs, truth, k=3)
        for value in result.values():
            self.assertAlmostEqual(value, 1)
        reversed_recs = recs.iloc[::-1]
        self.assertGreater(result["NDCG@3"], metrics.ndcg_at_k(reversed_recs, truth, k=3))
        self.assertAlmostEqual(metrics.mean_average_precision_at_k(reversed_recs, truth, k=3), 1)

    def test_no_hits(self) -> None:
        recs = recommendations([(1, 98), (1, 99), (1, 10)])
        truth = interactions([(1, 10)])
        result = metrics.evaluate(recs, truth, k=2)
        self.assertTrue(all(value == 0 for value in result.values()))

    def test_cutoff_and_normalization_with_more_relevant_items_than_k(self) -> None:
        recs = recommendations([(1, 99), (1, 20), (1, 10)])
        truth = interactions([(1, 10), (1, 20), (1, 30), (1, 40)])
        result = metrics.evaluate(recs, truth, k=2)
        self.assertAlmostEqual(result["Recall@2"], 1 / 4)
        self.assertAlmostEqual(result["MAP@2"], 1 / 4)
        self.assertAlmostEqual(result["MRR@2"], 1 / 2)
        self.assertAlmostEqual(result["NDCG@2"], 1 / (1 + math.log2(3)))
        self.assertAlmostEqual(
            metrics.evaluate(recs, truth, k=2, ap_normalization="all_relevant")["MAP@2"],
            1 / 8,
        )

    def test_short_recommendations_and_fewer_relevant_items_than_k(self) -> None:
        recs = recommendations([(1, 20)])
        truth = interactions([(1, 20)])
        result = metrics.evaluate(recs, truth, k=200)
        self.assertAlmostEqual(result["Precision@200"], 1 / 200)
        for name in ("MAP", "NDCG", "Recall", "MRR", "HitRate"):
            self.assertAlmostEqual(result[f"{name}@200"], 1)

    def test_macro_average_includes_user_without_recommendations(self) -> None:
        recs = recommendations([(2, 99), (1, 10), (4, 10), (2, 20), (1, 99)])
        truth = interactions([(1, 10), (2, 20), (2, 30), (2, 40), (3, 10)])
        result = metrics.evaluate(recs, truth, k=2)
        self.assertAlmostEqual(result["Recall@2"], (1 + 1 / 3) / 3)
        self.assertAlmostEqual(result["Precision@2"], 1 / 3)
        self.assertAlmostEqual(result["HitRate@2"], 2 / 3)
        self.assertAlmostEqual(result["MAP@2"], (1 + 1 / 4) / 3)
        self.assertAlmostEqual(result["MRR@2"], 1 / 2)

    def test_duplicate_ground_truth_and_relevant_items_outside_train(self) -> None:
        recs = recommendations([(1, 10), (1, 99)])
        truth = interactions([(1, 10), (1, 10), (1, 20)]).assign(relevance_graded=[1, 2, 5])
        train = interactions([(2, 10), (2, 99)])
        result = metrics.evaluate(recs, truth, train, k=2)
        self.assertAlmostEqual(result["Recall@2"], 1 / 2)
        self.assertAlmostEqual(result["MAP@2"], 1 / 2)
        self.assertAlmostEqual(result["NDCG@2"], 2 / (5 + 2 / math.log2(3)))

    def test_explicit_all_interactions_uses_unit_gain_and_accepts_raw_pairs(self) -> None:
        recs = recommendations([(1, 30), (1, 20)])
        truth = interactions([(1, 30), (1, 20)]).assign(
            relevance_binary=[0, 1], relevance_graded=[0, 5]
        )
        raw_pairs = truth[["user_id", "item_id"]]
        with self.assertRaisesRegex(ValueError, "relevance_binary"):
            metrics.evaluate(recs, raw_pairs, k=2)
        expected = metrics.evaluate(recs, raw_pairs, k=2, relevance_mode="all_interactions")
        self.assertEqual(expected, metrics.evaluate(recs, truth, k=2, relevance_mode="all_interactions"))
        self.assertAlmostEqual(expected["MAP@2"], 1)
        self.assertAlmostEqual(expected["NDCG@2"], 1)
        self.assertAlmostEqual(metrics.evaluate(recs, truth, k=2)["MAP@2"], 0.5)

    def test_users_without_positive_feedback_are_excluded_from_ranking(self) -> None:
        recs = recommendations([(1, 10), (2, 20)])
        truth = interactions([(1, 10), (2, 20)]).assign(
            relevance_binary=[1, 0], relevance_graded=[3, 0], relevance_score=[3, -5],
        )
        result = metrics.evaluate(recs, truth, k=1)
        self.assertTrue(all(value == 1 for value in result.values()))
        negatives = truth.iloc[1:]
        self.assertTrue(all(value == 0 for value in metrics.evaluate(recs, negatives, k=1).values()))

    def test_empty_recommendations_return_zero_ranking_metrics(self) -> None:
        result = metrics.evaluate(recommendations([]), interactions([(1, 10)]))
        self.assertTrue(all(value == 0 for value in result.values()))

    def test_duplicate_recommendations_after_cutoff_raise(self) -> None:
        recs = recommendations([(1, 10), (1, 99), (1, 99)])
        with self.assertRaisesRegex(ValueError, "повторяющиеся пары"):
            metrics.evaluate(recs, interactions([(1, 10)]), k=1)

    def test_invalid_cutoff_and_normalization_raise(self) -> None:
        recs = recommendations([(1, 10)])
        truth = interactions([(1, 10)])
        for value in (0, -1):
            with self.subTest(k=value), self.assertRaisesRegex(ValueError, "k должен"):
                metrics.evaluate(recs, truth, k=value)
        with self.assertRaisesRegex(ValueError, "ap_normalization"):
            metrics.evaluate(recs, truth, ap_normalization="invalid")

    def test_missing_columns_or_empty_truth_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "ground_truth.*item_id"):
            metrics.evaluate(recommendations([]), pd.DataFrame({"user_id": [1]}))
        with self.assertRaisesRegex(ValueError, "ground_truth.*пару"):
            metrics.evaluate(recommendations([]), interactions([]))
        with self.assertRaisesRegex(ValueError, "recommendations.*recs"):
            metrics.evaluate(pd.DataFrame({"user_id": [1]}), interactions([(1, 10)]))


class ContextTests(unittest.TestCase):
    def test_popularity_metrics_use_unique_train_users_and_macro_averaging(self) -> None:
        recs = recommendations([(1, 10), (2, 20), (1, 30), (4, 40)])
        truth = interactions([(1, 10), (2, 20), (3, 10), (4, 40)]).assign(
            relevance_binary=[1, 1, 1, 0], relevance_graded=[1, 1, 1, 0],
        )
        train = interactions(
            [(9, 10), (9, 10), (8, 10), (7, 10), (9, 20), (9, 30), (8, 30), (9, 40)]
        )
        result = metrics.evaluate(recs, truth, train, k=2)
        first_user_novelty = (math.log2(7 / 3) + math.log2(7 / 2)) / 2
        expected_average_popularity = ((3 + 2) / 2 + 1 + 1) / 3
        expected_novelty = (first_user_novelty + 2 * math.log2(7)) / 3
        self.assertAlmostEqual(result["Coverage@2"], 1)
        self.assertAlmostEqual(result["Novelty@2"], expected_novelty)
        self.assertAlmostEqual(result["AveragePopularity@2"], expected_average_popularity)
        self.assertAlmostEqual(result["PopularityBias@2"], expected_average_popularity / (7 / 4))
        self.assertAlmostEqual(result["LongTailCoverage@2"], 1)

        with self.subTest("отдельные функции"):
            self.assertAlmostEqual(metrics.coverage_at_k(recs, train, k=2), 1)
            self.assertAlmostEqual(metrics.novelty_at_k(recs, train, k=2), expected_novelty)
            self.assertAlmostEqual(
                metrics.average_popularity_at_k(recs, train, k=2),
                expected_average_popularity,
            )
            self.assertAlmostEqual(metrics.popularity_bias_at_k(recs, train, k=2), 6 / 7)

    def test_long_tail_breaks_popularity_ties_by_item_id(self) -> None:
        train = interactions([(5, 40), (5, 30), (5, 20), (5, 10)])
        recs = recommendations([(1, 40), (1, 20), (1, 10)])
        self.assertAlmostEqual(metrics.long_tail_coverage_at_k(recs, train, 2, 0.5), 1 / 2)

    def test_empty_recommendations_have_zero_coverage(self) -> None:
        truth = interactions([(1, 10)])
        train = interactions([(5, 10)])
        result = metrics.evaluate(recommendations([]), truth, train)
        self.assertAlmostEqual(result["Coverage@10"], 0)
        self.assertAlmostEqual(result["LongTailCoverage@10"], 0)
        self.assertTrue(math.isnan(result["Novelty@10"]))
        self.assertTrue(math.isnan(result["AveragePopularity@10"]))
        self.assertTrue(math.isnan(result["PopularityBias@10"]))

    def test_recommendations_outside_train_raise_even_after_cutoff(self) -> None:
        recs = recommendations([(1, 10), (1, 99)])
        truth = interactions([(1, 10)])
        with self.assertRaisesRegex(ValueError, "train.*99"):
            metrics.evaluate(recs, truth, interactions([(5, 10)]), k=1)

    def test_diversity_uses_each_distinct_pair_and_skips_unavailable_vectors(self) -> None:
        recs = recommendations(
            [(1, 10), (2, 10), (1, 20), (2, 40), (1, 30), (2, 99), (3, 30), (3, 10)]
        )
        embeddings = pd.DataFrame([[2, 0], [0, 3], [-2, 0], [0, 0]], index=[10, 20, 30, 40])
        self.assertAlmostEqual(metrics.diversity_at_k(recs, embeddings, k=3), (4 / 3 + 2) / 2)
        truth = interactions([(1, 10), (2, 20), (3, 30)]).assign(
            relevance_binary=[1, 1, 0], relevance_graded=[1, 1, 0],
        )
        result = metrics.evaluate(recs, truth, k=3, item_embeddings=embeddings)
        self.assertAlmostEqual(result["Diversity@3"], (4 / 3 + 2) / 2)
        self.assertTrue(math.isnan(metrics.diversity_at_k(recs, embeddings, k=1)))

    def test_serendipity_uses_relevant_items_absent_from_top_k_baseline(self) -> None:
        recs = recommendations([(1, 10), (1, 99), (1, 30), (1, 40), (3, 40)])
        truth = interactions([(1, 10), (1, 30), (1, 40), (2, 30), (1, 99), (3, 40)]).assign(
            relevance_binary=[1, 1, 1, 1, 0, 0], relevance_graded=[1, 1, 1, 1, 0, 0],
        )
        baseline = [10, 20, 50, 30]
        self.assertAlmostEqual(metrics.serendipity_at_k(recs, truth, baseline, k=3), 1 / 6)
        result = metrics.evaluate(recs, truth, k=3, baseline_recommendations=baseline)
        self.assertAlmostEqual(result["Serendipity@3"], 1 / 6)

    def test_duplicate_baseline_items_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "baseline_recommendations"):
            metrics.serendipity_at_k(recommendations([(1, 10)]), interactions([(1, 10)]), [20, 20])

    def test_evaluate_preserves_input_frames(self) -> None:
        recs = recommendations([(1, 30), (1, 10), (2, 30)])
        recs.index = [2, 2, 1]
        truth = interactions([(1, 10), (2, 30), (2, 30)])
        train = interactions([(5, 10), (5, 30)])
        originals = [frame.copy(deep=True) for frame in (recs, truth, train)]
        result = metrics.evaluate(recs, truth, train, k=2)
        self.assertAlmostEqual(result["Coverage@2"], 1)
        self.assertAlmostEqual(result["AveragePopularity@2"], 1)
        for frame, original in zip((recs, truth, train), originals):
            pd.testing.assert_frame_equal(frame, original)


class RocAucTests(unittest.TestCase):
    def test_macro_auc_skips_one_class_and_treats_ties_as_half(self) -> None:
        truth = interactions([(1, 10), (2, 10), (3, 10), (4, 10), (1, 20), (5, 10)]).assign(
            relevance_binary=[1, 1, 1, 1, 0, 0], relevance_graded=[4, 1, 1, 1, 0, 0],
        )
        scores = pd.DataFrame(
            [
                (1, 10, 0.9),
                (1, 20, 0.1),
                (2, 10, 0.2),
                (2, 20, 0.2),
                (2, 30, 0.3),
                (3, 10, 0.7),
                (4, 30, 0.9),
                (5, 10, 0.8),
            ],
            columns=["user_id", "item_id", "score"],
        )
        self.assertAlmostEqual(metrics.roc_auc(scores, truth), (1 + 1 / 4) / 2)
        result = metrics.evaluate(recommendations([]), truth, scores=scores)
        self.assertAlmostEqual(result["ROC-AUC"], (1 + 1 / 4) / 2)

    def test_auc_is_undefined_when_every_user_has_one_class(self) -> None:
        truth = interactions([(1, 10), (2, 10)])
        scores = pd.DataFrame(
            [(1, 10, 0.9), (2, 20, 0.1)], columns=["user_id", "item_id", "score"]
        )
        self.assertTrue(math.isnan(metrics.roc_auc(scores, truth)))

    def test_nonfinite_scores_raise(self) -> None:
        truth = interactions([(1, 10)])
        scores = pd.DataFrame(
            [(1, 10, math.inf), (1, 20, 0.1)], columns=["user_id", "item_id", "score"]
        )
        with self.assertRaisesRegex(ValueError, "scores.*конечные"):
            metrics.roc_auc(scores, truth)
