import unittest

import pandas as pd

from src.experiments import evaluate_validation, model_comparison


class ExperimentTests(unittest.TestCase):
    def test_validation_reports_feedback_and_all_interactions(self) -> None:
        catalog = pd.DataFrame({"user_id": [2, 3], "item_id": [10, 20]})
        interactions = pd.DataFrame({"user_id": [1, 1], "item_id": [10, 20]})
        truth = interactions.assign(relevance_binary=[0, 1], relevance_graded=[0, 5])
        recommendations = pd.DataFrame({"user_id": [1], "recs": [10]})

        scores = evaluate_validation(
            recommendations, truth=truth, interactions=interactions, catalog=catalog,
            k=1, ap_normalization="min_k",
        )

        self.assertEqual(scores["MAP@1_binary"], 0)
        self.assertEqual(scores["NDCG@1_graded"], 0)
        self.assertEqual(scores["MAP@1_all"], 1)
        self.assertEqual(scores["NDCG@1_all"], 1)
        self.assertEqual(scores["Recall@1_all"], 0.5)
        self.assertEqual(scores["Coverage@1"], 0.5)

    def test_comparison_uses_map_to_select_each_configuration(self) -> None:
        columns = ["model", "MAP@10_binary", "NDCG@10_graded", "Recall@10_binary", "Coverage@10"]
        baselines = pd.DataFrame([
            ("TopPop VK", 0.01, 0.02, 0.03, 0.04),
            ("Filtered TopPop", 0.02, 0.03, 0.04, 0.06),
            ("Weighted TopPop · relevance_graded", 0.03, 0.05, 0.03, 0.08),
            ("Weighted TopPop · relevance_binary", 0.04, 0.04, 0.06, 0.05),
        ], columns=columns)
        item_results = pd.DataFrame([
            ("jaccard", 0.05, 0.10, 0.12, 0.40),
            ("cosine", 0.06, 0.09, 0.11, 0.38),
        ], columns=columns)
        user_results = pd.DataFrame([
            ("jaccard", 0.08, 0.20, 0.14, 0.30),
            ("cosine", 0.07, 0.21, 0.14, 0.28),
        ], columns=columns)

        result = model_comparison(baselines, item_results, user_results, k=10)

        self.assertEqual(result["MAP@10_binary"].to_list(), [0.01, 0.02, 0.04, 0.06, 0.08])
        self.assertEqual(result["Coverage@10"].to_list(), [0.04, 0.06, 0.05, 0.38, 0.30])
