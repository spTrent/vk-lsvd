import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import evaluate
from src.models import baselines
from src.relevance import get_relevance
from src.solution_toppop import main as original_top_pop


def interaction_frame(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "item_id", "place"])


class BaselineTests(unittest.TestCase):
    def test_filtered_top_pop_and_binary_weighting(self) -> None:
        train = interaction_frame([(1, 10, 0), (2, 20, 0), (2, 20, 1), (3, 10, 0), (3, 30, 0)])
        expected = pd.DataFrame(
            [(1, 20), (1, 30), (99, 10), (99, 20), (99, 30)], columns=["user_id", "recs"]
        )
        result = baselines.top_pop(train, [1, 99, 1], k=4)
        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(
            baselines.weighted_top_pop(train, [1, 99, 1], k=4), expected
        )

    def test_original_top_pop_matches_script_including_ties(self) -> None:
        train = interaction_frame(
            [(user_id, item_id, 0) for user_id in (2, 1) for item_id in range(50, 20, -1)]
            + [(2, 49, 0), (1, 27, 0)]
        )
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "train.parquet"
            output_path = Path(directory) / "result.csv"
            train.to_parquet(input_path, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                original_top_pop(str(input_path), str(output_path))
            expected = pd.read_csv(output_path)

        result = baselines.top_pop(train, train["user_id"].unique(), filter_seen=False)
        pd.testing.assert_frame_equal(result, expected)

    def test_random_is_repeatable_and_keeps_only_eligible_items(self) -> None:
        train = interaction_frame([(1, 100, 0)] + [(2, item_id, 0) for item_id in range(101, 110)])
        result = baselines.random_recommender(train, [1, 2, 99], k=5, random_state=11)
        repeated = baselines.random_recommender(train, [1, 2, 99], k=5, random_state=11)
        pd.testing.assert_frame_equal(result, repeated)
        self.assertEqual(result.groupby("user_id").size().to_dict(), {1: 5, 2: 1, 99: 5})
        self.assertNotIn(100, result.loc[result["user_id"] == 1, "recs"].tolist())
        self.assertFalse(result.duplicated().any())
        self.assertTrue(result["recs"].isin(train["item_id"]).all())

    def test_top_liked_and_top_watch_time_use_different_scores(self) -> None:
        train = interaction_frame(
            [(1, 10, 0), (2, 10, 0), (1, 20, 0), (1, 30, 0), (2, 30, 0), (3, 30, 0)]
        ).assign(like=[True, False, True, False, True, False], timespent=[5, 5, 12, 6, 9, 6])
        self.assertEqual(baselines.top_liked(train, [99], k=3)["recs"].tolist(), [30, 10, 20])
        self.assertEqual(baselines.top_watch_time(train, [99], k=3)["recs"].tolist(), [20, 30, 10])
        self.assertEqual(baselines.top_liked(train, [2], k=3)["recs"].tolist(), [20])

    def test_like_rate_can_change_rank_after_smoothing(self) -> None:
        train = interaction_frame([(1, 10, 0)] + [(2, 20, 0)] * 10 + [(2, 30, 0)] * 20)
        train["like"] = [True] + [True] * 5 + [False] * 25
        first = baselines.top_like_rate(train, [99], k=3, alpha=0)
        smoothed = baselines.top_like_rate(train, [99], k=3, alpha=100)
        self.assertEqual(first["recs"].tolist(), [10, 20, 30])
        self.assertEqual(smoothed["recs"].tolist(), [20, 10, 30])

    def test_interaction_weights_and_dislikes(self) -> None:
        train = pd.DataFrame({
            "timespent": [0, 3], "like": [True, True], "share": [True, False],
            "bookmark": [False, True], "click_on_author": [False, True],
            "open_comments": [True, False], "dislike": [False, True],
        }, index=[7, 7])
        log_time = np.log(4)
        expected = {
            "binary": [1, 1], "watchtime": [0, 3], "log_watchtime": [0, log_time],
            "positive": [2, 2], "combined": [10, 10 + 0.5 * log_time],
            "combined_without_dislikes": [10, 0], "log_watchtime_without_dislikes": [0, 0],
        }
        for weighting, weights in expected.items():
            with self.subTest(weighting=weighting):
                result = baselines.get_interaction_weights(train, weighting)
                np.testing.assert_allclose(result.to_numpy(), weights)
                pd.testing.assert_index_equal(result.index, train.index)
        custom = baselines.get_interaction_weights(train, "combined", {"like": 0.0})
        np.testing.assert_allclose(custom, [7, 7 + 0.5 * log_time])

    def test_graded_relevance_uses_user_mean_and_adds_signed_reactions(self) -> None:
        train = pd.DataFrame({
            "user_id": [1, 1, 1, 2, 2, 3],
            "timespent": [10, 20, 30, 1, 3, 200],
            "like": [False, True, False, False, False, False],
            "dislike": [True, True, False, False, False, False],
            "share": [False, False, True, False, False, False],
            "bookmark": [False, False, True, False, False, False],
            "open_comments": [False, False, True, False, False, False],
            "click_on_author": [False, False, True, False, False, False],
        }, index=[5, 1, 1, 3, 4, 5])
        result = baselines.get_interaction_weights(train, "graded_relevance")
        pd.testing.assert_series_equal(
            result, pd.Series([-5, -2, 13, 0, 1, 0], index=train.index, name="weight")
        )

    def test_weighted_top_pop_applies_dislike_penalty_to_item_score(self) -> None:
        train = interaction_frame([(1, 10, 0), (2, 10, 0), (3, 20, 0), (4, 30, 0)]).assign(
            timespent=10,
            like=[True, False, True, False],
            dislike=[False, True, False, False],
            bookmark=[False, False, False, True],
            share=False, open_comments=False, click_on_author=False,
        )
        result = baselines.weighted_top_pop(train, [99], k=2, weighting="graded_relevance")
        self.assertEqual(result["recs"].tolist(), [30, 20])

    def test_map_relevance_requires_a_positive_validation_score(self) -> None:
        local_train = pd.DataFrame({"user_id": [1, 1, 2], "timespent": [10, 30, 110]})
        validation = interaction_frame(
            [(1, 10, 0), (1, 20, 0), (1, 30, 0), (1, 40, 0), (1, 50, 0), (2, 60, 0)]
        ).assign(
            timespent=[20, 21, 100, 10, 20, 100],
            like=[False, False, False, True, False, False],
            bookmark=[False, False, False, False, True, False],
            dislike=[False, False, True, False, True, False],
            share=False, open_comments=False, click_on_author=False,
        )
        truth = get_relevance(local_train, validation)
        self.assertEqual(truth["relevance_score"].tolist(), [0, 1, -5, 3, -5, 0])

        recommendations = pd.DataFrame(
            [(1, 99), (1, 10), (1, 20), (2, 60)], columns=["user_id", "recs"]
        )
        self.assertAlmostEqual(evaluate(recommendations, truth, k=3)["MAP@3"], 1 / 6)

    def test_binary_and_graded_training_weights_preserve_hard_negatives_as_zero(self) -> None:
        train = interaction_frame([(1, 10, 0), (1, 20, 0), (2, 30, 0)]).assign(
            timespent=[10, 30, 20],
            like=[False, True, False],
            bookmark=[False, True, True],
            dislike=[False, True, False],
            share=False, open_comments=False, click_on_author=False,
        )
        binary = baselines.get_interaction_weights(train, "relevance_binary")
        graded = baselines.get_interaction_weights(train, "relevance_graded")
        self.assertEqual(binary.tolist(), [0, 0, 1])
        self.assertEqual(graded.tolist(), [0, 0, 5])
        for mode in ("relevance_binary", "relevance_graded"):
            result = baselines.weighted_top_pop(train, [1], k=4, weighting=mode)
            self.assertEqual(result["recs"].tolist(), [30])

    def test_weighted_top_pop_fills_from_global_ranking(self) -> None:
        train = interaction_frame(
            [(1, 10, 0), (2, 10, 0), (2, 20, 0), (3, 30, 1), (4, 30, 1), (4, 40, 1)]
        ).assign(like=[True, False, False, False, False, True], share=False, bookmark=False)
        result = baselines.weighted_top_pop(train, [1], k=10, weighting="positive")
        self.assertEqual(result["recs"].tolist(), [40, 30, 20])

    def test_segment_top_pop_resolves_context_tie_and_fills_from_global(self) -> None:
        train = interaction_frame(
            [(1, 10, 1), (1, 20, 0), (2, 30, 0), (3, 50, 2)] + [(3, 40, 1)] * 8
        ).rename(columns={"place": "agent"})
        context = baselines.main_context_by_user(train, "agent")
        self.assertEqual(context.loc[1, "agent"], 0)
        self.assertAlmostEqual(context.loc[1, "context_share"], 0.5)
        result = baselines.segment_top_pop(train, [1, 99], k=2, context_col="agent")
        self.assertEqual(result.groupby("user_id")["recs"].agg(list).to_dict(), {1: [30, 40], 99: [40, 10]})

    def test_weighted_segment_scores_match_manual_example(self) -> None:
        rows = [
            (2, item_id, place)
            for place, frequencies in enumerate(((6, 3, 1), (1, 3, 6)))
            for item_id, count in zip((10, 20, 30), frequencies)
            for _ in range(count)
        ]
        train = interaction_frame(rows)
        probabilities = baselines._context_item_probabilities(train, "place", pd.Index([10, 20, 30]), 0)
        scores = np.array([0.7, 0.3], dtype=np.float32) @ probabilities.to_numpy()
        np.testing.assert_allclose(scores, [0.45, 0.30, 0.25], atol=1e-7)
        profile_rows = [(1, 40, 0)] * 7 + [(1, 40, 1)] * 3
        balance_rows = [(2, 40, 0)] * 3 + [(2, 40, 1)] * 7
        augmented = interaction_frame(rows + profile_rows + balance_rows)
        result = baselines.weighted_segment_top_pop(augmented, [99, 1], k=3, batch_size=1)
        self.assertEqual(result.groupby("user_id")["recs"].agg(list).to_dict(), {1: [10, 20, 30], 99: [40, 10, 30]})

    def test_weighted_segment_smoothing_and_fallback(self) -> None:
        train = interaction_frame([(1, 10, 0), (2, 20, 0)] + [(3, 30, 1)] * 5)
        probabilities = baselines._context_item_probabilities(train, "place", pd.Index([10, 20, 30]), 7)
        np.testing.assert_allclose(probabilities.loc[0], [2 / 9, 2 / 9, 5 / 9], atol=1e-7)
        plain = baselines.weighted_segment_top_pop(train, [1, 99], k=3)
        smoothed = baselines.weighted_segment_top_pop(train, [1, 99], k=3, alpha=7)
        self.assertEqual(plain.groupby("user_id")["recs"].agg(list).to_dict(), {1: [20, 30], 99: [30, 10, 20]})
        self.assertEqual(smoothed.groupby("user_id")["recs"].agg(list).to_dict(), {1: [30, 20], 99: [30, 10, 20]})

    def test_models_do_not_modify_train(self) -> None:
        train = interaction_frame([(1, 10, 0), (1, 20, 0), (2, 20, 1), (2, 30, 1)]).assign(
            timespent=[1, 2, 3, 4], like=True, share=False, bookmark=False,
            dislike=False, open_comments=True, click_on_author=False,
        )
        original = train.copy(deep=True)
        models = (
            baselines.random_recommender, baselines.top_pop, baselines.top_liked,
            baselines.top_like_rate, baselines.top_watch_time, baselines.weighted_top_pop,
            baselines.segment_top_pop, baselines.weighted_segment_top_pop,
        )
        for model in models:
            with self.subTest(model=model.__name__):
                result = model(train, [1, 2, 99], k=10)
                self.assertEqual(result.groupby("user_id").size().to_dict(), {1: 1, 2: 1, 99: 3})
                self.assertFalse(result.duplicated().any())
                pd.testing.assert_frame_equal(train, original)

    def test_invalid_cutoff_and_missing_feature_raise(self) -> None:
        train = interaction_frame([(1, 10, 0)])
        with self.assertRaisesRegex(ValueError, "k должен"):
            baselines.top_pop(train, [1], k=0)
        with self.assertRaisesRegex(ValueError, "like"):
            baselines.top_liked(train, [1])
