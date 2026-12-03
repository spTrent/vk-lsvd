import unittest

import pandas as pd

from src.relevance import get_relevance


REACTIONS = ("like", "bookmark", "share", "open_comments", "click_on_author", "dislike")


def interaction(user_id: int, item_id: int, timespent: int, *reactions: str) -> dict[str, int | bool]:
    return {
        "user_id": user_id, "item_id": item_id, "timespent": timespent,
        **{reaction: reaction in reactions for reaction in REACTIONS},
    }


class RelevanceTests(unittest.TestCase):
    def test_watchtime_reactions_and_hard_negatives(self) -> None:
        train = pd.DataFrame({"user_id": [1, 1], "timespent": [10, 30]})
        positive_reactions = REACTIONS[:-1]
        examples = [
            (10, (), 0),
            (20, (), 0),
            (21, (), 1),
            (20, ("like",), 3),
            (20, ("bookmark",), 5),
            (20, ("share",), 5),
            (20, ("open_comments",), 1),
            (20, ("click_on_author",), 1),
            (21, ("like",), 4),
            (20, ("like", "bookmark", "share"), 13),
            (21, positive_reactions, 16),
            (20, ("dislike",), -5),
            (21, ("dislike",), -5),
            (21, REACTIONS, -5),
        ]
        interactions = pd.DataFrame([
            interaction(1, item_id, timespent, *reactions)
            for item_id, (timespent, reactions, _) in enumerate(examples)
        ])
        result = get_relevance(train, interactions)
        expected = [score for _, _, score in examples]
        self.assertEqual(result["relevance_score"].tolist(), expected)
        self.assertEqual(result["relevance_binary"].tolist(), [int(score > 0) for score in expected])
        self.assertEqual(result["relevance_graded"].tolist(), [max(score, 0) for score in expected])

    def test_threshold_uses_train_and_cold_users_use_global_mean(self) -> None:
        train = pd.DataFrame({"user_id": [1, 1, 2], "timespent": [10, 20, 90]})
        validation = pd.DataFrame([
            interaction(1, 1, 15), interaction(1, 2, 16), interaction(1, 3, 1000),
            interaction(2, 1, 89), interaction(9, 1, 40), interaction(9, 2, 41),
        ])
        self.assertEqual(get_relevance(train, validation)["relevance_score"].tolist(), [0, 1, 1, 0, 0, 1])

    def test_source_data_and_columns_are_preserved(self) -> None:
        train = pd.DataFrame({"user_id": [1], "timespent": [10]})
        interactions = pd.DataFrame(
            [interaction(1, 5, 11), interaction(1, 6, 12, "dislike")], index=[2, 2],
        ).assign(extra=["a", "b"])
        original_train = train.copy(deep=True)
        original_interactions = interactions.copy(deep=True)
        result = get_relevance(train, interactions)
        pd.testing.assert_frame_equal(train, original_train)
        pd.testing.assert_frame_equal(interactions, original_interactions)
        pd.testing.assert_frame_equal(result[interactions.columns], original_interactions)
        new_columns = ["relevance_score", "relevance_binary", "relevance_graded"]
        self.assertEqual(result.columns.tolist(), interactions.columns.tolist() + new_columns)
        for column in new_columns:
            self.assertTrue(pd.api.types.is_integer_dtype(result[column]))

    def test_missing_columns_and_empty_training_history_raise(self) -> None:
        train = pd.DataFrame({"user_id": [1], "timespent": [20]})
        interactions = pd.DataFrame([interaction(1, 1, 20)])
        with self.assertRaisesRegex(ValueError, "bookmark"):
            get_relevance(train, interactions.drop(columns="bookmark"))
        with self.assertRaisesRegex(ValueError, "история"):
            get_relevance(train.iloc[:0], interactions)
