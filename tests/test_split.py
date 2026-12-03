import unittest

import pandas as pd

from src.split import split_by_user


class SplitByUserTests(unittest.TestCase):
    def test_splits_each_user_and_keeps_every_row_once(self) -> None:
        interactions = pd.DataFrame(
            {
                "user_id": [1] * 5 + [2] * 8 + [3] * 2 + [4],
                "item_id": range(16),
            },
            index=[0] * 16,
        )

        train, val = split_by_user(interactions)

        self.assertEqual(train["user_id"].value_counts().to_dict(), {1: 4, 2: 6, 3: 1, 4: 1})
        self.assertEqual(val["user_id"].value_counts().to_dict(), {1: 1, 2: 2, 3: 1})
        self.assertCountEqual(
            pd.concat([train, val])["item_id"], interactions["item_id"]
        )
        self.assertTrue(train["item_id"].is_monotonic_increasing)
        self.assertTrue(val["item_id"].is_monotonic_increasing)

    def test_repeated_calls_return_the_same_rows(self) -> None:
        interactions = pd.DataFrame({"user_id": [1] * 10, "item_id": range(10)})

        first_train, first_val = split_by_user(interactions)
        second_train, second_val = split_by_user(interactions)

        pd.testing.assert_frame_equal(first_train, second_train)
        pd.testing.assert_frame_equal(first_val, second_val)

    def test_empty_input_keeps_the_schema(self) -> None:
        interactions = pd.DataFrame({"user_id": pd.Series(dtype="int64")})

        train, val = split_by_user(interactions)

        pd.testing.assert_frame_equal(train, interactions)
        pd.testing.assert_frame_equal(val, interactions)

    def test_missing_user_column_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Отсутствует.*user_id"):
            split_by_user(pd.DataFrame({"item_id": [1]}))

    def test_missing_user_id_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "user_id содержит пропуски"):
            split_by_user(pd.DataFrame({"user_id": [1, None]}))

    def test_duplicate_user_column_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "user_id.*ровно один раз"):
            split_by_user(pd.DataFrame([[1, 2]], columns=["user_id", "user_id"]))
