"""Kiểm tra điểm, cách lấy mẫu theo nhóm và việc cách ly tập kiểm tra."""
import unittest

import numpy as np
import pandas as pd

from src.validation_ci import group_bootstrap, macro_f1, paired_difference, validation_rows


class ValidationCITest(unittest.TestCase):
    def setUp(self):
        self.manifest = pd.DataFrame({
            "domain": ["realwaste"] * 4,
            "path": ["a", "b", "c", "d"],
            "split": ["val", "val", "val", "test"],
            "label": ["paper", "metal", "metal", "paper"],
            "dup_group": ["G1", "G1", "G1", "G2"],
        })
        self.pred = self.manifest.iloc[:3][["path", "label"]].copy()
        self.pred["pred_label"] = ["paper", "metal", "paper"]

    def test_macro_equal_weight_for_classes(self):
        self.assertAlmostEqual(macro_f1(np.array([[3, 1], [0, 1]])), (6/7 + 2/3) / 2)

    def test_group_is_never_split(self):
        rows = validation_rows(self.manifest, self.pred)
        estimate, low, high = group_bootstrap(rows, repeats=100)
        self.assertAlmostEqual(estimate, 2/3)
        self.assertEqual(low, high)
        self.assertEqual(estimate, low)

    def test_reject_test_prediction_and_missing_row(self):
        for index in [self.pred.index[:2], self.manifest.index]:
            with self.subTest(index=index), self.assertRaises(ValueError):
                validation_rows(self.manifest, self.pred.reindex(index))

    def test_reject_overlapping_groups(self):
        self.manifest.loc[3, "dup_group"] = "G1"
        with self.assertRaises(ValueError):
            validation_rows(self.manifest, self.pred)

    def test_paired_difference_uses_same_groups(self):
        self.manifest.loc[2, "dup_group"] = "G3"
        rows = validation_rows(self.manifest, self.pred)
        self.assertEqual(paired_difference(rows, rows.iloc[::-1], repeats=60), (0, 0, 0))
        with self.assertRaises(ValueError):
            paired_difference(rows, rows.iloc[1:])

    def test_reproducible_under_reordering(self):
        self.manifest.loc[2, "dup_group"] = "G3"
        rows = validation_rows(self.manifest, self.pred)
        self.assertEqual(group_bootstrap(rows), group_bootstrap(rows.iloc[::-1]))


if __name__ == "__main__":
    unittest.main()
