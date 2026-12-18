import unittest

import numpy as np
import pandas as pd

from unicauca_reproduction import (
    _features_and_transformer,
    _macro_scores,
    _split_by_group,
)


class GroupSplitTests(unittest.TestCase):
    def test_group_split_keeps_flow_keys_in_one_partition(self) -> None:
        labels = np.repeat(np.arange(3), 20)
        groups = np.asarray([f"flow-{index // 2}" for index in range(len(labels))])

        train, validation, test = _split_by_group(labels, groups, seed=7)

        partitions = [set(groups[indices]) for indices in (train, validation, test)]
        self.assertFalse(partitions[0] & partitions[1])
        self.assertFalse(partitions[0] & partitions[2])
        self.assertFalse(partitions[1] & partitions[2])
        self.assertEqual(set(labels[train]), {0, 1, 2})

    def test_scaler_is_fitted_only_on_training_rows(self) -> None:
        frame = pd.DataFrame(
            {
                "flow_key": ["a", "b", "c"],
                "web_service": ["A", "B", "A"],
                "flowDuration": [1.0, 3.0, 10_000.0],
            }
        )

        _, _, _, transformer = _features_and_transformer(
            frame, np.asarray([0, 1])
        )

        scaler = transformer.named_transformers_["numeric"].named_steps["scaler"]
        self.assertEqual(scaler.mean_[0], 2.0)

    def test_macro_scores_include_classes_absent_from_test(self) -> None:
        precision, recall, f1 = _macro_scores(
            np.asarray([0, 1]), np.asarray([0, 1]), class_count=3
        )

        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertAlmostEqual(f1, 2 / 3)


if __name__ == "__main__":
    unittest.main()
