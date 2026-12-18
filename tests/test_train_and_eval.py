import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_and_eval import _evaluate, run_experiment


class RunExperimentTests(unittest.TestCase):
    def test_evaluation_reports_balanced_accuracy_and_netflix_fraction(self) -> None:
        class NetflixOnlyModel(torch.nn.Module):
            def forward(self, features: torch.Tensor) -> torch.Tensor:
                return torch.tensor([[2.0, 0.0]], device=features.device).repeat(
                    len(features), 1
                )

        result = _evaluate(
            NetflixOnlyModel(),
            np.asarray([[0.0], [1.0]], dtype=np.float32),
            np.asarray([0, 1], dtype=np.int64),
            ["netflix", "youtube"],
            torch.device("cpu"),
        )

        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertEqual(result["predicted_netflix_fraction"], 1.0)

    def test_train_test_indices_are_disjoint_and_stratified(self) -> None:
        labels = pd.Series(["A", "A", "A", "A", "B", "B", "B", "B"])
        indices = range(len(labels))
        from sklearn.model_selection import train_test_split
        train_indices, test_indices = train_test_split(
            list(indices),
            test_size=0.25,
            random_state=42,
            stratify=labels,
        )
        self.assertFalse(set(train_indices).intersection(test_indices))
        self.assertEqual(set(train_indices), set(range(8)) - set(test_indices))
        self.assertTrue(set(labels.iloc[train_indices].unique()) == {"A", "B"})
        self.assertTrue(set(labels.iloc[test_indices].unique()) == {"A", "B"})

    def test_trains_and_evaluates_on_explicitly_aligned_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_directory = root / "source"
            target_directory = root / "target"
            source_directory.mkdir()

            source_rows = []
            for class_index, label in enumerate(("HTTP", "SSH")):
                for sample in range(12):
                    source_rows.append(
                        {
                            "No.": sample,
                            "Time": sample * 0.1,
                            "Protocol": label,
                            "Length": 100 + class_index * 100 + sample,
                        }
                    )
                class_directory = target_directory / label
                class_directory.mkdir(parents=True)
                pd.DataFrame(
                    {
                        "No.": range(12),
                        "Time": [sample * 0.1 for sample in range(12)],
                        "Protocol": ["TCP"] * 12,
                        "Length": [
                            100 + class_index * 100 + sample
                            for sample in range(12)
                        ],
                    }
                ).to_csv(class_directory / "part.csv", index=False)
            pd.DataFrame(source_rows).to_csv(source_directory / "source.csv", index=False)

            config_path = root / "experiment.json"
            config_path.write_text(
                json.dumps(
                    {
                        "source": {
                            "name": "Unicauca",
                            "path": "source",
                            "label_column": "Protocol",
                        },
                        "targets": [
                            {
                                "name": "5G",
                                "path": "target",
                                "label_source": "parent_directory",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            results = run_experiment(
                config_path,
                root / "results",
                max_rows_per_class=20,
                chunk_size=4,
                epochs=1,
                batch_size=4,
                test_size=0.25,
                seed=1,
                model_choices=("dsc", "baseline"),
                device_name="cpu",
            )

            self.assertEqual(results["class_names"], ["HTTP", "SSH"])
            self.assertEqual(set(results["models"]), {"dsc", "baseline"})
            self.assertIn("5G", results["models"]["dsc"]["cross_dataset"])
            self.assertTrue(
                (root / "results" / "evaluation_results.json").is_file()
            )
            self.assertTrue((root / "results" / "dsc_model.pt").is_file())
            self.assertTrue(
                (root / "results" / "feature_transformer.joblib").is_file()
            )

    def test_rejects_unaligned_source_and_target_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_path = root / "source.csv"
            target_path = root / "target.csv"
            pd.DataFrame(
                {
                    "Time": [0.0, 0.1, 0.2, 0.3],
                    "Protocol": ["HTTP", "HTTP", "SSH", "SSH"],
                    "Length": [100, 110, 200, 210],
                }
            ).to_csv(source_path, index=False)
            pd.DataFrame(
                {
                    "Time": [0.0, 0.1, 0.2, 0.3],
                    "Protocol": ["TCP", "TCP", "UDP", "UDP"],
                    "Length": [100, 110, 200, 210],
                }
            ).to_csv(target_path, index=False)
            config_path = root / "experiment.json"
            config_path.write_text(
                json.dumps(
                    {
                        "source": {
                            "name": "source",
                            "path": "source.csv",
                            "label_column": "Protocol",
                        },
                        "targets": [
                            {
                                "name": "target",
                                "path": "target.csv",
                                "label_column": "Protocol",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "share at least two"):
                run_experiment(config_path, root / "results", epochs=1)


if __name__ == "__main__":
    unittest.main()
