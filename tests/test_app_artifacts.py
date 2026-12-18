import unittest

import torch

from app import DATASETS, MODELS, load_bundle, predict


class SavedDashboardArtifactTests(unittest.TestCase):
    def test_all_dataset_model_combinations_load_and_predict(self) -> None:
        for dataset in DATASETS:
            for model_name in MODELS:
                with self.subTest(dataset=dataset, model=model_name):
                    bundle, model, features, labels = load_bundle(dataset, model_name)
                    predictions, confidence = predict(model, features[:2])
                    self.assertEqual(
                        len(bundle["class_names"]),
                        model(torch.as_tensor(features[:1])).shape[1],
                    )
                    self.assertEqual(len(predictions), 2)
                    self.assertEqual(len(confidence), 2)
                    self.assertEqual(len(labels), len(features))


if __name__ == "__main__":
    unittest.main()
