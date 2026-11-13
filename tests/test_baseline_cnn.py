import unittest

import torch

from models.baseline_cnn import BaselineCNN


class BaselineCNNTests(unittest.TestCase):
    def test_accepts_tabular_and_single_channel_inputs(self) -> None:
        model = BaselineCNN(in_features=5, num_classes=3).eval()
        features = torch.randn(4, 5)

        with torch.inference_mode():
            tabular_logits = model(features)
            channel_logits = model(features.unsqueeze(1))

        self.assertEqual(tuple(tabular_logits.shape), (4, 3))
        self.assertTrue(torch.allclose(tabular_logits, channel_logits))

    def test_rejects_mismatched_input_shape(self) -> None:
        model = BaselineCNN(in_features=5, num_classes=3)

        with self.assertRaises(ValueError):
            model(torch.randn(4, 4))


if __name__ == "__main__":
    unittest.main()
