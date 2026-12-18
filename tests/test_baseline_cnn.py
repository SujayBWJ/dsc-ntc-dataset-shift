import unittest

import torch

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN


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

    def test_baseline_matches_dsc_branch_topology_with_standard_convolutions(self) -> None:
        baseline = BaselineCNN(in_features=5, num_classes=3)
        dsc = LightweightDSCCNN(in_features=5, num_classes=3)

        self.assertEqual(set(baseline.stage_b1), set(dsc.stage_b1._modules))
        self.assertEqual(set(baseline.stage_b2), set(dsc.stage_b2._modules))
        self.assertTrue(
            all(layer.groups == 1 for layer in baseline.modules() if isinstance(layer, torch.nn.Conv1d))
        )
        self.assertEqual(tuple(baseline(torch.randn(2, 5)).shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
