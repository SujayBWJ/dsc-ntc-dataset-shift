import unittest

import torch

from models.lightweight_dsc import (
    DepthwiseSeparableConv1d,
    LightweightDSCCNN,
)


class LightweightDSCCNNTests(unittest.TestCase):
    def test_accepts_tabular_and_single_channel_inputs(self) -> None:
        model = LightweightDSCCNN(in_features=17, num_classes=6).eval()
        features = torch.randn(4, 17)

        with torch.inference_mode():
            tabular_logits = model(features)
            channel_logits = model(features.unsqueeze(1))

        self.assertEqual(tuple(tabular_logits.shape), (4, 6))
        self.assertTrue(torch.allclose(tabular_logits, channel_logits))

    def test_rejects_mismatched_feature_count_and_channels(self) -> None:
        model = LightweightDSCCNN(in_features=17, num_classes=6)

        with self.assertRaises(ValueError):
            model(torch.randn(2, 16))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 2, 17))

    def test_depthwise_convolution_preserves_length(self) -> None:
        layer = DepthwiseSeparableConv1d(
            in_channels=3,
            out_channels=5,
            kernel_size=5,
        )

        output = layer(torch.randn(2, 3, 11))

        self.assertEqual(tuple(output.shape), (2, 5, 11))
        self.assertEqual(layer.depthwise.groups, 3)
        self.assertEqual(layer.group_norm.num_groups, 1)

    def test_rejects_even_kernel_size(self) -> None:
        with self.assertRaises(ValueError):
            DepthwiseSeparableConv1d(3, 4, kernel_size=2)

    def test_handles_feature_dimensions_smaller_than_kernel(self) -> None:
        model = LightweightDSCCNN(in_features=2, num_classes=2, base_channels=4)

        logits = model(torch.randn(1, 2))

        self.assertEqual(tuple(logits.shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
