import unittest

import numpy as np
import torch
from torch import nn

from xai.lime_shap_eval import ModelWrapperForXAI, _normalize_shap_values


class ModelWrapperForXAITests(unittest.TestCase):
    def test_returns_probabilities_and_restores_model_mode(self) -> None:
        model = nn.Linear(3, 2)
        model.train()
        wrapper = ModelWrapperForXAI(model, batch_size=1)
        self.assertFalse(model.training)

        probabilities = wrapper.predict_proba(
            np.asarray([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
        )
        wrapper.restore_training_state()

        self.assertEqual(probabilities.shape, (2, 2))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0))
        self.assertTrue(model.training)

    def test_normalizes_multiclass_shap_output_layouts(self) -> None:
        values = np.asarray(
            [
                [[1.0, -2.0], [3.0, -4.0]],
                [[-5.0, 6.0], [-7.0, 8.0]],
            ]
        )

        result = _normalize_shap_values(values, sample_count=2, feature_count=2)

        self.assertTrue(np.allclose(result, [3.5, 5.5]))

    def test_normalizes_classwise_shap_values(self) -> None:
        result = _normalize_shap_values(
            [np.asarray([[1.0, -3.0]]), np.asarray([[-5.0, 7.0]])],
            sample_count=1,
            feature_count=2,
        )

        self.assertTrue(np.allclose(result, [3.0, 5.0]))


if __name__ == "__main__":
    unittest.main()
