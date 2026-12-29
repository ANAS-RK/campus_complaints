"""Small offline tests of inference orchestration and ID lookup (no model download)."""
import unittest
from unittest.mock import Mock, patch
import numpy as np
from backend import model_service


class TestPrediction(unittest.TestCase):
    def setUp(self):
        self.embedder = Mock()
        self.embedder.encode.return_value = np.ones((1, 384))
        self.classifier = Mock()
        self.classifier.classes_ = np.array(["Wi-Fi & IT Support", "Food", "Lab", "Other class"])
        self.kmeans = Mock()
        self.kmeans.predict.return_value = np.array([0])
        self.models = {"Wi-Fi & IT Support": self.kmeans}

    def predict(self, scores):
        self.classifier.predict_proba.return_value = np.array([scores])
        with patch.object(model_service, "load_models", return_value=(
            self.embedder, {"classifier": self.classifier, "threshold": .30},
            self.models, "version123"
        )):
            return model_service.predict_complaint("Complaint")

    def test_category_and_cluster_zero(self):
        result = self.predict([.8123, .0877, .05, .05])
        self.assertAlmostEqual(result["score"], .8123)
        self.assertEqual(result["category"], "Wi-Fi & IT Support")
        self.assertEqual(result["cluster_index"], 0)
        self.embedder.encode.assert_called_once()
        self.kmeans.predict.assert_called_once()

    def test_other_when_below_threshold(self):
        result = self.predict([.28, .26, .25, .21])
        self.assertEqual(result["category"], "Other")
        self.assertIsNone(result["cluster_index"])
        self.kmeans.predict.assert_not_called()

    def test_other_has_own_model(self):
        self.models["Other"] = self.kmeans
        self.assertEqual(self.predict([.28, .26, .25, .21])["cluster_index"], 0)

    def test_resolve_database_ids(self):
        cursor = Mock()
        cursor.fetchall.side_effect = [[(7,)], [(81,)]]
        result = model_service.resolve_prediction(cursor, self.predict([.8, .1, .05, .05]))
        self.assertEqual(result, (7, 81))
        self.assertEqual(cursor.execute.call_args.args[1], (7, 0, "version123"))
        self.assertIn("cluster_number = %s", cursor.execute.call_args.args[0])

    def test_missing_mapping_fails(self):
        cursor = Mock()
        cursor.fetchall.side_effect = [[(7,)], []]
        with self.assertRaises(LookupError):
            model_service.resolve_prediction(cursor, self.predict([.8, .1, .05, .05]))


if __name__ == "__main__":
    unittest.main()
