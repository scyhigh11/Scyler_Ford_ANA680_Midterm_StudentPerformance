"""Tests for the saved classifier and the Flask request/response flow."""
import unittest
import pandas as pd

from app import app, metrics, model
from schema import CLASSES, FEATURES


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_homepage(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        for text in [b"Math score", b"Reading score", b"Writing score"]:
            self.assertIn(text, response.data)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")

    def test_sample_predictions(self):
        for row in metrics["example_predictions"]:
            with self.subTest(scores=row["scores"]):
                scores = row["scores"]
                response = self.client.post("/", data=dict(zip(["math", "reading", "writing"], scores)))
                self.assertEqual(response.status_code, 200)
                self.assertIn(row["label"].title().encode(), response.data)
                self.assertEqual(model.predict(pd.DataFrame([scores], columns=FEATURES))[0], row["label"])
                self.assertIn(b"not an identification", response.data)

    def test_out_of_range(self):
        for bad in ["-1", "101"]:
            with self.subTest(value=bad):
                response = self.client.post("/", data={"math": bad, "reading": "70", "writing": "70"})
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"Enter a whole number", response.data)

    def test_invalid_scores(self):
        for bad in ["text", "70.5", ""]:
            with self.subTest(value=bad):
                response = self.client.post("/", data={"math": bad, "reading": "70", "writing": "70"})
                self.assertEqual(response.status_code, 400)

    def test_boundaries(self):
        for value in [0, 100]:
            response = self.client.post("/", data={"math": value, "reading": value, "writing": value})
            self.assertEqual(response.status_code, 200)

    def test_model_schema_and_metrics(self):
        self.assertEqual(list(model.feature_names_in_), FEATURES)
        self.assertEqual(list(model.classes_), CLASSES)
        self.assertEqual(metrics["train_rows"] + metrics["test_rows"], metrics["usable_rows"])
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), metrics["test_rows"])
        correct = sum(metrics["confusion_matrix"][i][i] for i in range(len(CLASSES)))
        self.assertAlmostEqual(correct / metrics["test_rows"], metrics["test_accuracy"])


if __name__ == "__main__":
    unittest.main()
