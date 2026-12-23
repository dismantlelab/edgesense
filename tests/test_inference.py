"""Offline tests. No network access or third-party checkpoints are needed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from edgesense import EdgeText, HybridSearch
from edgesense.heads import Metric
from edgesense.lexical import Lexical, blend
from edgesense.paths import WEIGHTS
from edgesense.towers import prompt
from edgesense.weights import join_parts


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = EdgeText(independent=True, device="cpu")

    def test_recorded_query(self):
        docs = [
            "A falling object accelerates under gravity.",
            "The planet follows an elliptical path around the Sun.",
            "Plants use light to make sugars.",
        ]
        scores = (
            self.model.documents(docs)
            @ self.model.query("What shape is a planetary orbit?")[0]
        )
        np.testing.assert_allclose(
            scores, [0.3012562, 0.44139865, 0.04836476], atol=1e-5
        )

    def test_shapes_and_padding(self):
        x = self.model.encode(["Hello!", "A long text. " * 600])
        self.assertEqual(x.shape, (2, 128))
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(x[:1], self.model.encode("Hello!"), atol=1e-5)
        self.assertEqual(self.model.encode([]).shape, (0, 128))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            EdgeText(independent=True, equal=True)
        with self.assertRaises(ValueError):
            self.model.documents(["a", "b"], ["title"])
        with self.assertRaises(ValueError):
            self.model.query(" ")

    def test_both_fusion_heads_load(self):
        for name in ("sts", "retrieval"):
            model = Metric()
            model.load_state_dict(load_file(WEIGHTS / (name + ".safetensors")))
            y = model(torch.ones(2, 2176))
            torch.testing.assert_close(y.norm(dim=1), torch.ones(2))

    def test_corruption_detected(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "example"
            target.with_suffix(".part00").write_bytes(b"bad data")
            with self.assertRaises(ValueError):
                join_parts(target, "0" * 64)

    def test_prompt_contract(self):
        self.assertEqual(prompt("e5", "q", "ABC"), "query: ABC")
        self.assertEqual(
            prompt("google", "d", ("Study", "Body")), "title: Study | text: Body"
        )
        self.assertEqual(prompt("mx", "sts", "ABC"), "ABC")

    def test_keyword_search(self):
        lex = Lexical([("Orbits", "planet motion"), ("Biology", "cell cycle")])
        self.assertEqual(lex.score("planet").argmax(), 0)
        self.assertTrue(np.isfinite(blend(np.ones(2), np.ones(2), 0.05)).all())
        with patch("edgesense.search.EdgeText") as encoder:
            encoder.return_value.documents.return_value = np.eye(2)
            encoder.return_value.query.return_value = np.array([[1.0, 0.0]])
            index = HybridSearch(["planet motion", "cell cycle"])
            self.assertEqual(index.search("planet", 1)[0]["index"], 0)
            report = Path(__file__).resolve().parents[1] / "benchmarks/v3/adapt3.json"
            self.assertEqual(
                index.weight, json.loads(report.read_text())["equal_weight"]
            )


if __name__ == "__main__":
    unittest.main()
