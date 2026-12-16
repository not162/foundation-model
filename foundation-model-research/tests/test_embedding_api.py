import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.decoder_model import TwoMillionEmbeddingModel
from scripts.embedding_service import EMBEDDING_DIMENSION, EmbeddingRecordStore


class MiniEmbeddingTests(unittest.TestCase):
    def test_model_is_random_and_near_two_million_parameters(self):
        model = TwoMillionEmbeddingModel(seed=1729)
        parameter_count = model.trainable_parameter_count()

        self.assertFalse(model.config["pretrained_model_used"])
        self.assertEqual(model.config["initialization"], "random")
        self.assertEqual(model.embedding_dimension, EMBEDDING_DIMENSION)
        self.assertGreater(parameter_count, 1_000_000)
        self.assertLess(parameter_count, 3_000_000)

    def test_embedding_dimension_and_cosine_search(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "foundation.sqlite3"
            store = EmbeddingRecordStore(database)
            first = store.embed_text("rumah adalah bangunan untuk tempat tinggal")
            second = store.embed_text("rumah")

            self.assertEqual(first.shape, (EMBEDDING_DIMENSION,))
            self.assertEqual(second.shape, (EMBEDDING_DIMENSION,))
            self.assertAlmostEqual(float(np.linalg.norm(first)), 1.0, places=5)
            record = store.add_record(
                "rumah adalah bangunan untuk tempat tinggal",
                source="data.csv",
                record_id="csv-1",
                metadata={"license": "pending"},
            )
            results = store.search("rumah", limit=5)

            self.assertEqual(record["embedding_dimension"], 765)
            self.assertEqual(store.count(), 1)
            self.assertEqual(results[0]["id"], "csv-1")
            self.assertIn("similarity", results[0])

    def test_empty_text_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = EmbeddingRecordStore(
                Path(temporary_directory) / "foundation.sqlite3"
            )
            with self.assertRaisesRegex(ValueError, "non-empty"):
                store.embed_text("   ")


if __name__ == "__main__":
    unittest.main()
