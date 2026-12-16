import json
import tempfile
import unittest
from pathlib import Path

from scripts.train_tokenizer import train_tokenizer
from tokenizers import Tokenizer


class IndependentTokenizerTests(unittest.TestCase):
    def test_trains_exports_and_reloads_from_small_corpus(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for language, split_text in (
                ("english", "This is a small English training corpus."),
                ("indonesia", "Ini adalah korpus pelatihan bahasa Indonesia."),
                ("sunda", "Iki conto korpus Sunda."),
                ("jawa", "Iki contoh korpus basa Jawa."),
            ):
                language_dir = root / "data" / language
                language_dir.mkdir(parents=True)
                record = {
                    "language": language,
                    "text": split_text,
                }
                (language_dir / "train.jsonl").write_text(
                    json.dumps(record, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

            output = root / "tokenizer" / "v1"
            report = train_tokenizer(
                root / "data",
                output,
                vocab_size=512,
                seed=1729,
            )

            for artifact in (
                "tokenizer.json",
                "vocab.json",
                "merges.txt",
                "tokenizer_config.json",
                "tokenizer_report.json",
            ):
                self.assertTrue((output / artifact).is_file())
            loaded = Tokenizer.from_file(str(output / "tokenizer.json"))
            encoded = loaded.encode("Ini bahasa Indonesia")
            self.assertGreater(len(encoded.ids), 0)
            self.assertTrue(report["reload_and_round_trip"]["passed"])
            self.assertFalse(report["pretrained_tokenizer_loaded"])
            self.assertEqual(report["random_seed"], 1729)
            config = json.loads(
                (output / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(config["pretrained_model"])

    def test_missing_training_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaises(FileNotFoundError):
                train_tokenizer(
                    root / "missing",
                    root / "tokenizer",
                    vocab_size=512,
                    seed=1729,
                )

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            language_dir = root / "data" / "english"
            language_dir.mkdir(parents=True)
            (language_dir / "train.jsonl").write_text(
                json.dumps({"language": "english", "text": "English text"}) + "\n",
                encoding="utf-8",
            )
            output = root / "tokenizer"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                train_tokenizer(root / "data", output, 512, 1729)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
