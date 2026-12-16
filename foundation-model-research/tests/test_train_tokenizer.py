import json
import tempfile
import unittest
from pathlib import Path

from scripts.train_tokenizer import train_tokenizer
from tokenizers import Tokenizer


def _write_context(root: Path, context_id: str, split: str, text: str, index: int):
    directory = root / context_id
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "document_id": f"{context_id}-{split}-{index}",
        "context_id": context_id,
        "language": "id",
        "approval_status": "approved",
        "consent_status": "not_applicable",
        "processing_status": "processed",
        "text": text,
    }
    with (directory / f"{split}.jsonl").open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, ensure_ascii=False) + "\n")


class SharedContextTokenizerTests(unittest.TestCase):
    def test_trains_shared_tokenizer_from_approved_contexts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data = root / "data"
            for context_id, text in (
                ("general", "Matematika dan ilmu pengetahuan umum."),
                ("indonesia", "Tata bahasa dan kosakata Bahasa Indonesia."),
            ):
                for index in range(20):
                    _write_context(data, context_id, "train", f"{text} Contoh {index}.", index)
                for split in ("validation", "test"):
                    _write_context(data, context_id, split, text, 0)

            output = root / "tokenizer" / "v1"
            report = train_tokenizer(data, output, vocab_size=262, seed=1729)

            for artifact in (
                "tokenizer.json",
                "vocab.json",
                "merges.txt",
                "tokenizer_config.json",
                "tokenizer_report.json",
            ):
                self.assertTrue((output / artifact).is_file())
            loaded = Tokenizer.from_file(str(output / "tokenizer.json"))
            self.assertGreater(
                len(loaded.encode("<|context_indonesia|>\nBahasa Indonesia").ids),
                0,
            )
            self.assertTrue(report["reload_and_round_trip"]["passed"])
            self.assertFalse(report["pretrained_tokenizer_loaded"])
            self.assertEqual(report["random_seed"], 1729)
            self.assertEqual(set(report["context_metrics"]), {"general", "indonesia"})
            self.assertEqual(
                report["training_files"],
                ["general/train.jsonl", "indonesia/train.jsonl"],
            )
            self.assertNotIn("input_directory", report)
            config = json.loads(
                (output / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(config["pretrained_model"])
            self.assertEqual(config["tokenizer_version"], "two-context-bpe-v1")

    def test_unapproved_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _write_context(root / "data", "general", "train", "Korpus umum.", 0)
            path = root / "data" / "general" / "train.jsonl"
            record = json.loads(path.read_text(encoding="utf-8"))
            record["approval_status"] = "denied"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            with self.assertRaises(PermissionError):
                train_tokenizer(root / "data", root / "tokenizer", 262, 1729)

    def test_missing_training_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaises(FileNotFoundError):
                train_tokenizer(root / "missing", root / "tokenizer", 262, 1729)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _write_context(root / "data", "general", "train", "Korpus umum.", 0)
            output = root / "tokenizer"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                train_tokenizer(root / "data", output, 262, 1729)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
