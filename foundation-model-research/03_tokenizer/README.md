# Independent tokenizer stage

Train a fresh Byte-Level BPE tokenizer from JSONL documents in a processed
corpus. The script intentionally uses only the corpus `train` split and
never loads a pretrained tokenizer.

```powershell
python -m scripts.train_tokenizer ^
  --input-dir data\processed\corpus-v1\data ^
  --output-dir 03_tokenizer\artifacts\v1 ^
  --vocab-size 8192 ^
  --seed 1729
```

The output is atomic. Existing output directories are not overwritten.

Artifacts:

- `tokenizer.json`
- `vocab.json`
- `merges.txt`
- `tokenizer_config.json`
- `tokenizer_report.json`

No tokenizer is valid for training unless the corpus, license, split, and
exported tokenizer configuration are recorded and the artifacts pass reload
and round-trip tests.
