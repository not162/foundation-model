# Pretraining protocol

The pretraining executable has no silent fallback to pretrained weights. It
loads a freshly constructed `DecoderOnlyTransformer` and optionally resumes
only from a verified local random/known-phase checkpoint.

Startup gates:

1. Profile memory and CPU immediately before training.
2. Refuse to start unless at least 2 GiB is available.
3. Refuse to start unless processed train and validation JSONL data exist.
4. Refuse to start unless the independent tokenizer exists and reloads.
5. Configure 2 PyTorch intra-op threads and 1 inter-op thread.
6. Use physical batch size 1 and gradient accumulation 16.
7. Preserve base and pilot checkpoints separately.

Run a resource check without importing the model or allocating weights:

```powershell
python -m scripts.pretrain --check-only
```

A normal run is:

```powershell
python -m scripts.pretrain --processed-data data\processed\corpus-v1\data --tokenizer 03_tokenizer\artifacts\v1\tokenizer.json --output-dir checkpoints\pretraining
```

The executable records no fabricated loss or metric. It will emit JSON gate
failure evidence and exit nonzero if a startup constraint is unmet.
