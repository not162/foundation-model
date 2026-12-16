# Two-context research protocol

## Scope and invariants

The only primary data contexts are `general` and `indonesia`. Both use
Indonesian-language samples under `configs/research.yaml`; general knowledge is
a domain in `general`, not a separate language track. A single randomly
initialized decoder-only Transformer is shared by the two contexts. Its
embedding dimension is exactly 765, with 15 heads of 51 dimensions. No
pretrained model/tokenizer weights or external inference services are used.

## Data admission and processing

Place each dataset under `datasets/<context>/<dataset-id>/`, with a
`manifest.json` and its manifest-named JSONL file. The manifest must include
every required field in the central configuration. Human and CSV data require
a known license, HTTPS license evidence, explicit consent and approval, a named
approver, timestamp, and `model_training` permission. Default admission is
denied. Synthetic seed data has separate provenance and does not establish
human linguistic quality. Pending CSV rows are never copied to training or
staging JSONL; the staging report contains only counts and a file hash.

Run the pipeline in order:

```powershell
python -m scripts.context_data_builder
python -m scripts.process_two_contexts
python -m scripts.train_tokenizer --input-dir data/processed/two-context-v1 --output-dir 03_tokenizer/artifacts/v1
python -m scripts.pretrain --check-only
```

Processing validates context/language metadata, approval, consent, licensing,
domain, and required document fields; normalizes Unicode/text; redacts
detected PII/secrets; globally deduplicates; and assigns deterministic
document-level splits. Audit output contains dataset hashes, decisions, and
counts, not rejected text. The shared tokenizer reads only approved train
splits and prepends one of two dedicated context tokens.

## Model, experiments, and measurements

The configured model has one layer, tied embeddings, a 262-token byte-level
BPE vocabulary with two context markers, and a 24-wide SwiGLU bottleneck.
`reports/parameter_report.json` records the analytical parameter count; tests
compare it against a real model instance. The FP32 AdamW `16P` persistent
memory estimate and activation/attention estimates exclude Python, PyTorch
allocator, and operating-system overhead. Training FLOPs use `6PT`; effective
tokens use optimizer steps × batch size × accumulation × sequence length.
These are estimates, not measured hardware counters.

Use separate output directories and checkpoints for `general_focused`,
`indonesia_focused`, and `combined_balanced` runs. Balanced sampling is only
an initial condition. Track loss by context and compare held-out benchmark
results before making claims about transfer or forgetting. Mixed-context
sampling is a replay mechanism, not proof that catastrophic forgetting is
solved.

SFT, DPO, and RL data gates require approved, consented, context-labelled
records. Those phases remain blocked until sufficient reviewed examples exist.
Benchmark suites are synthetic starter cases; no score is claimed until an
actual verified checkpoint is evaluated.

## Privacy and limitations

PII/secret detection is heuristic and does not guarantee de-identification or
prevent memorization/extraction. Audit reports omit rejected contents. The
Rust gateway requires an API key and enforces request-size, generation-length,
and per-minute limits. Deployment is disabled until a trained checkpoint has
verified provenance/hash and explicit deployment approval. The existing
`data.csv` audit is denied and it is not eligible for training.

## Current execution record

The deterministic seed builder produced 600 unique synthetic records for each
context. The latest approved-data audit reports 548/25/27 train/validation/test
records for `general` and 540/33/27 for `indonesia`; global exact-duplicate
removal rejected none. A single shared 262-token byte-level BPE tokenizer was
trained from the two approved train splits, reloaded, and round-trip checked.
Its report is `03_tokenizer/artifacts/v1/tokenizer_report.json`.

Pretraining has not started. The last environment profile measured about
1.18 GiB of available RAM, below the configured 2 GiB safety floor, and
`python -m scripts.pretrain --check-only` failed closed for that reason. No
optimizer step, trained checkpoint, checkpoint promotion, benchmark score, or
deployment is claimed. Re-profile memory before a later attempt; do not lower
the safety floor to force training on a shared machine.
