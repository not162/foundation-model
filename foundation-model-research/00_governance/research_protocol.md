# Research protocol

## Objective

Build and evaluate a small multilingual decoder-only language model whose
weights are initialized randomly and trained only on locally prepared,
appropriately licensed text. Work proceeds in gated phases; no capability,
metric, or completed phase is assumed without recorded evidence.

## Research hypotheses

1. A tokenizer trained on an attributable multilingual corpus can represent
   Indonesian, English, Sundanese, and Javanese with measurable coverage.
2. A small decoder-only Transformer trained from random initialization can
   learn next-token regularities from a sufficiently large, clean corpus.
3. Replay data can reduce degradation on general-language validation sets
   during later domain-specific training.
4. Instruction tuning or preference optimization may improve selected
   evaluation measures, but may also regress other measures and must be
   compared against preserved checkpoints.

These are hypotheses to test, not results.

## Data acceptance and provenance

- Store raw sources separately by language under `data/raw/`.
- Record document ID, language, source, exact license, domain, collection date,
  quality score, and processing status for every admitted document.
- Never infer a license from public accessibility; exclude sources whose
  training permissions cannot be verified.
- Keep synthetic and human-generated samples distinguishable and record
  generation provenance for every synthetic sample.
- Split by document before creating training examples. Keep a manifest of
  split assignments and deduplication decisions.
- Do not put personal or sensitive material into datasets without an
  appropriate lawful basis and documented consent.

## Reproducibility and experiment registry

Every run must have a unique experiment ID and record its timestamp, source
revision, model and training configuration, dataset manifest/version, random
seed, software versions, hardware profile, metrics, and checkpoint paths.
Record the exact command used to start the run. Preserve prior checkpoints;
never overwrite the baseline checkpoint when creating a later phase.

Use explicit seeds for Python, NumPy, and PyTorch when those libraries are
used. Document nondeterministic operations and hardware-dependent differences.
Keep raw data, processed data, tokenizer files, model checkpoints, logs, and
reports in separate locations.

## Phase gates

1. **Environment and governance:** record machine constraints, storage, and
   available data; define the resource floor and provenance rules.
2. **Data intake and processing:** admit only licensed sources, validate
   metadata, clean and deduplicate, then split at document level.
3. **Tokenizer:** train from the accepted training split only; measure
   multilingual coverage and fragmentation.
4. **Model and pilot:** verify parameter and memory calculations; run unit
   tests and a short pilot only if the environment resource gate passes.
5. **Pretraining and later phases:** preserve and evaluate checkpoints at
   every transition; stop on unresolved integrity, safety, or resource
   failures.
6. **Export and deployment:** verify checkpoint integrity and local inference
   behavior before calling the model deployable.

## Current limitations

The inspected workspace has no dataset or project files. The inspected host
has approximately 0.5 GiB of free RAM, below the configured training safety
floor. Therefore no corpus, tokenizer, model, training run, or benchmark has
been produced. This protocol records plans only and must not be presented as
experimental evidence.
