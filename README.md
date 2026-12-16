# Foundation Model Mini

This repository contains a random-initialized, text-only mini foundation-model
implementation. It includes a Python model/API, a Rust Axum API gateway,
Docker Compose, GitHub Actions CI, and Vercel configuration.

## Architecture

- Decoder-only Transformer
- Random initialization
- 765 hidden and embedding dimensions
- 15 attention heads
- 51 dimensions per head
- exactly two contexts: `general` and `indonesia`
- Indonesian-only approved language policy for both contexts
- 262-token locally trained byte-level BPE, including two context markers
- 24-dimensional SwiGLU bottleneck
- RoPE
- RMSNorm
- 2,598,705 trainable parameters (within 30% of the 2M target)
- No pretrained checkpoint dependency

The parameter calculation is in
[parameter_report.json](foundation-model-research/reports/parameter_report.json).
Training and tokenizer creation are gated by dataset approval and hardware
availability. The current workspace has 600 approved synthetic seed records
per context and a freshly trained 262-token shared tokenizer. Pretraining is
blocked because available RAM was below the configured 2 GiB safety floor;
the repository does not contain a trained checkpoint.

## Rust API gateway

The Rust service is the public ingress gateway. It proxies approved requests
to the Python model API and requires:

1. `FOUNDATION_CHECKPOINT_APPROVED=true`
2. `FOUNDATION_CHECKPOINT_SHA256` matching the checkpoint file
3. `FOUNDATION_CHECKPOINT` naming the local checkpoint
4. `RUST_API_KEY` for protected endpoints

Protected endpoints require `x-api-key`; the gateway also enforces request
body and per-minute limits. The Python backend verifies the checkpoint and its
paired tokenizer hash/version/config before loading either artifact.

No inference checkpoint is published in this repository. The API must remain
deployed in degraded mode until an explicitly approved local checkpoint exists.

## Run locally

```powershell
docker compose up --build
```

Rust only:

```powershell
cd rust-api
cargo run
```

Python only:

```powershell
python -m uvicorn scripts.api:app --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /health`
- `POST /v1/embeddings`
- `POST /v1/records`
- `GET /v1/records/{record_id}`
- `POST /v1/search`
- `POST /v1/generate`

Inference requests select `context_id` as either `general` or `indonesia`.

## Data governance

The local `data.csv` source is not copied into this public repository. Public
availability is not permission to train. The mandatory approval metadata
includes source, exact license, license URL, consent, approval status,
approved-by identity, approval timestamp, permitted usage, and context ID.
Unapproved CSV staging writes only a hash/count report, never CSV row text.

## Two-context pipeline

From `foundation-model-research`:

```powershell
python -m scripts.context_data_builder
python -m scripts.process_two_contexts
python -m scripts.train_tokenizer --input-dir data/processed/two-context-v1 --output-dir 03_tokenizer/artifacts/v1
python -m scripts.pretrain --check-only
```

The available synthetic seed data is not a substitute for reviewed human
corpora or evidence of model quality. Pretraining must pass the configured
runtime memory gate. SFT, DPO, RL, and deployment remain gated until their
approved data and verified checkpoint prerequisites exist. Read
[the research protocol](foundation-model-research/00_governance/research_protocol.md)
before running experiments.

## Optional MCP search acquisition

Search is disabled by default. Set `MCP_SEARCH_COMMAND` to an MCP server command
that exposes a search/query tool, then run:

```powershell
cd foundation-model-research
python -m scripts.mcp_search_adapter --query "licensed Indonesian educational text" --limit 10 --output reports/mcp_search.json
```

MCP search is for data acquisition and source discovery only. It is not used
by model inference, API responses, or training without source/license
provenance and approval.

## Verification

```powershell
python -m unittest discover -s foundation-model-research/tests -v
cargo test --manifest-path rust-api/Cargo.toml
```

The Python implementation and Rust gateway include privacy redaction,
checkpoint verification, input limits, API-key support, and safe default
denial. They do not guarantee complete prevention of memorization or extraction.
