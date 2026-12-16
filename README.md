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
- 128-vocabulary byte fallback
- 64-dimensional SwiGLU bottleneck
- RoPE
- RMSNorm
- 2,587,995 trainable parameters
- No pretrained checkpoint dependency

## Rust API gateway

The Rust service is the public ingress gateway. It proxies approved requests
to the Python model API and requires:

1. `FOUNDATION_CHECKPOINT_APPROVED=true`
2. `FOUNDATION_CHECKPOINT_SHA256` matching the checkpoint file
3. `FOUNDATION_CHECKPOINT` naming the local checkpoint

Optional `RUST_API_KEY` enables `x-api-key` authentication.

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

## Data governance

The local `data.csv` source is not copied into this public repository. Public
availability is not permission to train. The mandatory approval metadata
includes source, exact license, license URL, consent, approval status,
approved-by identity, approval timestamp, and permitted usage.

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
