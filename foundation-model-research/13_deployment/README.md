# Local and Vercel-ready deployment

The API is FastAPI-based and stores embeddings locally in SQLite. It does not
use pretrained weights or external AI inference APIs.

Run locally:

```powershell
python -m uvicorn scripts.api:app --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /health`
- `POST /v1/embeddings`
- `POST /v1/records`
- `GET /v1/records/{record_id}`
- `POST /v1/search`

For Vercel, the SQLite file is ephemeral unless backed by persistent storage.
Production deployment should use Neon Postgres, object storage, or another
persistent database and a blob/vector column; do not assume Vercel filesystem
writes survive across deployments or instances.

The API's random mini model has not been trained. Embeddings are valid as
deterministic runtime vectors only and must not be presented as semantic
quality until independently trained and benchmarked.
