# Human document format

The only allowed primary context IDs are `general` and `indonesia`. Store
approved human documents under `datasets/<context-id>/<dataset-id>/`, together
with a `manifest.json`. Both contexts currently require `language: "id"` as
defined in `configs/research.yaml`; general knowledge is a domain, not a
separate language track.

Each JSONL document must contain:

| Field | Requirement |
| --- | --- |
| `document_id` | Stable, globally unique identifier |
| `context_id` | Exactly `general` or `indonesia`, matching its directory |
| `language` | `id`, matching the configured language policy |
| `source` | Source attribution |
| `license` | Exact verified license |
| `approval_status` | `approved` only after human review |
| `consent_status` | `granted` for human-originated content |
| `domain` | Allowed domain for the selected context |
| `quality_score` | Documented human score from 0 to 1 |
| `collection_date` | ISO date (`YYYY-MM-DD`) |
| `processing_status` | `pending` in raw input |
| `text` | Document text |

Each dataset manifest must contain `dataset_id`, `filename`, `source`,
`license`, `license_url`, `consent_status`, `approval_status`, `approved_by`,
`approval_timestamp`, `permitted_usage`, and `context_id`. Training requires a
known license, HTTPS license evidence, explicit approval/consent, and
`model_training` permission. Public accessibility is not evidence of training
rights. Missing or uncertain metadata means DENIED.

Example shape only; placeholders do not grant permission:

```json
{"document_id":"stable-source-id","context_id":"indonesia","language":"id","source":"reviewed source","license":"exact SPDX license","approval_status":"approved","consent_status":"granted","domain":"vocabulary","quality_score":0.8,"collection_date":"2026-01-01","processing_status":"pending","text":"Reviewed Indonesian text."}
```

Run the context-aware processor only after approving the dataset manifest:

```powershell
python -m scripts.process_two_contexts --input-dir datasets --output-dir data/processed/two-context-v1
```

Processing is streaming, globally deduplicates normalized documents, assigns
document-level splits, redacts detected PII/secrets, and writes audit counts
without rejected text. It cannot determine whether a license is legally
sufficient; a responsible human reviewer must verify the source terms.
