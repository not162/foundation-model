# Raw document format

Put UTF-8 JSON Lines files under `data/raw/<language>/`. Each line must be a
JSON object containing:

| Field | Requirement |
| --- | --- |
| `document_id` | Stable, globally unique source document identifier |
| `language` | One of `indonesia`, `english`, `sunda`, or `jawa`; must match its directory |
| `source` | Attribution identifying where the document came from |
| `license` | Exact license or permission terms as supplied by the source |
| `license_review_status` | Must be `approved` after a human has verified training rights |
| `license_evidence` | URL or local evidence reference used for that review |
| `domain` | Document subject/domain |
| `collection_date` | ISO date (`YYYY-MM-DD`) |
| `quality_score` | Documented human quality score from 0 to 1; do not invent one |
| `processing_status` | Must be `pending` in raw input |
| `text` | Human-generated document text |

Example shape only; this is not a training sample and does not establish
permission to use any source:

```json
{"document_id":"source-unique-id","language":"english","source":"source attribution","license":"exact terms","license_review_status":"approved","license_evidence":"https://example.invalid/terms","domain":"education","collection_date":"2026-01-01","quality_score":0.8,"processing_status":"pending","text":"Document text"}
```

The processing tool checks that license fields and review status are present;
it cannot determine whether a license is legally sufficient. A qualified
human must verify each source before setting `license_review_status` to
`approved`. Never use the example values above as actual source metadata.

Run processing only after reviewing the raw manifest:

```powershell
python -m scripts.process_corpus --input-dir data\raw --output-dir data\processed\corpus-v1
```

The output directory must not already exist. Processing is streaming and
publishes output atomically only after the run finishes. Exact normalized-text
duplicates are removed globally; near-duplicate detection and independent
language identification are not implemented yet and are reported as such.
