# Synthetic data stage

Synthetic samples are never mixed with human-generated corpus files for
licensing or provenance purposes. Every sample exports a separate provenance
object describing generation method, template version, seed, source file, and
review status.

```powershell
python -m scripts.generate_synthetic --output-dir datasets\synthetic\v1 --seed 1729 --count 100
```

The two-context builder creates 600 deterministic Indonesian seed records for
each configured context and records project-generated provenance in the
dataset manifest. Its CC0 approval permits controlled pipeline and training
experiments, but these templates are not reviewed human corpora and do not
establish factual accuracy, language expertise, or model quality. Any quality
claim requires separate human/computer validation. Do not mix these records
with human-source data or use them to bypass CSV licensing and consent gates.
