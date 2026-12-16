# Synthetic data stage

Synthetic samples are never mixed with human-generated corpus files for
licensing or provenance purposes. Every sample exports a separate provenance
object describing generation method, template version, seed, source file, and
review status.

```powershell
python -m scripts.generate_synthetic --output-dir datasets\synthetic\v1 --seed 1729 --count 100
```

Generated samples are controlled, deterministic templates. They are not
claims of factual validation or language expertise and must pass a downstream
human/computer validity review before any training use.
