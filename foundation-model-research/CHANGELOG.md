# Implementation changelog

## Consistency update

- Enforced exact text embedding dimension 765.
- Enforced hidden dimension 765, 15 attention heads, and 51 dimensions per head.
- Updated the approximately 2-million trainable parameter mini model to a byte
  vocabulary of 128 and a 64-dimensional SwiGLU bottleneck.
- Added odd-head-dimension support for RoPE.
- Added model forward-pass and backpropagation validation.
- Added mandatory CSV license, consent, approval, usage, and provenance gate.
- Added PII, secret, credential, and filesystem-path redaction.
- Changed API startup behavior so local inference requires an explicitly
  approved, locally generated checkpoint.
- Added checkpoint hash and model-config consistency checks.
- Added Vercel adapter and local FastAPI endpoints.
- Preserved the existing random-only/no-pretrained-weight policy.
