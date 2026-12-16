# Pretraining stage

This stage owns the randomly initialized decoder-only Transformer,
configuration validation, parameter/memory accounting, and the next-token
training/evaluation loop.

No pretrained weights are accepted. Any checkpoint loaded for resume must
carry a local `initialization: random` or later-phase provenance record and
must pass SHA-256 integrity verification.

Training remains blocked until:

- the environment memory gate passes,
- a processed training split with approved license metadata exists,
- the independent tokenizer exports pass reload tests,
- the random-initialized pilot run passes loss and checkpoint tests.
