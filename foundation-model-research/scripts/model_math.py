"""Programmatically verifiable Transformer parameter and resource formulas."""

from __future__ import annotations

import math
from typing import Any


def estimate_model_parameters(
    vocab_size: int,
    context_length: int,
    layers: int,
    hidden_size: int,
    attention_heads: int,
    intermediate_size: int | None = None,
    tie_embeddings: bool = True,
) -> dict[str, int]:
    if min(vocab_size, context_length, layers, hidden_size, attention_heads) <= 0:
        raise ValueError("model dimensions must be positive")
    if hidden_size % attention_heads != 0:
        raise ValueError("hidden_size must be divisible by attention_heads")
    if intermediate_size is None:
        intermediate_size = int(8 * hidden_size / 3)
        intermediate_size = 64 * math.ceil(intermediate_size / 64)

    embedding = vocab_size * hidden_size
    attention = 4 * hidden_size * hidden_size
    swiglu = 3 * hidden_size * intermediate_size
    norms = 2 * hidden_size
    block = attention + swiglu + norms
    lm_head = 0 if tie_embeddings else vocab_size * hidden_size
    trainable = embedding + layers * block + hidden_size + lm_head
    return {
        "embedding": embedding,
        "lm_head": lm_head,
        "attention_per_layer": attention,
        "swiglu_per_layer": swiglu,
        "norms_per_layer": norms,
        "block_per_layer": block,
        "final_norm": hidden_size,
        "intermediate_size": intermediate_size,
        "trainable": trainable,
    }


def estimate_training_memory(
    parameter_count: int,
    batch_size: int,
    sequence_length: int,
    hidden_size: int,
    attention_heads: int,
    layers: int,
    bytes_per_element: int = 4,
) -> dict[str, Any]:
    if min(parameter_count, batch_size, sequence_length, hidden_size, attention_heads, layers) <= 0:
        raise ValueError("memory dimensions must be positive")
    weights = parameter_count * bytes_per_element
    gradients = parameter_count * bytes_per_element
    adamw_states = parameter_count * 2 * bytes_per_element
    persistent = weights + gradients + adamw_states
    head_dim = hidden_size // attention_heads
    attention_buffer = (
        batch_size
        * attention_heads
        * sequence_length
        * sequence_length
        * bytes_per_element
        * layers
    )
    activation_per_layer = (
        batch_size
        * sequence_length
        * hidden_size
        * 8
        * bytes_per_element
    )
    activation = activation_per_layer * layers
    return {
        "weights_bytes": weights,
        "gradients_bytes": gradients,
        "adamw_states_bytes": adamw_states,
        "persistent_fp32_bytes": persistent,
        "attention_buffer_fp32_bytes": attention_buffer,
        "estimated_activation_fp32_bytes": activation,
        "estimated_basic_plus_activations_bytes": persistent
        + attention_buffer
        + activation,
        "head_dim": head_dim,
    }


def training_tokens(
    optimizer_steps: int,
    batch_size: int,
    gradient_accumulation: int,
    sequence_length: int,
) -> int:
    if min(optimizer_steps, batch_size, gradient_accumulation, sequence_length) < 0:
        raise ValueError("training token values must be non-negative")
    return optimizer_steps * batch_size * gradient_accumulation * sequence_length


def dense_transformer_training_flops(
    parameter_count: int,
    training_tokens: int,
) -> int:
    if parameter_count < 0 or training_tokens < 0:
        raise ValueError("FLOPs inputs must be non-negative")
    return 6 * parameter_count * training_tokens


def perplexity_from_loss(validation_loss: float) -> float:
    if not math.isfinite(validation_loss):
        raise ValueError("validation loss must be finite")
    if validation_loss < 0:
        raise ValueError("cross-entropy loss cannot be negative")
    return math.exp(validation_loss)


def generalization_gap(training_loss: float, validation_loss: float) -> float:
    if not math.isfinite(training_loss) or not math.isfinite(validation_loss):
        raise ValueError("loss values must be finite")
    return validation_loss - training_loss
