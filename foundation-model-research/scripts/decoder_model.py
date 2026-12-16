"""Randomly initialized decoder-only Transformer for local CPU experiments."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, values: Tensor) -> Tensor:
        normalized = values * torch.rsqrt(
            values.pow(2).mean(dim=-1, keepdim=True) + self.epsilon
        )
        return normalized * self.weight


def build_rope(
    head_dim: int,
    context_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    positions = torch.arange(context_length, device=device, dtype=dtype)
    rotary_dim = head_dim if head_dim % 2 == 0 else head_dim - 1
    inverse_frequencies = 1.0 / (
        10000 ** (
            torch.arange(0, rotary_dim, 2, device=device, dtype=dtype)
            / rotary_dim
        )
    )
    angles = positions[:, None] * inverse_frequencies[None, :]
    return angles.cos(), angles.sin()


def apply_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    sequence_length = values.shape[1]
    head_dim = values.shape[2]
    rotary_dim = head_dim if head_dim % 2 == 0 else head_dim - 1
    cos = cos[:sequence_length, :].view(1, sequence_length, rotary_dim // 2)
    sin = sin[:sequence_length, :].view(1, sequence_length, rotary_dim // 2)
    even = values[..., :rotary_dim:2]
    odd = values[..., 1:rotary_dim:2]
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    rotated_pairs = torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)
    if rotary_dim == head_dim:
        return rotated_pairs
    return torch.cat((rotated_pairs, values[..., rotary_dim:]), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        attention_heads: int,
        context_length: int,
    ) -> None:
        super().__init__()
        if hidden_size % attention_heads != 0:
            raise ValueError("hidden_size must be divisible by attention_heads")
        self.hidden_size = hidden_size
        self.attention_heads = attention_heads
        self.head_dim = hidden_size // attention_heads
        self.context_length = context_length
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, hidden_size, bias=False)
        cos, sin = build_rope(self.head_dim, context_length, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, values: Tensor) -> Tensor:
        batch_size, sequence_length, hidden_size = values.shape
        if sequence_length > self.context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context "
                f"length {self.context_length}"
            )
        qkv = self.qkv(values)
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.view(
            batch_size, sequence_length, self.attention_heads, self.head_dim
        ).transpose(1, 2)
        key = key.view(
            batch_size, sequence_length, self.attention_heads, self.head_dim
        ).transpose(1, 2)
        value = value.view(
            batch_size, sequence_length, self.attention_heads, self.head_dim
        ).transpose(1, 2)

        cos = self.rope_cos.to(dtype=query.dtype, device=query.device)
        sin = self.rope_sin.to(dtype=query.dtype, device=query.device)
        query = apply_rope(
            query.reshape(
                batch_size * self.attention_heads,
                sequence_length,
                self.head_dim,
            ),
            cos,
            sin,
        ).view(batch_size, self.attention_heads, sequence_length, self.head_dim)
        key = apply_rope(
            key.reshape(
                batch_size * self.attention_heads,
                sequence_length,
                self.head_dim,
            ),
            cos,
            sin,
        ).view(batch_size, self.attention_heads, sequence_length, self.head_dim)

        attention = F.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
            dropout_p=0.0,
        )
        attention = attention.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, hidden_size
        )
        return self.output(attention)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, values: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(values)) * self.up(values))


class DecoderBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        attention_heads: int,
        intermediate_size: int,
        context_length: int,
    ) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(hidden_size)
        self.attention = CausalSelfAttention(
            hidden_size,
            attention_heads,
            context_length,
        )
        self.feed_forward_norm = RMSNorm(hidden_size)
        self.feed_forward = SwiGLU(hidden_size, intermediate_size)

    def forward(self, values: Tensor) -> Tensor:
        values = values + self.attention(self.attention_norm(values))
        values = values + self.feed_forward(self.feed_forward_norm(values))
        return values


class DecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        layers: int,
        hidden_size: int,
        attention_heads: int,
        intermediate_size: int | None = None,
        tie_embeddings: bool = True,
    ) -> None:
        super().__init__()
        if vocab_size <= 0 or context_length <= 0 or layers <= 0:
            raise ValueError("vocab_size, context_length, and layers must be positive")
        if hidden_size % attention_heads != 0:
            raise ValueError("hidden_size must be divisible by attention_heads")
        if intermediate_size is None:
            intermediate_size = int(8 * hidden_size / 3)
            intermediate_size = 64 * math.ceil(intermediate_size / 64)
        self.config: dict[str, Any] = {
            "vocab_size": vocab_size,
            "context_length": context_length,
            "layers": layers,
            "hidden_size": hidden_size,
            "attention_heads": attention_heads,
            "head_dim": hidden_size // attention_heads,
            "intermediate_size": intermediate_size,
            "tie_embeddings": tie_embeddings,
            "position_encoding": "rope",
            "normalization": "rmsnorm",
            "activation": "swiglu",
            "output": "next_token_prediction",
            "initialization": "random",
        }
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    hidden_size,
                    attention_heads,
                    intermediate_size,
                    context_length,
                )
                for _ in range(layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config["context_length"]:
            raise ValueError("input_ids exceed configured context length")
        values = self.token_embedding(input_ids)
        for block in self.blocks:
            values = block(values)
        logits = self.lm_head(self.final_norm(values))
        loss = None
        if labels is not None:
            if labels.shape != logits.shape[:-1]:
                raise ValueError("labels must have shape [batch, sequence]")
            if torch.all(labels == -100):
                loss = logits.sum() * 0.0
            else:
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
        return logits, loss

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


class TwoMillionEmbeddingModel(nn.Module):
    """Random decoder-only model targeted at 2M parameters with a 765-D core."""

    def __init__(
        self,
        vocab_size: int = 262,
        context_length: int = 256,
        hidden_size: int = 765,
        attention_heads: int = 15,
        embedding_dimension: int = 765,
        intermediate_size: int = 24,
        seed: int = 1729,
    ) -> None:
        super().__init__()
        if embedding_dimension != 765:
            raise ValueError("embedding_dimension must remain exactly 765")
        if hidden_size != embedding_dimension:
            raise ValueError("hidden_size must equal embedding_dimension")
        if embedding_dimension % attention_heads != 0:
            raise ValueError("embedding_dimension must be divisible by attention_heads")
        if (embedding_dimension // attention_heads) != 51:
            raise ValueError("765-dimensional attention must use head dimension 51")
        torch.manual_seed(seed)
        self.hidden_model = DecoderOnlyTransformer(
            vocab_size=vocab_size,
            context_length=context_length,
            layers=1,
            hidden_size=hidden_size,
            attention_heads=attention_heads,
            intermediate_size=intermediate_size,
            tie_embeddings=True,
        )
        self.embedding_dimension = embedding_dimension
        self.config = {
            "architecture": "decoder_only_transformer",
            "vocab_size": vocab_size,
            "context_length": context_length,
            "layers": 1,
            "hidden_size": hidden_size,
            "attention_heads": attention_heads,
            "head_dim": hidden_size // attention_heads,
            "intermediate_size": intermediate_size,
            "embedding_dimension": embedding_dimension,
            "tie_embeddings": True,
            "pretrained_model_used": False,
            "initialization": "random",
            "random_seed": seed,
        }

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        logits, loss = self.hidden_model(input_ids, labels)
        return logits, loss

    def embed(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        values = self.hidden_model.token_embedding(input_ids)
        for block in self.hidden_model.blocks:
            values = block(values)
        values = self.hidden_model.final_norm(values)
        pooled = values.mean(dim=1)
        embedding = pooled
        embedding = F.normalize(embedding, p=2, dim=-1)
        return embedding

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
