"""765-dimensional local embeddings and SQLite record storage."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .decoder_model import TwoMillionEmbeddingModel
from .context_policy import validate_context_id
from .privacy_filter import redact_sensitive_text, safe_log_message


EMBEDDING_DIMENSION = 765


class EmbeddingRecordStore:
    def __init__(
        self,
        database_path: Path,
        model_seed: int = 1729,
        model_id: str = "foundation-mini-two-context-v1",
        tokenizer: Any | None = None,
        context_length: int = 256,
        model: TwoMillionEmbeddingModel | None = None,
    ) -> None:
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_seed = model_seed
        self.model_id = model_id
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.model = model or TwoMillionEmbeddingModel(
            embedding_dimension=EMBEDDING_DIMENSION, seed=model_seed
        )
        self.model.eval()
        self.lock = threading.RLock()
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        connection = self._connect()
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_records_created_at "
                "ON records(created_at)"
            )
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def encode_text(text: str, context_length: int = 256) -> torch.Tensor:
        """UTF-8 byte fallback independent of any pretrained tokenizer."""
        values = [byte % 128 for byte in text.encode("utf-8")[:context_length]]
        if not values:
            values = [0]
        return torch.tensor(values, dtype=torch.long).unsqueeze(0)

    def embed_text(self, text: str, context_id: str = "general") -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        context_id = validate_context_id(context_id)
        if self.tokenizer is None:
            input_ids = self.encode_text(text, self.context_length)
        else:
            encoded = self.tokenizer.encode(
                f"<|context_{context_id}|>\n{text}"
            )
            if not encoded.ids:
                raise ValueError("text produced no tokenizer tokens")
            if len(encoded.ids) > self.context_length:
                raise ValueError(
                    f"text exceeds the maximum of {self.context_length} tokens"
                )
            input_ids = torch.tensor(encoded.ids, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            embedding = self.model.embed(input_ids)[0].cpu().numpy()
        return embedding.astype(np.float32, copy=False)

    def add_record(
        self,
        text: str,
        source: str = "api",
        record_id: str | None = None,
        metadata: dict | None = None,
        context_id: str = "general",
    ) -> dict:
        context_id = validate_context_id(context_id)
        text, _ = redact_sensitive_text(text)
        source = safe_log_message(source)
        embedding = self.embed_text(text, context_id)
        metadata = dict(metadata or {})
        metadata["context_id"] = context_id
        if record_id is None:
            digest = hashlib.sha256(
                f"{source}\x00{text}".encode("utf-8")
            ).hexdigest()
            record_id = digest
        safe_metadata = _public_metadata(metadata or {})
        payload = json.dumps(safe_metadata, ensure_ascii=False, sort_keys=True)
        created_at = datetime.now(timezone.utc).isoformat()
        with self.lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO records
                    (id, source, text, model_id, embedding_dim, embedding, metadata, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record_id,
                        source,
                        text,
                        self.model_id,
                        EMBEDDING_DIMENSION,
                        embedding.tobytes(),
                        payload,
                        created_at,
                    ),
                )
                connection.commit()
            finally:
                connection.close()
        return {
            "id": record_id,
            "source": safe_log_message(source),
            "model_id": self.model_id,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "embedding_norm": float(np.linalg.norm(embedding)),
            "created_at": created_at,
        }

    def get_record(self, record_id: str, context_id: str = "general") -> dict | None:
        context_id = validate_context_id(context_id)
        with self.lock:
            connection = self._connect()
            try:
                row = connection.execute(
                    "SELECT * FROM records WHERE id = ?",
                    (record_id,),
                ).fetchone()
            finally:
                connection.close()
        if row is None:
            return None
        metadata = _public_metadata(json.loads(row["metadata"]))
        if metadata.get("context_id", "general") != context_id:
            return None
        return {
            "id": row["id"],
            "source": safe_log_message(row["source"]),
            "text": redact_sensitive_text(row["text"])[0],
            "model_id": row["model_id"],
            "embedding_dimension": row["embedding_dim"],
            "metadata": metadata,
            "created_at": row["created_at"],
        }

    def search(
        self,
        query: str,
        limit: int = 10,
        context_id: str = "general",
    ) -> list[dict]:
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        context_id = validate_context_id(context_id)
        query_embedding = self.embed_text(query, context_id)
        with self.lock:
            connection = self._connect()
            try:
                rows = connection.execute(
                    "SELECT id, source, text, model_id, embedding_dim, "
                    "embedding, metadata, created_at FROM records"
                ).fetchall()
            finally:
                connection.close()
        results: list[dict] = []
        for row in rows:
            metadata = _public_metadata(json.loads(row["metadata"]))
            if metadata.get("context_id", "general") != context_id:
                continue
            candidate = np.frombuffer(row["embedding"], dtype=np.float32)
            if candidate.size != EMBEDDING_DIMENSION:
                continue
            score = float(np.dot(query_embedding, candidate))
            results.append(
                {
                    "id": row["id"],
                    "source": safe_log_message(row["source"]),
                    "text": redact_sensitive_text(row["text"])[0],
                    "model_id": row["model_id"],
                    "similarity": score,
                    "metadata": metadata,
                    "created_at": row["created_at"],
                }
            )
        results.sort(key=lambda item: item["similarity"], reverse=True)
        return results[:limit]

    def count(self) -> int:
        connection = self._connect()
        try:
            return int(connection.execute("SELECT COUNT(*) FROM records").fetchone()[0])
        finally:
            connection.close()

    def generate(
        self, prompt: str, context_id: str, max_new_tokens: int = 64
    ) -> str:
        if self.tokenizer is None:
            raise RuntimeError("approved tokenizer is required for generation")
        context_id = validate_context_id(context_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if max_new_tokens < 1 or max_new_tokens > 128:
            raise ValueError("max_new_tokens must be between 1 and 128")
        input_ids = self.tokenizer.encode(
            f"<|context_{context_id}|>\n{prompt}"
        ).ids
        if len(input_ids) > self.context_length:
            raise ValueError(
                f"prompt exceeds the maximum of {self.context_length} tokens"
            )
        generated: list[int] = []
        self.model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                current = torch.tensor(
                    [input_ids + generated], dtype=torch.long
                )
                logits, _ = self.model(current)
                next_token = int(torch.argmax(logits[0, -1]).item())
                if next_token == self.tokenizer.token_to_id("<eos>"):
                    break
                generated.append(next_token)
                if len(input_ids) + len(generated) >= self.context_length:
                    break
        output = self.tokenizer.decode(generated, skip_special_tokens=True)
        return redact_sensitive_text(output)[0]


def _public_metadata(metadata: dict[str, Any]) -> dict[str, str]:
    allowed = {
        "approval_status",
        "consent_status",
        "context_id",
        "domain",
        "language",
        "license",
    }
    if not isinstance(metadata, dict):
        return {}
    safe: dict[str, str] = {}
    for key in allowed.intersection(metadata):
        value = metadata[key]
        if not isinstance(value, str) or len(value) > 128:
            continue
        cleaned, labels = redact_sensitive_text(value)
        if labels or safe_log_message(cleaned) != cleaned:
            continue
        if key == "context_id" and cleaned not in {"general", "indonesia"}:
            continue
        safe[key] = cleaned
    return safe
