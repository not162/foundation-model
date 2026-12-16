"""765-dimensional local embeddings and SQLite record storage."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .decoder_model import TwoMillionEmbeddingModel
from .privacy_filter import redact_sensitive_text


EMBEDDING_DIMENSION = 765


class EmbeddingRecordStore:
    def __init__(
        self,
        database_path: Path,
        model_seed: int = 1729,
        model_id: str = "foundation-mini-random-v1",
    ) -> None:
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_seed = model_seed
        self.model_id = model_id
        self.model = TwoMillionEmbeddingModel(
            embedding_dimension=EMBEDDING_DIMENSION,
            seed=model_seed,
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

    def embed_text(self, text: str) -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        with torch.no_grad():
            input_ids = self.encode_text(text)
            embedding = self.model.embed(input_ids)[0].cpu().numpy()
        return embedding.astype(np.float32, copy=False)

    def add_record(
        self,
        text: str,
        source: str = "api",
        record_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        text, _ = redact_sensitive_text(text)
        source, _ = redact_sensitive_text(source)
        embedding = self.embed_text(text)
        if record_id is None:
            digest = hashlib.sha256(
                f"{source}\x00{text}".encode("utf-8")
            ).hexdigest()
            record_id = digest
        payload = "{}" if metadata is None else (
            __import__("json").dumps(metadata, ensure_ascii=False, sort_keys=True)
        )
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
            "source": source,
            "model_id": self.model_id,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "embedding_norm": float(np.linalg.norm(embedding)),
            "created_at": created_at,
        }

    def get_record(self, record_id: str) -> dict | None:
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
        return {
            "id": row["id"],
            "source": row["source"],
            "text": redact_sensitive_text(row["text"])[0],
            "model_id": row["model_id"],
            "embedding_dimension": row["embedding_dim"],
            "metadata": __import__("json").loads(row["metadata"]),
            "created_at": row["created_at"],
        }

    def search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict]:
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        query_embedding = self.embed_text(query)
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
            candidate = np.frombuffer(row["embedding"], dtype=np.float32)
            if candidate.size != EMBEDDING_DIMENSION:
                continue
            score = float(np.dot(query_embedding, candidate))
            results.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "text": redact_sensitive_text(row["text"])[0],
                    "model_id": row["model_id"],
                    "similarity": score,
                    "metadata": __import__("json").loads(row["metadata"]),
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
