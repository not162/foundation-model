"""Local FastAPI for 765-dimensional embeddings and data ingestion."""

from __future__ import annotations

import os
import json
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .checkpoint_utils import verify_checkpoint
from .decoder_model import TwoMillionEmbeddingModel
from .embedding_service import EMBEDDING_DIMENSION, EmbeddingRecordStore


class EmbeddingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=16384)


class RecordRequest(BaseModel):
    text: str = Field(min_length=1, max_length=16384)
    source: str = Field(default="api", min_length=1, max_length=256)
    record_id: str | None = None
    metadata: dict = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=16384)
    limit: int = Field(default=10, ge=1, le=100)


DATABASE_PATH = Path(
    os.environ.get(
        "FOUNDATION_DATABASE",
        str(
            Path("/tmp/foundation.sqlite3")
            if os.environ.get("VERCEL")
            else Path(__file__).resolve().parents[1] / "data" / "foundation.sqlite3"
        ),
    )
)

store: EmbeddingRecordStore | None = None
store_lock = None
app = FastAPI(
    title="Random Foundation Mini API",
    version="1.0.0",
)


def get_approved_store() -> EmbeddingRecordStore:
    global store
    if store is not None:
        return store
    checkpoint_value = os.environ.get("FOUNDATION_CHECKPOINT")
    if not checkpoint_value:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "no_valid_approved_checkpoint",
                "message": "Set FOUNDATION_CHECKPOINT to an approved local checkpoint.",
            },
        )
    checkpoint_path = Path(checkpoint_value)
    try:
        verification = verify_checkpoint(checkpoint_path)
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "invalid_checkpoint",
                "message": str(error),
            },
        ) from error
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        state.get("approved_for_deployment") is not True
        or state.get("pretrained_model_used") is not False
        or state.get("initialization") != "random"
    ):
        raise HTTPException(
            status_code=503,
            detail={
                "error": "checkpoint_not_approved",
                "message": "Checkpoint is not explicitly approved for deployment.",
            },
        )
    model_config = state.get("model_config")
    expected = {
        "vocab_size": 128,
        "context_length": 256,
        "layers": 1,
        "hidden_size": 765,
        "attention_heads": 15,
        "head_dim": 51,
        "intermediate_size": 64,
        "embedding_dimension": 765,
        "tie_embeddings": True,
        "pretrained_model_used": False,
        "initialization": "random",
    }
    if not isinstance(model_config, dict) or any(
        model_config.get(key) != value for key, value in expected.items()
    ):
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_config_mismatch",
                "message": "Checkpoint configuration does not match the 765-dimension mini model.",
            },
        )
    model = TwoMillionEmbeddingModel(
        vocab_size=128,
        context_length=256,
        hidden_size=765,
        attention_heads=15,
        embedding_dimension=765,
        intermediate_size=64,
        seed=int(state.get("seed", 1729)),
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    store_instance = EmbeddingRecordStore(DATABASE_PATH)
    store_instance.model = model
    store_instance.model_id = str(state.get("model_id", "foundation-mini-random-v1"))
    store = store_instance
    return store


@app.get("/health")
def health() -> dict:
    try:
        approved_store = get_approved_store()
    except HTTPException as error:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "degraded",
                "error": error.detail,
            },
        ) from error
    return {
        "status": "ok",
        "model_id": approved_store.model_id,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "pretrained_model_used": False,
        "checkpoint_verified": True,
        "record_count": approved_store.count(),
    }


@app.post("/v1/embeddings")
def create_embedding(request: EmbeddingRequest) -> dict:
    approved_store = get_approved_store()
    embedding = approved_store.embed_text(request.text)
    return {
        "model_id": approved_store.model_id,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embedding": embedding.tolist(),
        "pretrained_model_used": False,
    }


@app.post("/v1/records")
def create_record(request: RecordRequest) -> dict:
    try:
        approved_store = get_approved_store()
        return approved_store.add_record(
            text=request.text,
            source=request.source,
            record_id=request.record_id,
            metadata=request.metadata,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/v1/records/{record_id}")
def get_record(record_id: str) -> dict:
    approved_store = get_approved_store()
    record = approved_store.get_record(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")
    return record


@app.post("/v1/search")
def search_records(request: SearchRequest) -> dict:
    try:
        approved_store = get_approved_store()
        results = approved_store.search(request.query, request.limit)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "model_id": approved_store.model_id,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "results": results,
    }
