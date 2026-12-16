"""Local FastAPI for 765-dimensional embeddings and data ingestion."""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .checkpoint_utils import sha256_file, verify_checkpoint
from .decoder_model import TwoMillionEmbeddingModel
from .embedding_service import EMBEDDING_DIMENSION, EmbeddingRecordStore
from tokenizers import Tokenizer


class EmbeddingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=16384)
    context_id: Literal["general", "indonesia"] = "general"


class RecordRequest(BaseModel):
    text: str = Field(min_length=1, max_length=16384)
    source: str = Field(default="api", min_length=1, max_length=256)
    record_id: str | None = None
    metadata: dict = Field(default_factory=dict)
    context_id: Literal["general", "indonesia"] = "general"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=16384)
    limit: int = Field(default=10, ge=1, le=100)
    context_id: Literal["general", "indonesia"] = "general"


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=16384)
    context_id: Literal["general", "indonesia"]
    max_new_tokens: int = Field(default=64, ge=1, le=128)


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
    title="Two-Context Foundation Mini API",
    version="2.0.0",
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
                "message": "Checkpoint integrity validation failed.",
            },
        ) from error
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        state.get("approved_for_deployment") is not True
        or state.get("pretrained_model_used") is not False
        or state.get("initialization") != "random"
        or state.get("model_version") != "foundation-mini-two-context-v1"
        or int(state.get("step", 0)) <= 0
        or not isinstance(state.get("dataset_audit_sha256"), str)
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
        "vocab_size": 262,
        "context_length": 256,
        "layers": 1,
        "hidden_size": 765,
        "attention_heads": 15,
        "head_dim": 51,
        "intermediate_size": 24,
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
    tokenizer_path = Path(
        os.environ.get(
            "FOUNDATION_TOKENIZER",
            str(Path(__file__).resolve().parents[1]
                / "03_tokenizer" / "artifacts" / "v1" / "tokenizer.json"),
        )
    )
    if not tokenizer_path.is_file():
        raise HTTPException(
            status_code=503,
            detail={
                "error": "no_valid_tokenizer",
                "message": "The checkpoint's locally trained tokenizer is missing.",
            },
        )
    tokenizer_hash = sha256_file(tokenizer_path)
    if state.get("tokenizer_sha256") != tokenizer_hash:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "tokenizer_integrity_mismatch",
                "message": "Tokenizer hash does not match the checkpoint provenance.",
            },
        )
    tokenizer_config_path = tokenizer_path.with_name("tokenizer_config.json")
    try:
        tokenizer_config = json.loads(
            tokenizer_config_path.read_text(encoding="utf-8")
        )
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "invalid_tokenizer",
                "message": "Tokenizer validation failed.",
            },
        ) from error
    if tokenizer.get_vocab_size() != expected["vocab_size"]:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "tokenizer_model_mismatch",
                "message": "Tokenizer vocabulary does not match model configuration.",
            },
        )
    tokenizer_version = tokenizer_config.get("tokenizer_version")
    if (
        not isinstance(tokenizer_version, str)
        or state.get("tokenizer_version") != tokenizer_version
    ):
        raise HTTPException(
            status_code=503,
            detail={
                "error": "tokenizer_version_mismatch",
                "message": "Tokenizer version does not match checkpoint provenance.",
            },
        )
    model = TwoMillionEmbeddingModel(
        vocab_size=262,
        context_length=256,
        hidden_size=765,
        attention_heads=15,
        embedding_dimension=765,
        intermediate_size=24,
        seed=int(state.get("seed", 1729)),
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    store_instance = EmbeddingRecordStore(
        DATABASE_PATH,
        model_seed=int(state.get("seed", 1729)),
        model_id=str(state.get("model_id", "foundation-mini-two-context-v1")),
        tokenizer=tokenizer,
        context_length=expected["context_length"],
        model=model,
    )
    store_instance.model_id = str(state.get("model_id", "foundation-mini-two-context-v1"))
    store_instance.checkpoint_sha256 = verification["manifest"]["sha256"]
    store_instance.tokenizer_version = tokenizer_version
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
        "checkpoint_sha256": approved_store.checkpoint_sha256,
        "tokenizer_version": approved_store.tokenizer_version,
        "record_count": approved_store.count(),
    }


@app.post("/v1/embeddings")
def create_embedding(request: EmbeddingRequest) -> dict:
    approved_store = get_approved_store()
    try:
        embedding = approved_store.embed_text(request.text, request.context_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "model_id": approved_store.model_id,
        "context_id": request.context_id,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embedding": embedding.tolist(),
        "pretrained_model_used": False,
        "checkpoint_sha256": approved_store.checkpoint_sha256,
        "tokenizer_version": approved_store.tokenizer_version,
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
            context_id=request.context_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/v1/records/{record_id}")
def get_record(
    record_id: str,
    context_id: Literal["general", "indonesia"] = "general",
) -> dict:
    approved_store = get_approved_store()
    record = approved_store.get_record(record_id, context_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")
    return record


@app.post("/v1/search")
def search_records(request: SearchRequest) -> dict:
    try:
        approved_store = get_approved_store()
        results = approved_store.search(
            request.query, request.limit, request.context_id
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "model_id": approved_store.model_id,
        "context_id": request.context_id,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "results": results,
        "checkpoint_sha256": approved_store.checkpoint_sha256,
        "tokenizer_version": approved_store.tokenizer_version,
    }


@app.post("/v1/generate")
def generate_text(request: GenerationRequest) -> dict:
    approved_store = get_approved_store()
    try:
        text = approved_store.generate(
            request.prompt,
            request.context_id,
            request.max_new_tokens,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "model_id": approved_store.model_id,
        "context_id": request.context_id,
        "text": text,
        "generated_tokens_limit": request.max_new_tokens,
        "checkpoint_sha256": approved_store.checkpoint_sha256,
        "tokenizer_version": approved_store.tokenizer_version,
        "pretrained_model_used": False,
    }
