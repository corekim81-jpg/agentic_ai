from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoModelForCausalLM, AutoProcessor


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "evidence" / "oss_server_logs"

MODEL_ID = os.getenv("HF_MODEL_ID", "google/gemma-4-E4B-it")
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("HF_MAX_NEW_TOKENS", "128"))

LOG_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="HF OpenAI-Compatible Server")

_processor: AutoProcessor | None = None
_model: AutoModelForCausalLM | None = None


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
        return "\n".join(chunks)
    return ""


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        text = extract_text(msg.get("content", ""))
        normalized.append({"role": role, "content": text})
    return normalized


def get_engine() -> tuple[AutoProcessor, AutoModelForCausalLM]:
    global _processor, _model
    if _processor is None or _model is None:
        print(f"[hf_openai_server] loading processor for {MODEL_ID}...")
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
        print(f"[hf_openai_server] loading model for {MODEL_ID}...")
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype="auto",
            device_map="auto",
        )
        print(f"[hf_openai_server] model ready: {MODEL_ID}")
    return _processor, _model


def write_log(payload: dict[str, Any], response_body: dict[str, Any]) -> None:
    ts = now_iso()
    path = LOG_DIR / f"{ts}.json"
    path.write_text(
        json.dumps({"request": payload, "response": response_body}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "loaded": _processor is not None and _model is not None,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "local-hf",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    payload = await request.json()
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        return JSONResponse(status_code=400, content={"error": {"message": "messages must be a list"}})

    processor, model = get_engine()
    normalized_messages = normalize_messages(messages)

    try:
        prompt = processor.apply_chat_template(
            normalized_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = processor.apply_chat_template(
            normalized_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = processor(text=prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]
    max_new_tokens = int(payload.get("max_tokens") or payload.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS)

    started_at = time.time()
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    elapsed_ms = int((time.time() - started_at) * 1000)

    response_text = processor.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
    user_text = extract_text(messages[-1].get("content", "")) if messages else ""

    response_body = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", MODEL_ID),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": estimate_tokens(user_text),
            "completion_tokens": estimate_tokens(response_text),
            "total_tokens": estimate_tokens(user_text) + estimate_tokens(response_text),
        },
        "server_metrics": {
            "elapsed_ms": elapsed_ms,
            "model_id": MODEL_ID,
        },
    }

    write_log(payload, response_body)
    return JSONResponse(content=response_body)
