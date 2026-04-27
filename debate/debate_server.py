"""
AI Debate Dashboard - Backend
  - FastAPI + SSE 스트리밍
  - Ollama qwen3:8b 두 에이전트 (찬성/반대)
  - Judge 에이전트로 최종 판정
  - CORS 허용 (로컬 HTML 직접 열기 가능)

실행: python debate_server.py
접속: http://localhost:8000
"""

import asyncio
import json
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="AI Debate Dashboard")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# OLLAMA_URL = "http://192.168.0.42:11434/api/chat"
# OLLAMA_URL = "http://192.168.0.42:11435/api/chat"
OLLAMA_URL = "http://ontune.iptime.org:6060/api/chat"


DEFAULT_MODEL = "qwen3:8b"
OLLAMA_API_KEY = "865bbaeb7df3308ac5ed43dda6b29a4739c7d5131ef5ba268dc38455cc033e04"

PERSONAS = {
    "pro": {
        "name": "찬성측 AI",
        "color": "blue",
        "system": (
            "당신은 논리적이고 설득력 있는 토론자입니다. "
            "항상 주어진 주제에 대해 찬성 입장을 취하고, "
            "명확한 근거와 예시를 들어 주장하세요. "
            "상대방의 반박을 예상하고 선제적으로 대응하세요. "
            "답변은 3-4문장으로 핵심만 간결하게 작성하세요."
        ),
    },
    "con": {
        "name": "반대측 AI",
        "color": "coral",
        "system": (
            "당신은 논리적이고 비판적인 토론자입니다. "
            "항상 주어진 주제에 대해 반대 입장을 취하고, "
            "상대방의 주장의 허점을 찾아 반박하세요. "
            "실질적인 위험성과 부작용을 강조하세요. "
            "답변은 3-4문장으로 핵심만 간결하게 작성하세요."
        ),
    },
    "judge": {
        "name": "판사 AI",
        "color": "green",
        "system": (
            "당신은 공정한 토론 심판입니다. "
            "양측의 주장을 객관적으로 분석하고, "
            "논리적 타당성, 근거의 충실성, 설득력을 기준으로 평가하세요. "
            "최종적으로 어느 쪽이 더 설득력 있었는지 판정하고, "
            "각 측의 강점과 약점을 구체적으로 언급하세요."
        ),
    },
}


class DebateRequest(BaseModel):
    topic: str
    rounds: int = 3
    model: str = DEFAULT_MODEL


# async def stream_ollama(model: str, messages: list, system: str):
async def stream_ollama(model: str, messages: list, system: str, options: dict = None):
    """Ollama API 스트리밍 호출"""

    opts = {"temperature": 0.7, "num_predict": 1500, "num_ctx": 8192}
    if options:
        opts.update(options)

    payload = {
        "model": model,
        # "messages": [{"role": "system", "content": system}] + messages,
        # 수정 - system이 있을 때만 추가
        "messages": ([{"role": "system", "content": system}] if system else [])
        + messages,
        "stream": True,
        "options": opts,
        # {
        #     # 이 옵션 쓰면 응답이 잘림
        #     # "temperature": 0.7,
        #     # "num_predict": 300,
        #     "temperature": 0.7,
        #     "num_predict": 1500,  # 800,   # ← 이 정도면 충분
        #     "num_ctx": 8192,
        # },
    }
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream(
            "POST", OLLAMA_URL, json=payload, headers={"X-API-Key": OLLAMA_API_KEY}
        ) as resp:
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break
                except json.JSONDecodeError:
                    continue


async def debate_generator(topic: str, rounds: int, model: str):
    """토론 진행 SSE 제너레이터"""

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    pro_history = []
    con_history = []
    full_debate = []

    yield sse("start", {"topic": topic, "rounds": rounds, "model": model})

    for round_num in range(1, rounds + 1):
        yield sse("round_start", {"round": round_num})

        # --- 찬성측 발언 ---
        yield sse(
            "speaker_start",
            {"side": "pro", "round": round_num, "name": PERSONAS["pro"]["name"]},
        )

        if round_num == 1:
            pro_prompt = f"주제: '{topic}'\n\n이 주제에 대해 찬성 입장으로 첫 번째 주장을 펼쳐주세요."
        else:
            last_con = full_debate[-1]["content"] if full_debate else ""
            pro_prompt = f"상대방(반대측)의 주장: '{last_con}'\n\n이에 반박하고 찬성 입장을 강화하세요."

        pro_history.append({"role": "user", "content": pro_prompt})
        pro_response = ""

        async for token in stream_ollama(model, pro_history, PERSONAS["pro"]["system"]):
            pro_response += token
            yield sse("token", {"side": "pro", "token": token})

        pro_history.append({"role": "assistant", "content": pro_response})
        full_debate.append({"side": "pro", "round": round_num, "content": pro_response})
        yield sse("speaker_end", {"side": "pro", "round": round_num})

        await asyncio.sleep(0.3)

        # --- 반대측 발언 ---
        yield sse(
            "speaker_start",
            {"side": "con", "round": round_num, "name": PERSONAS["con"]["name"]},
        )

        con_prompt = f"상대방(찬성측)의 주장: '{pro_response}'\n\n주제: '{topic}'\n\n이에 반박하고 반대 입장을 강화하세요."
        con_history.append({"role": "user", "content": con_prompt})
        con_response = ""

        async for token in stream_ollama(model, con_history, PERSONAS["con"]["system"]):
            con_response += token
            yield sse("token", {"side": "con", "token": token})

        con_history.append({"role": "assistant", "content": con_response})
        full_debate.append({"side": "con", "round": round_num, "content": con_response})
        yield sse("speaker_end", {"side": "con", "round": round_num})

        await asyncio.sleep(0.3)

    # --- 판사 판정 ---
    yield sse("judge_start", {})

    debate_summary = "\n\n".join(
        [
            f"[{'찬성' if d['side']=='pro' else '반대'} {d['round']}라운드]\n{d['content']}"
            for d in full_debate
        ]
    )
    judge_prompt = (
        f"주제: '{topic}'\n\n"
        f"다음은 전체 토론 내용입니다:\n\n{debate_summary}\n\n"
        "위 토론을 바탕으로 최종 판정을 내려주세요."
    )

    # judge 호출 직전에 추가
    print(f"[DEBUG] full_debate: {len(full_debate)}개")
    print(f"[DEBUG] debate_summary 앞 200자: {debate_summary[:200]}")

    judge_response = ""
    async for token in stream_ollama(
        model,
        [{"role": "user", "content": judge_prompt}],
        PERSONAS["judge"]["system"],
        {"temperature": 0.3, "num_predict": 2048, "num_ctx": 8192},
    ):
        judge_response += token
        yield sse("token", {"side": "judge", "token": token})

    yield sse("done", {"verdict": judge_response})

    # async for token in stream_ollama(
    #     model,
    #     [{"role": "user", "content": judge_prompt}],
    #     PERSONAS["judge"]["system"],
    #     {"temperature": 0.3, "num_predict": 2048, "num_ctx": 8192}):
    # ):


@app.post("/debate/stream")
async def debate_stream(req: DebateRequest):
    return StreamingResponse(
        debate_generator(req.topic, req.rounds, req.model),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/models")
async def list_models():
    """설치된 Ollama 모델 목록"""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get("http://localhost:11434/api/tags")
            data = resp.json()
            models = [m["name"] for m in data.get("models", [])]
            return {"models": models}
    except Exception:
        return {"models": [DEFAULT_MODEL], "error": "Ollama 연결 실패"}


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            await client.get("http://localhost:11434/api/tags")
        return {"status": "ok", "ollama": "connected"}
    except Exception:
        return {"status": "ok", "ollama": "disconnected"}


@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    print("=" * 50)
    print("  AI Debate Dashboard")
    print("  http://localhost:8000")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
