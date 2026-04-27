"""
통합 AI 대시보드 서버
  - /           : 메인 대시보드 (탭 전환)
  - /debate/stream    : 토론 시스템 SSE
  - /code/stream      : 코드 어시스턴트 SSE
  - /agent/stream     : MicroRCA ReAct/Plan 에이전트 SSE
  - /models           : Ollama 모델 목록
  - /health           : 헬스체크

실행: python dashboard_server.py
접속: http://localhost:8000
"""

import asyncio, json, httpx, os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from pathlib import Path

app = FastAPI(title="AI Dashboard")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

OLLAMA_URL   = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3:8b"

# ── 공통 Ollama 스트리밍 ──────────────────
async def stream_ollama(model, messages, system="", options=None):
    opts = {"temperature": 0.7, "num_predict": 800}
    if options:
        opts.update(options)
    payload = {
        "model": model,
        "messages": ([{"role": "system", "content": system}] if system else []) + messages,
        "stream": True,
        "options": opts,
    }
    async with httpx.AsyncClient(timeout=180) as client:
        async with client.stream("POST", OLLAMA_URL, json=payload) as resp:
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


# ══════════════════════════════════════════
# 1. 토론 시스템
# ══════════════════════════════════════════
DEBATE_PERSONAS = {
    "pro": {
        "system": (
            "당신은 논리적이고 설득력 있는 토론자입니다. "
            "항상 찬성 입장을 취하고 명확한 근거와 예시로 주장하세요. "
            "3-4문장으로 핵심만 간결하게 작성하세요."
        ),
    },
    "con": {
        "system": (
            "당신은 비판적인 토론자입니다. "
            "항상 반대 입장을 취하고 상대 주장의 허점을 찾아 반박하세요. "
            "3-4문장으로 핵심만 간결하게 작성하세요."
        ),
    },
    "judge": {
        "system": (
            "당신은 공정한 토론 심판입니다. "
            "양측 주장을 논리적 타당성·근거·설득력 기준으로 평가하고 "
            "최종 판정을 구체적 이유와 함께 내려주세요."
        ),
    },
}

class DebateRequest(BaseModel):
    topic: str
    rounds: int = 3
    model: str = DEFAULT_MODEL

async def debate_generator(topic, rounds, model):
    def sse(ev, d): return f"event: {ev}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n"
    pro_hist, con_hist, full = [], [], []
    yield sse("start", {"topic": topic, "rounds": rounds})

    for r in range(1, rounds + 1):
        yield sse("round_start", {"round": r})
        # 찬성
        yield sse("speaker_start", {"side": "pro", "round": r})
        pro_q = (f"주제: '{topic}'\n찬성 입장으로 첫 주장을 펼쳐주세요." if r == 1
                 else f"상대 주장: '{full[-1]['content']}'\n반박하고 찬성 입장을 강화하세요.")
        pro_hist.append({"role": "user", "content": pro_q})
        pro_resp = ""
        async for tok in stream_ollama(model, pro_hist, DEBATE_PERSONAS["pro"]["system"]):
            pro_resp += tok
            yield sse("token", {"side": "pro", "token": tok})
        pro_hist.append({"role": "assistant", "content": pro_resp})
        full.append({"side": "pro", "round": r, "content": pro_resp})
        yield sse("speaker_end", {"side": "pro"})
        await asyncio.sleep(0.2)

        # 반대
        yield sse("speaker_start", {"side": "con", "round": r})
        con_q = f"상대(찬성측): '{pro_resp}'\n주제: '{topic}'\n반박하고 반대 입장을 강화하세요."
        con_hist.append({"role": "user", "content": con_q})
        con_resp = ""
        async for tok in stream_ollama(model, con_hist, DEBATE_PERSONAS["con"]["system"]):
            con_resp += tok
            yield sse("token", {"side": "con", "token": tok})
        con_hist.append({"role": "assistant", "content": con_resp})
        full.append({"side": "con", "round": r, "content": con_resp})
        yield sse("speaker_end", {"side": "con"})
        await asyncio.sleep(0.2)

    # 판정
    yield sse("judge_start", {})
    summary = "\n\n".join(
        f"[{'찬성' if d['side']=='pro' else '반대'} {d['round']}R]\n{d['content']}" for d in full
    )
    judge_q = f"주제: '{topic}'\n\n전체 토론:\n{summary}\n\n최종 판정을 내려주세요."
    async for tok in stream_ollama(model, [{"role": "user", "content": judge_q}],
                                   DEBATE_PERSONAS["judge"]["system"]):
        yield sse("token", {"side": "judge", "token": tok})
    yield sse("done", {})

@app.post("/debate/stream")
async def debate_stream(req: DebateRequest):
    return StreamingResponse(debate_generator(req.topic, req.rounds, req.model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════
# 2. 코드 어시스턴트
# ══════════════════════════════════════════
CODE_SYSTEM = """당신은 시니어 소프트웨어 엔지니어이자 코드 리뷰어입니다.

[전문 분야]
- Python (FastAPI, LangChain, LangGraph, pandas, numpy)
- AIOps / MLOps 파이프라인
- Linux 시스템 프로그래밍
- Prometheus / Grafana / OTel 관련 코드

[응답 원칙]
1. 코드는 반드시 실행 가능하고 완성된 형태로 제공하세요
2. 주요 로직에는 한국어 주석을 달아주세요
3. 에러 처리와 엣지 케이스를 명시하세요
4. 더 나은 방법이 있으면 대안도 제시하세요
5. 코드 블록은 ```언어명 으로 시작하세요
"""

class CodeRequest(BaseModel):
    message: str
    history: list = []
    model: str = DEFAULT_MODEL
    code_context: str = ""   # 현재 편집 중인 코드 (선택)

async def code_generator(message, history, model, code_context):
    def sse(ev, d): return f"event: {ev}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n"
    yield sse("start", {})

    messages = []
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})

    user_content = message
    if code_context.strip():
        user_content = f"[현재 코드]\n```\n{code_context}\n```\n\n[질문]\n{message}"
    messages.append({"role": "user", "content": user_content})

    async for tok in stream_ollama(model, messages, CODE_SYSTEM, {"temperature": 0.2}):
        yield sse("token", {"token": tok})
    yield sse("done", {})

@app.post("/code/stream")
async def code_stream(req: CodeRequest):
    return StreamingResponse(
        code_generator(req.message, req.history, req.model, req.code_context),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════
# 3. MicroRCA 에이전트 (간소화 직접 통합)
# ══════════════════════════════════════════
RCA_SYSTEM = """당신은 BankSystem_16 AIOps RCA 전문 AI입니다.

[시스템]
- web_linux (Apache/Linux, Tier1)
- was_windows (Tomcat/Windows, Tier2)
- db_windows (MySQL/Windows, Tier2/3)
흐름: 클라이언트 → web_linux → was_windows → db_windows

[분석 원칙]
1. 이상 징후 → 메트릭 z-score 확인 (기준: ±2.5σ)
2. 인과관계 방향 추적 (Granger causality)
3. 로그 에러 패턴 확인
4. 근본 원인을 Tier 계층과 함께 명시
5. 권장 조치사항 제시 (즉시/단기/장기)

답변은 한국어로, 구조화된 RCA 리포트 형식으로 작성하세요.
"""

class AgentRequest(BaseModel):
    query: str
    mode: str = "react"
    model: str = DEFAULT_MODEL

async def agent_generator(query, mode, model):
    def sse(ev, d): return f"event: {ev}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n"
    yield sse("start", {"mode": mode, "query": query})

    if mode == "plan":
        # Plan 단계
        yield sse("phase", {"name": "계획 수립 중..."})
        plan_prompt = (
            f"다음 AIOps 분석 요청을 3-4개의 분석 단계로 분해하세요.\n"
            f"JSON 배열로만 응답하세요: [\"단계1\", \"단계2\", ...]\n\n요청: {query}"
        )
        plan_text = ""
        async for tok in stream_ollama(model,
            [{"role": "user", "content": plan_prompt}],
            options={"temperature": 0.1}):
            plan_text += tok

        try:
            s, e = plan_text.find("["), plan_text.rfind("]") + 1
            plan = json.loads(plan_text[s:e])
        except Exception:
            plan = [query]

        yield sse("plan", {"steps": plan})

        # 단계별 실행
        all_results = []
        for i, step in enumerate(plan):
            yield sse("phase", {"name": f"{i+1}단계: {step[:30]}..."})
            yield sse("step_start", {"step": i + 1, "desc": step})
            step_q = (
                f"원래 목표: {query}\n"
                + (f"이전 분석: {chr(10).join(all_results[-2:])}\n\n" if all_results else "")
                + f"현재 단계: {step}\n\n위 단계를 분석하세요."
            )
            step_result = ""
            async for tok in stream_ollama(model,
                [{"role": "user", "content": step_q}], RCA_SYSTEM,
                {"temperature": 0.3, "num_predict": 400}):
                step_result += tok
                yield sse("token", {"phase": "step", "step": i + 1, "token": tok})
            all_results.append(f"[{step}]\n{step_result}")
            yield sse("step_end", {"step": i + 1})
            await asyncio.sleep(0.2)

        # 종합
        yield sse("phase", {"name": "최종 RCA 리포트 작성 중..."})
        yield sse("final_start", {})
        synth_q = (
            f"원본 질문: {query}\n\n단계별 결과:\n"
            + "\n\n".join(all_results)
            + "\n\n위를 바탕으로 최종 RCA 리포트를 작성하세요."
        )
        async for tok in stream_ollama(model,
            [{"role": "user", "content": synth_q}], RCA_SYSTEM,
            {"temperature": 0.3, "num_predict": 800}):
            yield sse("token", {"phase": "final", "token": tok})

    else:  # react (단일 패스)
        yield sse("phase", {"name": "분석 중..."})
        async for tok in stream_ollama(model,
            [{"role": "user", "content": query}], RCA_SYSTEM,
            {"temperature": 0.3, "num_predict": 800}):
            yield sse("token", {"phase": "react", "token": tok})

    yield sse("done", {})

@app.post("/agent/stream")
async def agent_stream(req: AgentRequest):
    return StreamingResponse(
        agent_generator(req.query, req.mode, req.model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════
# 공통 엔드포인트
# ══════════════════════════════════════════
@app.get("/models")
async def list_models():
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get("http://localhost:11434/api/tags")
            models = [m["name"] for m in resp.json().get("models", [])]
            return {"models": models}
    except Exception:
        return {"models": [DEFAULT_MODEL], "error": "Ollama 미연결"}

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
    return HTMLResponse((Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8"))

if __name__ == "__main__":
    import uvicorn
    print("=" * 55)
    print("  AI 통합 대시보드  →  http://localhost:8000")
    print("=" * 55)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
