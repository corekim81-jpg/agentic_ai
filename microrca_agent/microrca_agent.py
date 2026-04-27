"""
MicroRCA Agentic AI - LangGraph + Ollama
==========================================
두 가지 패턴 지원:
  1. ReAct  (react_agent)        : 즉각적 추론+행동 반복
  2. Plan-and-Execute (plan_agent): 계획 수립 → 단계별 실행

사용:
  python microrca_agent.py --mode react   --query "db_windows CPU 급증 원인 분석해줘"
  python microrca_agent.py --mode plan    --query "web_linux 전체 서비스 상태 진단해줘"
  python microrca_agent.py --mode api     (FastAPI 서버 모드, 대시보드 연동)

환경 변수:
  OLLAMA_MODEL   : 사용할 모델 (기본: qwen3:8b)
  PROMETHEUS_URL : Prometheus 주소 (기본: http://localhost:9090)
  LOKI_URL       : Loki 주소 (기본: http://localhost:3100)
"""

import os
import json
import time
import argparse
import httpx
from datetime import datetime, timedelta
from typing import Annotated, TypedDict, Literal
from typing import List

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

# ──────────────────────────────────────────
# 설정
# ──────────────────────────────────────────
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL",   "qwen3:8b")
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
LOKI_URL       = os.getenv("LOKI_URL",       "http://localhost:3100")

SYSTEM_PROMPT = """당신은 BankSystem_16 AIOps 플랫폼의 루트 코즈 분석(RCA) 전문 AI입니다.

[시스템 구조]
- web_linux   : Apache 웹서버 (Linux) — Tier 1
- was_windows : Tomcat WAS (Windows)  — Tier 2
- db_windows  : MySQL DB (Windows)    — Tier 2 / Tier 3

[분석 원칙]
1. Prometheus로 이상 메트릭을 먼저 조회하라
2. z-score > 2.5 이상을 이상 징후로 판단하라
3. 로그에서 에러 패턴을 확인하라
4. 인과관계(Granger) 방향에 따라 근본 원인을 추적하라
5. 최종 답변은 한국어로, 근거와 함께 명확히 제시하라

도구를 적극 활용하여 단계적으로 분석하라.
"""

# ──────────────────────────────────────────
# Tools (LangChain @tool 데코레이터)
# ──────────────────────────────────────────

@tool
def query_prometheus(promql: str, duration_minutes: int = 10) -> str:
    """
    Prometheus에서 메트릭을 조회합니다.
    promql: PromQL 쿼리 문자열
    duration_minutes: 조회할 과거 시간 범위 (분)
    예) query_prometheus("rate(node_cpu_seconds_total{mode='idle'}[5m])", 15)
    """
    try:
        end = datetime.now()
        start = end - timedelta(minutes=duration_minutes)
        params = {
            "query": promql,
            "start": start.isoformat() + "Z",
            "end": end.isoformat() + "Z",
            "step": "60",
        }
        resp = httpx.get(f"{PROMETHEUS_URL}/api/v1/query_range", params=params, timeout=8)
        data = resp.json()

        if data.get("status") != "success":
            return f"[Prometheus 오류] {data.get('error', '알 수 없는 오류')}"

        results = data["data"]["result"]
        if not results:
            return f"[결과 없음] 쿼리: {promql}"

        lines = [f"쿼리: {promql}", f"기간: 최근 {duration_minutes}분", ""]
        for r in results[:5]:  # 최대 5개 시리즈
            labels = r.get("metric", {})
            values = r.get("values", [])
            if values:
                latest = float(values[-1][1])
                avg = sum(float(v[1]) for v in values) / len(values)
                peak = max(float(v[1]) for v in values)
                lines.append(f"레이블: {json.dumps(labels, ensure_ascii=False)}")
                lines.append(f"  최신값: {latest:.4f} | 평균: {avg:.4f} | 최대: {peak:.4f}")
        return "\n".join(lines)

    except httpx.ConnectError:
        # 개발 환경 - 시뮬레이션 데이터 반환
        return _simulate_prometheus(promql, duration_minutes)
    except Exception as e:
        return f"[오류] {type(e).__name__}: {e}"


@tool
def query_logs(service: str, keyword: str, minutes: int = 10, limit: int = 20) -> str:
    """
    Loki에서 서비스 로그를 조회합니다.
    service: 서비스명 (web_linux / was_windows / db_windows)
    keyword: 검색할 키워드 (예: ERROR, WARN, OOM)
    minutes: 최근 몇 분 로그
    limit: 최대 로그 라인 수
    """
    try:
        end_ns = int(time.time() * 1e9)
        start_ns = int((time.time() - minutes * 60) * 1e9)
        logql = f'{{service="{service}"}} |~ "{keyword}"'
        params = {
            "query": logql,
            "start": start_ns,
            "end": end_ns,
            "limit": limit,
            "direction": "backward",
        }
        resp = httpx.get(f"{LOKI_URL}/loki/api/v1/query_range", params=params, timeout=8)
        data = resp.json()

        streams = data.get("data", {}).get("result", [])
        if not streams:
            return f"[로그 없음] service={service}, keyword={keyword}"

        lines = [f"서비스: {service} | 키워드: '{keyword}' | 최근 {minutes}분", ""]
        count = 0
        for stream in streams:
            for ts, line in stream.get("values", []):
                dt = datetime.fromtimestamp(int(ts) / 1e9).strftime("%H:%M:%S")
                lines.append(f"[{dt}] {line[:120]}")
                count += 1
                if count >= limit:
                    break
        lines.append(f"\n총 {count}건")
        return "\n".join(lines)

    except httpx.ConnectError:
        return _simulate_logs(service, keyword, minutes)
    except Exception as e:
        return f"[오류] {type(e).__name__}: {e}"


@tool
def compute_zscore(metric_name: str, service: str, window_minutes: int = 30) -> str:
    """
    특정 메트릭의 z-score를 계산하여 이상 여부를 판단합니다.
    metric_name: 메트릭 이름 (예: cpu_usage, memory_usage, response_time)
    service: 서비스명 (web_linux / was_windows / db_windows)
    window_minutes: 기준 윈도우 (분)
    """
    # Prometheus에서 실제 데이터를 가져와 z-score 계산
    METRIC_MAP = {
        "cpu_usage":       f'rate(node_cpu_seconds_total{{mode!="idle",job="{service}"}}[5m])',
        "memory_usage":    f'node_memory_MemUsed_bytes{{job="{service}"}} / node_memory_MemTotal_bytes{{job="{service}"}}',
        "response_time":   f'histogram_quantile(0.95, rate(http_request_duration_seconds_bucket{{job="{service}"}}[5m]))',
        "disk_io":         f'rate(node_disk_io_time_seconds_total{{job="{service}"}}[5m])',
        "network_traffic": f'rate(node_network_receive_bytes_total{{job="{service}"}}[5m])',
        "error_rate":      f'rate(http_requests_total{{job="{service}",status=~"5.."}}[5m])',
    }

    promql = METRIC_MAP.get(metric_name, f'{metric_name}{{job="{service}"}}')

    try:
        end = datetime.now()
        start = end - timedelta(minutes=window_minutes)
        params = {
            "query": promql,
            "start": start.isoformat() + "Z",
            "end": end.isoformat() + "Z",
            "step": "60",
        }
        resp = httpx.get(f"{PROMETHEUS_URL}/api/v1/query_range", params=params, timeout=8)
        data = resp.json()
        results = data["data"]["result"]

        if not results:
            raise ValueError("데이터 없음")

        values = [float(v[1]) for v in results[0]["values"] if v[1] != "NaN"]
        if len(values) < 3:
            raise ValueError("데이터 부족")

        import statistics
        mean = statistics.mean(values)
        stdev = statistics.stdev(values)
        latest = values[-1]
        zscore = (latest - mean) / stdev if stdev > 0 else 0

    except Exception:
        # 시뮬레이션
        return _simulate_zscore(metric_name, service)

    level = "정상" if abs(zscore) < 2.0 else "주의" if abs(zscore) < 2.5 else "이상"
    return (
        f"[z-score 분석] {service} / {metric_name}\n"
        f"  평균: {mean:.4f} | 표준편차: {stdev:.4f}\n"
        f"  최신값: {latest:.4f}\n"
        f"  z-score: {zscore:+.2f} → [{level}]\n"
        f"  {'** 이상 징후 감지됨 — 추가 분석 필요 **' if level == '이상' else '정상 범위'}"
    )


@tool
def check_causal_direction(source_metric: str, target_metric: str, service: str) -> str:
    """
    두 메트릭 간의 인과관계 방향을 확인합니다 (Granger causality 기반).
    source_metric: 원인으로 의심되는 메트릭
    target_metric: 결과로 의심되는 메트릭
    service: 서비스명
    """
    # 실제 환경에서는 저장된 DAG 또는 Granger 결과를 조회
    # 여기서는 MicroRCA 도메인 지식 기반 룰 반환
    KNOWN_CAUSAL = {
        ("cpu_usage", "response_time"): ("cpu_usage → response_time", "CPU 과부하가 응답지연 유발"),
        ("memory_usage", "error_rate"): ("memory_usage → error_rate", "메모리 부족 → OOM → 에러 증가"),
        ("disk_io", "response_time"): ("disk_io → response_time", "I/O 병목이 응답지연 유발"),
        ("response_time", "error_rate"): ("response_time → error_rate", "응답지연 누적 → 타임아웃 에러"),
        ("network_traffic", "cpu_usage"): ("network_traffic → cpu_usage", "트래픽 급증 → CPU 상승"),
    }
    key = (source_metric, target_metric)
    rev_key = (target_metric, source_metric)

    if key in KNOWN_CAUSAL:
        direction, reason = KNOWN_CAUSAL[key]
        return f"[인과관계] {direction}\n  근거: {reason}\n  신뢰도: 높음 (도메인 규칙)"
    elif rev_key in KNOWN_CAUSAL:
        direction, reason = KNOWN_CAUSAL[rev_key]
        return (
            f"[인과관계] 역방향 감지\n"
            f"  알려진 방향: {direction}\n"
            f"  입력 방향과 반대 → {source_metric}이 원인일 가능성 낮음\n"
            f"  근거: {reason}"
        )
    else:
        return (
            f"[인과관계] {source_metric} ↔ {target_metric} 간 명확한 방향 미확인\n"
            f"  Granger p-value 계산 필요 (alpha=0.05 기준)\n"
            f"  권장: compute_zscore로 각 메트릭 이상 여부 먼저 확인"
        )


@tool
def get_system_topology() -> str:
    """
    BankSystem_16의 3-tier 아키텍처 구성과 현재 서비스 상태를 반환합니다.
    분석 시작 시 먼저 호출하여 전체 그림을 파악하세요.
    """
    return """
[BankSystem_16 시스템 토폴로지]

Tier 1 — 웹 계층
  서비스: web_linux
  스택:   Apache HTTP Server / Linux
  포트:   80, 443
  메트릭: cpu_usage, memory_usage, response_time, network_traffic, error_rate

Tier 2 — 애플리케이션 계층
  서비스: was_windows
  스택:   Apache Tomcat / Windows
  포트:   8080, 8443
  메트릭: cpu_usage, memory_usage, response_time, error_rate, thread_count

Tier 2/3 — 데이터베이스 계층
  서비스: db_windows
  스택:   MySQL / Windows
  포트:   3306
  메트릭: cpu_usage, memory_usage, disk_io, query_latency, connection_count

[트래픽 흐름]
  클라이언트 → web_linux → was_windows → db_windows

[관측 스택]
  OTel Collector → Prometheus (메트릭)
                 → Loki       (로그)
                 → Jaeger     (트레이스)
                 → Grafana    (시각화)
"""


# ──────────────────────────────────────────
# 시뮬레이션 헬퍼 (Prometheus/Loki 미연결 시)
# ──────────────────────────────────────────

def _simulate_prometheus(promql: str, duration_minutes: int) -> str:
    import random
    base = random.uniform(0.2, 0.8)
    spike = random.uniform(0.85, 0.97)
    return (
        f"[시뮬레이션] 쿼리: {promql}\n"
        f"기간: 최근 {duration_minutes}분\n"
        f"  평균값: {base:.4f} | 최대값: {spike:.4f} | 최신값: {spike:.4f}\n"
        f"  ※ 실제 Prometheus 미연결 — 시뮬레이션 데이터"
    )

def _simulate_logs(service: str, keyword: str, minutes: int) -> str:
    samples = {
        "ERROR":  [f"[ERROR] Connection timeout after 30s — {service}",
                   f"[ERROR] Out of memory: Kill process — {service}",
                   f"[ERROR] Too many connections (max: 151) — {service}"],
        "WARN":   [f"[WARN] High CPU usage: 94% — {service}",
                   f"[WARN] Slow query detected (3.2s) — {service}"],
        "OOM":    [f"[ERROR] java.lang.OutOfMemoryError: Java heap space — {service}"],
    }
    lines_pool = samples.get(keyword.upper(), [f"[{keyword}] 샘플 로그 — {service}"])
    now = datetime.now()
    result = [f"서비스: {service} | 키워드: '{keyword}' | 최근 {minutes}분 [시뮬레이션]\n"]
    for i, line in enumerate(lines_pool):
        t = (now - timedelta(minutes=i*2)).strftime("%H:%M:%S")
        result.append(f"[{t}] {line}")
    return "\n".join(result)

def _simulate_zscore(metric_name: str, service: str) -> str:
    import random
    zscore = random.choice([random.uniform(-1.5, 1.5), random.uniform(2.6, 4.0)])
    level = "정상" if abs(zscore) < 2.0 else "주의" if abs(zscore) < 2.5 else "이상"
    mean = random.uniform(0.3, 0.6)
    stdev = random.uniform(0.05, 0.15)
    latest = mean + zscore * stdev
    return (
        f"[z-score 분석 · 시뮬레이션] {service} / {metric_name}\n"
        f"  평균: {mean:.4f} | 표준편차: {stdev:.4f}\n"
        f"  최신값: {latest:.4f}\n"
        f"  z-score: {zscore:+.2f} → [{level}]\n"
        f"  {'** 이상 징후 감지됨 **' if level == '이상' else '정상 범위'}"
    )


# ──────────────────────────────────────────
# 에이전트 생성
# ──────────────────────────────────────────

TOOLS = [
    get_system_topology,
    query_prometheus,
    query_logs,
    compute_zscore,
    check_causal_direction,
]

def get_llm(streaming: bool = False):
    return ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0.3,
        streaming=streaming,
        num_predict=1024,
    )


# ── 1. ReAct Agent ──────────────────────
def build_react_agent():
    """LangGraph 내장 ReAct 에이전트"""
    llm = get_llm()
    agent = create_react_agent(
        llm,
        tools=TOOLS,
        state_modifier=SYSTEM_PROMPT,
    )
    return agent


# ── 2. Plan-and-Execute Agent ────────────
class PlanState(TypedDict):
    query: str
    plan: List[str]
    current_step: int
    step_results: List[str]
    final_answer: str


def build_plan_execute_agent():
    """
    Plan-and-Execute 패턴:
      planner → executor(반복) → synthesizer
    """
    llm = get_llm()
    react_agent = build_react_agent()

    def planner(state: PlanState) -> PlanState:
        """쿼리를 분석하여 단계별 계획을 수립"""
        prompt = f"""다음 AIOps 분석 요청을 3-5개의 구체적인 단계로 분해하세요.
각 단계는 하나의 명확한 분석 행동이어야 합니다.
JSON 배열로만 응답하세요. 예: ["1단계 내용", "2단계 내용"]

요청: {state['query']}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        text = response.content.strip()
        # JSON 파싱
        try:
            start = text.find("[")
            end = text.rfind("]") + 1
            plan = json.loads(text[start:end])
        except Exception:
            plan = [state["query"]]  # 파싱 실패 시 원본 쿼리 단일 단계
        return {**state, "plan": plan, "current_step": 0, "step_results": []}

    def executor(state: PlanState) -> PlanState:
        """현재 단계 실행"""
        step_idx = state["current_step"]
        step = state["plan"][step_idx]
        context = "\n".join(
            [f"[이전 결과 {i+1}] {r}" for i, r in enumerate(state["step_results"])]
        )
        step_query = f"원래 분석 목표: {state['query']}\n\n{context}\n\n현재 단계: {step}"
        result = react_agent.invoke({"messages": [HumanMessage(content=step_query)]})
        last_msg = result["messages"][-1].content
        new_results = state["step_results"] + [f"[{step}]\n{last_msg}"]
        return {**state, "current_step": step_idx + 1, "step_results": new_results}

    def should_continue(state: PlanState) -> Literal["executor", "synthesizer"]:
        if state["current_step"] < len(state["plan"]):
            return "executor"
        return "synthesizer"

    def synthesizer(state: PlanState) -> PlanState:
        """모든 단계 결과를 종합하여 최종 RCA 리포트 생성"""
        all_results = "\n\n".join(state["step_results"])
        prompt = f"""다음은 BankSystem_16에 대한 단계별 분석 결과입니다.

원본 질문: {state['query']}

분석 결과:
{all_results}

위 내용을 바탕으로 최종 루트 코즈 분석(RCA) 리포트를 작성하세요.
리포트는 다음 구조를 따르세요:
1. 이상 증상 요약
2. 근본 원인 (Root Cause)
3. 인과관계 경로
4. 권장 조치사항
"""
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt)
        ])
        return {**state, "final_answer": response.content}

    # 그래프 구성
    graph = StateGraph(PlanState)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("synthesizer", synthesizer)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", should_continue)
    graph.add_edge("synthesizer", END)

    return graph.compile()


# ──────────────────────────────────────────
# FastAPI 서버 모드 (대시보드 연동)
# ──────────────────────────────────────────

def run_api_server():
    import asyncio
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    app = FastAPI(title="MicroRCA Agent API")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    react_agent = build_react_agent()
    plan_agent = build_plan_execute_agent()

    class AgentRequest(BaseModel):
        query: str
        mode: str = "react"   # react | plan
        model: str = OLLAMA_MODEL

    async def react_stream(query: str):
        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        yield sse("start", {"mode": "react", "query": query})
        try:
            result = react_agent.invoke({"messages": [HumanMessage(content=query)]})
            for msg in result["messages"]:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        yield sse("tool_call", {"name": tc["name"], "args": tc["args"]})
                elif hasattr(msg, "content") and msg.content:
                    role = "ai" if isinstance(msg, AIMessage) else "tool"
                    yield sse("message", {"role": role, "content": msg.content})
                await asyncio.sleep(0.05)
            yield sse("done", {})
        except Exception as e:
            yield sse("error", {"message": str(e)})

    async def plan_stream(query: str):
        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        yield sse("start", {"mode": "plan", "query": query})
        try:
            result = plan_agent.invoke({
                "query": query, "plan": [], "current_step": 0,
                "step_results": [], "final_answer": ""
            })
            yield sse("plan", {"steps": result["plan"]})
            for i, step_result in enumerate(result["step_results"]):
                yield sse("step_result", {"step": i + 1, "content": step_result})
            yield sse("final", {"content": result["final_answer"]})
            yield sse("done", {})
        except Exception as e:
            yield sse("error", {"message": str(e)})

    @app.post("/agent/stream")
    async def agent_stream(req: AgentRequest):
        gen = react_stream(req.query) if req.mode == "react" else plan_stream(req.query)
        return StreamingResponse(gen, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/health")
    def health():
        return {"status": "ok", "model": OLLAMA_MODEL}

    import uvicorn
    print(f"MicroRCA Agent API → http://localhost:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")


# ──────────────────────────────────────────
# CLI 모드
# ──────────────────────────────────────────

def run_cli(mode: str, query: str):
    print(f"\n{'='*60}")
    print(f"  MicroRCA Agent [{mode.upper()} 모드]")
    print(f"  모델: {OLLAMA_MODEL}")
    print(f"{'='*60}")
    print(f"  질문: {query}\n")

    if mode == "react":
        agent = build_react_agent()
        result = agent.invoke({"messages": [HumanMessage(content=query)]})
        print("\n[추론 과정]")
        for msg in result["messages"]:
            if isinstance(msg, HumanMessage):
                print(f"\n[사용자] {msg.content[:80]}...")
            elif isinstance(msg, AIMessage):
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"\n[도구 호출] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)[:80]})")
                elif msg.content:
                    print(f"\n[AI 응답]\n{msg.content}")
            else:
                if hasattr(msg, "content") and msg.content:
                    preview = str(msg.content)[:200]
                    print(f"\n[도구 결과] {preview}...")

    elif mode == "plan":
        agent = build_plan_execute_agent()
        result = agent.invoke({
            "query": query, "plan": [], "current_step": 0,
            "step_results": [], "final_answer": ""
        })
        print("[수립된 계획]")
        for i, step in enumerate(result["plan"], 1):
            print(f"  {i}. {step}")
        print("\n[단계별 실행 결과]")
        for i, sr in enumerate(result["step_results"], 1):
            print(f"\n--- {i}단계 ---")
            print(sr[:300] + "..." if len(sr) > 300 else sr)
        print(f"\n{'='*60}")
        print("[최종 RCA 리포트]")
        print(result["final_answer"])

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MicroRCA LangGraph Agent")
    parser.add_argument("--mode",  choices=["react", "plan", "api"], default="react")
    parser.add_argument("--query", default="BankSystem_16 전체 서비스 상태를 진단하고 이상 징후를 찾아줘")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    args = parser.parse_args()

    if args.model != OLLAMA_MODEL:
        OLLAMA_MODEL = args.model

    if args.mode == "api":
        run_api_server()
    else:
        run_cli(args.mode, args.query)
