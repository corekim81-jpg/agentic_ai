"""
LangChain + Claude (Anthropic) 예제 모음
pip install langchain langchain-anthropic
"""

import os
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
# from langgraph.prebuilt import create_react_agent
# from langchain.agents import create_react_agent
from langgraph.prebuilt import create_react_agent
# from langchain import hub
# from langchain.agents import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

# ─────────────────────────────────────────────
# 0. 공통 설정
# ─────────────────────────────────────────────
# os.environ["ANTHROPIC_API_KEY"] = "your-api-key-here"  # 또는 환경변수로 설정

# llm = ChatAnthropic(
#     model="claude-sonnet-4-5",   # 최신 Sonnet 모델
#     temperature=0.7,
#     max_tokens=1024,
# )

# llm = ChatOllama(
#     model="gemma3",
#     # model="llama3.1",   # ✅ gemma3 → llama3.1 으로 변경
#     base_url="http://192.168.0.42:11434"
# )

llm = ChatOllama(
    model="qwen3:8b",
    base_url="http://192.168.0.42:11434",
    temperature=0.7,
    # num_predict=1024,
    num_ctx=8192,        # qwen3는 컨텍스트 길게 쓸수록 좋음
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 예제 1: 단순 호출 (invoke)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def example_1_basic():
    print("\n" + "="*50)
    print("예제 1: 기본 invoke 호출")
    print("="*50)

    response = llm.invoke("서울에서 가볼 만한 카페 3곳 추천해줘")
    print(response.content)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 예제 2: PromptTemplate + Chain (LCEL)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def example_2_chain():
    print("\n" + "="*50)
    print("예제 2: PromptTemplate + LCEL 체인")
    print("="*50)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 {domain} 전문가입니다. 간결하고 명확하게 답변하세요."),
        ("human", "{question}"),
    ])

    # LCEL 파이프 체인: prompt → llm → 문자열 파서
    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "domain": "AIOps / 서버 모니터링",
        "question": "Prometheus와 Grafana의 차이를 한 문단으로 설명해줘",
    })
    print(result)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 예제 3: 스트리밍 응답
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def example_3_streaming():
    print("\n" + "="*50)
    print("예제 3: 스트리밍 출력")
    print("="*50)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 친절한 AI 어시스턴트입니다."),
        ("human", "{input}"),
    ])
    chain = prompt | llm | StrOutputParser()

    print("▶ 스트리밍 시작:")
    for chunk in chain.stream({"input": "Python에서 제너레이터와 이터레이터의 차이를 설명해줘"}):
        print(chunk, end="", flush=True)
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 예제 4: 대화 히스토리 (멀티턴)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def example_4_chat_history():
    print("\n" + "="*50)
    print("예제 4: 멀티턴 대화 (히스토리 수동 관리)")
    print("="*50)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 루트 원인 분석(RCA) 전문가입니다."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    chain = prompt | llm | StrOutputParser()

    history = []

    def chat(user_input: str) -> str:
        response = chain.invoke({"history": history, "input": user_input})
        # 히스토리 누적
        history.append(HumanMessage(content=user_input))
        history.append(AIMessage(content=response))
        return response

    # 멀티턴 대화
    print("User: CPU 사용률이 갑자기 90%를 넘었어요.")
    print("AI:", chat("CPU 사용률이 갑자기 90%를 넘었어요."))

    print("\nUser: 어떤 프로세스를 먼저 확인해야 하나요?")
    print("AI:", chat("어떤 프로세스를 먼저 확인해야 하나요?"))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 예제 5: Tool Use + ReAct 에이전트 (LangGraph)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@tool
def get_server_metrics(server_name: str) -> str:
    """지정한 서버의 현재 CPU, 메모리, 디스크 사용률을 반환합니다."""
    # 실제 환경에서는 Prometheus API 호출
    mock_data = {
        "web_linux":  {"cpu": 85, "memory": 72, "disk": 91},
        "was_windows": {"cpu": 45, "memory": 60, "disk": 55},
        "db_windows":  {"cpu": 30, "memory": 88, "disk": 70},
    }
    data = mock_data.get(server_name, {"error": "서버를 찾을 수 없음"})
    return str(data)


@tool
def get_recent_logs(server_name: str, lines: int = 10) -> str:
    """지정한 서버의 최근 로그를 반환합니다."""
    mock_logs = {
        "web_linux": "ERROR: 503 Service Unavailable\nERROR: Connection timeout to WAS\nWARN: High disk usage detected",
        "was_windows": "INFO: Request processed in 1200ms\nWARN: Thread pool 80% utilized",
        "db_windows": "INFO: Query executed in 50ms\nERROR: Deadlock detected on table orders",
    }
    return mock_logs.get(server_name, "로그 없음")


# def example_5_react_agent():
#     print("\n" + "="*50)
#     print("예제 5: ReAct 에이전트 (Tool Use)")
#     print("="*50)

#     tools = [get_server_metrics, get_recent_logs]

#     # LangGraph ReAct 에이전트 생성
#     # agent = create_react_agent(
#     #     model=llm,
#     #     tools=tools,
#     #     state_modifier=(
#     #         "당신은 AIOps 루트 원인 분석 전문가입니다. "
#     #         "주어진 도구를 사용해 서버 상태를 조사하고 근본 원인을 파악하세요."
#     #     ),
#     # )
#     prompt = ChatPromptTemplate.from_messages([
#         ("system", "당신은 AIOps 루트 원인 분석 전문가입니다. 주어진 도구를 사용해 서버 상태를 조사하고 근본 원인을 파악하세요."),
#         ("human", "{input}"),
#         ("placeholder", "{agent_scratchpad}"),
#     ])
    
#     user_query = "web_linux 서버에 문제가 발생했습니다. 원인을 분석해주세요."
#     print(f"User: {user_query}\n")

#     agent = create_react_agent(llm, tools, prompt)
#     agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

#     result = agent_executor.invoke({"input": user_query})
#     print("Agent:", result["output"])
        
#     result = agent.invoke({"messages": [HumanMessage(content=user_query)]})

#     # 최종 AI 응답만 출력
#     final_msg = result["messages"][-1]
#     print("Agent:", final_msg.content)

def example_5_react_agent():
    print("\n" + "="*50)
    print("예제 5: ReAct 에이전트 (Tool Use)")
    print("="*50)

    from langgraph.prebuilt import create_react_agent  # ✅ 여기
    from langchain_core.messages import HumanMessage

    tools = [get_server_metrics, get_recent_logs]

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=(                           # ✅ state_modifier → prompt
            "당신은 AIOps 루트 원인 분석 전문가입니다. "
            "주어진 도구를 사용해 서버 상태를 조사하고 근본 원인을 파악하세요."
        ),
    )

    user_query = "web_linux 서버에 문제가 발생했습니다. 원인을 분석해주세요."
    print(f"User: {user_query}\n")

    result = agent.invoke({"messages": [HumanMessage(content=user_query)]})
    print("Agent:", result["messages"][-1].content)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 예제 6: 구조화 출력 (with_structured_output)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
from pydantic import BaseModel, Field
from typing import List

class RCAResult(BaseModel):
    """루트 원인 분석 결과"""
    root_cause: str = Field(description="근본 원인")
    affected_services: List[str] = Field(description="영향받는 서비스 목록")
    severity: str = Field(description="심각도: LOW / MEDIUM / HIGH / CRITICAL")
    recommended_actions: List[str] = Field(description="권장 조치 사항")

def example_6_structured_output():
    print("\n" + "="*50)
    print("예제 6: 구조화 출력 (Pydantic 모델)")
    print("="*50)

    structured_llm = llm.with_structured_output(RCAResult)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 AIOps RCA 분석기입니다. 주어진 증상을 분석해 구조화된 결과를 반환하세요."),
        ("human", "증상: {symptoms}"),
    ])

    chain = prompt | structured_llm

    result: RCAResult = chain.invoke({
        "symptoms": (
            "web_linux 서버 CPU 85%, 디스크 91% 사용 중. "
            "최근 503 에러 다수 발생. WAS 연결 타임아웃 로그 확인됨."
        )
    })

    print(f"근본 원인   : {result.root_cause}")
    print(f"영향 서비스 : {result.affected_services}")
    print(f"심각도      : {result.severity}")
    print("권장 조치   :")
    for action in result.recommended_actions:
        print(f"  - {action}")


# ─────────────────────────────────────────────
# 실행 엔트리포인트
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # example_1_basic()
    # example_2_chain()
    # example_3_streaming()
    # example_4_chat_history()
    # example_5_react_agent()
    example_6_structured_output()
