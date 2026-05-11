# pip install langchain-community chromadb sentence-transformers langchain-ollama langgraph

"""
Agentic RAG - LangGraph + Ollama (로컬 임베딩)
흐름: 질문 → 검색 필요 판단 → 벡터DB 검색 → LLM 답변
"""

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# 스크립트 파일 기준 절대 경로로 자동 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

# ── 설정 ──────────────────────────────
OLLAMA_URL = "http://192.168.0.42:11434"
MODEL = "microrca"  # 파인튜닝 한 모델
# MODEL = "llama3.2:latest"


def build_rag_agent():
    llm = ChatOllama(
        model=MODEL,
        base_url=OLLAMA_URL,
        temperature=0.3,
        # temperature=0.1,
        num_ctx=4096,
        # num_ctx=2048,
        num_predict=512,
        timeout=120,
    )
    return llm  # agent 대신 llm 직접 반환


def main():
    llm = build_rag_agent()

    while True:
        user_input = input("\n질문: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        response = llm.invoke([HumanMessage(content=user_input)])
        print(f"\n답변: {response.content}")


if __name__ == "__main__":
    main()
