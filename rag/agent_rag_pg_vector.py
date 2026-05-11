# pip install langchain-community chromadb sentence-transformers langchain-ollama langgraph

"""
Agentic RAG - LangGraph + Ollama (로컬 임베딩)
흐름: 질문 → 검색 필요 판단 → 벡터DB 검색 → LLM 답변
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# 스크립트 파일 기준 절대 경로로 자동 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# from langchain_community.vectorstores import Chroma
from langchain_postgres.vectorstores import PGVector
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # ← 수정
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

# ── 설정 ──────────────────────────────
OLLAMA_URL = "http://192.168.0.42:11434"
# MODEL = "qwen3:8b"
MODEL = "microrca"

# 빠른 모델로 교체
# MODEL = "llama3.2:latest"   # 2GB, 매우 빠름

# 질문: 26년 2월 3일에 web_linux 서버에 문제가 있엇니?

# [답변]
# {"name": "search_documents", "parameters": {"q": "web\_linux\\u2019\uae0;\\u314d\\u516c\\u3057\\u306f\\u5408\\u4e3b\\u3002"}}


# 또는
# MODEL = "gemma3:latest"     # 3.3GB, 빠르고 한국어 괜찮음
# 질문: 26년 2월 3일에 web_linux 서버에 문제가 있엇니?
# [오류] registry.ollama.ai/library/gemma3:latest does not support tools (status code: 400)
# 다시 질문해주세요.
# gemma3는 툴(Tool) 호출을 지원 안 해요. 툴 지원하는 모델로 바꿔야 해요:


# PostgreSQL 연결 정보 (ontune DB 기준)
CONNECTION_STRING = "postgresql+psycopg2://postgres:ontune@localhost:5432/ontune"
COLLECTION_NAME = "rag_documents"  # 벡터 컬렉션 이름

# CHROMA_DIR = "./chroma_db"   # 벡터DB 저장 경로

# ── 1. 임베딩 모델 (로컬, 무료) ──────────
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    # 한국어 포함 다국어 지원
)

# ── 2. 문서 로드 & 벡터DB 생성 ──────────
# def build_vectordb(doc_paths: list) -> Chroma:
def build_vectordb(doc_paths: list) -> PGVector:    
    """문서를 청크로 분할해서 ChromaDB에 저장"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    all_docs = []
    for path in doc_paths:
        if path.endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        chunks = splitter.split_documents(docs)
        all_docs.extend(chunks)
        print(f"[로드] {path} → {len(chunks)}개 청크")

    # vectordb = Chroma.from_documents(
    vectordb = PGVector.from_documents(    
        documents=all_docs,
        embedding=embeddings,
        # persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
        connection=CONNECTION_STRING,
        pre_delete_collection=True  # True면 기존 데이터 삭제 후 재적재
    )
    print(f"[완료] 총 {len(all_docs)}개 청크 → ChromaDB 저장")
    return vectordb

# def load_vectordb() -> Chroma:
def load_vectordb() -> PGVector:    
    # 기존 컬렉션 불러오기 (ChromaDB의 persist_directory와 동일 역할)
    # return Chroma(
    #     persist_directory=CHROMA_DIR,
    #     embedding_function=embeddings,
    # )
    return PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=CONNECTION_STRING,
    )

# ── 3. RAG Tool 정의 ─────────────────
vectordb = None  # 전역 벡터DB

@tool
def search_documents(query: str, k: int = 4) -> str:
    """
    내부 문서에서 관련 내용을 검색합니다.
    질문과 관련된 문서가 있을 것 같을 때 사용하세요.
    query: 검색할 내용
    k: 가져올 문서 수
    """
    global vectordb
    if vectordb is None:
        return "[오류] 문서가 로드되지 않았습니다."

    results = vectordb.similarity_search_with_score(query, k=k)

    if not results:
        return "관련 문서를 찾지 못했습니다."

    output = [f"[검색 결과: '{query}']\n"]
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get("source", "알 수 없음")
        output.append(
            f"[{i}] 관련도: {1-score:.2f} | 출처: {source}\n"
            f"{doc.page_content}\n"
        )
    return "\n".join(output)


@tool
def search_microrca_docs(query: str) -> str:
    """
    MicroRCA 관련 문서(장애 이력, 분석 결과, 설정 파일)를 검색합니다.
    AIOps 관련 질문이 들어오면 이 도구를 사용하세요.
    """
    return search_documents.invoke({"query": query, "k": 5})

# ── 4. Agentic RAG 에이전트 ──────────
def build_rag_agent():
    # llm = ChatOllama(
    #     model=MODEL,
    #     base_url=OLLAMA_URL,
    #     temperature=0.3,
    #     num_ctx=8192,
    # )
    llm = ChatOllama(
        model=MODEL,
        base_url=OLLAMA_URL,
        temperature=0.3,
        num_ctx=4096,      # 8192 → 4096으로 줄이기
        num_predict=512,   # 답변 길이 제한
        timeout=120,       # 2분 타임아웃
    )

    # system_prompt = """당신은 내부 문서를 기반으로 답변하는 AI 어시스턴트입니다.
    system_prompt = """/no_think
                    당신은 내부 문서를 기반으로 답변하는 AI 어시스턴트입니다.

                    [원칙]
                    1. 질문이 내부 문서와 관련 있으면 반드시 search_documents 도구를 먼저 사용하세요
                    2. 검색 결과를 바탕으로 답변하고, 출처를 명시하세요
                    3. 문서에서 찾을 수 없는 내용은 모른다고 솔직하게 말하세요
                    4. 한국어로 답변하세요
                    """
    agent = create_react_agent(
        llm,
        tools=[search_documents, search_microrca_docs],
        # state_modifier=system_prompt,   # ← 구버전
        prompt=system_prompt,  # ← 신버전
    )
    return agent

# ── 5. 실행 ──────────────────────────
def main():
    global vectordb

    # 문서 경로 설정 (본인 문서로 변경)
    DOC_PATHS = [
        os.path.join(BASE_DIR, "docs", "microrca_manual.txt"),
        # "./docs/banksystem_guide.pdf",
        # 더 추가 가능
    ]

    # 벡터DB 초기화 (처음 한 번만, 이후엔 load)
    # if not os.path.exists(CHROMA_DIR):
    #     print("벡터DB 생성 중...")
    #     vectordb = build_vectordb(DOC_PATHS)
    # else:
    #     print("기존 벡터DB 로드 중...")
    #     vectordb = load_vectordb()
    
    
    # pgvector — DB에 컬렉션이 있으면 로드, 없으면 빌드
    try:
        vectordb = load_vectordb()
        test = vectordb.similarity_search("test", k=1)
        
        if len(test) == 0:
            print("[pgvector] 컬렉션이 비어있음 → 빌드 시작")
            vectordb = build_vectordb(DOC_PATHS)    # ← 바로 빌드
        else:
            print("[pgvector] 기존 컬렉션 로드 완료")

    except Exception as e:
        print(f"[pgvector] 로드 실패 → 빌드 시작: {e}")
        vectordb = build_vectordb(DOC_PATHS)
    
    

    # 에이전트 생성
    agent = build_rag_agent()

    print("\n=== Agentic RAG 챗봇 ===")
    print("종료: Ctrl+C\n")

    # while True:
    #     query = input("질문: ").strip()
    #     if not query:
    #         continue

    #     result = agent.invoke({
    #         "messages": [HumanMessage(content=query)]
    #     })

    #     # 최종 답변 출력
    #     print(f"\n[답변]\n{result['messages'][-1].content}\n")
    #     print("-" * 50)
    # while True:
    #     query = input("질문: ").strip()
    #     if not query:
    #         continue

    #     try:
    #         # # 매 질문마다 새 메시지로 시작 (히스토리 초기화)
    #         # result = agent.invoke({
    #         #     "messages": [HumanMessage(content=query)]
    #         # })
    #         # print(f"\n[답변]\n{result['messages'][-1].content}\n")
    #         # print("-" * 50)
    #         # 수정 - 스트리밍
    #         print("\n[답변]")
    #         for chunk in agent.stream({"messages": [HumanMessage(content=query)]}):
    #             if "agent" in chunk:
    #                 msgs = chunk["agent"].get("messages", [])
    #                 for msg in msgs:
    #                     if hasattr(msg, "content") and msg.content:
    #                         print(msg.content, end="", flush=True)
            
    #         print("\n" + "-"*50)

    #     except Exception as e:
    #         print(f"[오류] {e}")
    #         print("다시 질문해주세요.\n")
    while True:
        query = input("질문: ").strip()
        if not query:
            continue

        try:
            print("\n[답변]")
            final_answer = ""

            for chunk in agent.stream({"messages": [HumanMessage(content=query)]}):
                if "agent" in chunk:
                    msgs = chunk["agent"].get("messages", [])
                    for msg in msgs:
                        if hasattr(msg, "content") and msg.content:
                            content = msg.content
                            if "</think>" in content:
                                content = content.split("</think>")[-1].strip()
                            final_answer = content  # 덮어쓰기 (마지막 것만 유지)

            print(final_answer)  # 루프 끝난 후 한 번만 출력
            print("-" * 50)

        except Exception as e:
            print(f"[오류] {e}")
            print("다시 질문해주세요.\n")

if __name__ == "__main__":
    main()