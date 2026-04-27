import anthropic
import json

client = anthropic.Anthropic()

# ── Tools 정의 ──────────────────────────────────
def get_weather(city: str) -> str:
    """실제로는 API 호출. 여기선 더미 데이터"""
    data = {
        "서울": "맑음, 22도",
        "부산": "흐림, 18도",
        "제주": "비, 15도"
    }
    return data.get(city, "알 수 없는 도시")

def send_alert(message: str) -> str:
    """알림 전송 (더미)"""
    print(f"[알림 전송] {message}")
    return "알림 전송 완료"

# Claude에게 알려줄 Tool 스키마
TOOLS = [
    {
        "name": "get_weather",
        "description": "도시의 현재 날씨를 조회한다",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "도시 이름"}
            },
            "required": ["city"]
        }
    },
    {
        "name": "send_alert",
        "description": "사용자에게 알림 메시지를 전송한다",
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "전송할 메시지"}
            },
            "required": ["message"]
        }
    }
]

# ── Tool 실행기 ─────────────────────────────────
def run_tool(name: str, inputs: dict) -> str:
    if name == "get_weather":
        return get_weather(inputs["city"])
    elif name == "send_alert":
        return send_alert(inputs["message"])
    return "알 수 없는 Tool"

# ── 에이전트 루프 ────────────────────────────────
def run_agent(goal: str):
    print(f"\n목표: {goal}")
    print("=" * 40)

    messages = [{"role": "user", "content": goal}]

    while True:
        # 1. Claude에게 다음 행동 결정 요청
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1024,
            tools=TOOLS,
            messages=messages
        )

        # 2. 결과 확인
        if response.stop_reason == "end_turn":
            # 목표 달성 → 루프 종료
            final = next(b.text for b in response.content if hasattr(b, "text"))
            print(f"\n최종 답변: {final}")
            return final

        # 3. Tool 호출 처리
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"\n[행동] {block.name}({block.input})")
                result = run_tool(block.name, block.input)
                print(f"[관찰] {result}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        # 4. 관찰 결과를 messages에 추가 → 다음 루프
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user",      "content": tool_results})


# ── 실행 ─────────────────────────────────────────
run_agent("서울과 제주 날씨를 확인하고, 비가 오는 곳이 있으면 알림을 보내줘")