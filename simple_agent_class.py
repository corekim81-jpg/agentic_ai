import anthropic

class SimpleAgent:
    def __init__(self, tools: list, tool_runner):
        self.client = anthropic.Anthropic()
        self.tools = tools
        self.tool_runner = tool_runner
        self.max_steps = 10          # 무한루프 방지

    def run(self, goal: str) -> str:
        messages = [{"role": "user", "content": goal}]
        step = 0

        while step < self.max_steps:
            step += 1
            response = self.client.messages.create(
                model="claude-opus-4-6",
                max_tokens=1024,
                tools=self.tools,
                messages=messages
            )

            # 종료 조건
            if response.stop_reason == "end_turn":
                return next(
                    b.text for b in response.content if hasattr(b, "text")
                )

            # Tool 실행
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = self.tool_runner(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result)
                    })

            # 다음 루프 준비
            messages += [
                {"role": "assistant", "content": response.content},
                {"role": "user",      "content": tool_results}
            ]

        return "최대 스텝 초과 — 목표 미달성"


# 사용
agent = SimpleAgent(tools=TOOLS, tool_runner=run_tool)
result = agent.run("서울 날씨 확인 후 맑으면 '산책 좋은 날'이라고 알림 보내줘")