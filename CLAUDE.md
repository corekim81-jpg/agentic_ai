# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running

```bash
python simple_agent.py
```

Requires `ANTHROPIC_API_KEY` set in the environment.

## Architecture

This is a minimal agentic AI example demonstrating the ReAct (Reason + Act) loop pattern using the Anthropic Python SDK.

**`simple_agent.py`** — single-file agent with three sections:

1. **Tool definitions** — Python functions (`get_weather`, `send_alert`) plus a `TOOLS` list containing their JSON schemas that Claude receives to understand what it can call.
2. **Tool dispatcher** (`run_tool`) — routes Claude's tool-use decisions to the corresponding Python function.
3. **Agent loop** (`run_agent`) — drives the conversation:
   - Sends `messages` to Claude with the tool schemas
   - If `stop_reason == "end_turn"`, Claude is done → print final answer and return
   - If Claude returns `tool_use` blocks, execute each tool, collect results as `tool_result` content, append both the assistant turn and the tool results to `messages`, then loop again

The loop continues until Claude decides no more tool calls are needed. This pattern (observe → decide → act → append → repeat) is the core of the agentic loop and is the key concept being demonstrated.
