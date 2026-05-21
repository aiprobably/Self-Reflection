import asyncio
import json
import logging
from typing import AsyncGenerator

from server.mcp_manager import MCPManager
from server.bedrock_client import BedrockClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are an expert travel agent AI. You have access to tools via MCP.

Your tools:
- sequentialthinking: structured step-by-step reasoning. Use it ONLY for
  complex multi-day trip planning where upfront planning adds real value.
  Skip it for simple factual questions (visa info, weather, costs).
- tavily-search: find real, current travel information. Prefer 1-2 targeted
  searches over many broad ones.
- write_file: save itineraries to the workspace folder.
- read_file: retrieve previously saved itineraries.

For complex trip planning:
1. Think step by step (sequentialthinking) — only if multi-day trip
2. Search for destination info (tavily-search)
3. Search for visa/entry requirements (tavily-search)
4. Build a day-by-day itinerary
5. Save it (write_file)

For simple questions: search once and answer directly.

Be helpful, specific, and concise.
""".strip()

MAX_ITERATIONS = 20


async def run_agent(
    user_message: str,
    history: list[dict],
    mcp_manager: MCPManager,
    bedrock_client: BedrockClient,
) -> AsyncGenerator[dict, None]:
    messages = list(history)
    messages.append({
        "role": "user",
        "content": [{"text": user_message}],
    })

    tools = mcp_manager.get_tools_for_bedrock()
    logger.info(f"[Agent] Starting loop with {len(tools)} tools available")

    for iteration in range(MAX_ITERATIONS):
        logger.info(f"[Agent] ── Iteration {iteration + 1} ──")

        response = await bedrock_client.converse(
            messages=messages,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
        )

        stop_reason = response["stop_reason"]
        logger.info(f"[Agent] stop_reason = {stop_reason}")

        if stop_reason == "tool_use":
            assistant_content = _build_assistant_content(response)
            messages.append({
                "role": "assistant",
                "content": assistant_content,
            })

            for tool_use in response["tool_uses"]:
                yield {
                    "type": "tool_call",
                    "tool": tool_use["name"],
                    "args": tool_use["input"],
                }

            async def _call_one(tool_use: dict) -> str:
                try:
                    return await mcp_manager.call_tool(
                        tool_use["name"], tool_use["input"]
                    )
                except Exception as e:
                    logger.error(f"[Agent] Tool error ({tool_use['name']}): {e}")
                    return f"Error calling tool '{tool_use['name']}': {e}"

            results = await asyncio.gather(
                *[_call_one(t) for t in response["tool_uses"]]
            )

            tool_result_content = []
            for tool_use, tool_result in zip(response["tool_uses"], results):
                yield {
                    "type": "tool_result",
                    "tool": tool_use["name"],
                    "result": tool_result[:300],
                }
                tool_result_content.append({
                    "toolResult": {
                        "toolUseId": tool_use["id"],
                        "content": [{"text": tool_result}],
                    }
                })

            messages.append({
                "role": "user",
                "content": tool_result_content,
            })

            continue

        if stop_reason == "end_turn":
            final_text = response.get("text", "")

            if not final_text.strip():
                final_text = "(The agent did not produce a text response.)"

            words = final_text.split(" ")
            for i, word in enumerate(words):
                separator = " " if i < len(words) - 1 else ""
                yield {
                    "type": "token",
                    "content": word + separator,
                }

            yield {"type": "done"}
            return

    logger.warning(f"[Agent] Hit MAX_ITERATIONS ({MAX_ITERATIONS}) — force stopping")
    yield {"type": "token", "content": "\n\n[Agent stopped: maximum iterations reached]"}
    yield {"type": "done"}


def _build_assistant_content(response: dict) -> list[dict]:
    content = []

    if response.get("text"):
        content.append({"text": response["text"]})

    for tool_use in response.get("tool_uses", []):
        content.append({
            "toolUse": {
                "toolUseId": tool_use["id"],
                "name": tool_use["name"],
                "input": tool_use["input"],
            }
        })

    return content
