import asyncio
import os
import logging
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)

SERVER_CONNECT_TIMEOUT = 30.0


def _build_server_configs() -> list[dict]:
    tavily_key = os.getenv("TAVILY_API_KEY", "")
    workspace_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "workspace")
    )

    return [
        {
            "name": "tavily-server",
            "params": StdioServerParameters(
                command="npx",
                args=["-y", "tavily-mcp@0.2.1"],
                env={
                    **os.environ,
                    "TAVILY_API_KEY": tavily_key,
                },
            ),
        },
        {
            "name": "filesystem-server",
            "params": StdioServerParameters(
                command="npx",
                args=[
                    "-y",
                    "@modelcontextprotocol/server-filesystem@0.6.2",
                    workspace_path,
                ],
                env=os.environ.copy(),
            ),
        },
        {
            "name": "thinking-server",
            "params": StdioServerParameters(
                command="npx",
                args=["-y", "@modelcontextprotocol/server-sequential-thinking"],
                env=os.environ.copy(),
            ),
        },
    ]


TOOL_ALLOWLIST: set[str] = {
    "tavily-search",
    "sequentialthinking",
    "read_file",
    "write_file",
}


class MCPManager:
    def __init__(self):
        self.sessions: dict[str, ClientSession] = {}
        self.tool_registry: dict[str, str] = {}
        self.all_tools: list[dict] = []
        self._server_tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        server_configs = _build_server_configs()

        ready_events: dict[str, asyncio.Event] = {
            cfg["name"]: asyncio.Event() for cfg in server_configs
        }

        for cfg in server_configs:
            task = asyncio.create_task(
                self._run_server(cfg["name"], cfg["params"], ready_events[cfg["name"]]),
                name=f"mcp-{cfg['name']}",
            )
            self._server_tasks.append(task)

        for name, event in ready_events.items():
            try:
                await asyncio.wait_for(event.wait(), timeout=SERVER_CONNECT_TIMEOUT)
                logger.info(f"[MCP] ✓ {name} is ready")
            except asyncio.TimeoutError:
                logger.warning(
                    f"[MCP] ⚠ {name} did not connect within "
                    f"{SERVER_CONNECT_TIMEOUT}s — skipping"
                )

        logger.info(
            f"[MCP] All servers processed. "
            f"Total tools available: {len(self.all_tools)}"
        )

    async def _run_server(
        self,
        server_name: str,
        params: StdioServerParameters,
        ready_event: asyncio.Event,
    ) -> None:
        logger.info(f"[MCP] Connecting to {server_name}...")

        try:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    logger.info(
                        f"[MCP] ✓ {server_name} — initialize() handshake complete"
                    )

                    tools_result = await session.list_tools()

                    self.sessions[server_name] = session

                    for tool in tools_result.tools:
                        self.tool_registry[tool.name] = server_name

                        if tool.name not in TOOL_ALLOWLIST:
                            logger.info(
                                f"[MCP]   └─ tool discovered (not forwarded): "
                                f"{tool.name} ({server_name})"
                            )
                            continue

                        bedrock_tool = self._convert_tool_to_bedrock_format(tool)
                        self.all_tools.append(bedrock_tool)

                        logger.info(
                            f"[MCP]   └─ tool registered: {tool.name} ({server_name})"
                        )

                    ready_event.set()

                    await asyncio.Future()

        except asyncio.CancelledError:
            logger.info(f"[MCP] {server_name} — connection closed")
            raise

        except Exception as exc:
            logger.error(f"[MCP] {server_name} — failed to connect: {exc}", exc_info=True)
            ready_event.set()

    async def call_tool(self, tool_name: str, tool_args: dict) -> str:
        server_name = self.tool_registry.get(tool_name)
        if not server_name:
            raise ValueError(
                f"Unknown tool: '{tool_name}'. "
                f"Known tools: {list(self.tool_registry.keys())}"
            )

        session = self.sessions[server_name]

        logger.info(f"[MCP] ─► calling tool: {tool_name} on {server_name}")

        result = await session.call_tool(tool_name, tool_args)

        output = _extract_text_from_result(result)

        logger.info(f"[MCP] ◄─ result received ({len(output)} chars)")
        return output

    def get_tools_for_bedrock(self) -> list[dict]:
        return self.all_tools

    async def stop(self) -> None:
        logger.info("[MCP] Shutting down all servers...")
        for task in self._server_tasks:
            task.cancel()
        await asyncio.gather(*self._server_tasks, return_exceptions=True)
        logger.info("[MCP] All servers stopped.")

    @staticmethod
    def _convert_tool_to_bedrock_format(tool: Any) -> dict:
        input_schema = (
            dict(tool.inputSchema)
            if tool.inputSchema
            else {}
        )

        if input_schema.get("type") != "object":
            input_schema["type"] = "object"
        if "properties" not in input_schema:
            input_schema["properties"] = {}

        return {
            "toolSpec": {
                "name": tool.name,
                "description": tool.description or f"Tool: {tool.name}",
                "inputSchema": {"json": input_schema},
            }
        }


def _extract_text_from_result(result: Any) -> str:
    if not result or not result.content:
        return "(empty result)"

    parts = []
    for block in result.content:
        if hasattr(block, "text"):
            parts.append(block.text)
        elif hasattr(block, "data"):
            parts.append(f"[binary content: {type(block).__name__}]")

    return "\n".join(parts) if parts else "(no text content)"
