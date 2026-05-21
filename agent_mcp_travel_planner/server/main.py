import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

load_dotenv()

from server.mcp_manager import MCPManager
from server.bedrock_client import BedrockClient
from server.agent import run_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
WORKSPACE_DIR = Path(__file__).parent.parent / "workspace"

app = FastAPI(
    title="Travel Agent MCP",
    description="Travel agent using MCP + AWS Bedrock",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    logger.info("═" * 60)
    logger.info("Travel Agent MCP — Starting up")
    logger.info("═" * 60)

    mcp_manager = MCPManager()
    await mcp_manager.start()

    bedrock_client = BedrockClient()

    app.state.mcp_manager = mcp_manager
    app.state.bedrock_client = bedrock_client

    logger.info("═" * 60)
    logger.info(f"Travel Agent MCP — Ready at http://localhost:8000")
    logger.info(f"Tools endpoint: http://localhost:8000/tools")
    logger.info("═" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Travel Agent MCP — Shutting down...")
    if hasattr(app.state, "mcp_manager"):
        await app.state.mcp_manager.stop()


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html_path = FRONTEND_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>frontend/index.html not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text())


@app.get("/tools")
async def get_tools():
    tools = app.state.mcp_manager.get_tools_for_bedrock()
    tool_registry = app.state.mcp_manager.tool_registry

    enriched = []
    for tool in tools:
        spec = tool["toolSpec"]
        enriched.append({
            "name": spec["name"],
            "description": spec["description"],
            "server": tool_registry.get(spec["name"], "unknown"),
            "inputSchema": spec["inputSchema"],
        })

    return JSONResponse({
        "total_tools": len(enriched),
        "servers_connected": list(app.state.mcp_manager.sessions.keys()),
        "tools": enriched,
    })


@app.get("/itinerary")
async def list_itineraries():
    WORKSPACE_DIR.mkdir(exist_ok=True)

    files = []
    for f in WORKSPACE_DIR.iterdir():
        if f.name == ".gitkeep":
            continue
        if f.is_file():
            try:
                content = f.read_text(encoding="utf-8")
            except Exception:
                content = "(binary file)"
            files.append({
                "name": f.name,
                "content": content,
                "size": f.stat().st_size,
            })

    return JSONResponse({"files": files})


@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    user_message = body.get("message", "").strip()
    history = body.get("history", [])

    if not user_message:
        return JSONResponse({"error": "message is required"}, status_code=400)

    mcp_manager = app.state.mcp_manager
    bedrock_client = app.state.bedrock_client

    async def event_generator():
        try:
            async for event in run_agent(
                user_message=user_message,
                history=history,
                mcp_manager=mcp_manager,
                bedrock_client=bedrock_client,
            ):
                yield {"data": json.dumps(event)}

        except Exception as e:
            logger.error(f"[Main] Agent error: {e}", exc_info=True)
            yield {"data": json.dumps({
                "type": "token",
                "content": f"\n\n[Error: {str(e)}]"
            })}
            yield {"data": json.dumps({"type": "done"})}

    return EventSourceResponse(event_generator())
