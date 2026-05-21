import asyncio
import os
import json
import logging
import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)


class BedrockClient:
    def __init__(self):
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        )
        self.model_id = os.getenv(
            "AWS_MODEL_ID", "global.anthropic.claude-sonnet-4-6"
        )
        logger.info(f"[Bedrock] Initialized with model: {self.model_id}")

    async def converse(
        self,
        messages: list[dict],
        tools: list[dict],
        system_prompt: str,
    ) -> dict:
        logger.info(f"[Bedrock] Calling converse() with {len(messages)} messages, "
                    f"{len(tools)} tools")

        try:
            tool_config = {
                "tools": tools,
                "toolChoice": {"auto": {}},
            } if tools else {}

            response = await asyncio.to_thread(
                self.client.converse,
                modelId=self.model_id,
                messages=messages,
                system=[{"text": system_prompt}],
                toolConfig=tool_config,
            )

        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            error_msg = e.response["Error"]["Message"]
            logger.error(f"[Bedrock] API error {error_code}: {error_msg}")
            raise RuntimeError(f"Bedrock API error: {error_code} — {error_msg}") from e

        return self._parse_response(response)

    def _parse_response(self, response: dict) -> dict:
        stop_reason = response.get("stopReason", "end_turn")
        output_message = response.get("output", {}).get("message", {})
        content_blocks = output_message.get("content", [])

        result = {
            "stop_reason": stop_reason,
            "text": "",
            "tool_uses": [],
            "raw_response": response,
        }

        for block in content_blocks:
            if "text" in block:
                result["text"] += block["text"]
            elif "toolUse" in block:
                tool_use = block["toolUse"]
                result["tool_uses"].append({
                    "id": tool_use["toolUseId"],
                    "name": tool_use["name"],
                    "input": tool_use.get("input", {}),
                })

        logger.info(
            f"[Bedrock] stop_reason={stop_reason}, "
            f"text_len={len(result['text'])}, "
            f"tool_calls={len(result['tool_uses'])}"
        )

        return result

    @staticmethod
    def build_tool_result_message(tool_use_id: str, tool_name: str, result: str) -> dict:
        return {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "content": [{"text": result}],
                    }
                }
            ],
        }
