#!/usr/bin/env python
"""Expose the running inference harness to Codex; this proxy never connects to CAN."""

from __future__ import annotations

import argparse
import asyncio

from client import HarnessClient
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import ToolAnnotations


def create_server(url: str, allow_execution: bool = False) -> FastMCP:
    client = HarnessClient(url)
    server = FastMCP(
        "NERO-policy-harness",
        instructions=(
            "Use the existing inference platform only. Read the reference demonstrations and fresh observation "
            "before each decision. In agent mode the robot is paused awaiting your reply. Submit a decision "
            "bound to the current run_id and observation_id; maximum chunks is shown in options. "
            "For executor=code, use run_code with chunks=1 and verify all facts in next_stage.requires. "
            "Never infer metric positions from pixels, change task prompts or limits, or open another CAN controller. "
            "finish requires repeated fresh evidence of correct support, placement, release and retraction. "
            "A backend completion or timeout is not task success. A live Codex session must keep driving the loop."
        ),
    )
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False)
    control = ToolAnnotations(readOnlyHint=False, destructiveHint=True)

    @server.tool(annotations=read)
    async def get_harness_info() -> dict:
        """Read model readiness, task catalog, decision schema and the current run; no hardware connection."""
        return await asyncio.to_thread(client.status)

    @server.tool(annotations=read, structured_output=False)
    async def observe_harness() -> list:
        """Get the current ticket and its real camera images. Read every image before submitting a decision."""
        value = await asyncio.to_thread(client.observation)
        content: list = [value]
        if value.get("pending"):
            for camera, path in value["pending"]["frames"].items():
                content.append({"camera": camera})
                content.append(Image(data=await asyncio.to_thread(client.frame, path), format="jpeg"))
        return content

    @server.tool(annotations=control)
    async def start_harness(
        task_id: str = "body", duration_s: float = 300, mode: str = "agent", executor: str = "code"
    ) -> dict:
        """Start a bounded trial after the human has set up and confirmed the platform. Requires --allow-execution."""
        if not allow_execution:
            raise ValueError("This proxy is observation-only; restart with --allow-execution")
        return await asyncio.to_thread(client.start, task_id, mode, duration_s, False, executor)

    @server.tool(annotations=control)
    async def submit_decision(
        run_id: str, observation_id: str, action: str, evaluation: dict, chunks: int = 1
    ) -> dict:
        """Submit one bounded tool selection with explicit visual evidence; no free-form motion is accepted."""
        if not allow_execution:
            raise ValueError("This proxy is observation-only; restart with --allow-execution")
        return await asyncio.to_thread(
            client.submit,
            {
                "run_id": run_id,
                "observation_id": observation_id,
                "action": action,
                "chunks": chunks,
                "evaluation": evaluation,
            },
        )

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    async def stop_harness(run_id: str) -> dict:
        """Request the platform's existing stop-and-hold flow. This is not a hardware e-stop."""
        return await asyncio.to_thread(client.stop, run_id)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7862")
    parser.add_argument("--allow-execution", action="store_true")
    args = parser.parse_args()
    create_server(args.url, args.allow_execution).run(transport="stdio")


if __name__ == "__main__":
    main()
