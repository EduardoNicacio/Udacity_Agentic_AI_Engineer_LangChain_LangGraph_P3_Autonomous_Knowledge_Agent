"""Compatibility helpers for invoking MCP-backed tools from sync agent nodes.

Why this exists:
    ``langchain-mcp-adapters`` (>= 0.3.0) combined with ``langchain-core`` (>= 1.0)
    returns ``StructuredTool`` objects that only support *async* invocation.
    Calling ``tool.invoke(...)`` from a synchronous node raises
    ``NotImplementedError: StructuredTool does not support sync invocation``.

    MCP results are also wrapped as content blocks (``[{"type": "text",
    "text": "<json>"}]``) instead of the plain dict/list the agents expect.

``invoke_tool`` papers over both differences so agent nodes can stay synchronous:

1. Try the fast path: ``tool.invoke(...)``.
2. On ``NotImplementedError``, fall back to ``tool.ainvoke(...)`` (running it on
   an event loop, or on a worker thread when one is already running).
3. Unwrap MCP content blocks and parse the JSON payload so callers always
   receive plain Python dicts/lists.

Falls back to the raw result whenever unwrapping is not possible, so behaviour
with direct (non-MCP) tools is unchanged.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any


def _unwrap_mcp_content(result: Any) -> Any:
    """Parse MCP content blocks (``[{"type": "text", "text": ...}]``) into Python objects."""
    if not (isinstance(result, list) and result and isinstance(result[0], dict)):
        return result
    if result[0].get("type") != "text" or "text" not in result[0]:
        return result

    text = "".join(
        block.get("text", "") for block in result
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()
    if not text:
        return result

    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        # Plain-text payload: return the text itself when it is the whole result.
        return text if len(result) == 1 else result


def _run_ainvoke(tool: Any, args: dict) -> Any:
    """Await ``tool.ainvoke`` from synchronous code."""
    coro = tool.ainvoke(args)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # A loop is already running in this thread: execute on a worker thread.
    outcome: dict[str, Any] = {}

    def _target() -> None:
        try:
            outcome["result"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            outcome["error"] = exc

    worker = threading.Thread(target=_target)
    worker.start()
    worker.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def invoke_tool(tool: Any, args: dict | None = None, **kwargs: Any) -> Any:
    """Invoke an MCP or direct tool from a sync context and unwrap its result.

    Args:
        tool: A LangChain tool (MCP ``StructuredTool`` or a direct callable wrapper).
        args: Positional input dict for the tool.
        **kwargs: Additional keyword inputs for the tool.

    Returns:
        The tool result with MCP content blocks unwrapped to dict/list/str.

    Raises:
        Exception: Any error raised by the tool itself (propagated unchanged).
    """
    args = args or {}

    try:
        result = tool.invoke(args, **kwargs)
    except NotImplementedError:
        result = _run_ainvoke(tool, args)

    return _unwrap_mcp_content(result)
