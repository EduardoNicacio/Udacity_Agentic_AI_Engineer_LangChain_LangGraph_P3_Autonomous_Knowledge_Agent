"""Tests for agentic.tools.mcp_compat - sync-safe MCP tool invocation.

Regression coverage for the langchain-mcp-adapters >= 0.3.0 breaking change where
MCP-backed StructuredTool objects reject sync .invoke() and wrap results as
content blocks ([{"type": "text", "text": "<json>"}]).
"""

import json

from agentic.tools.mcp_compat import _unwrap_mcp_content, invoke_tool


class FakeAsyncMCPTool:
    """Simulates an MCP StructuredTool: async-only invoke, content-block results."""

    name = "kb_search"

    def invoke(self, args):
        raise NotImplementedError("StructuredTool does not support sync invocation.")

    async def ainvoke(self, args):
        payload = [{"article_id": "a1", "title": "Refund Policy", "score": 12}]
        return [{"type": "text", "text": json.dumps(payload)}]


class FakeDirectTool:
    """Simulates a direct (non-MCP) tool wrapper: sync invoke, plain results."""

    name = "direct"

    def invoke(self, args):
        return {"status": "ok", "input": args}


def test_invoke_tool_falls_back_to_ainvoke_for_mcp_tools():
    result = invoke_tool(FakeAsyncMCPTool(), {"ticket_text": "refund please"})
    assert isinstance(result, list)
    assert result[0]["title"] == "Refund Policy"
    assert result[0]["score"] == 12


def test_invoke_tool_unwraps_single_object_payload():
    class Tool(FakeAsyncMCPTool):
        async def ainvoke(self, args):
            return [{"type": "text", "text": json.dumps({"status": "written", "memory_id": "m1"})}]

    result = invoke_tool(Tool(), {})
    assert result == {"status": "written", "memory_id": "m1"}


def test_invoke_tool_unwraps_plain_text_payload():
    class Tool(FakeAsyncMCPTool):
        async def ainvoke(self, args):
            return [{"type": "text", "text": "plain answer"}]

    assert invoke_tool(Tool(), {}) == "plain answer"


def test_invoke_tool_passes_through_direct_tools_unchanged():
    result = invoke_tool(FakeDirectTool(), {"email": "a@b.com"})
    assert result == {"status": "ok", "input": {"email": "a@b.com"}}


def test_invoke_tool_propagates_tool_errors():
    class BrokenTool(FakeAsyncMCPTool):
        def invoke(self, args):
            raise ValueError("ticket not found")

    try:
        invoke_tool(BrokenTool(), {})
    except ValueError as exc:
        assert "ticket not found" in str(exc)
    else:
        raise AssertionError("expected ValueError to propagate")


def test_unwrap_returns_non_content_blocks_unchanged():
    assert _unwrap_mcp_content({"a": 1}) == {"a": 1}
    assert _unwrap_mcp_content([1, 2, 3]) == [1, 2, 3]
    assert _unwrap_mcp_content([]) == []
    assert _unwrap_mcp_content(None) is None


def test_unwrap_keeps_mixed_content_blocks_fallback():
    blocks = [{"type": "image", "data": "x"}, {"type": "text", "text": "hello"}]
    # Not a pure text-only payload starting with a text block: returned as-is.
    assert _unwrap_mcp_content(blocks) == blocks
