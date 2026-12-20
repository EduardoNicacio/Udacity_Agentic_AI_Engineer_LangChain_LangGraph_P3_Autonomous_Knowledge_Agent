"""Regression tests for short-term and long-term memory behavior.

Covers the reviewer's required changes:
  - format_conversation: earlier turns are available to agent prompts
  - chat_interface: ONE stable thread_id per session, messages accumulate
  - route_by_label: long-term memory can override the routing decision
  - read_memory: customer-scoped recency read before classification
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from utils import format_conversation
from langchain_core.messages import HumanMessage, AIMessage


# ---------------------------------------------------------------------------
# format_conversation (short-term memory for prompts)
# ---------------------------------------------------------------------------

def test_format_conversation_empty_on_first_turn():
    state = {"messages": [HumanMessage(content="I can't log in")],
             "ticket_text": "I can't log in"}
    # Only the current message exists -> no prior history.
    assert format_conversation(state) == ""


def test_format_conversation_includes_earlier_turns_only():
    state = {
        "messages": [
            HumanMessage(content="I can't log in"),
            AIMessage(content="We escalated your login issue."),
            HumanMessage(content="it still doesn't work"),
        ],
        "ticket_text": "it still doesn't work",  # current turn
    }
    history = format_conversation(state)
    assert "I can't log in" in history
    assert "We escalated your login issue." in history
    # The current turn is passed separately as ticket_text, not duplicated.
    assert "it still doesn't work" not in history


def test_format_conversation_keeps_repeated_phrase_from_earlier_turn():
    # Same words typed in an earlier turn must NOT be dropped.
    state = {
        "messages": [
            HumanMessage(content="it still doesn't work"),
            AIMessage(content="Understood."),
            HumanMessage(content="it still doesn't work"),
        ],
        "ticket_text": "it still doesn't work",
    }
    history = format_conversation(state)
    assert "it still doesn't work" in history  # earlier occurrence kept


# ---------------------------------------------------------------------------
# route_by_label (long-term memory influences the routing decision)
# ---------------------------------------------------------------------------

def _route_state(routing_label, category, memory_context):
    return {
        "ticket_id": "test-route",
        "classification": {"category": category, "routing_label": routing_label},
        "memory_context": memory_context,
    }


def test_route_by_label_normal_resolver_without_memory():
    from agentic.workflow import route_by_label
    state = _route_state("resolver", "billing", [])
    assert route_by_label(state) == "support_tools"


def test_route_by_label_escalates_when_memory_escalated_same_category():
    from agentic.workflow import route_by_label
    memory = [{"customer_id": "angry@example.com", "category": "billing",
               "resolution_type": "escalated",
               "summary": "Escalated: charged multiple times"}]
    state = _route_state("resolver", "billing", memory)
    # Same category previously escalated -> skip automation, go to a human.
    assert route_by_label(state) == "escalation"


def test_route_by_label_resolved_memory_does_not_override():
    from agentic.workflow import route_by_label
    memory = [{"customer_id": "billing@example.com", "category": "billing",
               "resolution_type": "resolved",
               "summary": "Resolved: updated payment method"}]
    state = _route_state("resolver", "billing", memory)
    assert route_by_label(state) == "support_tools"


def test_route_by_label_different_category_memory_does_not_override():
    from agentic.workflow import route_by_label
    memory = [{"customer_id": "angry@example.com", "category": "billing",
               "resolution_type": "escalated",
               "summary": "Escalated: charged multiple times"}]
    # Memory is for billing, current ticket is account -> no override.
    state = _route_state("resolver", "account", memory)
    assert route_by_label(state) == "support_tools"


def test_route_by_label_escalation_label_unchanged():
    from agentic.workflow import route_by_label
    state = _route_state("escalation", "account", [])
    assert route_by_label(state) == "escalation"


# ---------------------------------------------------------------------------
# read_memory (customer-scoped long-term read before classification)
# ---------------------------------------------------------------------------

def test_read_memory_customer_scoped_before_classification():
    db = Path(__file__).resolve().parent.parent / "data" / "core" / "udahub.db"
    if not db.exists():
        pytest.skip("seed DB not created yet (run notebooks 01/02 first)")
    from agentic.tools.memory_tool import read_memory

    # Pre-classification read (category unknown), returning customer.
    rows = read_memory(category="unknown", ticket_text="irrelevant text here",
                       customer_id="a4ab87")
    if not rows:
        pytest.skip("seed row for a4ab87 not present")
    assert all(r["customer_id"] == "a4ab87" for r in rows)

    # A customer with no history gets nothing - no account-wide leakage.
    empty = read_memory(category="unknown", ticket_text="irrelevant text here",
                        customer_id="no-such-customer-xyz")
    assert empty == []


# ---------------------------------------------------------------------------
# chat_interface (one stable thread_id, messages accumulate)
# ---------------------------------------------------------------------------

def _make_mock_classification(category, urgency, routing_label):
    mock_result = MagicMock()
    mock_result.category = category
    mock_result.urgency = urgency
    mock_result.routing_label = routing_label
    return mock_result


def test_chat_interface_single_thread_accumulates_messages():
    from agentic.workflow import compile_graph
    from utils import chat_interface

    graph = compile_graph()
    session = "test-chat-session"

    inputs = iter(["I can't log in", "it still doesn't work", "quit"])

    with patch("builtins.input", side_effect=lambda prompt="": next(inputs)):
        with patch("agentic.agents.classifier_agent.ChatOpenAI") as mock_cls:
            structured = MagicMock()
            # Turn 1 -> account/resolver; turn 2 (no keyword match) -> escalation
            structured.side_effect = [
                _make_mock_classification("account", "medium", "resolver"),
                _make_mock_classification("unknown", "low", "escalation"),
            ]
            mock_cls.return_value.with_structured_output.return_value = structured

            with patch("agentic.agents.resolver_agent._get_kb_search_tools") as mock_kb:
                tool = MagicMock()
                tool.invoke.return_value = [{
                    "article_id": "kb-001", "title": "Login Help",
                    "content": "Reset your password from the login screen.",
                    "tags": "login,password", "score": 10,
                }]
                mock_kb.return_value = [tool]

                with patch("agentic.agents.resolver_agent.ChatOpenAI") as mock_res:
                    resp = MagicMock()
                    resp.content = ("{\"response\": \"Reset your password.\", "
                                    "\"confidence\": 0.9}")
                    mock_res.return_value.return_value = resp

                    with patch("agentic.agents.support_tools_agent._get_support_tools",
                               return_value=[]):
                        with patch("agentic.agents.supervisor_agent._get_memory_tools") as mock_mem:
                            read_tool = MagicMock()
                            read_tool.invoke.return_value = []
                            write_tool = MagicMock()
                            write_tool.invoke.return_value = {"status": "written"}
                            mock_mem.return_value = [read_tool, write_tool]

                            with patch("agentic.agents.supervisor_agent.ChatOpenAI") as mock_sup:
                                sup_resp = MagicMock()
                                sup_resp.content = "Thank you for contacting support!"
                                mock_sup.return_value.return_value = sup_resp

                                with patch("agentic.agents.escalation_agent.ChatOpenAI") as mock_esc:
                                    esc_resp = MagicMock()
                                    esc_resp.content = (
                                        '{"reason": "needs human", "priority": "medium",'
                                        ' "customer_context": "follow-up",'
                                        ' "suggested_actions": ["Call customer"]}')
                                    mock_esc.return_value.return_value = esc_resp

                                    chat_interface(graph, session)

    # ONE thread for the whole session: both turns are in its state.
    snap = graph.get_state({"configurable": {"thread_id": session}})
    messages = snap.values.get("messages", [])
    human_turns = [m.content for m in messages if m.type == "human"]

    assert human_turns == ["I can't log in", "it still doesn't work"]
    assert len(messages) == 4  # 2 human + 2 assistant
    assert snap.values.get("ticket_id") == session  # stable id, no -1/-2 suffix

    # No per-turn thread was ever created (the old bug: ticket-1-1, ticket-1-2...).
    old_style = graph.get_state({"configurable": {"thread_id": f"{session}-1"}})
    assert not old_style.values
