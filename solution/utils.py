"""Shared utilities for UDA-Hub: DB helpers, structured logger, memory utilities, ticket parser."""

import json
import os
from datetime import datetime, timezone
from contextlib import contextmanager

from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph


Base = declarative_base()


def reset_db(db_path: str, echo: bool = True):
    """Drop the existing SQLite DB file and recreate all tables."""
    if os.path.exists(db_path):
        os.remove(db_path)

    engine = create_engine(f"sqlite:///{db_path}", echo=echo)
    Base.metadata.create_all(engine)


@contextmanager
def get_session(engine: Engine):
    """Context manager for a SQLAlchemy session with auto-commit/rollback."""
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def model_to_dict(instance):
    """Convert a SQLAlchemy model instance to a dictionary."""
    return {
        column.name: getattr(instance, column.name)
        for column in instance.__table__.columns
    }


def log_agent_step(agent: str, action: str, details: dict, ticket_id: str = ""):
    """Emit a structured JSON log line for an agent step.

    Args:
        agent: Name of the agent or node.
        action: Action being performed (e.g., classify_ticket, kb_search).
        details: Dict with action-specific details.
        ticket_id: Optional ticket identifier for correlation.
    """
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "agent": agent,
        "action": action,
        "ticket_id": ticket_id,
        "details": details,
    }
    print(json.dumps(log_entry, default=str))


def format_conversation(state: dict) -> str:
    """Format prior turns from state['messages'] into a transcript for agent prompts.

    Excludes the current turn's human message (it is passed separately as
    ticket_text), so the result contains only EARLIER turns. This is what lets
    agents understand follow-ups like "it still doesn't work".

    Args:
        state: Graph state containing 'messages' and 'ticket_text'.

    Returns:
        A transcript string like "Customer: ...\nAssistant: ...", or "" when
        there is no prior context (first turn of a session).
    """
    messages = list(state.get("messages") or [])
    ticket_text = state.get("ticket_text", "")

    # Drop only the final human message when it is the current ticket, so an
    # identical phrase typed earlier in the session is still kept as history.
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        content = getattr(m, "content", "") or ""
        if not isinstance(content, str):
            content = str(content)
        if getattr(m, "type", "") == "human" and content == ticket_text:
            del messages[i]
            break

    lines = []
    for m in messages:
        content = getattr(m, "content", "") or ""
        if not isinstance(content, str):
            content = str(content)
        role = "Customer" if getattr(m, "type", "") == "human" else "Assistant"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def parse_ticket_input(raw_text: str) -> dict:
    """Parse raw user input into ticket_text and optionally extract user_email.

    Args:
        raw_text: The raw input string from the user.

    Returns:
        dict with keys ticket_text and user_email.
    """
    import re
    email_pattern = r'[\w\.-]+@[\w\.-]+\.\w+'
    emails = re.findall(email_pattern, raw_text)

    ticket_text = raw_text.strip()
    user_email = emails[0] if emails else "unknown@email.com"

    return {
        "ticket_text": ticket_text,
        "user_email": user_email,
    }


def chat_interface(agent: CompiledStateGraph, ticket_id: str):
    """Interactive chat loop using the compiled agent graph.

    Short-term memory: ONE stable thread_id is used for the entire session, so
    the checkpointer accumulates state across turns and each new customer
    message is appended to state['messages'] via the message reducer. Agents
    (classifier/resolver) read earlier turns from state['messages'] to
    understand follow-ups like "it still doesn't work".

    Args:
        agent: Compiled LangGraph state graph.
        ticket_id: Session identifier; becomes the single thread_id for all turns.

    Usage:
        from utils import chat_interface
        from agentic.workflow import compile_graph
        graph = compile_graph()
        chat_interface(graph, "ticket-123")
    """
    print(f"\n--- UDA-Hub Customer Support Agent ---")
    print(f"Session: {ticket_id} (thread_id: {ticket_id})")
    print("Type your ticket or question. Type 'quit', 'exit', or 'q' to end.\n")

    turn = 0
    while True:
        try:
            user_input = input("User: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Assistant: Goodbye!")
            break

        turn += 1
        parsed = parse_ticket_input(user_input)

        # One thread per session: the checkpointer preserves prior turns, and
        # the reducer appends this message to state['messages'].
        state_update = {
            "ticket_id": ticket_id,
            "ticket_text": parsed["ticket_text"],
            "user_email": parsed["user_email"],
            "customer_id": parsed["user_email"],
            "classification": {},
            "resolution": {},
            "escalation": {},
            "tool_results": [],
            "memory_context": [],
            "agent_trace": [],
            "messages": [HumanMessage(content=parsed["ticket_text"])],
        }

        config = {
            "configurable": {
                "thread_id": ticket_id,
            }
        }

        result = agent.invoke(input=state_update, config=config)

        messages = result.get("messages", [])
        agent_trace = result.get("agent_trace", [])

        if messages:
            last_msg = messages[-1]
            content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
            print(f"Assistant: {content}")
        else:
            print("Assistant: No response generated.")

        resolution = result.get("resolution", {})
        escalation = result.get("escalation", {})

        if resolution and resolution.get("status") == "resolved":
            print(f"[Resolved - confidence: {resolution.get('confidence', 0):.2f}]")
        elif escalation and escalation.get("reason"):
            print(f"[Escalated - priority: {escalation.get('priority', 'unknown')}]")

        trace_str = " -> ".join(agent_trace) if agent_trace else "(trace not recorded)"
        print(f"[Trace: {trace_str}]\n")
