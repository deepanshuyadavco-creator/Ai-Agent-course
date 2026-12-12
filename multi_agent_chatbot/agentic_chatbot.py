import asyncio
import os
import sys
import uuid
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gemini_compat import build_run_config, format_agent_error, load_project_env

load_project_env()

import chainlit as cl
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent

_mcp_lock = asyncio.Lock()
_mcp_connected = False


async def _get_active_agent():
    """Connect Exa MCP once if EXA_API_KEY is present, otherwise fall back without MCP."""
    global _mcp_connected
    if not os.environ.get("EXA_API_KEY", "").strip():
        return nutrition_agent.clone(mcp_servers=[])

    async with _mcp_lock:
        if not _mcp_connected:
            try:
                await exa_search_mcp.connect()
                _mcp_connected = True
            except Exception as exc:
                print(f"Warning: Exa MCP unavailable, continuing without web search: {exc}")
                return nutrition_agent.clone(mcp_servers=[])

    return nutrition_agent


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or uuid.uuid4().hex
    session = SQLiteSession(f"conversation_history_{session_id}")
    cl.user_session.set("agent_session", session)
    cl.user_session.set("active_agent", await _get_active_agent())


@cl.on_message
async def on_message(message: cl.Message):
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        await cl.Message(
            content="Configuration error: `OPENAI_API_KEY` is not set. Please set it in `.env` or environment variables."
        ).send()
        return

    session = cl.user_session.get("agent_session")
    if session is None:
        session_id = cl.user_session.get("id") or uuid.uuid4().hex
        session = SQLiteSession(f"conversation_history_{session_id}")
        cl.user_session.set("agent_session", session)

    active_agent = cl.user_session.get("active_agent") or await _get_active_agent()
    cl.user_session.set("active_agent", active_agent)

    msg = cl.Message(content="")
    try:
        result = Runner.run_streamed(
            active_agent,
            message.content,
            session=session,
            run_config=build_run_config(),
        )

        async for event in result.stream_events():
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                async with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments
                    print(
                        f"\nTool call: {event.data.item.name} with args: {event.data.item.arguments}"
                    )

        await msg.update()
    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="I can only answer questions about food and nutrition."
        ).send()
    except Exception as exc:
        await cl.Message(
            content=f"Sorry, I encountered an error: {format_agent_error(exc)}"
        ).send()


if (
    os.environ.get("CHAINLIT_AUTH_SECRET", "").strip()
    and os.environ.get("CHAINLIT_USERNAME", "").strip()
    and os.environ.get("CHAINLIT_PASSWORD", "").strip()
):

    @cl.password_auth_callback
    def auth_callback(username: str, password: str):
        if (username, password) == (
            os.getenv("CHAINLIT_USERNAME"),
            os.getenv("CHAINLIT_PASSWORD"),
        ):
            return cl.User(
                identifier="Student",
                metadata={"role": "student", "provider": "credentials"},
            )
        return None
