import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gemini_compat import build_run_config, format_agent_error, load_project_env

load_project_env()

import chainlit as cl
from agents import Runner
from nutrition_agent import nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent


@cl.on_message
async def on_message(message: cl.Message):
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        await cl.Message(
            content="Configuration error: `OPENAI_API_KEY` is not set. Please set it in `.env` or environment variables."
        ).send()
        return

    msg = cl.Message(content="")
    try:
        result = Runner.run_streamed(
            nutrition_agent,
            message.content,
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
                async with cl.Step(
                    name=event.data.item.name,
                    type="tool",
                ) as step:
                    step.input = event.data.item.arguments
                    print(
                        f"\nTool call: {event.data.item.name}"
                        f" with args: {event.data.item.arguments}"
                    )

        await msg.update()
    except Exception as exc:
        await cl.Message(
            content=f"Sorry, I encountered an error: {format_agent_error(exc)}"
        ).send()
