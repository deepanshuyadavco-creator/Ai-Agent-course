import os
import dotenv

dotenv.load_dotenv(override=True)

import chainlit as cl
from openai import AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent

from agents import (
    Runner,
    RunConfig,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)

from nutrition_agent import nutrition_agent

# Disable OpenAI tracing
set_tracing_disabled(True)

# Configure Gemini API client
client = AsyncOpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

# Configure Gemini model
model = OpenAIChatCompletionsModel(
    model=os.environ["OPENAI_DEFAULT_MODEL"],
    openai_client=client,
)

print("Using model:", os.environ["OPENAI_DEFAULT_MODEL"])
print("API URL:", client.base_url)


@cl.on_message
async def on_message(message: cl.Message):

    result = Runner.run_streamed(
        nutrition_agent,
        message.content,
        run_config=RunConfig(model=model),
    )

    msg = cl.Message(content="")

    async for event in result.stream_events():

        # Stream final message text to screen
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
            with cl.Step(
                name=event.data.item.name,
                type="tool"
            ) as step:
                step.input = event.data.item.arguments

                print(
                    f"\nTool call: {event.data.item.name}"
                    f" with args: {event.data.item.arguments}"
                )

    await msg.update()
    