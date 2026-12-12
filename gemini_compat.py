"""Shared Gemini / OpenAI-compatible runtime helpers for the AI Agent course."""

from __future__ import annotations

import os
import re
from collections.abc import AsyncIterator, Iterable
from functools import wraps
from pathlib import Path
from typing import Any

import dotenv
from agents import (
    OpenAIChatCompletionsModel,
    RunConfig,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.models.chatcmpl_converter import Converter
from agents.models.chatcmpl_stream_handler import ChatCmplStreamHandler
from openai import APIStatusError, AsyncOpenAI
from openai.types.chat import ChatCompletionChunk, ChatCompletionMessage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputItemDoneEvent,
)

_ENV_KEYS_TO_PRUNE = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_DEFAULT_MODEL",
    "EXA_API_KEY",
)

_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_THOUGHT_SIGNATURE_CACHE: dict[str, Any] = {}
_PATCHED = False

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,}|(exaApiKey|api_key|key)=[^&\s\"']+)"
)


def _redact_secrets(text: str) -> str:
    """Redact API keys and sensitive query parameters from error messages."""
    def _replace(match: re.Match[str]) -> str:
        key_name = match.group(2)
        if key_name:
            return f"{key_name}=***"
        return "***"

    return _SECRET_PATTERN.sub(_replace, text)


def load_project_env() -> None:
    """Load .env from repo root and CWD without overriding set vars, pruning empty placeholders."""
    repo_root = Path(__file__).resolve().parent
    for env_path in (repo_root / ".env", Path.cwd() / ".env"):
        if env_path.is_file():
            dotenv.load_dotenv(dotenv_path=env_path, override=False)

    for key in _ENV_KEYS_TO_PRUNE:
        if key in os.environ and os.environ[key].strip() == "":
            os.environ.pop(key, None)


def _get_extra_content(obj: Any) -> Any:
    """Extract extra_content from a dict or Pydantic model."""
    if isinstance(obj, dict):
        return obj.get("extra_content")
    extra = getattr(obj, "extra_content", None)
    if extra is not None:
        return extra
    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, dict):
        return model_extra.get("extra_content")
    return None


def _attach_extra_content(item: ResponseFunctionToolCall, extra: Any) -> None:
    """Attach extra_content to a ResponseFunctionToolCall instance."""
    if extra is not None:
        setattr(item, "extra_content", extra)


def enable_gemini_thought_signatures() -> None:
    """Patch openai-agents to handle Gemini parallel tool_calls and thought_signature."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    orig_handle_stream = ChatCmplStreamHandler.handle_stream.__func__
    orig_message_to_output_items = Converter.message_to_output_items.__func__
    orig_items_to_messages = Converter.items_to_messages.__func__

    @classmethod  # type: ignore[misc]
    @wraps(orig_handle_stream)
    async def patched_handle_stream(
        cls: type[ChatCmplStreamHandler],
        response: Response,
        stream: AsyncIterator[ChatCompletionChunk],
    ) -> AsyncIterator[Any]:
        id_to_synthetic_index: dict[str, int] = {}
        raw_index_to_active_synthetic: dict[int, int] = {}
        syn_idx_to_call_id: dict[int, str] = {}
        extra_by_call_id: dict[str, Any] = {}
        extra_by_syn_idx: dict[int, Any] = {}
        next_synthetic_index = 0

        async def remapped_stream() -> AsyncIterator[ChatCompletionChunk]:
            nonlocal next_synthetic_index
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta:
                    delta = chunk.choices[0].delta
                    if delta.tool_calls:
                        for tc_delta in delta.tool_calls:
                            raw_idx = 0 if tc_delta.index is None else tc_delta.index
                            tc_id = getattr(tc_delta, "id", None)

                            if tc_id:
                                if tc_id in id_to_synthetic_index:
                                    syn_idx = id_to_synthetic_index[tc_id]
                                else:
                                    syn_idx = next_synthetic_index
                                    next_synthetic_index += 1
                                    id_to_synthetic_index[tc_id] = syn_idx
                                raw_index_to_active_synthetic[raw_idx] = syn_idx
                                syn_idx_to_call_id[syn_idx] = tc_id
                            elif raw_idx in raw_index_to_active_synthetic:
                                syn_idx = raw_index_to_active_synthetic[raw_idx]
                            else:
                                syn_idx = next_synthetic_index
                                next_synthetic_index += 1
                                raw_index_to_active_synthetic[raw_idx] = syn_idx

                            if tc_delta.index != syn_idx:
                                tc_delta.index = syn_idx

                            extra = _get_extra_content(tc_delta)
                            if extra is not None:
                                extra_by_syn_idx[syn_idx] = extra
                                resolved_id = tc_id or syn_idx_to_call_id.get(syn_idx)
                                if resolved_id:
                                    extra_by_call_id[resolved_id] = extra
                                    _THOUGHT_SIGNATURE_CACHE[resolved_id] = extra
                            elif tc_id and syn_idx in extra_by_syn_idx:
                                extra_by_call_id[tc_id] = extra_by_syn_idx[syn_idx]
                                _THOUGHT_SIGNATURE_CACHE[tc_id] = extra_by_syn_idx[syn_idx]

                yield chunk

        async for event in orig_handle_stream(cls, response, remapped_stream()):
            if isinstance(event, ResponseOutputItemDoneEvent) and isinstance(
                event.item, ResponseFunctionToolCall
            ):
                call_id = event.item.call_id
                extra = extra_by_call_id.get(call_id) or _THOUGHT_SIGNATURE_CACHE.get(call_id)
                if extra is not None:
                    _THOUGHT_SIGNATURE_CACHE[call_id] = extra
                    _attach_extra_content(event.item, extra)
            elif isinstance(event, ResponseCompletedEvent):
                for item in event.response.output:
                    if isinstance(item, ResponseFunctionToolCall):
                        call_id = item.call_id
                        extra = extra_by_call_id.get(call_id) or _THOUGHT_SIGNATURE_CACHE.get(
                            call_id
                        )
                        if extra is not None:
                            _THOUGHT_SIGNATURE_CACHE[call_id] = extra
                            _attach_extra_content(item, extra)
            yield event

    @classmethod  # type: ignore[misc]
    @wraps(orig_message_to_output_items)
    def patched_message_to_output_items(
        cls: type[Converter], message: ChatCompletionMessage
    ) -> list[Any]:
        items = orig_message_to_output_items(cls, message)
        if getattr(message, "tool_calls", None):
            extra_map: dict[str, Any] = {}
            for tc in message.tool_calls:
                tc_id = getattr(tc, "id", None)
                extra = _get_extra_content(tc)
                if tc_id and extra is not None:
                    extra_map[tc_id] = extra
                    _THOUGHT_SIGNATURE_CACHE[tc_id] = extra
            for item in items:
                if isinstance(item, ResponseFunctionToolCall) and item.call_id in extra_map:
                    _attach_extra_content(item, extra_map[item.call_id])
        return items

    @classmethod  # type: ignore[misc]
    @wraps(orig_items_to_messages)
    def patched_items_to_messages(
        cls: type[Converter], items: str | Iterable[Any]
    ) -> list[Any]:
        if isinstance(items, str):
            return orig_items_to_messages(cls, items)

        items_list = list(items)
        for item in items_list:
            if isinstance(item, dict) and item.get("type") == "function_call":
                call_id = item.get("call_id")
                extra = item.get("extra_content")
                if call_id and extra is not None:
                    _THOUGHT_SIGNATURE_CACHE[call_id] = extra
            elif isinstance(item, ResponseFunctionToolCall):
                extra = _get_extra_content(item)
                if item.call_id and extra is not None:
                    _THOUGHT_SIGNATURE_CACHE[item.call_id] = extra

        messages = orig_items_to_messages(cls, items_list)
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    tc_id = tc.get("id")
                    if tc_id and tc_id in _THOUGHT_SIGNATURE_CACHE:
                        tc["extra_content"] = _THOUGHT_SIGNATURE_CACHE[tc_id]
        return messages

    ChatCmplStreamHandler.handle_stream = patched_handle_stream  # type: ignore[method-assign]
    Converter.message_to_output_items = patched_message_to_output_items  # type: ignore[method-assign]
    Converter.items_to_messages = patched_items_to_messages  # type: ignore[method-assign]


def _normalize_gemini_base_url(base_url: str, api_key: str) -> str:
    """Resolve and normalize the OpenAI-compatible base URL for Gemini if applicable."""
    if not base_url and api_key.startswith("AIza"):
        return _GEMINI_OPENAI_BASE_URL
    if "generativelanguage.googleapis.com" in base_url and "/openai" not in base_url:
        return base_url.rstrip("/") + "/openai/"
    return base_url


def build_run_config() -> RunConfig:
    """Build a RunConfig configured for Gemini OpenAI-compatibility when applicable."""
    load_project_env()

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = _normalize_gemini_base_url(
        os.environ.get("OPENAI_BASE_URL", "").strip(),
        api_key,
    )
    model_name = os.environ.get("OPENAI_DEFAULT_MODEL", "").strip()

    if base_url and api_key:
        set_tracing_disabled(True)
        if not model_name:
            model_name = _DEFAULT_GEMINI_MODEL
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        set_default_openai_client(client)
        set_default_openai_api("chat_completions")
        enable_gemini_thought_signatures()
        return RunConfig(
            model=OpenAIChatCompletionsModel(
                model=model_name,
                openai_client=client,
            )
        )

    if model_name:
        return RunConfig(model=model_name)
    return RunConfig()


def format_agent_error(exc: Exception) -> str:
    """Format agent/API errors with status, URL, model, and response text without leaking secrets."""
    model_name = os.environ.get("OPENAI_DEFAULT_MODEL") or "default"

    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", "unknown")
        req_url = str(getattr(getattr(exc, "request", None), "url", "unknown"))
        resp_text = ""
        response = getattr(exc, "response", None)
        if response is not None:
            resp_text = getattr(response, "text", "") or ""
        if len(resp_text) > 500:
            resp_text = resp_text[:500] + "..."
        msg = (
            f"API error (HTTP {status}) for model `{model_name}` "
            f"at `{_redact_secrets(req_url)}`: {_redact_secrets(resp_text or str(exc))}"
        )
        return msg

    return f"{type(exc).__name__} (model `{model_name}`): {_redact_secrets(str(exc))}"
