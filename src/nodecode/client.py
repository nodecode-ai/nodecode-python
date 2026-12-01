"""Zero-dependency HTTP client for the Nodecode inference API."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import json
import os
import ssl
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from .errors import decode_api_error
from .types import (
    AccountUsage,
    ChatCompletionChunk,
    ChatCompletionResponse,
    ImageGenerationResponse,
    Message,
    Model,
    ModelList,
    Tool,
)

__version__ = "0.1.0"

DEFAULT_BASE_URL = "https://api.nodecode.ai/v1"
DEFAULT_ENV_API_KEY = "NODECODE_API_KEY"

MODEL_CYBER_V1 = "nodecode-cyber-v1"
MODEL_DECIDE_V1 = "nodecode-decide-v1"
MODEL_IMAGE_V1 = "nodecode-image-v1"


def _normalize_message(msg: Message | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(msg, Message):
        return msg.to_dict()
    return dict(msg)


def _normalize_tool(tool: Tool | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(tool, Tool):
        return tool.to_dict()
    return dict(tool)


class Client:
    """Client for the Nodecode inference API (https://api.nodecode.ai/v1).

    Create API keys at https://nodecode.ai/account/keys and set
    ``NODECODE_API_KEY`` in the environment or pass ``api_key`` directly.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 120.0,
        user_agent: str = f"nodecode-python/{__version__}",
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get(DEFAULT_ENV_API_KEY, "")
        self.api_key = resolved_key.strip()
        self.base_url = base_url.strip().rstrip("/") or DEFAULT_BASE_URL
        self.timeout = timeout
        self.user_agent = user_agent
        self._ssl_context = ssl_context

    def __enter__(self) -> Client:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def _headers(self, *, accept: str = "application/json", has_body: bool = False) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "User-Agent": self.user_agent,
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        accept: str = "application/json",
    ) -> urllib_request.Request:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        return urllib_request.Request(
            url,
            data=data,
            headers=self._headers(accept=accept, has_body=data is not None),
            method=method,
        )

    def _open(self, req: urllib_request.Request) -> Any:
        try:
            return urllib_request.urlopen(
                req,
                timeout=self.timeout,
                context=self._ssl_context,
            )
        except urllib_error.HTTPError as exc:
            body = exc.read()
            req_id = exc.headers.get("X-Request-Id", "") if exc.headers else ""
            exc.close()
            raise decode_api_error(exc.code, body, request_id=req_id) from None

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req = self._build_request(method, path, payload)
        with self._open(req) as resp:
            raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"nodecode: expected JSON object from {path}")
        return data

    def _chat_payload(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        *,
        model: str,
        stream: bool,
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        stop: str | Sequence[str] | None,
        tools: Sequence[Tool | Mapping[str, Any]] | None,
        tool_choice: Any,
        seed: int | None,
        stream_options: Mapping[str, Any] | None,
        extra_body: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or MODEL_CYBER_V1,
            "messages": [_normalize_message(m) for m in messages],
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if stop is not None:
            payload["stop"] = stop if isinstance(stop, str) else list(stop)
        if tools is not None:
            payload["tools"] = [_normalize_tool(t) for t in tools]
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if seed is not None:
            payload["seed"] = seed
        if stream_options is not None:
            payload["stream_options"] = dict(stream_options)
        if extra_body is not None:
            payload.update(extra_body)
        return payload

    def chat_completion(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        *,
        model: str = MODEL_CYBER_V1,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: str | Sequence[str] | None = None,
        tools: Sequence[Tool | Mapping[str, Any]] | None = None,
        tool_choice: Any = None,
        seed: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> ChatCompletionResponse:
        """Send a non-streaming POST /v1/chat/completions request."""
        payload = self._chat_payload(
            messages,
            model=model,
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stream_options=None,
            extra_body=extra_body,
        )
        data = self._request_json("POST", "/chat/completions", payload)
        return ChatCompletionResponse.from_dict(data)

    def chat_completion_stream(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        *,
        model: str = MODEL_CYBER_V1,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: str | Sequence[str] | None = None,
        tools: Sequence[Tool | Mapping[str, Any]] | None = None,
        tool_choice: Any = None,
        seed: int | None = None,
        include_usage: bool = True,
        extra_body: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatCompletionChunk]:
        """Stream SSE chunks from POST /v1/chat/completions."""
        stream_options = {"include_usage": True} if include_usage else None
        payload = self._chat_payload(
            messages,
            model=model,
            stream=True,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stream_options=stream_options,
            extra_body=extra_body,
        )
        req = self._build_request(
            "POST",
            "/chat/completions",
            payload,
            accept="text/event-stream",
        )
        resp = self._open(req)
        try:
            data_lines: list[str] = []
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        event_data = "\n".join(data_lines).strip()
                        data_lines.clear()
                        if event_data == "[DONE]":
                            break
                        if event_data:
                            yield ChatCompletionChunk.from_dict(json.loads(event_data))
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
            if data_lines:
                event_data = "\n".join(data_lines).strip()
                if event_data and event_data != "[DONE]":
                    yield ChatCompletionChunk.from_dict(json.loads(event_data))
        finally:
            resp.close()

    def list_models(self) -> ModelList:
        """Fetch GET /v1/models with live pricing (works without an API key)."""
        data = self._request_json("GET", "/models")
        return ModelList.from_dict(data)

    def get_model(self, model_id: str) -> Model:
        """Fetch GET /v1/models/{id} for one hosted model (works without an API key)."""
        if not model_id.strip():
            raise ValueError("nodecode: model_id must not be empty")
        escaped = urllib_parse.quote(model_id, safe="")
        data = self._request_json("GET", f"/models/{escaped}")
        return Model.from_dict(data)

    def usage(self) -> AccountUsage:
        """Fetch GET /v1/usage for the configured API key."""
        data = self._request_json("GET", "/usage")
        return AccountUsage.from_dict(data)

    def generate_image(
        self,
        prompt: str,
        *,
        model: str = MODEL_IMAGE_V1,
        n: int | None = None,
        size: str | None = None,
        response_format: str = "b64_json",
        quality: str | None = None,
        style: str | None = None,
    ) -> ImageGenerationResponse:
        """Send POST /v1/images/generations using Image v1 by default."""
        payload: dict[str, Any] = {
            "model": model or MODEL_IMAGE_V1,
            "prompt": prompt,
            "response_format": response_format or "b64_json",
        }
        if n is not None:
            payload["n"] = n
        if size is not None:
            payload["size"] = size
        if quality is not None:
            payload["quality"] = quality
        if style is not None:
            payload["style"] = style
        data = self._request_json("POST", "/images/generations", payload)
        return ImageGenerationResponse.from_dict(data)


Nodecode = Client
