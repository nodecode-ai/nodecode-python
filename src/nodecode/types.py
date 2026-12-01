"""Typed data models for the Nodecode API."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any


ROLE_SYSTEM = "system"
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_TOOL = "tool"


@dataclass(frozen=True)
class ToolFunction:
    """Definition of a callable function tool offered to the model."""

    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name}
        if self.description is not None:
            out["description"] = self.description
        if self.parameters is not None:
            out["parameters"] = self.parameters
        if self.strict is not None:
            out["strict"] = self.strict
        return out


@dataclass(frozen=True)
class Tool:
    """Callable tool definition for chat completions."""

    function: ToolFunction
    type: str = "function"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "function": self.function.to_dict()}


@dataclass(frozen=True)
class ToolCallFunction:
    """Function name and JSON-encoded arguments in an assistant tool call."""

    name: str = ""
    arguments: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCallFunction:
        return cls(
            name=str(data.get("name") or ""),
            arguments=str(data.get("arguments") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


@dataclass(frozen=True)
class ToolCall:
    """Tool invocation requested by the assistant."""

    function: ToolCallFunction
    id: str = ""
    type: str = "function"
    index: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        idx = data.get("index")
        fn = data.get("function")
        return cls(
            id=str(data.get("id") or ""),
            type=str(data.get("type") or "function"),
            index=int(idx) if idx is not None else None,
            function=ToolCallFunction.from_dict(fn if isinstance(fn, dict) else {}),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": self.type,
            "function": self.function.to_dict(),
        }
        if self.id:
            out["id"] = self.id
        if self.index is not None:
            out["index"] = self.index
        return out


@dataclass(frozen=True)
class Message:
    """One turn in a chat completion conversation.

    Cyber v1 is a reasoning model: assistant replies carry thinking in
    ``reasoning`` (or ``reasoning_content``) and the final answer in ``content``.
    """

    role: str
    content: str = ""
    reasoning: str = ""
    reasoning_content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    @property
    def reasoning_text(self) -> str:
        """Return reasoning trace, checking ``reasoning`` then ``reasoning_content``."""
        return self.reasoning or self.reasoning_content

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        raw_calls = data.get("tool_calls") or []
        calls = tuple(
            ToolCall.from_dict(tc) for tc in raw_calls if isinstance(tc, dict)
        )
        return cls(
            role=str(data.get("role") or ""),
            content=str(data.get("content") or ""),
            reasoning=str(data.get("reasoning") or ""),
            reasoning_content=str(data.get("reasoning_content") or ""),
            name=data.get("name"),
            tool_call_id=data.get("tool_call_id"),
            tool_calls=calls,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role}
        if self.content or self.role in (ROLE_USER, ROLE_SYSTEM, ROLE_TOOL):
            out["content"] = self.content
        if self.name is not None:
            out["name"] = self.name
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            out["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        return out


@dataclass(frozen=True)
class PromptTokensDetails:
    """Breakdown of cached input tokens."""

    cached_tokens: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PromptTokensDetails:
        return cls(cached_tokens=int(data.get("cached_tokens") or 0))


@dataclass(frozen=True)
class CompletionTokensDetails:
    """Breakdown of reasoning tokens inside completion output."""

    reasoning_tokens: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompletionTokensDetails:
        return cls(reasoning_tokens=int(data.get("reasoning_tokens") or 0))


@dataclass(frozen=True)
class Usage:
    """Token counts returned on a chat completion response or final stream chunk."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_details: PromptTokensDetails | None = None
    completion_tokens_details: CompletionTokensDetails | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Usage:
        ptd = data.get("prompt_tokens_details")
        ctd = data.get("completion_tokens_details")
        return cls(
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
            total_tokens=int(data.get("total_tokens") or 0),
            prompt_tokens_details=(
                PromptTokensDetails.from_dict(ptd) if isinstance(ptd, dict) else None
            ),
            completion_tokens_details=(
                CompletionTokensDetails.from_dict(ctd) if isinstance(ctd, dict) else None
            ),
        )


@dataclass(frozen=True)
class Choice:
    """One completion choice in a non-streaming response."""

    index: int
    message: Message
    finish_reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Choice:
        msg = data.get("message")
        return cls(
            index=int(data.get("index") or 0),
            message=Message.from_dict(msg if isinstance(msg, dict) else {}),
            finish_reason=data.get("finish_reason"),
        )


@dataclass(frozen=True)
class ChatCompletionResponse:
    """Response from POST /v1/chat/completions."""

    id: str
    object: str
    created: int
    model: str
    choices: tuple[Choice, ...] = ()
    usage: Usage | None = None
    system_fingerprint: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatCompletionResponse:
        choices = tuple(
            Choice.from_dict(c)
            for c in (data.get("choices") or [])
            if isinstance(c, dict)
        )
        u = data.get("usage")
        return cls(
            id=str(data.get("id") or ""),
            object=str(data.get("object") or "chat.completion"),
            created=int(data.get("created") or 0),
            model=str(data.get("model") or ""),
            choices=choices,
            usage=Usage.from_dict(u) if isinstance(u, dict) else None,
            system_fingerprint=data.get("system_fingerprint"),
        )


@dataclass(frozen=True)
class StreamDelta:
    """Incremental message fragment inside a streamed SSE chunk."""

    role: str = ""
    content: str = ""
    reasoning: str = ""
    reasoning_content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()

    @property
    def reasoning_text(self) -> str:
        """Return streamed reasoning fragment, checking ``reasoning`` then ``reasoning_content``."""
        return self.reasoning or self.reasoning_content

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamDelta:
        raw_calls = data.get("tool_calls") or []
        calls = tuple(
            ToolCall.from_dict(tc) for tc in raw_calls if isinstance(tc, dict)
        )
        return cls(
            role=str(data.get("role") or ""),
            content=str(data.get("content") or ""),
            reasoning=str(data.get("reasoning") or ""),
            reasoning_content=str(data.get("reasoning_content") or ""),
            tool_calls=calls,
        )


@dataclass(frozen=True)
class StreamChoice:
    """One choice delta inside a streamed SSE chunk."""

    index: int
    delta: StreamDelta
    finish_reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamChoice:
        delta = data.get("delta")
        return cls(
            index=int(data.get("index") or 0),
            delta=StreamDelta.from_dict(delta if isinstance(delta, dict) else {}),
            finish_reason=data.get("finish_reason"),
        )


@dataclass(frozen=True)
class ChatCompletionChunk:
    """One SSE frame emitted by POST /v1/chat/completions with stream=true."""

    id: str
    object: str
    created: int
    model: str
    choices: tuple[StreamChoice, ...] = ()
    usage: Usage | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatCompletionChunk:
        choices = tuple(
            StreamChoice.from_dict(c)
            for c in (data.get("choices") or [])
            if isinstance(c, dict)
        )
        u = data.get("usage")
        return cls(
            id=str(data.get("id") or ""),
            object=str(data.get("object") or "chat.completion.chunk"),
            created=int(data.get("created") or 0),
            model=str(data.get("model") or ""),
            choices=choices,
            usage=Usage.from_dict(u) if isinstance(u, dict) else None,
        )


@dataclass(frozen=True)
class LongContextPricing:
    """Cached-input multiplier applied above ``over_tokens``."""

    over_tokens: int
    cached_input_times: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LongContextPricing:
        return cls(
            over_tokens=int(data.get("over_tokens") or 0),
            cached_input_times=float(data.get("cached_input_times") or 1.0),
        )


@dataclass(frozen=True)
class ModelPricing:
    """Live per-million-token or per-image pricing."""

    input_per_million: float | None = None
    cached_input_per_million: float | None = None
    output_per_million: float | None = None
    per_image: float | None = None
    currency: str = ""
    long_context: LongContextPricing | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelPricing:
        def _opt_float(key: str) -> float | None:
            v = data.get(key)
            return float(v) if v is not None else None

        lc = data.get("long_context")
        return cls(
            input_per_million=_opt_float("input_per_million"),
            cached_input_per_million=_opt_float("cached_input_per_million"),
            output_per_million=_opt_float("output_per_million"),
            per_image=_opt_float("per_image"),
            currency=str(data.get("currency") or ""),
            long_context=(
                LongContextPricing.from_dict(lc) if isinstance(lc, dict) else None
            ),
        )


@dataclass(frozen=True)
class Model:
    """One hosted model returned by GET /v1/models or GET /v1/models/{id}."""

    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = ""
    name: str = ""
    kind: str = ""
    context_length: int | None = None
    max_output_tokens: int | None = None
    pricing: ModelPricing | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Model:
        cl = data.get("context_length")
        mot = data.get("max_output_tokens")
        pr = data.get("pricing")
        return cls(
            id=str(data.get("id") or ""),
            object=str(data.get("object") or "model"),
            created=int(data.get("created") or 0),
            owned_by=str(data.get("owned_by") or ""),
            name=str(data.get("name") or ""),
            kind=str(data.get("kind") or ""),
            context_length=int(cl) if cl is not None else None,
            max_output_tokens=int(mot) if mot is not None else None,
            pricing=ModelPricing.from_dict(pr) if isinstance(pr, dict) else None,
        )


@dataclass(frozen=True)
class OnboardingLinks:
    """Discovery and self-serve onboarding URLs returned by GET /v1/models."""

    coins_url: str | None = None
    challenge_url: str | None = None
    orders_url: str | None = None
    openapi_url: str | None = None
    skill_url: str | None = None
    x402_key_url: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnboardingLinks:
        return cls(
            coins_url=data.get("coins_url"),
            challenge_url=data.get("challenge_url"),
            orders_url=data.get("orders_url"),
            openapi_url=data.get("openapi_url"),
            skill_url=data.get("skill_url"),
            x402_key_url=data.get("x402_key_url"),
        )


@dataclass(frozen=True)
class ModelList:
    """Response from GET /v1/models."""

    object: str = "list"
    data: tuple[Model, ...] = ()
    onboarding: OnboardingLinks | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelList:
        models = tuple(
            Model.from_dict(m) for m in (data.get("data") or []) if isinstance(m, dict)
        )
        ob = data.get("onboarding")
        return cls(
            object=str(data.get("object") or "list"),
            data=models,
            onboarding=OnboardingLinks.from_dict(ob) if isinstance(ob, dict) else None,
        )


@dataclass(frozen=True)
class PlanUsage:
    """Active plan request allowance and concurrency utilization."""

    name: str = ""
    label: str = ""
    requests: int = 0
    carried: int = 0
    used: float = 0.0
    left: float = 0.0
    resets_at: str = ""
    ends_at: str | None = None
    threads: int = 0
    running: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanUsage:
        return cls(
            name=str(data.get("name") or ""),
            label=str(data.get("label") or ""),
            requests=int(data.get("requests") or 0),
            carried=int(data.get("carried") or 0),
            used=float(data.get("used") or 0.0),
            left=float(data.get("left") or 0.0),
            resets_at=str(data.get("resets_at") or ""),
            ends_at=data.get("ends_at"),
            threads=int(data.get("threads") or 0),
            running=int(data.get("running") or 0),
        )


@dataclass(frozen=True)
class Balance:
    """Prepaid credit balance in one currency, stored in micro-units."""

    currency: str
    micros: int

    @property
    def amount(self) -> float:
        """Balance in major currency units (for example, USD or EUR)."""
        return self.micros / 1_000_000.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Balance:
        return cls(
            currency=str(data.get("currency") or ""),
            micros=int(data.get("micros") or 0),
        )


@dataclass(frozen=True)
class HouseUsage:
    """Concurrency limits on house keys."""

    threads: int = 0
    running: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HouseUsage:
        return cls(
            threads=int(data.get("threads") or 0),
            running=int(data.get("running") or 0),
        )


@dataclass(frozen=True)
class AccountUsage:
    """Response from GET /v1/usage."""

    object: str = "account.usage"
    plan: PlanUsage | None = None
    balance: tuple[Balance, ...] = ()
    pays: str = ""
    house: HouseUsage | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AccountUsage:
        plan = data.get("plan")
        house = data.get("house")
        balances = tuple(
            Balance.from_dict(b)
            for b in (data.get("balance") or [])
            if isinstance(b, dict)
        )
        return cls(
            object=str(data.get("object") or "account.usage"),
            plan=PlanUsage.from_dict(plan) if isinstance(plan, dict) else None,
            balance=balances,
            pays=str(data.get("pays") or ""),
            house=HouseUsage.from_dict(house) if isinstance(house, dict) else None,
        )


@dataclass(frozen=True)
class GeneratedImage:
    """One image item returned by POST /v1/images/generations."""

    b64_json: str = ""
    url: str = ""
    revised_prompt: str = ""

    def decode_bytes(self) -> bytes:
        """Decode ``b64_json`` into raw image bytes."""
        if not self.b64_json:
            raise ValueError("nodecode: image has empty b64_json")
        return base64.b64decode(self.b64_json)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeneratedImage:
        return cls(
            b64_json=str(data.get("b64_json") or ""),
            url=str(data.get("url") or ""),
            revised_prompt=str(data.get("revised_prompt") or ""),
        )


@dataclass(frozen=True)
class ImageGenerationResponse:
    """Response from POST /v1/images/generations."""

    created: int = 0
    data: tuple[GeneratedImage, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImageGenerationResponse:
        items = tuple(
            GeneratedImage.from_dict(item)
            for item in (data.get("data") or [])
            if isinstance(item, dict)
        )
        return cls(
            created=int(data.get("created") or 0),
            data=items,
        )
