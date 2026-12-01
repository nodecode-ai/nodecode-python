"""Typed API error and HTTP 402 refill metadata for the Nodecode API."""

from __future__ import annotations

from dataclasses import dataclass
import http
import json
from typing import Any


@dataclass(frozen=True)
class RefillInfo:
    """Programmatic refill endpoints returned alongside a 402 error.

    Manual top-ups are available at https://nodecode.ai/account/top-up.
    """

    url: str = ""
    method: str = ""
    auth: str = ""
    balance_url: str | None = None
    coins_url: str | None = None
    openapi_url: str | None = None
    x402_topup_url: str | None = None
    min_usd: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RefillInfo:
        min_usd = data.get("min_usd")
        return cls(
            url=str(data.get("url") or ""),
            method=str(data.get("method") or ""),
            auth=str(data.get("auth") or ""),
            balance_url=data.get("balance_url"),
            coins_url=data.get("coins_url"),
            openapi_url=data.get("openapi_url"),
            x402_topup_url=data.get("x402_topup_url"),
            min_usd=float(min_usd) if min_usd is not None else None,
        )


class APIError(Exception):
    """Raised when the Nodecode API returns an HTTP 4xx or 5xx status.

    See https://nodecode.ai/docs/pricing for 402 and 429 behavior.
    """

    def __init__(
        self,
        status_code: int,
        message: str = "",
        *,
        error_type: str = "",
        code: str = "",
        param: str = "",
        request_id: str = "",
        refill: RefillInfo | None = None,
        raw_body: str = "",
    ) -> None:
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.message = message
        self.param = param
        self.request_id = request_id
        self.refill = refill
        self.raw_body = raw_body
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        head = f"nodecode api error (status {self.status_code}"
        if self.code:
            head += f", code {self.code}"
        head += ")"
        detail = self.message or self.raw_body
        if detail:
            return f"{head}: {detail}"
        return head

    @property
    def is_insufficient_balance(self) -> bool:
        return (
            self.status_code == 402
            or self.code in ("insufficient_balance", "topup_required")
        )

    @property
    def is_rate_limited(self) -> bool:
        return self.status_code == 429

    @property
    def is_unauthorized(self) -> bool:
        return self.status_code == 401


def is_insufficient_balance(err: BaseException) -> bool:
    """Return True if err is an HTTP 402 insufficient_balance or topup_required error."""
    return isinstance(err, APIError) and err.is_insufficient_balance


def is_rate_limited(err: BaseException) -> bool:
    """Return True if err is an HTTP 429 rate-limit or concurrency error."""
    return isinstance(err, APIError) and err.is_rate_limited


def is_unauthorized(err: BaseException) -> bool:
    """Return True if err is an HTTP 401 authentication error."""
    return isinstance(err, APIError) and err.is_unauthorized


def decode_api_error(
    status_code: int,
    body_bytes: bytes,
    request_id: str = "",
) -> APIError:
    """Parse an error response body from the Nodecode API into an APIError."""
    raw = body_bytes[: 1 << 20].decode("utf-8", errors="replace").strip()
    message = ""
    error_type = ""
    code = ""
    param = ""
    req_id = request_id
    refill: RefillInfo | None = None

    try:
        parsed = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        nested = parsed.get("error")
        if isinstance(nested, dict):
            message = str(nested.get("message") or "")
            error_type = str(nested.get("type") or "")
            code = str(nested.get("code") or "")
            param = str(nested.get("param") or "")
            if nested.get("request_id"):
                req_id = str(nested["request_id"])
            if isinstance(nested.get("refill"), dict):
                refill = RefillInfo.from_dict(nested["refill"])
        elif isinstance(nested, str) or parsed.get("message"):
            code = str(nested) if isinstance(nested, str) else ""
            message = str(parsed.get("message") or "")

    if not message:
        try:
            message = http.HTTPStatus(status_code).phrase
        except ValueError:
            message = f"HTTP {status_code}"

    return APIError(
        status_code=status_code,
        message=message,
        error_type=error_type,
        code=code,
        param=param,
        request_id=req_id,
        refill=refill,
        raw_body=raw,
    )
