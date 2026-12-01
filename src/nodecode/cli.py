"""Command-line helper (nodecode-api) for the Nodecode inference API."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
import sys

from .client import Client, DEFAULT_BASE_URL, MODEL_CYBER_V1, __version__
from .errors import APIError
from .types import Message, ROLE_SYSTEM, ROLE_USER


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nodecode-api",
        description="CLI client for the Nodecode API (Cyber v1, Decide v1, Image v1).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"nodecode-api {__version__}",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"API base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Bearer API key (defaults to NODECODE_API_KEY)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds (default: 120)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="List hosted models and live pricing")
    p_models.add_argument("--id", dest="model_id", default=None, help="Fetch one model by ID")
    p_models.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")

    p_usage = sub.add_parser("usage", help="Show remaining balance, plan, and concurrency")
    p_usage.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")

    p_chat = sub.add_parser("chat", help="Send a chat completion prompt")
    p_chat.add_argument("prompt", help="User prompt text")
    p_chat.add_argument("--model", default=MODEL_CYBER_V1, help=f"Model ID (default: {MODEL_CYBER_V1})")
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    p_chat.add_argument("--max-tokens", type=int, default=1024, help="Max tokens (thinking + answer)")
    p_chat.add_argument("--stream", action="store_true", help="Stream tokens via SSE")
    p_chat.add_argument("--show-reasoning", action="store_true", help="Print reasoning trace to stderr")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    client = Client(
        api_key=args.api_key,
        base_url=args.base_url,
        timeout=args.timeout,
    )

    try:
        if args.command == "models":
            if args.model_id:
                model = client.get_model(args.model_id)
                if args.as_json:
                    print(json.dumps(asdict(model), indent=2))
                else:
                    ctx = f"{model.context_length:,}" if model.context_length else "n/a"
                    print(f"{model.id}\t{model.kind}\tctx={ctx}\t{model.name}")
                return 0
            listing = client.list_models()
            if args.as_json:
                print(json.dumps(asdict(listing), indent=2))
            else:
                for model in listing.data:
                    ctx = f"{model.context_length:,}" if model.context_length else "n/a"
                    print(f"{model.id}\t{model.kind}\tctx={ctx}\t{model.name}")
            return 0

        if args.command == "usage":
            usage = client.usage()
            if args.as_json:
                print(json.dumps(asdict(usage), indent=2))
            else:
                balances = ", ".join(f"{b.amount:.4f} {b.currency}" for b in usage.balance) or "none"
                plan = f"{usage.plan.label or usage.plan.name} ({usage.plan.left:g} left)" if usage.plan else "none"
                print(f"pays={usage.pays or 'unknown'}  plan={plan}  balance={balances}")
            return 0

        if args.command == "chat":
            messages: list[Message] = []
            if args.system:
                messages.append(Message(role=ROLE_SYSTEM, content=args.system))
            messages.append(Message(role=ROLE_USER, content=args.prompt))

            if args.stream:
                for chunk in client.chat_completion_stream(
                    messages,
                    model=args.model,
                    max_tokens=args.max_tokens,
                ):
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if args.show_reasoning and delta.reasoning_text:
                        sys.stderr.write(delta.reasoning_text)
                        sys.stderr.flush()
                    if delta.content:
                        sys.stdout.write(delta.content)
                        sys.stdout.flush()
                sys.stdout.write("\n")
                return 0

            resp = client.chat_completion(
                messages,
                model=args.model,
                max_tokens=args.max_tokens,
            )
            if resp.choices:
                msg = resp.choices[0].message
                if args.show_reasoning and msg.reasoning_text:
                    print(msg.reasoning_text, file=sys.stderr)
                print(msg.content)
            return 0
    except APIError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
