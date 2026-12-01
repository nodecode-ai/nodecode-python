"""Unit tests for the zero-dependency Nodecode Python SDK."""

from __future__ import annotations

import base64
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import unittest

import nodecode
from nodecode.cli import main as cli_main


class _MockServer:
    def __init__(self, handler_fn):
        self._handler_fn = handler_fn
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer._dispatch(self, "GET")

            def do_POST(self):
                outer._dispatch(self, "POST")

            def log_message(self, fmt, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def _dispatch(self, req_handler: BaseHTTPRequestHandler, method: str) -> None:
        length = int(req_handler.headers.get("Content-Length") or 0)
        raw_body = req_handler.rfile.read(length) if length else b""
        status, headers, payload = self._handler_fn(
            method, req_handler.path, dict(req_handler.headers), raw_body
        )
        req_handler.send_response(status)
        for k, v in headers.items():
            req_handler.send_header(k, v)
        req_handler.end_headers()
        req_handler.wfile.write(payload)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> _MockServer:
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class ClientTests(unittest.TestCase):
    def test_chat_completion_and_reasoning(self) -> None:
        captured: dict[str, object] = {}

        def handler(method, path, headers, body):
            captured["method"] = method
            captured["path"] = path
            captured["auth"] = headers.get("Authorization")
            captured["body"] = json.loads(body.decode("utf-8"))
            resp = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1764500000,
                "model": "nodecode-cyber-v1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning": "Enumerate 8080 first.",
                            "content": "1. Banner grab 8080/tcp.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 45,
                    "total_tokens": 165,
                    "prompt_tokens_details": {"cached_tokens": 96},
                    "completion_tokens_details": {"reasoning_tokens": 30},
                },
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(resp).encode()

        with _MockServer(handler) as srv:
            client = nodecode.Client(api_key="sk-nc-test", base_url=srv.base_url)
            out = client.chat_completion(
                [nodecode.Message(role=nodecode.ROLE_USER, content="22 and 8080 open")],
                max_tokens=512,
                tools=[
                    nodecode.Tool(
                        function=nodecode.ToolFunction(
                            name="scan_port",
                            description="Inspect one port",
                            parameters={"type": "object"},
                        )
                    )
                ],
            )

        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["path"], "/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer sk-nc-test")
        self.assertEqual(out.choices[0].message.reasoning_text, "Enumerate 8080 first.")
        self.assertEqual(out.choices[0].message.content, "1. Banner grab 8080/tcp.")
        self.assertIsNotNone(out.usage)
        assert out.usage is not None
        assert out.usage.prompt_tokens_details is not None
        assert out.usage.completion_tokens_details is not None
        self.assertEqual(out.usage.prompt_tokens_details.cached_tokens, 96)
        self.assertEqual(out.usage.completion_tokens_details.reasoning_tokens, 30)

    def test_chat_completion_stream_sse(self) -> None:
        sse = (
            ": keep-alive\n\n"
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"nodecode-cyber-v1",'
            '"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Think..."}}]}\n\n'
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"nodecode-cyber-v1",'
            '"choices":[{"index":0,"delta":{"content":"Answer "}}]}\n\n'
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"nodecode-cyber-v1",'
            '"choices":[{"index":0,"delta":{"content":"here."},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")

        def handler(method, path, headers, body):
            return 200, {"Content-Type": "text/event-stream"}, sse

        with _MockServer(handler) as srv:
            client = nodecode.Client(api_key="sk-nc-test", base_url=srv.base_url)
            chunks = list(
                client.chat_completion_stream(
                    [{"role": "user", "content": "hi"}],
                    max_tokens=256,
                )
            )

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].choices[0].delta.reasoning_text, "Think...")
        self.assertEqual(
            "".join(c.choices[0].delta.content for c in chunks if c.choices),
            "Answer here.",
        )
        assert chunks[-1].usage is not None
        self.assertEqual(chunks[-1].usage.total_tokens, 15)

    def test_list_and_get_models(self) -> None:
        model_obj = {
            "id": "nodecode-cyber-v1",
            "object": "model",
            "created": 0,
            "owned_by": "nodecode",
            "name": "Cyber v1 (security model)",
            "kind": "chat",
            "context_length": 1048576,
            "max_output_tokens": 131072,
            "pricing": {
                "input_per_million": 0.33,
                "cached_input_per_million": 0.009,
                "output_per_million": 1.32,
                "currency": "usd",
                "long_context": {"over_tokens": 262144, "cached_input_times": 4},
            },
        }

        def handler(method, path, headers, body):
            if path == "/v1/models":
                payload = {
                    "object": "list",
                    "data": [model_obj],
                    "onboarding": {"openapi_url": "https://nodecode.ai/openapi.json"},
                }
                return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()
            if path == "/v1/models/nodecode-cyber-v1":
                return 200, {"Content-Type": "application/json"}, json.dumps(model_obj).encode()
            return 404, {"Content-Type": "application/json"}, b'{"error":"not_found"}'

        with _MockServer(handler) as srv:
            client = nodecode.Client(base_url=srv.base_url)
            listing = client.list_models()
            single = client.get_model(nodecode.MODEL_CYBER_V1)

        self.assertEqual(len(listing.data), 1)
        self.assertEqual(listing.data[0].context_length, 1048576)
        assert listing.data[0].pricing is not None
        self.assertEqual(listing.data[0].pricing.cached_input_per_million, 0.009)
        assert listing.data[0].pricing.long_context is not None
        self.assertEqual(listing.data[0].pricing.long_context.over_tokens, 262144)
        self.assertEqual(single.id, "nodecode-cyber-v1")

    def test_usage_and_balance_amount(self) -> None:
        def handler(method, path, headers, body):
            payload = {
                "object": "account.usage",
                "plan": {
                    "name": "pro",
                    "label": "Pro",
                    "requests": 1000,
                    "carried": 0,
                    "used": 12.5,
                    "left": 987.5,
                    "resets_at": "2026-12-31T00:00:00Z",
                    "ends_at": None,
                    "threads": 4,
                    "running": 1,
                },
                "balance": [{"currency": "usd", "micros": 12500000}],
                "pays": "plan",
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

        with _MockServer(handler) as srv:
            client = nodecode.Client(api_key="sk-nc-test", base_url=srv.base_url)
            u = client.usage()

        assert u.plan is not None
        self.assertEqual(u.plan.threads, 4)
        self.assertEqual(u.balance[0].currency, "usd")
        self.assertAlmostEqual(u.balance[0].amount, 12.5)

    def test_generate_image_decode_bytes(self) -> None:
        raw_png = b"\x89PNG\r\n\x1a\nfake"

        def handler(method, path, headers, body):
            payload = {
                "created": 1764500000,
                "data": [{"b64_json": base64.b64encode(raw_png).decode("ascii")}],
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

        with _MockServer(handler) as srv:
            client = nodecode.Client(api_key="sk-nc-test", base_url=srv.base_url)
            res = client.generate_image("minimalist diagram")

        self.assertEqual(res.data[0].decode_bytes(), raw_png)

    def test_api_error_402_refill_and_helpers(self) -> None:
        def handler(method, path, headers, body):
            if path == "/v1/chat/completions":
                payload = {
                    "error": {
                        "message": "Balance exhausted",
                        "type": "billing_error",
                        "code": "insufficient_balance",
                        "request_id": "req_402",
                        "refill": {
                            "url": "https://nodecode.ai/api/v1/agent/orders",
                            "method": "POST",
                            "auth": "bearer",
                            "min_usd": 5.0,
                        },
                    }
                }
                return 402, {"Content-Type": "application/json"}, json.dumps(payload).encode()
            if path == "/v1/usage":
                return 429, {"Content-Type": "application/json"}, b'{"error":"rate_limited","message":"Slow down"}'
            return 401, {"Content-Type": "application/json"}, b'{"error":{"message":"Bad key","code":"invalid_api_key"}}'

        with _MockServer(handler) as srv:
            client = nodecode.Client(api_key="sk-nc-test", base_url=srv.base_url)
            with self.assertRaises(nodecode.APIError) as ctx_402:
                client.chat_completion([{"role": "user", "content": "hi"}])
            err402 = ctx_402.exception
            self.assertTrue(nodecode.is_insufficient_balance(err402))
            self.assertEqual(err402.request_id, "req_402")
            assert err402.refill is not None
            self.assertEqual(err402.refill.min_usd, 5.0)

            with self.assertRaises(nodecode.APIError) as ctx_429:
                client.usage()
            self.assertTrue(nodecode.is_rate_limited(ctx_429.exception))

            with self.assertRaises(nodecode.APIError) as ctx_401:
                client.list_models()
            self.assertTrue(nodecode.is_unauthorized(ctx_401.exception))

    def test_cli_models(self) -> None:
        def handler(method, path, headers, body):
            payload = {
                "object": "list",
                "data": [
                    {
                        "id": "nodecode-cyber-v1",
                        "object": "model",
                        "created": 0,
                        "owned_by": "nodecode",
                        "name": "Cyber v1",
                        "kind": "chat",
                        "context_length": 1048576,
                    }
                ],
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

        with _MockServer(handler) as srv:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--base-url", srv.base_url, "models"])
        self.assertEqual(rc, 0)
        self.assertIn("nodecode-cyber-v1", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
