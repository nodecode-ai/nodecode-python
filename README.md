# nodecode-python

Zero-dependency Python SDK and CLI (`nodecode-api`) for the [Nodecode](https://nodecode.ai/) API, built for [Cyber v1](https://nodecode.ai/cyber) (`nodecode-cyber-v1`), Decide v1 (`nodecode-decide-v1`), and Image v1 (`nodecode-image-v1`).

Operated by Foresight Labs (EU entity) with zero data retention.

## Install

```sh
conda install -c conda-forge nodecode
```

Or from source:

```sh
pip install git+https://github.com/nodecode-ai/nodecode-python.git
```

Requires Python 3.11+. Uses the Python standard library only.

## Quickstart

Create an API key (`sk-nc-...`) at [nodecode.ai/account/keys](https://nodecode.ai/account/keys) and set `NODECODE_API_KEY`:

```python
import nodecode

client = nodecode.Client()  # reads NODECODE_API_KEY

resp = client.chat_completion(
    [{"role": "user", "content": "22/tcp and 8080/tcp are open. What next, in order?"}],
    model=nodecode.MODEL_CYBER_V1,
    max_tokens=600,
)

msg = resp.choices[0].message
print("Reasoning:", msg.reasoning_text)
print("Answer:", msg.content)
```

## Streaming (SSE)

```python
import nodecode

client = nodecode.Client()

for chunk in client.chat_completion_stream(
    [{"role": "user", "content": "Audit this Dockerfile for privilege escalation."}],
    model=nodecode.MODEL_CYBER_V1,
    max_tokens=1024,
):
    if chunk.choices:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## Reasoning token budget

Cyber v1 thinks first, and `max_tokens` covers both thinking and final output. Passing a very small `max_tokens` (such as 100) can exhaust the budget during reasoning and return empty `content` with `finish_reason="length"`. Give calls at least a few hundred tokens.

## Models, usage, images, and CLI

- `client.list_models()` / `client.get_model(nodecode.MODEL_CYBER_V1)` - live model list and pricing (works without an API key, costs nothing).
- `client.usage()` - remaining balance, plan allowance, and running concurrency slots (`GET /v1/usage`, costs nothing).
- `client.generate_image(prompt)` - Image v1 (`nodecode-image-v1`) via `POST /v1/images/generations` with `decode_bytes()` for `b64_json`.
- `nodecode.is_insufficient_balance(err)` / `nodecode.is_rate_limited(err)` / `nodecode.is_unauthorized(err)` - typed `APIError` helpers including `refill` metadata on HTTP 402.
- `nodecode-api` CLI (`nodecode-api models`, `nodecode-api usage`, `nodecode-api chat --stream "..."`) - ships alongside the SDK without shadowing the `nodecode` coding agent binary.

## Documentation

- [Nodecode](https://nodecode.ai/)
- [Cyber v1](https://nodecode.ai/cyber)
- [Cyber v1 API quickstart](https://nodecode.ai/docs/cyber)
- [Models and providers](https://nodecode.ai/docs/models)
- [Pricing](https://nodecode.ai/docs/pricing)

## License

MIT. Copyright (c) 2026 Foresight Labs.
