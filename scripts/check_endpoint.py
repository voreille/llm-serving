"""Smoke-test a running OpenAI-compatible endpoint: models, reasoning chat and tool calls.

Exits non-zero if any check fails. With --strict, a missing parsed reasoning field
and a final tool answer that ignores the tool result also fail. This checks
serving, not model quality.
"""

import argparse
import json
import os
import sys
import time
from typing import Any

from openai import OpenAI

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_temperature",
        "description": "Return the current temperature in Celsius for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def soft_failure(message: str, strict: bool) -> None:
    if strict:
        raise RuntimeError(message)
    print(f"warning: {message} (use --strict to fail)")


def reasoning_text(message: Any) -> str | None:
    # vLLM has used both field names for the parsed reasoning.
    for field in ("reasoning_content", "reasoning"):
        value = getattr(message, field, None)
        if value is None and message.model_extra:
            value = message.model_extra.get(field)
        if value:
            return value
    return None


def check_models(client: OpenAI) -> str:
    models = [model.id for model in client.models.list().data]
    print(f"[models] {models}")
    if not models:
        raise RuntimeError("endpoint lists no models")
    return models[0]


def check_chat(
    client: OpenAI, model: str, max_tokens: int, effort: str | None, strict: bool
) -> None:
    start = time.monotonic()
    extra = {"reasoning_effort": effort} if effort else {}
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Explain the relationship between PCA and SVD."}],
        max_tokens=max_tokens,
        **extra,
    )
    elapsed = time.monotonic() - start
    message = response.choices[0].message
    reasoning = reasoning_text(message)
    print(f"[chat] {elapsed:.1f}s, finish_reason={response.choices[0].finish_reason}")
    if response.usage:
        print(f"[chat] usage: {response.usage.model_dump()}")
    print(f"[chat] reasoning: {len(reasoning or '')} chars (parsed separately: {bool(reasoning)})")
    print(f"[chat] answer:\n{(message.content or '').strip()[:1500]}\n")
    if not message.content:
        raise RuntimeError("empty answer; raise --max-tokens if finish_reason is 'length'")
    if reasoning is None:
        soft_failure("no separate reasoning field; check --reasoning-parser", strict)


def check_tools(client: OpenAI, model: str, max_tokens: int, strict: bool) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What is the temperature in Lausanne? Use the tool."}
    ]
    first = client.chat.completions.create(
        model=model, messages=messages, tools=[WEATHER_TOOL], max_tokens=max_tokens
    )
    message = first.choices[0].message
    calls = message.tool_calls or []
    if not calls:
        raise RuntimeError(f"no tool call returned; content was: {message.content!r}")
    call = calls[0]
    arguments = json.loads(call.function.arguments)
    print(f"[tools] call: {call.function.name}({arguments})")
    if call.function.name != "get_temperature" or "city" not in arguments:
        raise RuntimeError("tool call has unexpected name or arguments")

    messages.append(message.model_dump(exclude_none=True))
    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(12.5)})
    second = client.chat.completions.create(
        model=model, messages=messages, tools=[WEATHER_TOOL], max_tokens=max_tokens
    )
    answer = (second.choices[0].message.content or "").strip()
    print(f"[tools] final answer: {answer[:500]}")
    if "12.5" not in answer:
        soft_failure("final answer does not quote the tool result (12.5)", strict)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VLLM_API_KEY", "EMPTY"),
        help="defaults to $VLLM_API_KEY, else EMPTY",
    )
    parser.add_argument("--model", help="defaults to the first served model")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-effort", help="e.g. low, medium, xhigh (model-specific)")
    parser.add_argument("--skip-tools", action="store_true")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail when reasoning is not parsed or the tool result is not used",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)
    failures = 0
    try:
        model = args.model or check_models(client)
    except Exception as error:
        print(f"[models] FAILED: {error}")
        return 1
    checks = [
        (
            "chat",
            lambda: check_chat(client, model, args.max_tokens, args.reasoning_effort, args.strict),
        )
    ]
    if not args.skip_tools:
        checks.append(("tools", lambda: check_tools(client, model, args.max_tokens, args.strict)))
    for name, check in checks:
        try:
            check()
        except Exception as error:
            print(f"[{name}] FAILED: {error}")
            failures += 1
    print("OK" if failures == 0 else f"{failures} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
