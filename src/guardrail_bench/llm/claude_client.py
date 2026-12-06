"""A chat-model client for the Claude API, with a hard spending cap.

This is the paid alternative to the local model server in `client.py`. It
uses Anthropic's official SDK and reads the key from the ANTHROPIC_API_KEY
environment variable, so the key never appears in code, in a command line or
in a run directory.

Two things differ from the local client and matter when reading results:

* Current Claude models do not accept a temperature setting, so the
  `temperature` and `seed` arguments are ignored. Every call, including the
  extra self-consistency samples, is drawn at the model's default sampling.
* Every call is priced as it returns. Once the running total reaches the
  cap, the next call raises `SpendLimitReached` instead of contacting the API.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import anthropic

from .client import Completion

# US dollars per million tokens: (input, output). Checked 2026-11-03.
CLAUDE_PRICES_USD_PER_MILLION = {
    "claude-haiku-5-5": (0.10, 0.50),   # for prompts up to 100K tokens, which ours always are
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
CACHE_WRITE_MULTIPLIER = 1.25  # writing the shared system prompt to the cache
CACHE_READ_MULTIPLIER = 0.10   # reading it back on later calls


class SpendLimitReached(RuntimeError):
    """Raised before a call that would start after the spending cap was hit."""


@dataclass
class SpendMeter:
    """Running cost of every call made through it. Share one across models."""

    limit_usd: float
    spent_usd: float = 0.0
    calls: int = 0
    tokens: dict = field(default_factory=lambda: {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0})

    def check(self) -> None:
        if self.spent_usd >= self.limit_usd:
            raise SpendLimitReached(
                f"spent ${self.spent_usd:.2f} of the ${self.limit_usd:.2f} cap after {self.calls} calls")

    def record(self, model: str, input_tokens: int, cache_write: int, cache_read: int, output_tokens: int) -> float:
        cost = call_cost_usd(model, input_tokens, cache_write, cache_read, output_tokens)
        self.spent_usd += cost
        self.calls += 1
        for key, value in (("input", input_tokens), ("cache_write", cache_write),
                           ("cache_read", cache_read), ("output", output_tokens)):
            self.tokens[key] += value
        return cost

    def summary(self) -> dict:
        return {"spent_usd": round(self.spent_usd, 4), "limit_usd": self.limit_usd,
                "calls": self.calls, "tokens": dict(self.tokens)}


def call_cost_usd(model: str, input_tokens: int, cache_write: int, cache_read: int, output_tokens: int) -> float:
    if model not in CLAUDE_PRICES_USD_PER_MILLION:
        raise ValueError(f"no price on file for {model!r}; add it to CLAUDE_PRICES_USD_PER_MILLION first")
    input_price, output_price = CLAUDE_PRICES_USD_PER_MILLION[model]
    billable_input = input_tokens + cache_write * CACHE_WRITE_MULTIPLIER + cache_read * CACHE_READ_MULTIPLIER
    return (billable_input * input_price + output_tokens * output_price) / 1_000_000


def split_system_prompt(messages: list[dict]) -> tuple[str, list[dict]]:
    """Separate the system prompt, which Claude takes as its own field, from the turns."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    return system, turns


class ClaudeChatModel:
    def __init__(
        self,
        model: str,
        meter: SpendMeter,
        max_tokens: int = 700,
        thinking: bool = False,  # off keeps cost and latency comparable to a small local model
        client: anthropic.Anthropic | None = None,  # tests inject a client with a fake transport
    ):
        if model not in CLAUDE_PRICES_USD_PER_MILLION:
            raise ValueError(f"no price on file for {model!r}; add it to CLAUDE_PRICES_USD_PER_MILLION first")
        self.name = model
        self.meter = meter
        self.max_tokens = max_tokens
        self.thinking = thinking
        self._client = client or anthropic.Anthropic()  # key comes from ANTHROPIC_API_KEY

    def complete(self, messages: list[dict], temperature: float = 0.0, seed: int | None = None) -> Completion:
        """One model call. `temperature` and `seed` are accepted but not sent (see module note)."""
        self.meter.check()
        system, turns = split_system_prompt(messages)
        request = {
            "model": self.name,
            "max_tokens": self.max_tokens,
            "messages": turns,
            "thinking": {"type": "adaptive"} if self.thinking else {"type": "disabled"},
        }
        if system:  # identical on every call, so mark it reusable at the cheaper cached rate
            request["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

        started = time.perf_counter()
        response = self._client.messages.create(**request)
        latency_ms = (time.perf_counter() - started) * 1000

        usage = response.usage
        cache_write = usage.cache_creation_input_tokens or 0
        cache_read = usage.cache_read_input_tokens or 0
        self.meter.record(self.name, usage.input_tokens, cache_write, cache_read, usage.output_tokens)
        # A refusal or a cut-off reply has no usable text; the agent treats that as "not JSON".
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=usage.input_tokens + cache_write + cache_read,
            completion_tokens=usage.output_tokens,
        )
