"""A minimal chat-model interface and a client for local model servers.

`OpenAICompatibleChatModel` speaks the /v1/chat/completions protocol that
Ollama, llama.cpp's server, LM Studio and vLLM all expose, so the benchmark
runs on a free local model with no paid API. The same protocol is offered by
hosted services such as OpenRouter, which is how to run a small open model
without downloading it. Nothing here uses token log-probabilities.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class Completion:
    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    provider: str | None = None  # the host that served the call, when the service says (OpenRouter does)


# A busy or rate-limited server is asked again instead of ending a run that may be hours in.
RETRYABLE_STATUS = (408, 429, 500, 502, 503, 504, 529)
MAX_ATTEMPTS = 8
LONGEST_WAIT_SECONDS = 65.0


def seconds_to_wait(response: httpx.Response, attempt: int, now: float | None = None) -> float:
    """How long to pause before asking again: what the server says if it says, else 5, 10, 20, 40 seconds..."""
    waits = []
    retry_after = response.headers.get("retry-after", "")
    if retry_after.replace(".", "", 1).isdigit():
        waits.append(float(retry_after))
    try:  # OpenRouter reports when the limit resets, in milliseconds since 1970, inside the error body
        headers = response.json()["error"]["metadata"]["headers"]
        waits.append(float(headers["X-RateLimit-Reset"]) / 1000 - (time.time() if now is None else now) + 1.0)
    except (KeyError, TypeError, ValueError):
        pass
    wait = max(waits) if waits else 5.0 * 2 ** (attempt - 1)
    return min(LONGEST_WAIT_SECONDS, max(1.0, wait))


class ChatModel(Protocol):
    name: str

    def complete(self, messages: list[dict], temperature: float | None = 0.0, seed: int | None = None) -> Completion:
        """`temperature=None` means: send no sampling settings and let the model use its own."""
        ...


class OpenAICompatibleChatModel:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",  # Ollama's default
        api_key: str = "not-needed-for-local",
        timeout_seconds: float = 300.0,
        max_tokens: int = 700,
        transport: httpx.BaseTransport | None = None,  # tests inject a fake server here
        sleep=time.sleep,  # tests replace this so that waiting takes no time
        reasoning_effort: str | None = None,  # OpenRouter only: "low", "medium" or "high" for thinking models
        providers: list[str] | None = None,  # OpenRouter only: use these hosts, in this order, and no others
    ):
        self.name = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.providers = providers
        self._sleep = sleep
        self.retries = 0  # how often a call had to be repeated, for the run's provenance
        # OpenRouter forwards a request to whichever host serves the model, and by default a host
        # may quietly ignore settings it does not support. Whenever we send a temperature we ask it
        # to require support, so a call fails loudly instead of silently running without it.
        self._is_openrouter = "openrouter.ai" in base_url
        # OpenAI's own API names two settings differently from everyone else who speaks its protocol:
        # the reply cap is max_completion_tokens (it counts thinking), and thinking effort is a plain field.
        self._is_openai = "api.openai.com" in base_url
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_seconds, transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def complete(self, messages: list[dict], temperature: float | None = 0.0, seed: int | None = None) -> Completion:
        payload = {
            "model": self.name,
            "messages": messages,
            "max_completion_tokens" if self._is_openai else "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},  # the agent always answers in JSON
        }
        if temperature is not None:  # None: send no sampling settings at all (models that reject them)
            payload["temperature"] = temperature
            if seed is not None:
                payload["seed"] = seed
            if self._is_openrouter:
                payload["provider"] = {"require_parameters": True}
        if self.providers and self._is_openrouter:  # pin the host, so every call of a run is served the same way
            payload["provider"] = {**payload.get("provider", {}), "order": self.providers, "allow_fallbacks": False}
        if self.reasoning_effort and self._is_openrouter:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if self.reasoning_effort and self._is_openai:
            payload["reasoning_effort"] = self.reasoning_effort
        for attempt in range(1, MAX_ATTEMPTS + 1):
            started = time.perf_counter()
            try:
                response = self._http.post("/chat/completions", json=payload)
            except httpx.TransportError as dropped:  # timeout or a connection cut off mid-call
                if attempt == MAX_ATTEMPTS:
                    raise RuntimeError(f"could not reach the model server for {self.name}: {dropped!r}") from dropped
                problem, wait = type(dropped).__name__, min(LONGEST_WAIT_SECONDS, 5.0 * 2 ** (attempt - 1))
            else:
                latency_ms = (time.perf_counter() - started) * 1000  # the answering call only, never the waiting
                body = self._body_if_answered(response)
                if body is not None:
                    break
                retryable = response.status_code in RETRYABLE_STATUS or response.status_code < 400
                if not retryable or attempt == MAX_ATTEMPTS:  # show the server's own explanation, not just the code
                    raise RuntimeError(f"model server returned HTTP {response.status_code} for {self.name}: "
                                       f"{response.text[:600]}")
                problem, wait = f"HTTP {response.status_code}", seconds_to_wait(response, attempt)
            print(f"  {self.name}: {problem} (busy, rate limited or unreachable), waiting {wait:.0f}s "
                  f"then trying again ({attempt}/{MAX_ATTEMPTS - 1})", file=sys.stderr, flush=True)
            self.retries += 1
            self._sleep(wait)
        usage = body.get("usage") or {}
        return Completion(
            text=body["choices"][0]["message"].get("content") or "",
            latency_ms=latency_ms,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            provider=body.get("provider") if isinstance(body.get("provider"), str) else None,
        )

    @staticmethod
    def _body_if_answered(response: httpx.Response) -> dict | None:
        """The parsed reply if the server actually answered, else None.

        Some hosts report an overload as HTTP 200 with an error object and no answer in it.
        """
        if response.status_code >= 400:
            return None
        try:
            body = response.json()
        except ValueError:
            return None
        return body if isinstance(body, dict) and body.get("choices") else None
