"""A minimal chat-model interface and a client for local model servers.

`OpenAICompatibleChatModel` speaks the /v1/chat/completions protocol that
Ollama, llama.cpp's server, LM Studio and vLLM all expose, so the benchmark
runs on a free local model with no paid API. The same protocol is offered by
hosted services such as OpenRouter, which is how to run a small open model
without downloading it. Nothing here uses token log-probabilities.
"""

from __future__ import annotations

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
        reasoning_effort: str | None = None,  # OpenRouter only: "low", "medium" or "high" for thinking models
    ):
        self.name = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        # OpenRouter forwards a request to whichever host serves the model, and by default a host
        # may quietly ignore settings it does not support. Whenever we send a temperature we ask it
        # to require support, so a call fails loudly instead of silently running without it.
        self._is_openrouter = "openrouter.ai" in base_url
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_seconds, transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def complete(self, messages: list[dict], temperature: float | None = 0.0, seed: int | None = None) -> Completion:
        payload = {
            "model": self.name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},  # the agent always answers in JSON
        }
        if temperature is not None:  # None: send no sampling settings at all (models that reject them)
            payload["temperature"] = temperature
            if seed is not None:
                payload["seed"] = seed
            if self._is_openrouter:
                payload["provider"] = {"require_parameters": True}
        if self.reasoning_effort and self._is_openrouter:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        started = time.perf_counter()
        response = self._http.post("/chat/completions", json=payload)
        latency_ms = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:  # show the server's own explanation, not just the status code
            raise RuntimeError(f"model server returned HTTP {response.status_code} for {self.name}: "
                               f"{response.text[:600]}")
        body = response.json()
        usage = body.get("usage") or {}
        return Completion(
            text=body["choices"][0]["message"].get("content") or "",
            latency_ms=latency_ms,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )
