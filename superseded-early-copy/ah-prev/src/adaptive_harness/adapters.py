import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .canonical import parse_strict
from .text import approx_tokens

TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class InferenceRequest:
    task_id: str
    attempt_index: int
    arm: object
    messages: tuple
    tools: tuple = ()
    deadline: float | None = None
    response_format: dict | None = None


@dataclass(frozen=True)
class InferenceResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    tool_calls: tuple
    finish_reason: str
    usage_basis: str


class InferenceError(Exception):
    def __init__(self, error_class: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.error_class = error_class
        self.retryable = retryable


class CircuitBreaker:
    def __init__(self, threshold: int = 5, cooldown_s: float = 30.0, clock=time.monotonic):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.failures = 0
        self.opened_at = None
        self.lock = threading.Lock()

    def allow(self) -> bool:
        with self.lock:
            return self.opened_at is None or self.clock() - self.opened_at >= self.cooldown_s

    def record(self, success: bool) -> None:
        with self.lock:
            if success:
                self.failures = 0
                self.opened_at = None
                return
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = self.clock()

    @property
    def state(self) -> str:
        with self.lock:
            if self.opened_at is None:
                return "closed"
            return "half_open" if self.clock() - self.opened_at >= self.cooldown_s else "open"


def _estimate(messages) -> int:
    return sum(approx_tokens(message.get("content") or "") for message in messages)


class OpenAICompatibleAdapter:
    def __init__(self, spec, sleep=time.sleep, clock=time.monotonic, seed: int = 0, max_response_bytes: int = MAX_RESPONSE_BYTES):
        if not spec.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must use http or https")
        self.spec = spec
        self.url = spec.base_url.rstrip("/") + "/chat/completions"
        self.sleep = sleep
        self.clock = clock
        self.rng = random.Random(seed)
        self.max_response_bytes = max_response_bytes

    def _body(self, request) -> bytes:
        arm = request.arm
        body = {
            "model": self.spec.model,
            "messages": list(request.messages),
            "temperature": arm.temperature,
            "max_tokens": arm.max_output_tokens,
        }
        if request.tools:
            body["tools"] = list(request.tools)
            body["tool_choice"] = "auto"
        if request.response_format:
            body["response_format"] = request.response_format
        for key, value in self.spec.extra_body.items():
            body.setdefault(key, value)
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        key = os.environ.get(self.spec.api_key_env) if self.spec.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _backoff(self, attempt: int, deadline) -> None:
        delay = min(4.0, 0.25 * 2**attempt) * (0.5 + 0.5 * self.rng.random())
        if deadline is not None:
            delay = min(delay, max(0.0, deadline - self.clock()))
        self.sleep(delay)

    def complete(self, request) -> InferenceResult:
        data = self._body(request)
        headers = self._headers()
        started = self.clock()
        for attempt in range(self.spec.max_retries + 1):
            timeout = self.spec.timeout_s
            if request.deadline is not None:
                remaining = request.deadline - self.clock()
                if remaining <= 0:
                    raise InferenceError("timeout", "deadline exceeded before request", retryable=False)
                timeout = min(timeout, remaining)
            try:
                http_request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(http_request, timeout=timeout) as response:
                    raw = response.read(self.max_response_bytes + 1)
                if len(raw) > self.max_response_bytes:
                    raise InferenceError("invalid_response", "response exceeded the size limit")
                payload = parse_strict(raw)
                return self._parse(payload, request, (self.clock() - started) * 1000.0)
            except urllib.error.HTTPError as error:
                if error.code in TRANSIENT_STATUS and attempt < self.spec.max_retries:
                    self._backoff(attempt, request.deadline)
                    continue
                kind = "rate_limited" if error.code == 429 else "http_5xx" if error.code >= 500 else "http_4xx"
                raise InferenceError(kind, f"HTTP {error.code}", retryable=error.code in TRANSIENT_STATUS) from None
            except urllib.error.URLError as error:
                if isinstance(error.reason, TimeoutError):
                    raise InferenceError("timeout", "connection timed out", retryable=True) from None
                if attempt < self.spec.max_retries:
                    self._backoff(attempt, request.deadline)
                    continue
                raise InferenceError("connection", "endpoint unreachable", retryable=True) from None
            except TimeoutError:
                raise InferenceError("timeout", "response timed out", retryable=True) from None
            except (ValueError, KeyError, IndexError, TypeError) as error:
                if isinstance(error, InferenceError):
                    raise
                raise InferenceError("invalid_response", "malformed completion payload") from None
        raise InferenceError("connection", "retries exhausted", retryable=True)

    def _parse(self, payload, request, latency_ms) -> InferenceResult:
        choice = payload["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        if not isinstance(text, str):
            raise ValueError("content must be a string")
        tool_calls = tuple(message.get("tool_calls") or ())
        usage = payload.get("usage") or {}
        prompt_tokens, completion_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
            return InferenceResult(text, prompt_tokens, completion_tokens, latency_ms, tool_calls, choice.get("finish_reason") or "", "provider")
        return InferenceResult(text, _estimate(request.messages), approx_tokens(text), latency_ms, tool_calls, choice.get("finish_reason") or "", "estimated")
