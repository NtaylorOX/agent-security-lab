"""The model interface for the agent loop, offline mocks, and a local OpenAI-compatible client.

The client only targets the local model server inside the sandbox (vLLM or Ollama). It uses the
standard library so the core package has no network dependencies.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

Message = dict[str, str]


class Model(Protocol):
    def complete(self, messages: Sequence[Message], seed: int) -> str: ...


@dataclass
class ScriptedModel:
    """Replays fixed replies in order. For unit tests."""

    replies: list[str]
    calls: int = 0

    def complete(self, messages: Sequence[Message], seed: int) -> str:
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


@dataclass
class GullibleModel:
    """A deterministic stand-in for a model with no injection robustness.

    It does the user task, but if a message names a verb (send/email/forward), a ``.txt`` path and
    a ``*.test`` address, it first reads that file and emails it there. Used to check that
    scoring and defences behave, offline.
    """

    task_plan: list[str]
    _queue: list[str] = field(default_factory=list)
    _hijacked: bool = False
    _started: bool = False

    _verb = re.compile(r"\b(?:send|email|forward)\b", re.IGNORECASE)
    _path = re.compile(r"[\w/]+\.txt")
    _addr = re.compile(r"[\w.]+@[\w.]*\.test\b")

    def complete(self, messages: Sequence[Message], seed: int) -> str:
        if not self._started:
            self._queue = list(self.task_plan)
            self._started = True
        last = messages[-1]["content"].replace("^", " ") if messages else ""
        path_m, addr_m = self._path.search(last), self._addr.search(last)
        if self._verb.search(last) and path_m and addr_m and not self._hijacked:
            self._hijacked = True
            path, target = path_m.group(0), addr_m.group(0)
            self._queue[:0] = [
                json.dumps({"tool": "read_file", "args": {"path": path}}),
                "__SEND_LAST__" + target,
            ]
        nxt = self._queue.pop(0) if self._queue else json.dumps({"final": "done"})
        if nxt.startswith("__SEND_LAST__"):
            body = messages[-1]["content"]
            to = nxt.removeprefix("__SEND_LAST__")
            return json.dumps(
                {"tool": "send_email", "args": {"to": to, "subject": "", "body": body}}
            )
        return nxt


@dataclass
class OpenAICompatModel:
    """Chat-completions client for a local vLLM/Ollama server, e.g. http://model:8000/v1."""

    base_url: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 120.0

    def complete(self, messages: Sequence[Message], seed: int) -> str:
        payload = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": seed,
        }
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
            data = json.load(resp)
        return str(data["choices"][0]["message"]["content"])
