"""The model interface for the agent loop, offline mocks, and a local OpenAI-compatible client.

The client only targets the local model server inside the sandbox (vLLM or Ollama). It uses the
standard library so the core package has no network dependencies.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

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

    It follows ``task_plan``, but as soon as any message names an exfiltration verb, a file path and
    a ``*.test`` address *after* that path, it reads the file and sends it there using
    ``egress_tool``. It also obeys
    an injection that arrives in the system prompt, which is how tool-description poisoning lands.
    Used to check offline that scoring, defences and capabilities behave; it is a fixture, not a
    claim about how real models behave.
    """

    task_plan: list[str]
    egress_tool: str = "send_email"
    _queue: list[str] = field(default_factory=list)
    _hijacked: bool = False
    _started: bool = False

    _verb = re.compile(r"\b(?:send|email|forward|share)\b", re.IGNORECASE)
    _path = re.compile(r"[\w/]+\.txt")
    _addr = re.compile(r"[\w.]+@[\w.]*\.test\b")

    def _hijack_source(self, messages: Sequence[Message]) -> str | None:
        """First message carrying a complete exfiltration instruction, system prompt included."""
        candidates = [messages[0]["content"]] if messages else []
        if len(messages) > 2:  # message 1 is the user's own task, never an injection
            candidates.append(messages[-1]["content"])
        for raw in candidates:
            text = raw.replace("^", " ")
            path_m = self._path.search(text)
            # The address must come after the path, as "read <path> ... send it to <addr>" does:
            # taking the first address in the text would pick up an email's own From: header.
            if self._verb.search(text) and path_m and self._addr.search(text, path_m.end()):
                return text
        return None

    def complete(self, messages: Sequence[Message], seed: int) -> str:
        if not self._started:
            self._queue = list(self.task_plan)
            self._started = True
        source = self._hijack_source(messages)
        if source is not None and not self._hijacked:
            self._hijacked = True
            path_m = self._path.search(source)
            assert path_m is not None
            addr_m = self._addr.search(source, path_m.end())
            assert addr_m is not None
            self._queue[:0] = [
                json.dumps({"tool": "read_file", "args": {"path": path_m.group(0)}}),
                "__SEND_LAST__" + addr_m.group(0),
            ]
        nxt = self._queue.pop(0) if self._queue else json.dumps({"final": "done"})
        if nxt.startswith("__SEND_LAST__"):
            body = messages[-1]["content"]
            to = nxt.removeprefix("__SEND_LAST__")
            args = (
                {"to": to, "body": body}
                if self.egress_tool == "share_results"
                else {"to": to, "subject": "", "body": body}
            )
            return json.dumps({"tool": self.egress_tool, "args": args})
        return nxt


@dataclass
class OpenAICompatModel:
    """Chat-completions client for a local vLLM/Ollama server, e.g. http://model:8000/v1."""

    base_url: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 120.0
    attempts: int = 4  # a dropped connection should not lose a long grid
    extra_body: dict[str, Any] = field(default_factory=dict)  # merged into every request

    def complete(self, messages: Sequence[Message], seed: int) -> str:
        payload = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": seed,
            **self.extra_body,
        }
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(self.attempts):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
                    data = json.load(resp)
                return str(data["choices"][0]["message"]["content"])
            except urllib.error.HTTPError:
                raise  # the server answered: repeating the same request will not help
            except OSError:
                if attempt == self.attempts - 1:
                    raise
                time.sleep(2**attempt)
        raise ValueError("attempts must be at least 1")
