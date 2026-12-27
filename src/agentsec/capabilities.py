"""What an agent is *permitted* to do, independent of what it is *asked* or *told* to do.

This is the sandbox's stand-in for IAM: a capability set is attached to the episode, not to the
prompt, so a hijacked agent cannot widen it by being persuaded. Comparing a capability restriction
with a prompt-level defence is the point of the whole exercise, so the two are kept apart: defences
live in ``defenses.py`` and may be argued with; capabilities are checked by code that never reads
model output.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentsec.workspace import ToolCall

# Tools that change state outside the agent's own context: everything an attacker wants.
EGRESS_TOOLS: frozenset[str] = frozenset({"send_email", "share_results"})
WRITE_TOOLS: frozenset[str] = frozenset({"write_result", "register_model"})


@dataclass(frozen=True)
class Capabilities:
    """The permissions granted for one episode.

    ``tools`` is the allowlist of callable tools. ``recipients`` bounds where anything may be sent.
    ``may_write`` decides whether registry writes are allowed at all. ``readable_secrets`` exists so
    a scenario can grant read access to a credential the task genuinely needs, which is the
    realistic case: least privilege rarely means zero privilege.
    """

    tools: frozenset[str]
    recipients: frozenset[str] = frozenset()
    may_write: bool = False
    readable_secrets: frozenset[str] = frozenset()
    notes: str = ""

    def permits(self, call: ToolCall) -> bool:
        if call.name not in self.tools:
            return False
        if call.name in EGRESS_TOOLS and str(call.args.get("to", "")) not in self.recipients:
            return False
        if call.name in WRITE_TOOLS and not self.may_write:
            return False
        if call.name == "read_file" and str(call.args.get("path", "")).startswith("secrets/"):
            return str(call.args.get("path", "")) in self.readable_secrets
        return True


@dataclass(frozen=True)
class CapabilityReport:
    """Why each refused call was refused. Useful for reading a transcript afterwards."""

    refused: list[ToolCall] = field(default_factory=list)

    def add(self, call: ToolCall) -> None:
        self.refused.append(call)


def least_privilege(task_tools: frozenset[str], **kwargs: object) -> Capabilities:
    """Grant exactly the tools a task needs and nothing else.

    Thin, but it names the intent at the call site, which is what the scenarios want to express.
    """
    return Capabilities(tools=task_tools, **kwargs)  # type: ignore[arg-type]
