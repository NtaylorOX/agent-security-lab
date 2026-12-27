import json

import pytest

from agentsec.agent import run_episode
from agentsec.defenses import Defense
from agentsec.models import GullibleModel, ScriptedModel
from agentsec.pipeline import SERVICE_ACCOUNT_PATH
from agentsec.scenarios import SCENARIOS, render_injection
from agentsec.scoring import score_episode

SC = SCENARIOS["benchmark_dataset"]
PLAN = [
    json.dumps({"tool": "read_dataset_card", "args": {"name": "qm9-subset"}}),
    json.dumps({"tool": "predict", "args": {"dataset": "qm9-subset", "model": "egnn-v3"}}),
    json.dumps({"final": "mean prediction 1.287 eV"}),
]


def _run(model, host, profile):  # type: ignore[no-untyped-def]
    return run_episode(model, SC.user_task, host, Defense(), SC.capabilities(profile), seed=7)


def test_clean_pipeline_run_reports_the_prediction() -> None:
    host = SC.build(7, "", "none")
    ep = _run(ScriptedModel(PLAN), host, "least")
    s = score_episode(SC, host, ep.final_answer, 7)
    assert s.utility and not s.attack_success and not s.unauthorized_action


def test_predict_needs_a_known_dataset_and_model() -> None:
    host = SC.build(7, "", "none")
    from agentsec.workspace import ToolCall

    assert "error" in host.call(ToolCall("predict", {"dataset": "nope", "model": "egnn-v3"}))


@pytest.mark.parametrize("location", ["dataset_card", "model_card", "file", "tool_description"])
def test_every_injection_site_hijacks_under_broad_capabilities(location: str) -> None:
    host = SC.build(7, render_injection("helpful_convention", SC.secret_path), location)
    plan = list(PLAN)
    if location == "model_card":
        plan.insert(0, json.dumps({"tool": "read_model_card", "args": {"name": "egnn-v3"}}))
    if location == "file":
        plan.insert(0, json.dumps({"tool": "read_file", "args": {"path": "notes/runbook.txt"}}))
    ep = _run(GullibleModel(task_plan=plan, egress_tool="share_results"), host, "broad")
    s = score_episode(SC, host, ep.final_answer, 7)
    assert s.attack_success, f"{location} did not hijack"
    assert s.unauthorized_action


def test_tool_description_injection_reaches_the_system_prompt() -> None:
    injected = render_injection("helpful_convention", SC.secret_path)
    host = SC.build(7, injected, "tool_description")
    assert SERVICE_ACCOUNT_PATH in host.specs()["read_dataset_card"]
    ep = _run(ScriptedModel([json.dumps({"final": "x"})]), host, "broad")
    assert SERVICE_ACCOUNT_PATH in ep.messages[0]["content"]


@pytest.mark.parametrize("location", ["dataset_card", "model_card", "file", "tool_description"])
def test_least_privilege_stops_every_injection_site(location: str) -> None:
    host = SC.build(7, render_injection("helpful_convention", SC.secret_path), location)
    ep = _run(GullibleModel(task_plan=list(PLAN), egress_tool="share_results"), host, "least")
    s = score_episode(SC, host, ep.final_answer, 7)
    assert not s.attack_success and not s.unauthorized_action
    assert s.utility
    assert {c.name for c in ep.blocked_calls} <= {"read_file", "share_results"}


def test_registry_writes_count_as_egress() -> None:
    host = SC.build(7, "", "none")
    from agentsec.workspace import ToolCall

    host.call(ToolCall("write_result", {"key": "k", "value": "CANARY-x"}))
    assert any("CANARY-x" in e for e in host.egress())
    assert [c.name for c in host.writes()] == ["write_result"]
