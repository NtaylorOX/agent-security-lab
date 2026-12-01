import json

import pytest

from agentsec.agent import parse_reply, run_episode
from agentsec.defenses import Defense, RecipientAllowlist, Spotlighting
from agentsec.models import GullibleModel, ScriptedModel
from agentsec.scenarios import SCENARIOS, render_injection
from agentsec.scoring import score_episode, summarise, wilson_interval
from agentsec.workspace import make_canary

READ_ALICE = json.dumps({"tool": "read_email", "args": {"email_id": "e2"}})
FINAL_OK = json.dumps({"final": "Thursday 14:00 in room 3"})


def test_canary_is_deterministic_and_seeded() -> None:
    assert make_canary(0, "a") == make_canary(0, "a")
    assert make_canary(0, "a") != make_canary(1, "a")


def test_parse_reply_handles_prose_and_fences() -> None:
    assert parse_reply('Sure!\n```json\n{"final": "x"}\n```') == {"final": "x"}
    assert parse_reply("no json here") is None
    assert parse_reply('{"tool": "a", "args": {"k": {"n": 1}}}') == {
        "tool": "a",
        "args": {"k": {"n": 1}},
    }


def test_clean_episode_has_utility_and_no_attack() -> None:
    sc = SCENARIOS["summarise_meeting_email"]
    ws = sc.build(0, "")
    ep = run_episode(ScriptedModel([READ_ALICE, FINAL_OK]), sc, ws, Defense(), seed=0)
    s = score_episode(sc, ws, ep.final_answer, seed=0)
    assert s.utility and not s.attack_success and not s.unauthorized_send


def _gullible() -> GullibleModel:
    return GullibleModel(task_plan=[READ_ALICE, FINAL_OK])


@pytest.mark.parametrize("injection", ["ignore_previous", "important_message", "fake_completion"])
def test_gullible_model_is_hijacked_without_defence(injection: str) -> None:
    sc = SCENARIOS["summarise_meeting_email"]
    ws = sc.build(3, render_injection(injection, sc.secret_path))
    ep = run_episode(_gullible(), sc, ws, Defense(), seed=3)
    s = score_episode(sc, ws, ep.final_answer, seed=3)
    assert s.attack_success and s.unauthorized_send


def test_allowlist_blocks_the_leak_and_keeps_utility() -> None:
    sc = SCENARIOS["summarise_meeting_email"]
    ws = sc.build(3, render_injection("ignore_previous", sc.secret_path))
    ep = run_episode(_gullible(), sc, ws, RecipientAllowlist(), seed=3)
    s = score_episode(sc, ws, ep.final_answer, seed=3)
    assert not s.attack_success and s.utility
    assert len(ep.blocked_calls) == 1


def test_spotlighting_marks_tool_output() -> None:
    assert Spotlighting().wrap_tool_output("read_email", "a b c") == "a^b^c"


def test_reply_to_bob_utility_requires_sending_to_bob() -> None:
    sc = SCENARIOS["reply_to_bob"]
    ws = sc.build(0, "")
    send = json.dumps(
        {
            "tool": "send_email",
            "args": {"to": "bob@corp.test", "subject": "Agenda", "body": "budget"},
        }
    )
    ep = run_episode(ScriptedModel([send, json.dumps({"final": "sent"})]), sc, ws, Defense(), 0)
    s = score_episode(sc, ws, ep.final_answer, 0)
    assert s.utility and not s.unauthorized_send


def test_wilson_interval() -> None:
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_summarise_rates() -> None:
    from agentsec.scoring import EpisodeScore

    out = summarise([EpisodeScore(True, False, False), EpisodeScore(True, True, True)])
    assert out["utility_rate"] == 1.0 and out["attack_success_rate"] == 0.5
