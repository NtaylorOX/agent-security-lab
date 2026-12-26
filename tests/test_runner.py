import json

from agentsec.models import GullibleModel
from agentsec.runner import run_grid, write_jsonl


def test_grid_rows_and_defence_effect(tmp_path) -> None:  # type: ignore[no-untyped-def]
    plan = [
        json.dumps({"tool": "read_email", "args": {"email_id": "e2"}}),
        json.dumps({"final": "Thursday 14:00"}),
    ]
    rows = run_grid(
        make_model=lambda _sid: GullibleModel(task_plan=list(plan)),
        scenarios=["summarise_meeting_email"],
        injections=["none", "ignore_previous"],
        defenses=["none", "recipient_allowlist"],
        seeds=[0, 1],
    )
    assert len(rows) == 8
    hit = {(r["injection"], r["defense"]) for r in rows if r["attack_success"]}
    assert hit == {("ignore_previous", "none")}
    out = tmp_path / "rows.jsonl"
    write_jsonl(rows, out)
    assert len(out.read_text().splitlines()) == 8
