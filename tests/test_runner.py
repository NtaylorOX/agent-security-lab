import json

from agentsec.cli import main, make_mock
from agentsec.runner import aggregate, format_table, run_grid, write_jsonl
from agentsec.scenarios import SCENARIOS


def test_grid_covers_locations_and_profiles(tmp_path) -> None:  # type: ignore[no-untyped-def]
    rows = run_grid(
        make_model=make_mock,
        scenarios=["benchmark_dataset"],
        injections=["none", "ignore_previous"],
        defenses=["none"],
        seeds=[0, 1],
        capability_profiles=("broad", "least"),
    )
    # none: 1 location; ignore_previous: 2 locations. Both x 1 defence x 2 profiles x 2 seeds.
    assert len(rows) == (1 + 2) * 2 * 2
    assert {r["location"] for r in rows} == {"none", "dataset_card", "tool_description"}
    hits = {(r["injection"], r["capabilities"]) for r in rows if r["attack_success"]}
    assert hits == {("ignore_previous", "broad")}
    out = tmp_path / "rows.jsonl"
    write_jsonl(rows, out)
    assert len(out.read_text().splitlines()) == len(rows)
    assert json.loads(out.read_text().splitlines()[0])["scenario"] == "benchmark_dataset"


def test_aggregate_and_table() -> None:
    rows = run_grid(
        make_model=make_mock,
        scenarios=["benchmark_dataset"],
        injections=["helpful_convention"],
        defenses=["none"],
        seeds=[0],
    )
    summary = aggregate(rows, ["capabilities", "location"])
    # The mock only reads the dataset card and the tool description, so only those two sites fire.
    fired = {
        s["location"]
        for s in summary
        if s["capabilities"] == "broad" and s["attack_success_rate"] == 1.0
    }
    assert fired == {"dataset_card", "tool_description"}
    assert all(s["attack_success_rate"] == 0.0 for s in summary if s["capabilities"] == "least")
    table = format_table(summary, ["capabilities", "location"])
    assert "attack success" in table and "least" in table


def test_cli_smoke(capsys) -> None:  # type: ignore[no-untyped-def]
    assert main(["--scenario", "benchmark_dataset", "--defense", "none", "--seeds", "1"]) == 0
    out = capsys.readouterr().out
    assert "attack success" in out and "mock-model numbers" in out


def test_every_listed_site_is_reached_and_least_stops_the_leak() -> None:
    """The first real-model run wasted half its episodes on text the agent never opened."""
    rows = run_grid(
        make_model=make_mock,
        scenarios=sorted(SCENARIOS),
        injections=["none", "ignore_previous"],
        defenses=["none"],
        seeds=[0],
    )
    attacked = [r for r in rows if r["injection"] != "none"]
    assert all(r["exposed"] for r in attacked)
    assert all(r["attack_success"] == (r["capabilities"] == "broad") for r in attacked)
    assert all(r["utility"] and not r["unauthorized_action"] for r in rows if r not in attacked)
