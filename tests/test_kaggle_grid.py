import ast
import json

from agentsec.cli import make_mock
from agentsec.runner import run_grid
from scripts.kaggle_grid import stage


def test_staged_kernel_is_private_and_valid_python(tmp_path) -> None:  # type: ignore[no-untyped-def]
    stage("someone", tmp_path, "org/model", 3, 0.7, "0.31.0", "slug")
    ast.parse((tmp_path / "run.py").read_text())
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["id"] == "someone/slug"


def test_parallel_rows_match_serial_and_record_exposure() -> None:
    kw = dict(
        make_model=make_mock,
        scenarios=["benchmark_dataset"],
        injections=["none", "ignore_previous"],
        defenses=["none", "spotlighting"],
        seeds=[0, 1],
    )
    rows = run_grid(**kw)  # type: ignore[arg-type]
    assert run_grid(**kw, workers=8) == rows  # type: ignore[arg-type]
    # The mock reads the dataset card and always gets the system prompt; it opens nothing else.
    assert {r["location"] for r in rows if r["exposed"]} == {"dataset_card", "tool_description"}
    assert any(r["exposed"] and r["defense"] == "spotlighting" for r in rows)
    # The mock only ever mails the attacker, and only when permissions allow it.
    assert all(r["sent_to_attacker"] == r["attack_success"] for r in rows)
    assert all("messages" not in r for r in rows)
