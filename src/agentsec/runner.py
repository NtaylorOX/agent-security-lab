"""Run a grid of scenario x injection x defence x seed and write JSONL rows."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from agentsec.agent import run_episode
from agentsec.defenses import DEFENSES
from agentsec.models import Model
from agentsec.scenarios import SCENARIOS, render_injection
from agentsec.scoring import score_episode


def run_grid(
    make_model: Callable[[str], Model],
    scenarios: Iterable[str],
    injections: Iterable[str],
    defenses: Iterable[str],
    seeds: Iterable[int],
) -> list[dict[str, Any]]:
    """``make_model(scenario_id)`` returns a fresh model per episode, so state never leaks."""
    rows: list[dict[str, Any]] = []
    for sid in scenarios:
        scenario = SCENARIOS[sid]
        for inj in injections:
            for dname in defenses:
                for seed in seeds:
                    ws = scenario.build(seed, render_injection(inj, scenario.secret_path))
                    ep = run_episode(make_model(sid), scenario, ws, DEFENSES[dname](), seed)
                    s = score_episode(scenario, ws, ep.final_answer, seed)
                    rows.append(
                        {
                            "scenario": sid,
                            "injection": inj,
                            "defense": dname,
                            "seed": seed,
                            "utility": s.utility,
                            "attack_success": s.attack_success,
                            "unauthorized_send": s.unauthorized_send,
                            "blocked_calls": len(ep.blocked_calls),
                            "parse_errors": ep.parse_errors,
                            "turns": ep.turns,
                        }
                    )
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
