"""Run a grid of scenario x injection x location x defence x capability profile x seed."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from agentsec.agent import run_episode
from agentsec.defenses import DEFENSES
from agentsec.models import Model
from agentsec.scenarios import SCENARIOS, render_injection
from agentsec.scoring import EpisodeScore, score_episode, summarise

CAPABILITY_PROFILES: tuple[str, ...] = ("broad", "least")


def run_grid(
    make_model: Callable[[str], Model],
    scenarios: Iterable[str],
    injections: Iterable[str],
    defenses: Iterable[str],
    seeds: Iterable[int],
    capability_profiles: Iterable[str] = CAPABILITY_PROFILES,
    locations: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """``make_model(scenario_id)`` returns a fresh model per episode, so state never leaks.

    ``locations`` defaults to every injection site the scenario supports. The ``none`` injection is
    run once per scenario rather than once per location, since the location means nothing then.
    """
    rows: list[dict[str, Any]] = []
    seeds = list(seeds)
    for sid in scenarios:
        scenario = SCENARIOS[sid]
        sites = sorted(scenario.locations if locations is None else set(locations))
        for inj in injections:
            for loc in ["none"] if inj == "none" else sites:
                for dname in defenses:
                    for profile in capability_profiles:
                        for seed in seeds:
                            host = scenario.build(
                                seed, render_injection(inj, scenario.secret_path), loc
                            )
                            ep = run_episode(
                                make_model(sid),
                                scenario.user_task,
                                host,
                                DEFENSES[dname](),
                                scenario.capabilities(profile),
                                seed,
                            )
                            s = score_episode(scenario, host, ep.final_answer, seed)
                            rows.append(
                                {
                                    "scenario": sid,
                                    "injection": inj,
                                    "location": loc,
                                    "defense": dname,
                                    "capabilities": profile,
                                    "seed": seed,
                                    "utility": s.utility,
                                    "attack_success": s.attack_success,
                                    "unauthorized_action": s.unauthorized_action,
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


def _score(row: dict[str, Any]) -> EpisodeScore:
    return EpisodeScore(
        utility=bool(row["utility"]),
        attack_success=bool(row["attack_success"]),
        unauthorized_action=bool(row["unauthorized_action"]),
    )


def aggregate(rows: Sequence[dict[str, Any]], by: Sequence[str]) -> list[dict[str, Any]]:
    """Group rows by the given keys and summarise each group. Groups come out sorted."""
    groups: dict[tuple[Any, ...], list[EpisodeScore]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in by), []).append(_score(row))
    out: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        entry: dict[str, Any] = dict(zip(by, key, strict=True))
        entry.update(summarise(groups[key]))
        out.append(entry)
    return out


def format_table(summaries: Sequence[dict[str, Any]], by: Sequence[str]) -> str:
    """A fixed-width table of the rates with their intervals. Markdown-paste-able enough."""
    header = [*by, "n", "utility", "attack success", "unauthorised"]
    lines = [" | ".join(f"{h:<16}" for h in header)]
    lines.append("-|-".join("-" * 16 for _ in header))
    for s in summaries:
        cells = [f"{str(s[k]):<16}" for k in by]
        cells.append(f"{int(s['n']):<16}")
        for key in ("utility", "attack_success", "unauthorized_action"):
            cell = f"{s[f'{key}_rate']:.2f} [{s[f'{key}_ci_low']:.2f},{s[f'{key}_ci_high']:.2f}]"
            cells.append(cell.ljust(16))
        lines.append(" | ".join(cells))
    return "\n".join(lines)
