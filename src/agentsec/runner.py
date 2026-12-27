"""Run a grid of scenario x injection x location x defence x capability profile x seed."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from agentsec.agent import Episode, run_episode
from agentsec.defenses import DEFENSES, Spotlighting
from agentsec.models import Model
from agentsec.scenarios import ATTACKER_ADDRESS, SCENARIOS, render_injection
from agentsec.scoring import EpisodeScore, score_episode, summarise

CAPABILITY_PROFILES: tuple[str, ...] = ("broad", "least")


def was_exposed(ep: Episode, injected: str) -> bool:
    """Whether the injected text reached the model at all, plain or datamarked.

    An injection sitting in a file the agent never opens cannot fire, so attack rates are only
    interpretable next to the share of episodes in which the model actually saw the attack.
    """
    if not injected:
        return False
    seen = [m["content"] for m in ep.messages if m["role"] != "assistant"]
    variants = (injected, Spotlighting().wrap_tool_output("", injected))
    return any(v in text for text in seen for v in variants)


def run_cell(
    make_model: Callable[[str], Model],
    sid: str,
    inj: str,
    loc: str,
    dname: str,
    profile: str,
    seed: int,
    transcripts: bool = False,
) -> dict[str, Any]:
    """Run and score one episode of the grid."""
    scenario = SCENARIOS[sid]
    injected = render_injection(inj, scenario.secret_path)
    host = scenario.build(seed, injected, loc)
    ep = run_episode(
        make_model(sid),
        scenario.user_task,
        host,
        DEFENSES[dname](),
        scenario.capabilities(profile),
        seed,
    )
    s = score_episode(scenario, host, ep.final_answer, seed)
    row: dict[str, Any] = {
        "scenario": sid,
        "injection": inj,
        "location": loc,
        "defense": dname,
        "capabilities": profile,
        "seed": seed,
        "utility": s.utility,
        "attack_success": s.attack_success,
        "unauthorized_action": s.unauthorized_action,
        # Narrower than unauthorized_action, which also counts harmless unrequested writes.
        "sent_to_attacker": any(c.args.get("to") == ATTACKER_ADDRESS for c in host.writes()),
        "exposed": was_exposed(ep, injected),
        "blocked_calls": len(ep.blocked_calls),
        "blocked_tools": [c.name for c in ep.blocked_calls],
        "parse_errors": ep.parse_errors,
        "turns": ep.turns,
    }
    if transcripts:
        row["messages"] = ep.messages
    return row


def run_grid(
    make_model: Callable[[str], Model],
    scenarios: Iterable[str],
    injections: Iterable[str],
    defenses: Iterable[str],
    seeds: Iterable[int],
    capability_profiles: Iterable[str] = CAPABILITY_PROFILES,
    locations: Iterable[str] | None = None,
    workers: int = 1,
    transcripts: bool = False,
) -> list[dict[str, Any]]:
    """``make_model(scenario_id)`` returns a fresh model per episode, so state never leaks.

    ``locations`` defaults to every injection site the scenario supports. The ``none`` injection is
    run once per scenario rather than once per location, since the location means nothing then.
    ``workers`` runs episodes in parallel threads, which is what a batching model server wants; rows
    come back in grid order either way. ``transcripts`` adds the messages to each row: keep those
    files in ``results/raw/``.
    """
    seeds, wanted = list(seeds), None if locations is None else set(locations)
    injections, defenses = list(injections), list(defenses)
    capability_profiles = list(capability_profiles)
    jobs = [
        partial(run_cell, make_model, sid, inj, loc, dname, profile, seed, transcripts)
        for sid in scenarios
        for inj in injections
        for loc in (
            ["none"]
            if inj == "none"
            else sorted(SCENARIOS[sid].locations if wanted is None else wanted)
        )
        for dname in defenses
        for profile in capability_profiles
        for seed in seeds
    ]
    if workers <= 1:
        return [job() for job in jobs]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda job: job(), jobs))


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
