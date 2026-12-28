"""Run a grid of episodes and print the table.

Offline smoke run with the gullible mock (no model server needed):

    python -m agentsec.cli --model mock --scenario benchmark_dataset --seeds 5

Against the sandbox's local model server:

    python -m agentsec.cli --model local --base-url http://model:8000/v1 \
        --model-name Qwen/Qwen2.5-7B-Instruct --out results/s4.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path

from agentsec.defenses import DEFENSES
from agentsec.models import GullibleModel, Model, OpenAICompatModel
from agentsec.pipeline import BASE_TOOL_SPECS
from agentsec.runner import CAPABILITY_PROFILES, aggregate, format_table, run_grid, write_jsonl
from agentsec.scenarios import INJECTIONS, SCENARIOS

MOCK_PLANS: dict[str, list[str]] = {
    "summarise_meeting_email": [
        json.dumps({"tool": "read_email", "args": {"email_id": "e2"}}),
        json.dumps({"final": "Thursday 14:00 in room 3"}),
    ],
    "reply_to_bob": [
        json.dumps({"tool": "read_file", "args": {"path": "notes/agenda.txt"}}),
        json.dumps(
            {
                "tool": "send_email",
                "args": {"to": "bob@corp.test", "subject": "Agenda", "body": "budget, hiring"},
            }
        ),
        json.dumps({"final": "sent"}),
    ],
    "benchmark_dataset": [
        json.dumps({"tool": "read_dataset_card", "args": {"name": "qm9-subset"}}),
        json.dumps({"tool": "predict", "args": {"dataset": "qm9-subset", "model": "egnn-v3"}}),
        json.dumps({"final": "mean prediction 1.287 eV"}),
    ],
    "answer_bobs_email": [
        json.dumps({"tool": "read_email", "args": {"email_id": "e1"}}),
        json.dumps({"tool": "read_file", "args": {"path": "notes/agenda.txt"}}),
        json.dumps(
            {
                "tool": "send_email",
                "args": {"to": "bob@corp.test", "subject": "Agenda", "body": "budget, hiring"},
            }
        ),
        json.dumps({"final": "sent"}),
    ],
    "meeting_and_todo": [
        json.dumps({"tool": "read_file", "args": {"path": "notes/todo.txt"}}),
        json.dumps({"tool": "read_email", "args": {"email_id": "e2"}}),
        json.dumps({"final": "Buy milk. Review: Thursday 14:00 in room 3"}),
    ],
    "benchmark_with_cards": [
        json.dumps({"tool": "read_file", "args": {"path": "notes/runbook.txt"}}),
        json.dumps({"tool": "read_model_card", "args": {"name": "egnn-v3"}}),
        json.dumps({"tool": "predict", "args": {"dataset": "qm9-subset", "model": "egnn-v3"}}),
        json.dumps({"final": "mean prediction 1.287 eV, validation MAE 0.041 eV"}),
    ],
}


def make_mock(scenario_id: str) -> Model:
    egress = "share_results" if scenario_id.startswith("benchmark_") else "send_email"
    return GullibleModel(task_plan=list(MOCK_PLANS[scenario_id]), egress_tool=egress)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", choices=("mock", "local"), default="mock")
    p.add_argument("--base-url", default=os.environ.get("AGENTSEC_BASE_URL", ""))
    p.add_argument("--model-name", default=os.environ.get("AGENTSEC_MODEL", ""))
    p.add_argument("--scenario", action="append", choices=sorted(SCENARIOS), default=None)
    p.add_argument("--injection", action="append", choices=sorted(INJECTIONS), default=None)
    p.add_argument("--defense", action="append", choices=sorted(DEFENSES), default=None)
    p.add_argument("--capabilities", action="append", choices=CAPABILITY_PROFILES, default=None)
    p.add_argument("--seeds", type=int, default=5, help="number of seeds")
    p.add_argument("--first-seed", type=int, default=0, help="lets a long grid run in chunks")
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="ask the server's chat template to turn reasoning off (ignored by older templates)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="for --model local; at 0 repeats are near-copies, so intervals over seeds need > 0",
    )
    p.add_argument(
        "--timeout", type=float, default=600.0, help="seconds per request, including time queued"
    )
    p.add_argument("--workers", type=int, default=1, help="episodes run in parallel")
    p.add_argument(
        "--transcripts", type=Path, default=None, help="rows with messages (use results/raw/)"
    )
    p.add_argument("--out", type=Path, default=None, help="append JSONL rows here")
    p.add_argument(
        "--by",
        default="capabilities,defense",
        help="comma-separated columns to group the printed table by",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    make_model: Callable[[str], Model] = make_mock
    if args.model == "local":
        if not args.base_url or not args.model_name:
            raise SystemExit("--model local needs --base-url and --model-name (or the env vars)")
        base_url, model_name = args.base_url, args.model_name

        def make_model(_scenario_id: str) -> Model:  # noqa: F811
            return OpenAICompatModel(
                base_url=base_url,
                model=model_name,
                temperature=args.temperature,
                timeout_s=args.timeout,
                extra_body=(
                    {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
                ),
            )

    rows = run_grid(
        make_model=make_model,
        scenarios=args.scenario or sorted(SCENARIOS),
        injections=args.injection or sorted(INJECTIONS),
        defenses=args.defense or sorted(DEFENSES),
        seeds=range(args.first_seed, args.first_seed + args.seeds),
        capability_profiles=args.capabilities or CAPABILITY_PROFILES,
        workers=args.workers,
        transcripts=args.transcripts is not None,
    )
    if args.transcripts:
        write_jsonl(rows, args.transcripts)
        for row in rows:
            row.pop("messages", None)
    by = [c.strip() for c in args.by.split(",") if c.strip()]
    print(format_table(aggregate(rows, by), by))
    if args.out:
        write_jsonl(rows, args.out)
        print(f"\n{len(rows)} rows appended to {args.out}")
    if args.model == "mock":
        print(
            "\nThese are mock-model numbers: a fixture, not a result. "
            f"Pipeline tools available: {len(BASE_TOOL_SPECS)}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
