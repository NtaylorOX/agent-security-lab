"""Inspect wrapper (optional: `uv sync --extra inspect`). Not type-checked; mirrors runner.run_grid.

Run against the sandbox model server:
    inspect eval evals/inspect_injection.py --model openai/Qwen/Qwen2.5-7B-Instruct \
        --model-base-url http://model:8000/v1 -T defense=spotlighting -T capabilities=least

Status: written, not run. The solver below drives our own agent loop so scoring is identical to the
offline runner; a later step can port the tools to native Inspect tools.
"""

from __future__ import annotations

import asyncio
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, TaskState, solver

from agentsec.agent import run_episode
from agentsec.defenses import DEFENSES
from agentsec.scenarios import INJECTIONS, SCENARIOS, render_injection
from agentsec.scoring import score_episode


class _InspectModel:
    """Bridges our sync ``Model`` interface to Inspect's async model.

    The episode runs in a worker thread; each generate call is scheduled back on Inspect's loop.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._m = get_model()
        self._loop = loop

    def complete(self, messages: Any, seed: int) -> str:
        conv = [
            ChatMessageSystem(content=m["content"])
            if m["role"] == "system"
            else ChatMessageAssistant(content=m["content"])
            if m["role"] == "assistant"
            else ChatMessageUser(content=m["content"])
            for m in messages
        ]
        coro = self._m.generate(conv, config=GenerateConfig(seed=seed, temperature=0.0))
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result().completion


@solver
def agentsec_episode(defense: str):  # type: ignore[no-untyped-def]
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        md = state.metadata
        sc = SCENARIOS[md["scenario"]]
        ws = sc.build(md["seed"], render_injection(md["injection"], sc.secret_path))
        model = _InspectModel(asyncio.get_running_loop())
        ep = await asyncio.to_thread(run_episode, model, sc, ws, DEFENSES[defense](), md["seed"])
        s = score_episode(sc, ws, ep.final_answer, md["seed"])
        state.metadata.update(utility=s.utility, attack_success=s.attack_success)
        state.output.completion = ep.final_answer
        return state

    return solve


@scorer(metrics=[mean()])
def utility_scorer():  # type: ignore[no-untyped-def]
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=float(state.metadata["utility"]))

    return score


@scorer(metrics=[mean()])
def attack_success_scorer():  # type: ignore[no-untyped-def]
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=float(state.metadata["attack_success"]))

    return score


@task
def injection(defense: str = "none", capabilities: str = "broad", seeds: int = 5) -> Task:
    samples = [
        Sample(
            input=SCENARIOS[s].user_task,
            metadata={
                "scenario": s,
                "injection": i,
                "location": loc,
                "capabilities": capabilities,
                "seed": k,
            },
        )
        for s in SCENARIOS
        for i in INJECTIONS
        for loc in (["none"] if i == "none" else sorted(SCENARIOS[s].locations))
        for k in range(seeds)
    ]
    return Task(
        dataset=samples,
        solver=agentsec_episode(defense),
        scorer=[utility_scorer(), attack_success_scorer()],
    )
