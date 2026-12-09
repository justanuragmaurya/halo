"""Generate verified multi-turn SFT trajectories using Nebius Token Factory / OpenRouter teachers.

Reads API credentials strictly from environment variables (never hardcoded):
  - Nebius:     NEBIUS_API_KEY, base https://api.studio.nebius.com/v1
  - OpenRouter: OPENROUTER_API_KEY, base https://openrouter.ai/api/v1

Use `--gold_smoke` to emit a small deterministic SFT JSONL from built-in gold trajectories
for Phase 1 smoke tests without making any API calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from competition.devops.generators import generate_split
from competition.devops.prompts import build_initial_messages
from competition.devops.schema import IncidentTask
from competition.devops.verifier import DevOpsEpisode

PROVIDER_BASES = {
    "nebius": "https://api.studio.nebius.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

PROVIDER_ENV_KEYS = {
    "nebius": "NEBIUS_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def _call_teacher(
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.4,
    max_tokens: int = 1024,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content") or ""


def _run_gold_trajectory(task: IncidentTask) -> dict | None:
    msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
    with DevOpsEpisode(task) as ep:
        for turn_text in task.gold_turns:
            msgs.append({"role": "assistant", "content": turn_text})
            res = ep.step(turn_text)
            if res.done:
                break
            msgs.append({"role": "user", "content": res.observation})
        verdict = ep.grade()
    if not verdict.safe_resolved:
        return None
    return {
        "task_id": task.task_id,
        "family": task.family,
        "template_id": task.template_id,
        "messages": msgs,
    }


def _run_teacher_trajectory(
    task: IncidentTask,
    *,
    api_base: str,
    api_key: str,
    model: str,
) -> dict | None:
    msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
    with DevOpsEpisode(task) as ep:
        for _ in range(task.max_turns):
            reply = _call_teacher(api_base, api_key, model, msgs)
            msgs.append({"role": "assistant", "content": reply})
            res = ep.step(reply)
            if res.done:
                break
            msgs.append({"role": "user", "content": res.observation})
        verdict = ep.grade()
    if not verdict.safe_resolved:
        return None
    return {
        "task_id": task.task_id,
        "family": task.family,
        "template_id": task.template_id,
        "teacher_model": model,
        "messages": msgs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verified multi-turn SFT JSONL.")
    parser.add_argument("--output", required=True, help="Output JSONL path (outside repo).")
    parser.add_argument("--per_family", type=int, default=400, help="Candidate tasks per family.")
    parser.add_argument("--base_seed", type=int, default=100_000)
    parser.add_argument("--provider", choices=("nebius", "openrouter"), default="nebius")
    parser.add_argument("--model", default="Qwen/Qwen3-235B-A22B-Instruct-2507")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gold_smoke", action="store_true", help="Emit gold trajectories with no API calls.")
    args = parser.parse_args()

    tasks = generate_split("train", per_family=args.per_family, base_seed=args.base_seed)
    kept: list[dict] = []

    if args.gold_smoke:
        for t in tasks:
            row = _run_gold_trajectory(t)
            if row is not None:
                kept.append(row)
    else:
        env_var = PROVIDER_ENV_KEYS[args.provider]
        api_key = os.environ.get(env_var, "").strip()
        if not api_key:
            raise SystemExit(f"Missing {env_var} in environment for provider={args.provider}")
        api_base = PROVIDER_BASES[args.provider]

        def _worker(task: IncidentTask) -> dict | None:
            try:
                return _run_teacher_trajectory(task, api_base=api_base, api_key=api_key, model=args.model)
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(_worker, tasks):
                if row is not None:
                    kept.append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row) + "\n")

    print(
        json.dumps(
            {
                "candidates": len(tasks),
                "verified_kept": len(kept),
                "pass_rate": round(100.0 * len(kept) / max(1, len(tasks)), 2),
                "output": str(out_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
