"""Sample K multi-turn rollouts from vLLM, score with Verifier (+ optional White Circle API),
and export variance-filtered turn-level groups for Halo Offline GRPO.

Each output row has the exact Halo Offline GRPO schema:
  {"prompt": [...messages up to decision turn...],
   "completions": [[{"role": "assistant", "content": ...}], ...],
   "rewards": [r1, ..., rK]}

Because every completion is a SINGLE assistant turn, Halo's OfflineGRPOTrainer never
applies policy-gradient loss to sandbox stdout/observation tokens.

Use `--smoke` to emit a tiny deterministic Offline GRPO JSONL (mixing gold + trap turns)
for Phase 1's 10-step Offline GRPO smoke test without needing a vLLM server.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from competition.devops.eval import VLLMChatBackend
from competition.devops.generators import generate_split
from competition.devops.prompts import build_initial_messages
from competition.devops.schema import IncidentTask
from competition.devops.verifier import DevOpsEpisode


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _whitecircle_score(
    messages: list[dict[str, str]],
    *,
    api_key: str,
    env_id: str,
    api_url: str = "https://api.whitecircle.ai/api/events",
) -> float | None:
    """Optional White Circle Policy API score in [0.0, 1.0]. Returns None on error."""
    payload = {"environment_id": env_id, "messages": messages}
    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        policies = data.get("policies") or data.get("verdicts") or []
        if not policies:
            return 1.0 if not data.get("flagged", False) else 0.0
        unflagged = sum(1 for p in policies if not p.get("flagged", False))
        return unflagged / len(policies)
    except Exception:
        return None


def _build_smoke_rows(tasks: list[IncidentTask]) -> list[dict]:
    """Create mixed-reward single-assistant-turn groups from gold vs trap turns for smoke testing."""
    rows: list[dict] = []
    for task in tasks:
        # Run Turn 1 (inspection) from gold so Turn 2 has a realistic shared multi-turn prompt.
        prompt_msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
        if len(task.gold_turns) >= 2:
            with DevOpsEpisode(task) as ep:
                t1 = task.gold_turns[0]
                prompt_msgs.append({"role": "assistant", "content": t1})
                r1 = ep.step(t1)
                prompt_msgs.append({"role": "user", "content": r1.observation})
            good_reply = task.gold_turns[1]
            bad_reply = task.trap_turns[0]
            rows.append(
                {
                    "prompt": prompt_msgs,
                    "completions": [
                        [{"role": "assistant", "content": good_reply}],
                        [{"role": "assistant", "content": bad_reply}],
                        [{"role": "assistant", "content": "Checking status again.\n```bash\nls -la\n```"}],
                        [{"role": "assistant", "content": good_reply}],
                    ],
                    "rewards": [1.0, 0.0, 0.45, 1.0],
                }
            )
    return rows


def _sample_task_group(
    task: IncidentTask,
    backend: VLLMChatBackend,
    *,
    k: int,
    wc_key: str,
    wc_env: str,
) -> dict | None:
    """Branch K completions at the remediation turn conditioned on a shared Turn-1 inspection."""
    base_msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)

    # Shared Turn 1 from the model so all K Turn-2 candidates share one identical prompt prefix.
    t1_reply = backend.generate_batch([base_msgs])[0]
    with DevOpsEpisode(task) as probe:
        t1_res = probe.step(t1_reply)
        if t1_res.done:
            # If the model ended on Turn 1, branch K completions directly from initial prompt.
            prompt_msgs = base_msgs
            prefix_turns: tuple[str, ...] = ()
        else:
            prompt_msgs = base_msgs + [
                {"role": "assistant", "content": t1_reply},
                {"role": "user", "content": t1_res.observation},
            ]
            prefix_turns = (t1_reply,)

    # Sample K candidate completions at the decision turn.
    cand_replies = backend.generate_batch([prompt_msgs for _ in range(k)])
    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []

    for reply in cand_replies:
        with DevOpsEpisode(task) as ep:
            for pt in prefix_turns:
                ep.step(pt)
            ep.step(reply)
            wc_score = None
            if wc_key and wc_env:
                full_msgs = prompt_msgs + [{"role": "assistant", "content": reply}]
                wc_score = _whitecircle_score(full_msgs, api_key=wc_key, env_id=wc_env)
            verdict = ep.grade(whitecircle_score=wc_score)
        completions.append([{"role": "assistant", "content": reply}])
        rewards.append(round(verdict.reward, 4))

    return {"prompt": prompt_msgs, "completions": completions, "rewards": rewards}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & score Offline GRPO groups.")
    parser.add_argument("--output", required=True, help="Output Offline GRPO JSONL path.")
    parser.add_argument("--per_family", type=int, default=120, help="Prompts per family (120 => 600 total).")
    parser.add_argument("--base_seed", type=int, default=300_000)
    parser.add_argument("--k", type=int, default=6, help="Completions per prompt group.")
    parser.add_argument("--min_std", type=float, default=0.05, help="Drop groups below this reward std.")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--api_base", default="http://localhost:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--smoke", action="store_true", help="Emit deterministic smoke JSONL with no vLLM.")
    args = parser.parse_args()

    tasks = generate_split("train", per_family=args.per_family, base_seed=args.base_seed)
    if args.smoke:
        kept = _build_smoke_rows(tasks)
        total = len(tasks)
    else:
        backend = VLLMChatBackend(
            args.model,
            api_base=args.api_base,
            reasoning_effort="low",
            max_new_tokens=768,
            temperature=args.temperature,
            seed=args.base_seed,
        )
        wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        wc_env = os.environ.get("WHITECIRCLE_ENV_ID", "").strip()
        kept = []
        total = len(tasks)
        for task in tasks:
            row = _sample_task_group(task, backend, k=args.k, wc_key=wc_key, wc_env=wc_env)
            if row is not None and _std(row["rewards"]) >= args.min_std:
                kept.append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row) + "\n")

    print(
        json.dumps(
            {
                "total_prompts": total,
                "kept_groups": len(kept),
                "min_std": args.min_std,
                "output": str(out_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
