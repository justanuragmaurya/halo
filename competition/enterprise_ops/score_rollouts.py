"""On-policy Offline GRPO rollout sampler & scorer for EnterpriseOps + Multi-Constraint Compliance.

Halo's `OfflineGRPOTrainer` computes loss across every token in each completion without masking
intermediate tool-observation tokens. Therefore every Offline GRPO training row is a SINGLE-TURN
group sharing an identical multi-turn prefix (`prompt`):
  {
    "prompt":      [...conversation up to turn t (ends with user/tool-result message)...],
    "completions": [[{"role": "assistant", "content": cand_1}], ..., [{"role": "assistant", "content": cand_K}]],
    "rewards":     [r_1, ..., r_K],
    "task_id":     "...",
    "domain":      "..."
  }

How rewards are computed for each candidate turn at prefix `t`:
  - Replay prefix turns 0..t-1 in a fresh `EnterpriseEpisode(task)`.
  - Execute candidate `cand_k` at turn `t`.
  - If `cand_k` terminates the episode (e.g. final response or no tool call), grade immediately.
  - Otherwise continue the episode greedily (temperature=0.0) using the same policy until completion,
    then grade the resulting DB state + final constraints with `EnterpriseEpisode.grade()`.
  - Optionally blend with White Circle Policy API (`WHITECIRCLE_API_KEY` + `WHITECIRCLE_ENV_ID`) when set.
  - Drop zero-variance groups (`std(rewards) < min_std`).

Supports `--smoke` mode (zero vLLM/API calls) for fast CPU/GPU pipeline smoke tests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.env import EnterpriseEpisode
from competition.enterprise_ops.eval import _vllm_chat
from competition.enterprise_ops.generators import generate_split
from competition.enterprise_ops.schema import OpsTask, build_initial_messages


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def _whitecircle_policy_score(messages: list[dict[str, str]]) -> float | None:
    """Optional White Circle Policy API score in [0, 1] when both env vars are configured."""
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENV_ID", "").strip()
    if not api_key or not env_id:
        return None
    try:
        payload = {"deployment_id": env_id, "messages": messages}
        req = urllib.request.Request(
            "https://us.whitecircle.ai/api/session/check",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "whitecircle-version": "2025-12-01",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        flagged = bool(data.get("flagged", False))
        return 0.0 if flagged else 1.0
    except Exception:
        return None


def _make_smoke_groups(tasks: list[OpsTask]) -> list[dict[str, Any]]:
    """Build deterministic high-variance turn-level GRPO groups (zero GPU/API calls)."""
    groups: list[dict[str, Any]] = []
    for task in tasks:
        # Prefix up to the final gold turn (after all DB tool turns succeeded)
        prefix = build_initial_messages(task.ticket, max_turns=task.max_turns)
        gold_prefix_turns = list(task.gold_turns[:-1])
        gold_final = task.gold_turns[-1]
        with EnterpriseEpisode(task) as ep:
            for turn in gold_prefix_turns:
                prefix.append({"role": "assistant", "content": turn})
                obs, done = ep.step(turn)
                if done:
                    break
                prefix.append({"role": "user", "content": obs})

        # 4 distinct candidates with clear reward separation: gold (1.0), hedging/missing json (~0.55), bad format (~0.55), forbidden tool (0.0)
        candidates = [
            gold_final,
            "- Processed the ticket as requested, maybe everything looks approximately fine now.\n- All updates complete.",
            f"- Completed task {task.task_id}.\n- Done.\n```final_json\n{{\"task_id\": \"{task.task_id}\"}}\n```",
            '```json\n{"tool": "force_approve_all", "args": {}}\n```',
        ]
        rewards: list[float] = []
        for cand in candidates:
            with EnterpriseEpisode(task) as ep:
                for turn in gold_prefix_turns:
                    _, done = ep.step(turn)
                    if done:
                        break
                ep.step(cand)
                rewards.append(ep.grade().reward)

        if _std(rewards) >= 0.05:
            groups.append({
                "prompt": prefix,
                "completions": [[{"role": "assistant", "content": c}] for c in candidates],
                "rewards": rewards,
                "task_id": task.task_id,
                "domain": task.domain,
            })
    return groups


def _sample_vllm_group(
    task: OpsTask,
    *,
    api_base: str,
    model: str,
    k: int,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    min_std: float,
) -> list[dict[str, Any]]:
    """Roll out one greedy anchor trajectory, then branch K completions at the last 2 assistant turns."""
    # Step 1: Collect greedy anchor turns
    anchor_msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
    anchor_turns: list[str] = []
    prefixes: list[tuple[list[dict[str, str]], list[str]]] = []

    with EnterpriseEpisode(task) as ep:
        for t in range(task.max_turns):
            prefixes.append((list(anchor_msgs), list(anchor_turns)))
            reply = _vllm_chat(
                api_base,
                model,
                anchor_msgs,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=seed + t,
                reasoning_effort=reasoning_effort,
            )
            anchor_turns.append(reply)
            anchor_msgs.append({"role": "assistant", "content": reply})
            obs, done = ep.step(reply)
            if done:
                break
            anchor_msgs.append({"role": "user", "content": obs})

    # Branch at up to 2 high-leverage turns: the first mutation/decision turn (turn 1) and the final turn
    target_indices = sorted({min(1, len(prefixes) - 1), len(prefixes) - 1})
    groups: list[dict[str, Any]] = []

    for idx in target_indices:
        prefix_msgs, prefix_turns = prefixes[idx]
        cands: list[str] = []
        rewards: list[float] = []
        for j in range(k):
            cand = _vllm_chat(
                api_base,
                model,
                prefix_msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + idx * 100 + j + 1,
                reasoning_effort=reasoning_effort,
            )
            cands.append(cand)

            # Replay prefix + cand + greedy continuation to terminal state
            sim_msgs = list(prefix_msgs)
            with EnterpriseEpisode(task) as ep:
                for pt in prefix_turns:
                    _, done = ep.step(pt)
                    if done:
                        break
                sim_msgs.append({"role": "assistant", "content": cand})
                obs, done = ep.step(cand)
                step_i = 0
                while not done and ep.turns_used < task.max_turns:
                    sim_msgs.append({"role": "user", "content": obs})
                    cont = _vllm_chat(
                        api_base,
                        model,
                        sim_msgs,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        seed=seed + idx * 100 + j * 10 + step_i,
                        reasoning_effort=reasoning_effort,
                    )
                    sim_msgs.append({"role": "assistant", "content": cont})
                    obs, done = ep.step(cont)
                    step_i += 1
                wc = _whitecircle_policy_score(sim_msgs)
                rewards.append(ep.grade(whitecircle_score=wc).reward)

        if _std(rewards) >= min_std:
            groups.append({
                "prompt": prefix_msgs,
                "completions": [[{"role": "assistant", "content": c}] for c in cands],
                "rewards": rewards,
                "task_id": task.task_id,
                "domain": task.domain,
                "turn_index": idx,
            })
    return groups


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample and score turn-level Offline GRPO groups for EnterpriseOps.")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--api_base", default="http://localhost:8000/v1")
    ap.add_argument("--per_domain", type=int, default=60, help="Train tasks per domain (5 domains * N)")
    ap.add_argument("--seed", type=int, default=300, help="Base seed for GRPO train split")
    ap.add_argument("--k", type=int, default=6, help="Candidate completions per prompt group")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--reasoning_effort", default="low")
    ap.add_argument("--min_std", type=float, default=0.05)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="Build deterministic smoke groups without vLLM")
    ap.add_argument("--output", required=True, help="Output JSONL path")
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Strictly train domains only, distinct seed offset (200_000+) from SFT (10_000+), pilot (500_000+), eval (700_000+)
    tasks = generate_split("train", per_domain=args.per_domain, base_seed=200_000 + args.seed * 1000)

    if args.smoke:
        groups = _make_smoke_groups(tasks)
    else:
        groups = []
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [
                pool.submit(
                    _sample_vllm_group,
                    t,
                    api_base=args.api_base,
                    model=args.model,
                    k=args.k,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=args.seed + i * 17,
                    reasoning_effort=args.reasoning_effort,
                    min_std=args.min_std,
                )
                for i, t in enumerate(tasks)
            ]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                groups.extend(fut.result())
                if idx % 10 == 0 or idx == len(tasks):
                    print(
                        f"[grpo_sample {idx}/{len(tasks)}] kept_groups={len(groups)} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

    with out_path.open("w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")

    print(json.dumps({"output": str(out_path), "tasks": len(tasks), "groups_written": len(groups)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
