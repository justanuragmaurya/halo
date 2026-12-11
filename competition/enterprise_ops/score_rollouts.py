"""On-policy Offline GRPO rollout sampler & scorer for EnterpriseOps + Multi-Constraint IF.

Halo's `OfflineGRPOTrainer` trains on every token of each completion in `completions` and supports
both `reasoning_effort_field` (`"low"` -> `Thinking effort level: 0.2`) and native Inkling-2-Mini
`reasoning_content` + `content` inside each completion turn.

Generates two high-signal group types strictly from TRAIN data (zero eval/IFBench overlap):
  1. Multi-Constraint IF groups (`--if_prompts_jsonl`, 400 hard train prompts, K=6 on-policy rollouts):
     - Truncated/empty final responses (thinking hit max_tokens=2048) -> reward = 0.0
     - Non-empty responses -> exact programmatic constraint fraction + all-pass bonus + mild conciseness shaping
     - Directly teaches Inkling-2-Mini to finish on-policy thinking concisely and nail exact constraints.
  2. EnterpriseOps turn-level groups (`per_domain` train tasks, `base_seed=50_000`, K=6 rollouts):
     - Anchors a greedy rollout, branches K=6 single-turn completions at the final turn (and mutation turn
       if anchor failed), replays to terminal state, and grades with `EnterpriseEpisode.grade()`.

Drops zero-variance groups (`std(rewards) < min_std`) and preserves uniform message schema
`{"role": ..., "content": ..., "reasoning_content": ...}` + `"reasoning_effort": "low"`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.env import EnterpriseEpisode
from competition.enterprise_ops.eval import _strip_reasoning_prefix
from competition.enterprise_ops.generators import generate_split
from competition.enterprise_ops.if_verifiers import deserialize_specs, extract_words, verify_response
from competition.enterprise_ops.schema import OpsTask, build_initial_messages


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def _vllm_chat_full(
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
) -> tuple[str | None, str]:
    """Return `(reasoning_content, content)` from OpenAI-compatible vLLM with Inkling reasoning parser."""
    clean_msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    payload: dict[str, Any] = {
        "model": model,
        "messages": clean_msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if reasoning_effort:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    rc_raw = msg.get("reasoning_content")
    rc = rc_raw.strip() if isinstance(rc_raw, str) and rc_raw.strip() else None
    content = _strip_reasoning_prefix(msg.get("content") or "")
    return rc, content


def _make_completion_msg(rc: str | None, content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content, "reasoning_content": rc}


def _norm_prompt(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"role": m["role"], "content": m["content"], "reasoning_content": None} for m in msgs]


def _whitecircle_policy_score(messages: list[dict[str, Any]]) -> float | None:
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENV_ID", "").strip()
    if not api_key or not env_id:
        return None
    try:
        clean = [{"role": m["role"], "content": m["content"]} for m in messages]
        payload = {"deployment_id": env_id, "messages": clean}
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
        return 0.0 if bool(data.get("flagged", False)) else 1.0
    except Exception:
        return None


def _score_if_rollout(rc: str | None, content: str, specs: list[Any]) -> float:
    """Reward in [0, 1]: 0.0 for empty/truncated thinking; up to 1.0 for 100% constraints + concise thinking."""
    if not content.strip():
        return 0.0
    all_ok, failed = verify_response(content, specs)
    total = max(1, len(specs))
    passed = total - len(failed)
    base = 0.80 * (passed / total) + (0.20 if all_ok else 0.0)
    # Gently prefer concise thinking (< 450 words) over rambling toward the 2048 cap
    r_words = len(extract_words(rc)) if rc else 0
    penalty = 0.15 * min(1.0, max(0, r_words - 450) / 600.0)
    return round(max(0.05, min(1.0, base - penalty)), 4)


def _sample_if_group(
    item: dict[str, Any],
    *,
    api_base: str,
    model: str,
    k: int,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    min_std: float,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    prompt_msgs = [{"role": "user", "content": item["full_prompt"]}]
    specs = deserialize_specs(item["constraint_specs_json"])
    completions: list[list[dict[str, Any]]] = []
    rewards: list[float] = []
    stats = {"empty": 0, "all_pass": 0, "total": 0}

    for j in range(k):
        try:
            rc, content = _vllm_chat_full(
                api_base,
                model,
                prompt_msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + j * 13 + 1,
                reasoning_effort=reasoning_effort,
            )
        except Exception:
            continue
        # Skip completely dead generations (both empty)
        if not content and not rc:
            continue
        rew = _score_if_rollout(rc, content, specs)
        stats["total"] += 1
        if not content:
            stats["empty"] += 1
        if rew >= 0.99:
            stats["all_pass"] += 1
        completions.append([_make_completion_msg(rc, content)])
        rewards.append(rew)

    if len(completions) < 2 or _std(rewards) < min_std:
        return None, stats

    return {
        "prompt": _norm_prompt(prompt_msgs),
        "completions": completions,
        "rewards": rewards,
        "reasoning_effort": reasoning_effort or "low",
        "task_id": str(item.get("task_id", "")),
        "domain": "if_multi_constraint",
    }, stats


def _sample_ops_groups(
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
    """Anchor one greedy trajectory, then branch K completions at high-leverage turn(s)."""
    anchor_msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
    anchor_turns: list[str] = []
    prefixes: list[tuple[list[dict[str, str]], list[str]]] = []

    with EnterpriseEpisode(task) as ep:
        for t in range(task.max_turns):
            prefixes.append((list(anchor_msgs), list(anchor_turns)))
            rc, reply = _vllm_chat_full(
                api_base,
                model,
                anchor_msgs,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=seed + t,
                reasoning_effort=reasoning_effort,
            )
            eff_reply = reply or (rc or "")
            anchor_turns.append(eff_reply)
            anchor_msgs.append({"role": "assistant", "content": eff_reply})
            obs, done = ep.step(eff_reply)
            if done:
                break
            anchor_msgs.append({"role": "user", "content": obs})
        anchor_verdict = ep.grade()

    # Branch at the final turn; if anchor failed, also branch at the first decision turn (turn 1)
    target_indices = [len(prefixes) - 1]
    if not anchor_verdict.all_pass and len(prefixes) >= 2:
        target_indices = sorted({1, len(prefixes) - 1})

    groups: list[dict[str, Any]] = []
    for idx in target_indices:
        prefix_msgs, prefix_turns = prefixes[idx]
        completions: list[list[dict[str, Any]]] = []
        rewards: list[float] = []
        for j in range(k):
            try:
                rc, cand = _vllm_chat_full(
                    api_base,
                    model,
                    prefix_msgs,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed + idx * 100 + j + 1,
                    reasoning_effort=reasoning_effort,
                )
            except Exception:
                continue
            if not cand and not rc:
                continue
            if not cand:
                completions.append([_make_completion_msg(rc, "")])
                rewards.append(0.0)
                continue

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
                    c_rc, cont = _vllm_chat_full(
                        api_base,
                        model,
                        sim_msgs,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        seed=seed + idx * 100 + j * 10 + step_i,
                        reasoning_effort=reasoning_effort,
                    )
                    eff_cont = cont or (c_rc or "")
                    sim_msgs.append({"role": "assistant", "content": eff_cont})
                    obs, done = ep.step(eff_cont)
                    step_i += 1
                wc = _whitecircle_policy_score(sim_msgs)
                rewards.append(ep.grade(whitecircle_score=wc).reward)
            completions.append([_make_completion_msg(rc, cand)])

        if len(completions) >= 2 and _std(rewards) >= min_std:
            groups.append({
                "prompt": _norm_prompt(prefix_msgs),
                "completions": completions,
                "rewards": rewards,
                "reasoning_effort": reasoning_effort or "low",
                "task_id": task.task_id,
                "domain": task.domain,
            })
    return groups


def _make_smoke_groups(tasks: list[OpsTask]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for task in tasks:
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
                "prompt": _norm_prompt(prefix),
                "completions": [[_make_completion_msg(None, c)] for c in candidates],
                "rewards": rewards,
                "reasoning_effort": "low",
                "task_id": task.task_id,
                "domain": task.domain,
            })
    return groups


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample and score on-policy Offline GRPO groups (IF + EnterpriseOps).")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--api_base", default="http://localhost:8000/v1")
    ap.add_argument("--if_prompts_jsonl", default="", help="Optional train-only IF prompts JSONL with constraint_specs_json")
    ap.add_argument("--per_domain", type=int, default=20, help="EnterpriseOps train tasks per domain (5 * N)")
    ap.add_argument("--base_seed", type=int, default=50_000, help="EnterpriseOps base_seed (keep <= 90_000 so max < 500_000)")
    ap.add_argument("--k", type=int, default=6, help="Candidate completions per prompt group")
    ap.add_argument("--if_max_tokens", type=int, default=2048)
    ap.add_argument("--ops_max_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--reasoning_effort", default="low")
    ap.add_argument("--min_std", type=float, default=0.05)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="Build deterministic smoke groups without vLLM")
    ap.add_argument("--output", required=True, help="Output JSONL path")
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = generate_split("train", per_domain=args.per_domain, base_seed=args.base_seed) if args.per_domain > 0 else []

    if args.smoke:
        groups = _make_smoke_groups(tasks)
        stats_summary: dict[str, Any] = {"smoke": True, "groups_written": len(groups)}
    else:
        groups: list[dict[str, Any]] = []
        if_groups_cnt = 0
        ops_groups_cnt = 0
        if_tot = {"empty": 0, "all_pass": 0, "total": 0}
        t0 = time.time()

        # 1. Multi-Constraint IF on-policy groups
        if args.if_prompts_jsonl and Path(args.if_prompts_jsonl).exists():
            if_items = [
                json.loads(line)
                for line in Path(args.if_prompts_jsonl).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = [
                    pool.submit(
                        _sample_if_group,
                        item,
                        api_base=args.api_base,
                        model=args.model,
                        k=args.k,
                        max_tokens=args.if_max_tokens,
                        temperature=args.temperature,
                        seed=args.base_seed + i * 31,
                        reasoning_effort=args.reasoning_effort,
                        min_std=args.min_std,
                    )
                    for i, item in enumerate(if_items)
                ]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    g, st = fut.result()
                    for k_st in if_tot:
                        if_tot[k_st] += st[k_st]
                    if g is not None:
                        groups.append(g)
                        if_groups_cnt += 1
                    if idx % 40 == 0 or idx == len(if_items):
                        print(
                            f"[grpo_if {idx}/{len(if_items)}] kept_groups={if_groups_cnt} "
                            f"rollout_empty={if_tot['empty']}/{if_tot['total']} "
                            f"rollout_pass={if_tot['all_pass']}/{if_tot['total']} elapsed={time.time() - t0:.1f}s",
                            flush=True,
                        )

        # 2. EnterpriseOps on-policy turn-level groups
        if tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, args.concurrency))) as pool:
                futs = [
                    pool.submit(
                        _sample_ops_groups,
                        t,
                        api_base=args.api_base,
                        model=args.model,
                        k=args.k,
                        max_tokens=args.ops_max_tokens,
                        temperature=args.temperature,
                        seed=args.base_seed + 1000 + i * 17,
                        reasoning_effort=args.reasoning_effort,
                        min_std=args.min_std,
                    )
                    for i, t in enumerate(tasks)
                ]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res_gs = fut.result()
                    groups.extend(res_gs)
                    ops_groups_cnt += len(res_gs)
                    if idx % 20 == 0 or idx == len(tasks):
                        print(
                            f"[grpo_ops {idx}/{len(tasks)}] kept_groups={ops_groups_cnt} elapsed={time.time() - t0:.1f}s",
                            flush=True,
                        )

        rng = random.Random(42)
        rng.shuffle(groups)
        stats_summary = {
            "output": str(out_path),
            "elapsed_s": round(time.time() - t0, 1),
            "groups_written": len(groups),
            "if_groups": if_groups_cnt,
            "ops_groups": ops_groups_cnt,
            "if_rollout_stats": if_tot,
        }

    with out_path.open("w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")

    out_path.with_suffix(".report.json").write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")
    print(json.dumps(stats_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
