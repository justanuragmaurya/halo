"""Rejection-sampled SFT dataset generator for EnterpriseOps + Multi-Constraint Compliance.

Generates verified multi-turn agent trajectories STRICTLY on the 5 train domains (10 templates):
  - `itsm`, `csm_calendar`, `hr_expense`, `order_refund`, `iam_governance`
  - NEVER touches the 5 structurally disjoint held-out eval domains.

Every teacher trajectory is executed live in `EnterpriseEpisode` and KEPT ONLY IF
`verdict.all_pass == True` (100% DB state exact + 100% final constraints exact + zero forbidden tools).

Providers supported (OpenAI-compatible chat completions):
  - `nebius`     (NEBIUS_API_KEY,     https://api.tokenfactory.nebius.com/v1)
  - `openrouter` (OPENROUTER_API_KEY, https://openrouter.ai/api/v1)
  - `vllm`       (local/Modal vLLM,   http://localhost:8000/v1)

Also supports `--gold_smoke` to emit deterministic gold trajectories with zero API calls (for smoke tests).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.env import EnterpriseEpisode
from competition.enterprise_ops.generators import generate_split
from competition.enterprise_ops.schema import OpsTask, build_initial_messages

PROVIDER_ENDPOINTS = {
    "nebius": ("NEBIUS_API_KEY", "https://api.tokenfactory.nebius.com/v1"),
    "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    "vllm": ("", "http://localhost:8000/v1"),
}


def _load_dotenv() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _call_chat(
    *,
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    extra_headers: dict[str, str] | None = None,
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    last_err: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(
            f"{api_base.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            if not content.strip() and msg.get("reasoning_content"):
                content = msg["reasoning_content"]
            return content.strip()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Chat completion failed after retries: {last_err}")


def _gold_trajectory_row(task: OpsTask) -> dict[str, Any]:
    msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
    with EnterpriseEpisode(task) as ep:
        for turn in task.gold_turns:
            msgs.append({"role": "assistant", "content": turn})
            obs, done = ep.step(turn)
            if done:
                break
            msgs.append({"role": "user", "content": obs})
        verdict = ep.grade()
    if not verdict.all_pass:
        raise RuntimeError(f"Gold trajectory failed for {task.task_id}: {verdict.failed_checks}")
    return {
        "messages": msgs,
        "task_id": task.task_id,
        "domain": task.domain,
        "template_id": task.template_id,
        "source": "gold_reference",
    }


def _generate_teacher_row(
    task: OpsTask,
    *,
    provider: str,
    api_base: str,
    api_key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    max_attempts: int,
) -> dict[str, Any] | None:
    extra_headers = {"HTTP-Referer": "https://whitecircle.com/halo", "X-Title": "halo-entops"} if provider == "openrouter" else None
    for attempt in range(max_attempts):
        temp = temperature if attempt == 0 else min(0.8, temperature + 0.15 * attempt)
        msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
        with EnterpriseEpisode(task) as ep:
            for _ in range(task.max_turns):
                try:
                    reply = _call_chat(
                        api_base=api_base,
                        api_key=api_key,
                        model=model,
                        messages=msgs,
                        max_tokens=max_tokens,
                        temperature=temp,
                        extra_headers=extra_headers,
                    )
                except Exception:
                    break
                msgs.append({"role": "assistant", "content": reply})
                obs, done = ep.step(reply)
                if done:
                    break
                msgs.append({"role": "user", "content": obs})
            verdict = ep.grade()
        if verdict.all_pass:
            return {
                "messages": msgs,
                "task_id": task.task_id,
                "domain": task.domain,
                "template_id": task.template_id,
                "source": f"{provider}:{model}",
                "turns_used": verdict.turns_used,
            }
    return None


def main() -> None:
    _load_dotenv()
    ap = argparse.ArgumentParser(description="Generate verified SFT trajectories for EnterpriseOps train domains.")
    ap.add_argument("--provider", choices=("nebius", "openrouter", "vllm"), default="nebius")
    ap.add_argument("--model", default="Qwen/Qwen3-235B-A22B-Instruct-2507")
    ap.add_argument("--api_base", default="", help="Optional override for OpenAI-compatible API base URL")
    ap.add_argument("--per_domain", type=int, default=200, help="Train tasks per domain (5 domains * N)")
    ap.add_argument("--seed", type=int, default=100, help="Base seed for train split (strictly disjoint from pilot/eval)")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max_attempts", type=int, default=2, help="Rejection-sampling retries per task")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--gold_smoke", action="store_true", help="Emit deterministic gold trajectories (zero API cost)")
    ap.add_argument("--mix_if_jsonl", default="", help="Optional verified constraint-following JSONL to mix into SFT")
    ap.add_argument("--mix_if_limit", type=int, default=0, help="Max rows to take from --mix_if_jsonl (0 = all)")
    ap.add_argument("--output", required=True, help="Output JSONL path (writes outside repo recommended)")
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Train split uses base_seed in [10_000 .. 499_999], disjoint from pilot (500_000+) and eval (700_000+)
    tasks = generate_split("train", per_domain=args.per_domain, base_seed=10_000 + args.seed * 1000)

    rows: list[dict[str, Any]] = []
    if args.gold_smoke:
        for t in tasks:
            rows.append(_gold_trajectory_row(t))
    else:
        env_var, default_base = PROVIDER_ENDPOINTS[args.provider]
        api_base = args.api_base or default_base
        api_key = os.environ.get(env_var, "") if env_var else ""
        if env_var and not api_key:
            raise SystemExit(f"Missing required environment variable {env_var} for provider={args.provider}")

        kept = 0
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [
                pool.submit(
                    _generate_teacher_row,
                    t,
                    provider=args.provider,
                    api_base=api_base,
                    api_key=api_key,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    max_attempts=args.max_attempts,
                )
                for t in tasks
            ]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                row = fut.result()
                if row is not None:
                    rows.append(row)
                    kept += 1
                if idx % 20 == 0 or idx == len(tasks):
                    print(
                        f"[{args.provider} {idx}/{len(tasks)}] kept={kept} ({100.0 * kept / idx:.1f}%) elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

    if args.mix_if_jsonl:
        if_path = Path(args.mix_if_jsonl)
        if_rows = [json.loads(line) for line in if_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng = random.Random(args.seed)
        rng.shuffle(if_rows)
        if args.mix_if_limit > 0:
            if_rows = if_rows[: args.mix_if_limit]
        for r in if_rows:
            if "messages" in r and isinstance(r["messages"], list):
                rows.append({"messages": r["messages"], "domain": "if_multi_constraint", "source": r.get("source", "if_mix")})

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    by_dom = Counter(r.get("domain", "unknown") for r in rows)
    summary = {
        "output": str(out_path),
        "total_rows": len(rows),
        "attempted_ops_tasks": len(tasks),
        "by_domain": dict(sorted(by_dom.items())),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
