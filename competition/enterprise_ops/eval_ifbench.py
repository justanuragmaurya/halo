"""Generate apples-to-apples predictions on public `allenai/IFBench_test` (300 prompts) via vLLM.

Uses the exact same inference settings as the base calibration run (`max_tokens=2048`,
`temperature=0.0`, `reasoning_effort="low"`, `concurrency=16`) and writes `{key, prompt, response}`
JSONL for official local scoring with `allenai/IFBench`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path
from typing import Any


def _vllm_chat_raw(
    api_base: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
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
    return (msg.get("content") or "").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate IFBench_test predictions via OpenAI-compatible vLLM.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api_base", default="http://localhost:8000/v1")
    ap.add_argument("--prompts_jsonl", default="/mnt/halo/evals/ifbench_base/preds.jsonl")
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning_effort", default="low")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    src = Path(args.prompts_jsonl)
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    def _run_one(row: dict[str, Any]) -> dict[str, Any]:
        resp = _vllm_chat_raw(
            args.api_base,
            args.model,
            row["prompt"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
        )
        return {"key": row["key"], "prompt": row["prompt"], "response": resp}

    results: list[dict[str, Any]] = []
    empty = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        for idx, res in enumerate(pool.map(_run_one, rows), 1):
            results.append(res)
            if not res["response"]:
                empty += 1
            if idx % 50 == 0 or idx == len(rows):
                print(
                    f"[ifbench {idx}/{len(rows)}] empty={empty} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(
        json.dumps(
            {
                "output": str(out_path),
                "n_prompts": len(results),
                "empty_responses": empty,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
