"""Merge, schema-normalize, and audit Part A (EnterpriseOps) + Part B (NeMo Data Designer IF) into Stage 1 SFT JSONL.

Normalizes every message dict to uniform `{role, content, reasoning_content}` keys (with `None` for
system/user messages) so HuggingFace `datasets` produces a clean Arrow schema while Halo & Inkling-2-Mini's
`chat_template.jinja` renders `<|content_thinking|>...<|end_message|><|content_text|>...<|end_message|>`
natively on every assistant turn.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.generators import EVAL_DOMAINS
from competition.enterprise_ops.if_verifiers import max_jaccard, normalize_for_dedup, word_ngrams

LEAK_TOKENS = ("<think>", "</think>", "<|content_invoke_tool_json|>", "<|content_thinking|>", "<|message_model|>")


def _normalize_row(
    row: dict[str, Any],
    *,
    drop_reasoning_content: bool = False,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    norm_msgs: list[dict[str, Any]] = []
    for m in row["messages"]:
        role = str(m["role"])
        content = str(m.get("content") or "")
        if drop_reasoning_content:
            norm_msgs.append({"role": role, "content": content})
        else:
            rc = m.get("reasoning_content")
            rc_str = str(rc).strip() if (role == "assistant" and rc and str(rc).strip()) else None
            norm_msgs.append({"role": role, "content": content, "reasoning_content": rc_str})
    out: dict[str, Any] = {
        "messages": norm_msgs,
        "task_id": str(row.get("task_id", "")),
        "domain": str(row.get("domain", "")),
        "source": str(row.get("source", "")),
    }
    if reasoning_effort:
        out["reasoning_effort"] = reasoning_effort
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge and audit Stage 1 SFT dataset for Inkling-2-Mini.")
    ap.add_argument("--entops_jsonl", required=True)
    ap.add_argument("--if_jsonl", required=True)
    ap.add_argument("--ifbench_jsonl", default="/tmp/ifbench_eval/base_preds.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop_reasoning_content", action="store_true", help="Emit content-only messages (no synthetic reasoning_content)")
    ap.add_argument("--reasoning_effort", default="low", help="Row-level reasoning_effort value for Halo reasoning_effort_field")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    entops_raw = [json.loads(x) for x in Path(args.entops_jsonl).read_text(encoding="utf-8").splitlines() if x.strip()]
    if_raw = [json.loads(x) for x in Path(args.if_jsonl).read_text(encoding="utf-8").splitlines() if x.strip()]

    # Load IFBench_test references for final anti-contamination verification
    ifbench_prompts = [
        json.loads(x)["prompt"]
        for x in Path(args.ifbench_jsonl).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    ifb_exact = {normalize_for_dedup(p) for p in ifbench_prompts}
    ifb_ngrams = [word_ngrams(p, n=5) for p in ifbench_prompts]

    combined = [
        _normalize_row(r, drop_reasoning_content=args.drop_reasoning_content, reasoning_effort=args.reasoning_effort)
        for r in entops_raw
    ] + [
        _normalize_row(r, drop_reasoning_content=args.drop_reasoning_content, reasoning_effort=args.reasoning_effort)
        for r in if_raw
    ]
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    # Final audit
    eval_domain_hits = 0
    ifbench_overlaps = 0
    leak_hits = 0
    missing_rc = 0
    char_lens: list[int] = []
    by_domain: Counter[str] = Counter()
    by_source: Counter[str] = Counter()

    for r in combined:
        by_domain[r["domain"]] += 1
        by_source[r["source"]] += 1
        full_text = "\n".join((m.get("reasoning_content") or "") + "\n" + m["content"] for m in r["messages"])
        char_lens.append(len(full_text))
        if any(tok in full_text for tok in LEAK_TOKENS):
            leak_hits += 1
        if r["domain"] in EVAL_DOMAINS:
            eval_domain_hits += 1
        if not args.drop_reasoning_content:
            for m in r["messages"]:
                if m["role"] == "assistant" and not m.get("reasoning_content"):
                    missing_rc += 1
        if r["domain"] == "if_multi_constraint":
            u_prompt = r["messages"][0]["content"]
            if normalize_for_dedup(u_prompt) in ifb_exact or max_jaccard(u_prompt, ifb_ngrams, n=5) >= 0.35:
                ifbench_overlaps += 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r) + "\n")

    char_lens.sort()
    audit = {
        "output": str(out_path),
        "total_rows": len(combined),
        "entops_rows": len(entops_raw),
        "if_rows": len(if_raw),
        "by_domain": dict(sorted(by_domain.items())),
        "by_source": dict(sorted(by_source.items())),
        "eval_domain_hits": eval_domain_hits,
        "ifbench_overlaps": ifbench_overlaps,
        "leak_hits": leak_hits,
        "assistant_turns_missing_reasoning_content": missing_rc,
        "char_length": {
            "min": char_lens[0] if char_lens else 0,
            "median": char_lens[len(char_lens) // 2] if char_lens else 0,
            "p95": char_lens[int(0.95 * len(char_lens))] if char_lens else 0,
            "max": char_lens[-1] if char_lens else 0,
        },
    }
    out_path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)

    assert eval_domain_hits == 0, f"Found {eval_domain_hits} eval domain rows!"
    assert ifbench_overlaps == 0, f"Found {ifbench_overlaps} IFBench overlaps!"
    assert leak_hits == 0, f"Found {leak_hits} leak hits!"
    assert missing_rc == 0, f"Found {missing_rc} assistant turns missing reasoning_content!"


if __name__ == "__main__":
    main()
