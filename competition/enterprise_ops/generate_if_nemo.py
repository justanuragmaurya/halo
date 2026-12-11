"""NVIDIA NeMo Data Designer (`data-designer`) pipeline for Part B Multi-Constraint IF SFT data.

Connects NeMo Data Designer to Nebius Token Factory (and/or OpenRouter) via OpenAI-compatible
`ModelProvider`, samples orthogonal diversity axes via `SamplerColumnConfig`, generates natural
multi-constraint prompts + compact Inkling-2-Mini `reasoning_content` + final `response`, and
applies a 4-gate quality waterfall:
  1. Hard deterministic Python constraint verification (`LocalCallableValidatorParams`)
  2. Strict zero-overlap dedup against `allenai/IFBench_test` (exact + 5-gram Jaccard < 0.35)
  3. Reasoning & format hygiene (compact 20-150 word reasoning, zero `<think>`/native-token leaks)
  4. Naturalness & helpfulness `LLMJudgeColumnConfig` (>= 4/5 on both rubrics)

Run offline (never inside Halo's rerun image):
  uv run --no-project --python 3.12 --with data-designer python \
    competition/enterprise_ops/generate_if_nemo.py \
    --mode preview --num_records 25 --output /tmp/nemo_if_preview/if_preview.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

import data_designer.config as dd
from data_designer.config.custom_column import custom_column_generator
from data_designer.interface import DataDesigner

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.if_verifiers import (
    deserialize_specs,
    extract_words,
    max_jaccard,
    normalize_for_dedup,
    sample_constraint_bundle,
    serialize_specs,
    verify_response,
    word_ngrams,
)

TOPIC_DOMAINS = [
    "distributed systems engineering",
    "personal finance and budgeting",
    "supply chain operations",
    "biotechnology and lab safety",
    "urban transit planning",
    "culinary arts and food science",
    "renewable energy grids",
    "cybersecurity incident response",
    "classroom teaching strategies",
    "wildlife conservation",
    "maritime logistics",
    "aerospace maintenance",
    "product roadmap strategy",
    "clinical trial coordination",
    "architecture and acoustics",
    "agricultural soil health",
    "open-source software governance",
    "sports physiology and recovery",
    "museum curation and archival work",
    "contract risk review",
    "podcasts and audio production",
    "small business inventory planning",
    "earthquake preparedness",
    "cloud cost optimization",
    "public library programming",
]

WRITING_FORMATS = [
    "concise memo",
    "practical how-to guide",
    "executive summary",
    "critical review",
    "onboarding note",
    "checklist briefing",
    "comparative analysis",
    "short explainer",
]

AUDIENCE_TONES = [
    "technical and direct",
    "executive and crisp",
    "friendly and practical",
    "analytical and structured",
    "clear and instructional",
]

REFUSAL_PATTERNS = (
    "i cannot fulfill",
    "i can't fulfill",
    "as an ai",
    "i am unable to",
    "sorry, i cannot",
)

LEAK_PATTERNS = (
    "<think>",
    "</think>",
    "<|content_invoke_tool_json|>",
    "<|content_thinking|>",
    "<|message_model|>",
    "<|end_message|>",
)


class IFResponseWithReasoning(BaseModel):
    reasoning_content: str = Field(
        description=(
            "Compact self-verification scratchpad (35-100 words, 2-4 short lines) explicitly "
            "checking each constraint (exact counts, letters, ratios, formatting) before finalizing."
        )
    )
    response: str = Field(
        description="The final answer satisfying EVERY constraint in the user prompt with natural, helpful prose."
    )


def _load_dotenv() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _load_ifbench_refs(ifbench_jsonl: Path | None) -> tuple[set[str], list[set[tuple[str, ...]]]]:
    prompts: list[str] = []
    if ifbench_jsonl and ifbench_jsonl.exists():
        for line in ifbench_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                prompts.append(json.loads(line)["prompt"])
    if not prompts:
        try:
            from datasets import load_dataset

            ds = load_dataset("allenai/IFBench_test", split="train")
            prompts = [row["prompt"] for row in ds]
        except Exception as exc:
            raise RuntimeError(
                f"Could not load allenai/IFBench_test for anti-contamination dedup (checked {ifbench_jsonl}): {exc}"
            ) from exc
    exact = {normalize_for_dedup(p) for p in prompts}
    ngrams = [word_ngrams(p, n=5) for p in prompts]
    return exact, ngrams


def _build_pipeline(
    *,
    provider_name: str,
    endpoint: str,
    api_key: str,
    teacher_model: str,
    judge_model: str,
    teacher_max_tokens: int,
    seed: int,
    max_parallel: int,
    ifbench_exact: set[str],
    ifbench_ngrams: list[set[tuple[str, ...]]],
    skip_judge: bool,
) -> tuple[DataDesigner, dd.DataDesignerConfigBuilder]:
    providers = [
        dd.ModelProvider(
            name=provider_name,
            endpoint=endpoint,
            provider_type="openai",
            api_key=api_key,
        )
    ]
    model_configs = [
        dd.ModelConfig(
            alias="prompt_writer",
            model=judge_model,
            provider=provider_name,
            inference_parameters=dd.ChatCompletionInferenceParams(
                temperature=0.85,
                max_tokens=220,
                max_parallel_requests=max_parallel,
            ),
        ),
        dd.ModelConfig(
            alias="teacher",
            model=teacher_model,
            provider=provider_name,
            inference_parameters=dd.ChatCompletionInferenceParams(
                temperature=0.35,
                max_tokens=teacher_max_tokens,
                max_parallel_requests=max_parallel,
            ),
        ),
        dd.ModelConfig(
            alias="judge",
            model=judge_model,
            provider=provider_name,
            inference_parameters=dd.ChatCompletionInferenceParams(
                temperature=0.0,
                max_tokens=384,
                max_parallel_requests=max_parallel,
            ),
        ),
    ]

    cfg = dd.DataDesignerConfigBuilder(model_configs=model_configs)

    # 1. Orthogonal samplers for diversity
    cfg.add_column(
        dd.SamplerColumnConfig(
            name="row_uid",
            sampler_type=dd.SamplerType.UUID,
            params=dd.UUIDSamplerParams(prefix="if_", short_form=True, uppercase=False),
        )
    )
    cfg.add_column(
        dd.SamplerColumnConfig(
            name="topic_domain",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=TOPIC_DOMAINS),
        )
    )
    cfg.add_column(
        dd.SamplerColumnConfig(
            name="writing_format",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=WRITING_FORMATS),
        )
    )
    cfg.add_column(
        dd.SamplerColumnConfig(
            name="audience_tone",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=AUDIENCE_TONES),
        )
    )
    cfg.add_column(
        dd.SamplerColumnConfig(
            name="num_constraints",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=[2, 3, 4], weights=[0.20, 0.50, 0.30]),
        )
    )

    # 2. Custom column generating deterministic non-contradictory constraint bundles
    @custom_column_generator(
        required_columns=["row_uid", "num_constraints"],
        side_effect_columns=["constraint_instructions", "if_families_json"],
    )
    def build_constraint_bundle(row: dict[str, Any]) -> dict[str, Any]:
        h = int(hashlib.sha256(f"{seed}:{row['row_uid']}".encode()).hexdigest()[:12], 16)
        rng = random.Random(h)
        specs = sample_constraint_bundle(rng, int(row["num_constraints"]))
        row["constraint_specs_json"] = serialize_specs(specs)
        row["constraint_instructions"] = "\n".join(f"- {s.instruction}" for s in specs)
        row["if_families_json"] = json.dumps(sorted({s.if_family for s in specs}))
        return row

    cfg.add_column(
        dd.CustomColumnConfig(
            name="constraint_specs_json",
            generator_function=build_constraint_bundle,
        )
    )

    # 3. Natural base task writer (avoids repetitive boilerplate prompts)
    cfg.add_column(
        dd.LLMTextColumnConfig(
            name="base_task",
            model_alias="prompt_writer",
            system_prompt=(
                "Write ONE specific, realistic user request (1-2 sentences, 12-30 words) on the given topic, "
                "format, and tone. Do NOT add formatting/length/word constraints (those are added separately). "
                "Output ONLY the user request text with no preamble or quotes."
            ),
            prompt=(
                "Topic domain: {{ topic_domain }}\n"
                "Format: {{ writing_format }}\n"
                "Tone: {{ audience_tone }}\n"
                "Write one fresh, concrete request:"
            ),
        )
    )

    # 4. Assemble complete user prompt = base_task + exact constraints
    cfg.add_column(
        dd.ExpressionColumnConfig(
            name="full_prompt",
            expr="{{ base_task.strip() }}\n\nFollow ALL of these requirements strictly:\n{{ constraint_instructions }}",
            dtype="str",
        )
    )

    # 5. Structured teacher generation: compact reasoning_content + exact response
    cfg.add_column(
        dd.LLMStructuredColumnConfig(
            name="teacher_output",
            model_alias="teacher",
            output_format=IFResponseWithReasoning,
            system_prompt=(
                "You are an expert writer who satisfies EVERY formatting, lexical, ratio, and count constraint "
                "with 100% precision.\n"
                "Return JSON with exactly two fields:\n"
                "1. `reasoning_content`: 2-4 crisp self-verification lines (35-100 words total) listing each "
                "constraint and explicitly verifying your draft's exact word count, sentence count, letter/word "
                "counts, ratios, and punctuation before finalizing. Write it as natural internal thinking about "
                "the user's task — NEVER mention JSON wrappers, schemas, or output fields.\n"
                "2. `response`: the clean final answer obeying EVERY constraint while reading naturally."
            ),
            prompt="{{ full_prompt }}",
        )
    )

    # 6. Hard deterministic 3-part validator inside NeMo Data Designer
    def validate_if_rows(df: pd.DataFrame) -> pd.DataFrame:
        flags: list[bool] = []
        for _, row in df.iterrows():
            specs = deserialize_specs(row["constraint_specs_json"])
            full_prompt = str(row.get("full_prompt") or "")
            out = row.get("teacher_output")
            if isinstance(out, str):
                try:
                    out = json.loads(out)
                except Exception:
                    out = None
            if not isinstance(out, dict):
                flags.append(False)
                continue
            reasoning = str(out.get("reasoning_content") or "").strip()
            response = str(out.get("response") or "").strip()

            # Gate A: 100% hard constraint verification
            ok_constraints, _ = verify_response(response, specs)

            # Gate B: Reasoning & format hygiene (compact thinking, zero leaks/refusals)
            r_words = len(extract_words(reasoning))
            low_resp = response.lower()
            low_both = (reasoning + "\n" + response).lower()
            ok_hygiene = (
                20 <= r_words <= 150
                and not any(p in low_resp for p in REFUSAL_PATTERNS)
                and not any(tok in low_both for tok in LEAK_PATTERNS)
                and len(full_prompt) + len(reasoning) + len(response) < 20_000
            )

            # Gate C: Strict zero-overlap with allenai/IFBench_test
            norm_p = normalize_for_dedup(full_prompt)
            ok_dedup = (norm_p not in ifbench_exact) and (max_jaccard(full_prompt, ifbench_ngrams, n=5) < 0.35)

            flags.append(bool(ok_constraints and ok_hygiene and ok_dedup))
        return pd.DataFrame({"is_valid": flags})

    cfg.add_column(
        dd.ValidationColumnConfig(
            name="programmatic_check",
            target_columns=["constraint_specs_json", "full_prompt", "teacher_output"],
            validator_type=dd.ValidatorType.LOCAL_CALLABLE,
            validator_params=dd.LocalCallableValidatorParams(validation_function=validate_if_rows),
            batch_size=50,
        )
    )

    # 7. Anti-gibberish LLM judge (naturalness + helpfulness)
    if not skip_judge:
        cfg.add_column(
            dd.LLMJudgeColumnConfig(
                name="quality_judge",
                model_alias="judge",
                prompt=(
                    "Evaluate the assistant's final response to the user's request.\n\n"
                    "User Request:\n{{ full_prompt }}\n\n"
                    "Assistant Response:\n{{ teacher_output.response }}"
                ),
                scores=[
                    dd.Score(
                        name="naturalness",
                        description="Reads like coherent, natural writing rather than awkward gibberish or keyword-stuffing.",
                        options={
                            1: "Unreadable gibberish or broken grammar.",
                            2: "Very awkward or heavily stuffed.",
                            3: "Passable but noticeably stilted.",
                            4: "Natural, coherent prose with minor stiffness from constraints.",
                            5: "Completely natural, fluent, publication-grade writing.",
                        },
                    ),
                    dd.Score(
                        name="helpfulness",
                        description="Genuinely addresses the user's underlying topic and format request.",
                        options={
                            1: "Off-topic or empty.",
                            2: "Superficial filler that ignores the topic.",
                            3: "Partially addresses the topic.",
                            4: "Solid, relevant content addressing the request.",
                            5: "Insightful, concrete, directly useful response.",
                        },
                    ),
                ],
            )
        )

    designer = DataDesigner(model_providers=providers)
    return designer, cfg


def _extract_judge_score(val: Any, key: str) -> int:
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except Exception:
            return 0
    if isinstance(val, dict):
        sub = val.get(key)
        if isinstance(sub, dict):
            try:
                return int(sub.get("score", 0))
            except Exception:
                return 0
    return 0


def _export_and_audit(
    df: pd.DataFrame,
    *,
    output_jsonl: Path,
    report_json: Path,
    source_tag: str,
    min_judge_score: int,
    skip_judge: bool,
    ifbench_exact: set[str],
    ifbench_ngrams: list[set[tuple[str, ...]]],
    elapsed_s: float,
) -> dict[str, Any]:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    kept_rows: list[dict[str, Any]] = []
    seen_ngrams: list[set[tuple[str, ...]]] = []
    fail_reasons: Counter[str] = Counter()
    fam_attempt: Counter[str] = Counter()
    fam_kept: Counter[str] = Counter()
    cid_fail: Counter[str] = Counter()
    judge_nat_scores: list[int] = []
    judge_help_scores: list[int] = []
    reasoning_word_lens: list[int] = []
    max_ifbench_j = 0.0

    for _, row in df.iterrows():
        specs = deserialize_specs(row["constraint_specs_json"])
        for s in specs:
            fam_attempt[s.if_family] += 1

        full_prompt = str(row.get("full_prompt") or "").strip()
        out = row.get("teacher_output")
        if isinstance(out, str):
            try:
                out = json.loads(out)
            except Exception:
                out = None
        if not isinstance(out, dict):
            fail_reasons["bad_structured_output"] += 1
            continue

        reasoning = str(out.get("reasoning_content") or "").strip()
        response = str(out.get("response") or "").strip()

        ok_c, failed_cids = verify_response(response, specs)
        if not ok_c:
            fail_reasons["constraint_failed"] += 1
            for fc in failed_cids:
                cid_fail[fc] += 1
            continue

        r_words = len(extract_words(reasoning))
        low_both = (reasoning + "\n" + response).lower()
        if not (20 <= r_words <= 150):
            fail_reasons["reasoning_len_out_of_range"] += 1
            continue
        if any(p in response.lower() for p in REFUSAL_PATTERNS) or any(t in low_both for t in LEAK_PATTERNS):
            fail_reasons["hygiene_leak_or_refusal"] += 1
            continue
        if "json_format" not in {s.constraint_id for s in specs} and any(
            meta in reasoning.lower() for meta in ("json schema", "json formatting", "output fields", "schema fields")
        ):
            fail_reasons["reasoning_meta_leak"] += 1
            continue

        norm_p = normalize_for_dedup(full_prompt)
        j_ifb = max_jaccard(full_prompt, ifbench_ngrams, n=5)
        if j_ifb > max_ifbench_j:
            max_ifbench_j = j_ifb
        if norm_p in ifbench_exact or j_ifb >= 0.35:
            fail_reasons["ifbench_overlap"] += 1
            continue

        if max_jaccard(full_prompt, seen_ngrams, n=5) >= 0.50:
            fail_reasons["intra_duplicate"] += 1
            continue

        nat = 5 if skip_judge else _extract_judge_score(row.get("quality_judge"), "naturalness")
        hlp = 5 if skip_judge else _extract_judge_score(row.get("quality_judge"), "helpfulness")
        judge_nat_scores.append(nat)
        judge_help_scores.append(hlp)
        if not skip_judge and (nat < min_judge_score or hlp < min_judge_score):
            fail_reasons["judge_rejected"] += 1
            continue

        seen_ngrams.append(word_ngrams(full_prompt, n=5))
        reasoning_word_lens.append(r_words)
        for s in specs:
            fam_kept[s.if_family] += 1

        kept_rows.append(
            {
                "messages": [
                    {"role": "user", "content": full_prompt},
                    {"role": "assistant", "reasoning_content": reasoning, "content": response},
                ],
                "task_id": str(row.get("row_uid", "")),
                "domain": "if_multi_constraint",
                "topic_domain": str(row.get("topic_domain", "")),
                "if_families": sorted({s.if_family for s in specs}),
                "constraint_ids": [s.constraint_id for s in specs],
                "judge_naturalness": nat,
                "judge_helpfulness": hlp,
                "source": source_tag,
                "verified": True,
            }
        )

    with output_jsonl.open("w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r) + "\n")

    n_total = len(df)
    n_kept = len(kept_rows)
    report = {
        "output_jsonl": str(output_jsonl),
        "source": source_tag,
        "elapsed_s": round(elapsed_s, 1),
        "attempted_rows": n_total,
        "kept_rows": n_kept,
        "acceptance_rate_pct": round(100.0 * n_kept / max(1, n_total), 2),
        "fail_reasons": dict(fail_reasons),
        "top_failed_constraints": cid_fail.most_common(10),
        "by_if_family": {
            fam: {
                "attempted_slots": fam_attempt[fam],
                "kept_slots": fam_kept[fam],
                "pass_pct": round(100.0 * fam_kept[fam] / max(1, fam_attempt[fam]), 1),
            }
            for fam in sorted(fam_attempt)
        },
        "judge_stats": {
            "evaluated": len(judge_nat_scores),
            "mean_naturalness": round(sum(judge_nat_scores) / max(1, len(judge_nat_scores)), 2),
            "mean_helpfulness": round(sum(judge_help_scores) / max(1, len(judge_help_scores)), 2),
            "min_judge_threshold": min_judge_score,
        },
        "reasoning_words": {
            "min": min(reasoning_word_lens) if reasoning_word_lens else 0,
            "median": sorted(reasoning_word_lens)[len(reasoning_word_lens) // 2] if reasoning_word_lens else 0,
            "max": max(reasoning_word_lens) if reasoning_word_lens else 0,
        },
        "ifbench_test_overlap": {
            "overlaps": fail_reasons.get("ifbench_overlap", 0),
            "max_5gram_jaccard": round(max_ifbench_j, 4),
        },
        "sample_kept": kept_rows[:2],
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    _load_dotenv()
    ap = argparse.ArgumentParser(description="Generate verified Multi-Constraint IF SFT rows with NeMo Data Designer.")
    ap.add_argument("--mode", choices=("preview", "create"), default="preview")
    ap.add_argument("--provider", choices=("nebius", "openrouter"), default="nebius")
    ap.add_argument("--teacher_model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017-fast")
    ap.add_argument("--judge_model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--teacher_max_tokens", type=int, default=6144)
    ap.add_argument("--num_records", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_parallel", type=int, default=8)
    ap.add_argument("--min_judge_score", type=int, default=4)
    ap.add_argument("--skip_judge", action="store_true")
    ap.add_argument("--ifbench_jsonl", default="/tmp/ifbench_eval/base_preds.jsonl")
    ap.add_argument("--output", required=True, help="Path for verified Halo SFT JSONL (outside repo recommended)")
    ap.add_argument("--artifact_dir", default="/tmp/nemo_dd_artifacts", help="NeMo Data Designer artifact dir")
    args = ap.parse_args()

    if args.provider == "nebius":
        endpoint = "https://api.tokenfactory.nebius.com/v1"
        api_key = os.environ.get("NEBIUS_API_KEY", "")
        if not api_key:
            raise SystemExit("NEBIUS_API_KEY is not set.")
    else:
        endpoint = "https://openrouter.ai/api/v1"
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise SystemExit("OPENROUTER_API_KEY is not set.")

    ifbench_exact, ifbench_ngrams = _load_ifbench_refs(Path(args.ifbench_jsonl))
    designer, cfg = _build_pipeline(
        provider_name=args.provider,
        endpoint=endpoint,
        api_key=api_key,
        teacher_model=args.teacher_model,
        judge_model=args.judge_model,
        teacher_max_tokens=args.teacher_max_tokens,
        seed=args.seed,
        max_parallel=args.max_parallel,
        ifbench_exact=ifbench_exact,
        ifbench_ngrams=ifbench_ngrams,
        skip_judge=args.skip_judge,
    )

    t0 = time.time()
    if args.mode == "preview":
        res = designer.preview(config_builder=cfg, num_records=args.num_records)
        df = res.dataset
    else:
        res = designer.create(
            config_builder=cfg,
            num_records=args.num_records,
            dataset_name=Path(args.output).stem,
            artifact_path=args.artifact_dir,
        )
        df = res.load_dataset()
    elapsed = time.time() - t0

    out_jsonl = Path(args.output)
    report_json = out_jsonl.with_suffix(".report.json")
    report = _export_and_audit(
        df,
        output_jsonl=out_jsonl,
        report_json=report_json,
        source_tag=f"nemo-data-designer:{args.provider}:{args.teacher_model}",
        min_judge_score=args.min_judge_score,
        skip_judge=args.skip_judge,
        ifbench_exact=ifbench_exact,
        ifbench_ngrams=ifbench_ngrams,
        elapsed_s=elapsed,
    )
    print("\n=== NEMO DATA DESIGNER IF REPORT ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "sample_kept"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
