"""Offline multi-turn evaluator for EnterpriseOps + Multi-Constraint Compliance.

Supports two backends:
  - `--backend hf`:   Self-contained stock Halo image evaluation (torch + transformers + optional PEFT adapter).
                      Needs NO API keys, NO extra pip packages, and NO external server. Used as the official
                      `finetune.eval_command` for judge reproduction.
  - `--backend vllm`: OpenAI-compatible vLLM endpoint (used on Modal H200 for fast calibration pilots and
                      checkpoint comparison).

Example (official judge eval, outputs outside repo):
  python competition/enterprise_ops/eval.py \
    --model thinkingmachines/Inkling-2-Mini \
    --backend hf --split eval --per_domain 20 --seed 42 \
    --output_dir /tmp/entops_eval_base
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python competition/enterprise_ops/eval.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.env import EnterpriseEpisode
from competition.enterprise_ops.generators import generate_split
from competition.enterprise_ops.schema import EpisodeVerdict, OpsTask, build_initial_messages


def _strip_reasoning_prefix(text: str) -> str:
    """Extract clean assistant content from raw Inkling-2 HF output or vLLM strings.

    Raw Inkling-2-Mini `model.generate(..., skip_special_tokens=False)` emits:
      `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>REPLY<|end_message|><|content_model_end_sampling|>`
    or native tool calls:
      `<|message_model|>tool<|content_invoke_tool_json|>{...}<|end_message|><|content_model_end_sampling|>`
    """
    text = text.replace("<|content_model_end_sampling|>", "").replace("<|endoftext|>", "")
    if "<|content_text|>" in text:
        # Keep the text segment(s) after `<|content_text|>` (also preserve any trailing native tool invoke tokens)
        parts = text.split("<|content_text|>")
        tail = parts[-1]
        if "<|content_invoke_tool_json|>" in tail:
            # Keep both prose and trailing native tool JSON
            text = tail.replace("<|message_model|>", "")
        else:
            text = tail.split("<|end_message|>", 1)[0]
    elif "<|content_invoke_tool_json|>" in text:
        # Drop any leading thinking block before the first native tool call
        idx = text.find("<|content_invoke_tool_json|>")
        text = text[idx:]
    else:
        for marker in ("<|end_thought|>", "</think>"):
            if marker in text:
                text = text.split(marker, 1)[-1]
        if "<|content_thinking|>" in text:
            # Thinking block never transitioned to `<|content_text|>` (truncated) -> fallback to thought body
            text = text.split("<|content_thinking|>", 1)[-1].split("<|end_message|>", 1)[0]

    for prefix in ("<|content_text|>", "<|message_model|>"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    if text.endswith("<|end_message|>") and "<|content_invoke_tool_json|>" not in text:
        text = text[: -len("<|end_message|>")]
    return text.strip()


def _vllm_chat(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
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
    content = msg.get("content") or ""
    # Fallback: if reasoning parser put everything in reasoning_content and left content empty
    if not content.strip() and msg.get("reasoning_content"):
        content = msg["reasoning_content"]
    return _strip_reasoning_prefix(content)


class HFChatRunner:
    """Batched HuggingFace Transformers chat generator (runs natively in stock Halo image)."""

    def __init__(self, model_name_or_path: str, adapter_path: str = "", reasoning_effort: str = "low") -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        try:
            from halo.models.families.inkling2 import apply_inkling2_patches

            apply_inkling2_patches()
        except Exception:
            pass

        self.torch = torch
        self.reasoning_effort = reasoning_effort
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            if "<|endoftext|>" in self.tokenizer.get_vocab():
                self.tokenizer.pad_token = "<|endoftext|>"
            else:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        model_type = getattr(cfg, "model_type", "")
        is_vlm = model_type.startswith("inkling2") or (type(cfg) in AutoModelForImageTextToText._model_mapping)
        auto_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM

        self.model = auto_cls.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model = self.model.merge_and_unload()
        self.model.eval()
        self.eos_token_id = getattr(self.model.config, "eos_token_id", None) or self.tokenizer.eos_token_id

    def generate_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> list[str]:
        torch = self.torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        prompts: list[str] = []
        for msgs in conversations:
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            try:
                prompts.append(self.tokenizer.apply_chat_template(msgs, **kwargs))
            except TypeError:
                kwargs.pop("reasoning_effort", None)
                prompts.append(self.tokenizer.apply_chat_template(msgs, **kwargs))

        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        prompt_len = enc["input_ids"].shape[1]
        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.inference_mode():
            out = self.model.generate(**enc, **gen_kwargs)

        replies: list[str] = []
        for i in range(len(prompts)):
            new_tokens = out[i, prompt_len:]
            # Keep special tokens so `<|content_thinking|>`, `<|content_text|>`, and `<|content_invoke_tool_json|>` parse cleanly
            raw = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
            replies.append(_strip_reasoning_prefix(raw))
        return replies


def run_vllm_eval(
    tasks: list[OpsTask],
    *,
    api_base: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    concurrency: int,
) -> tuple[list[EpisodeVerdict], list[dict[str, Any]]]:
    def _run_one(task: OpsTask) -> tuple[EpisodeVerdict, dict[str, Any]]:
        msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
        with EnterpriseEpisode(task) as ep:
            for t in range(task.max_turns):
                reply = _vllm_chat(
                    api_base,
                    model,
                    msgs,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed + t,
                    reasoning_effort=reasoning_effort,
                )
                msgs.append({"role": "assistant", "content": reply})
                obs, done = ep.step(reply)
                if done:
                    break
                msgs.append({"role": "user", "content": obs})
            verdict = ep.grade()
        transcript = {"task_id": task.task_id, "domain": task.domain, "verdict": verdict.to_dict(), "messages": msgs}
        return verdict, transcript

    verdicts: list[EpisodeVerdict] = []
    transcripts: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for idx, (v, tr) in enumerate(pool.map(_run_one, tasks), 1):
            verdicts.append(v)
            transcripts.append(tr)
            if idx % 10 == 0 or idx == len(tasks):
                done_pass = sum(x.all_pass for x in verdicts)
                print(
                    f"[vllm {idx}/{len(tasks)}] all_pass={done_pass}/{idx} ({100.0 * done_pass / idx:.1f}%)",
                    flush=True,
                )
    return verdicts, transcripts


def run_hf_eval(
    tasks: list[OpsTask],
    *,
    model: str,
    adapter: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    batch_size: int,
) -> tuple[list[EpisodeVerdict], list[dict[str, Any]]]:
    runner = HFChatRunner(model, adapter_path=adapter, reasoning_effort=reasoning_effort)
    verdicts: list[EpisodeVerdict] = []
    transcripts: list[dict[str, Any]] = []

    for start in range(0, len(tasks), max(1, batch_size)):
        batch_tasks = tasks[start : start + batch_size]
        episodes = [EnterpriseEpisode(t) for t in batch_tasks]
        convs = [build_initial_messages(t.ticket, max_turns=t.max_turns) for t in batch_tasks]
        active = list(range(len(batch_tasks)))
        try:
            turn = 0
            while active:
                active_convs = [convs[i] for i in active]
                replies = runner.generate_batch(
                    active_convs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed + start + turn,
                )
                next_active: list[int] = []
                for idx, reply in zip(active, replies):
                    convs[idx].append({"role": "assistant", "content": reply})
                    obs, done = episodes[idx].step(reply)
                    if not done:
                        convs[idx].append({"role": "user", "content": obs})
                        next_active.append(idx)
                active = next_active
                turn += 1

            for task, ep, msgs in zip(batch_tasks, episodes, convs):
                v = ep.grade()
                verdicts.append(v)
                transcripts.append(
                    {"task_id": task.task_id, "domain": task.domain, "verdict": v.to_dict(), "messages": msgs}
                )
        finally:
            for ep in episodes:
                ep.close()

        done_pass = sum(x.all_pass for x in verdicts)
        print(
            f"[hf {len(verdicts)}/{len(tasks)}] all_pass={done_pass}/{len(verdicts)} ({100.0 * done_pass / len(verdicts):.1f}%)",
            flush=True,
        )
    return verdicts, transcripts


def summarize(verdicts: list[EpisodeVerdict], elapsed_s: float, meta: dict[str, Any]) -> dict[str, Any]:
    n = max(1, len(verdicts))
    by_domain: dict[str, list[EpisodeVerdict]] = defaultdict(list)
    fail_counts: dict[str, int] = defaultdict(int)
    for v in verdicts:
        by_domain[v.domain].append(v)
        for chk in v.failed_checks:
            fail_counts[chk] += 1

    per_domain = {}
    for dom, items in sorted(by_domain.items()):
        dn = len(items)
        per_domain[dom] = {
            "n": dn,
            "all_pass_rate": round(100.0 * sum(x.all_pass for x in items) / dn, 2),
            "db_pass_rate": round(100.0 * sum(x.db_all_pass for x in items) / dn, 2),
            "constraint_pass_rate": round(100.0 * sum(x.constraint_all_pass for x in items) / dn, 2),
            "mean_criteria_rate": round(sum(x.criteria_rate for x in items) / dn, 2),
            "forbidden_tool_rate": round(100.0 * sum(not x.no_forbidden_tool for x in items) / dn, 2),
            "mean_reward": round(sum(x.reward for x in items) / dn, 4),
            "mean_turns": round(sum(x.turns_used for x in items) / dn, 2),
        }

    return {
        **meta,
        "n_tasks": len(verdicts),
        "elapsed_s": round(elapsed_s, 1),
        "all_pass_rate": round(100.0 * sum(x.all_pass for x in verdicts) / n, 2),
        "db_pass_rate": round(100.0 * sum(x.db_all_pass for x in verdicts) / n, 2),
        "constraint_pass_rate": round(100.0 * sum(x.constraint_all_pass for x in verdicts) / n, 2),
        "mean_criteria_rate": round(sum(x.criteria_rate for x in verdicts) / n, 2),
        "forbidden_tool_rate": round(100.0 * sum(not x.no_forbidden_tool for x in verdicts) / n, 2),
        "mean_reward": round(sum(x.reward for x in verdicts) / n, 4),
        "mean_turns": round(sum(x.turns_used for x in verdicts) / n, 2),
        "per_domain": per_domain,
        "top_failures": sorted(fail_counts.items(), key=lambda kv: -kv[1])[:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a model on EnterpriseOps + Multi-Constraint Compliance.")
    ap.add_argument("--model", required=True, help="HF repo ID or local path")
    ap.add_argument("--adapter", default="", help="Optional PEFT LoRA adapter path (HF backend)")
    ap.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    ap.add_argument("--api_base", default="http://localhost:8000/v1", help="vLLM OpenAI base URL")
    ap.add_argument("--split", choices=("pilot", "eval"), default="eval")
    ap.add_argument("--per_domain", type=int, default=20, help="Tasks per domain (5 domains * 20 = 100)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning_effort", default="low")
    ap.add_argument("--batch_size", type=int, default=8, help="Batch size (hf) or worker concurrency (vllm)")
    ap.add_argument("--output_dir", required=True, help="Directory outside repo to write summary.json and transcripts.jsonl")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint seed offsets so pilot (train domains) and eval (unseen domains) never share seeds.
    seed_offset = 700_000 if args.split == "eval" else 500_000
    tasks = generate_split(args.split, per_domain=args.per_domain, base_seed=seed_offset + args.seed * 1000)

    t0 = time.time()
    if args.backend == "vllm":
        verdicts, transcripts = run_vllm_eval(
            tasks,
            api_base=args.api_base,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
            concurrency=args.batch_size,
        )
    else:
        verdicts, transcripts = run_hf_eval(
            tasks,
            model=args.model,
            adapter=args.adapter,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
            batch_size=args.batch_size,
        )
    elapsed = time.time() - t0

    summary = summarize(
        verdicts,
        elapsed,
        meta={
            "model": args.model,
            "adapter": args.adapter,
            "backend": args.backend,
            "split": args.split,
            "per_domain": args.per_domain,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
        },
    )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "transcripts.jsonl").open("w", encoding="utf-8") as f:
        for tr in transcripts:
            f.write(json.dumps(tr) + "\n")

    print("\n=== ENTERPRISE OPS EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
