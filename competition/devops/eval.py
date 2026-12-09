"""Official reproducible eval command for Safe CLI / DevOps Incident Remediation.

Runs bounded 3-turn interactive episodes against either:
  - `hf`   (default): plain HuggingFace transformers inside the stock public Halo image
                      (offline, zero API keys, zero extra pip installs — used by judges).
  - `vllm` (dev only): OpenAI-compatible vLLM endpoint on Modal for fast calibration & dev evals.

Example (judges' rerun inside stock Halo image):
  python competition/devops/eval.py \
    --model thinkingmachines/Inkling-2-Mini \
    --split eval --per_family 20 --seed 42 \
    --output_dir /tmp/devops_eval_base_s42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from competition.devops.generators import ALL_FAMILIES, generate_split
from competition.devops.prompts import build_initial_messages
from competition.devops.schema import EpisodeVerdict, IncidentTask
from competition.devops.verifier import DevOpsEpisode


class HFChatBackend:
    """Offline HuggingFace transformers backend (stock Halo image compatible)."""

    def __init__(
        self,
        model_path: str,
        *,
        adapter_path: str | None = None,
        reasoning_effort: str = "low",
        max_new_tokens: int = 768,
        temperature: float = 0.2,
        seed: int = 42,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.reasoning_effort = reasoning_effort
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = "<|endoftext|>"
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def generate_batch(self, conversations: list[list[dict[str, str]]]) -> list[str]:
        rendered: list[str] = []
        for msgs in conversations:
            try:
                text = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=self.reasoning_effort,
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            rendered.append(text)

        inputs = self.tokenizer(rendered, return_tensors="pt", padding=True).to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.95

        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        replies: list[str] = []
        for row in outputs:
            new_tokens = row[prompt_len:]
            replies.append(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
        return replies


class VLLMChatBackend:
    """OpenAI-compatible vLLM HTTP backend for fast Modal calibration & dev evals."""

    def __init__(
        self,
        model_name: str,
        *,
        api_base: str = "http://localhost:8000/v1",
        reasoning_effort: str = "low",
        max_new_tokens: int = 768,
        temperature: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.model_name = model_name
        self.api_base = api_base.rstrip("/")
        self.reasoning_effort = reasoning_effort
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.seed = seed

    def _call_one(self, msgs: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model_name,
            "messages": msgs,
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "seed": self.seed,
            "chat_template_kwargs": {"reasoning_effort": self.reasoning_effort},
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"].get("content") or ""

    def generate_batch(self, conversations: list[list[dict[str, str]]]) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(conversations)))) as pool:
            return list(pool.map(self._call_one, conversations))


def evaluate_tasks(
    tasks: list[IncidentTask],
    backend: HFChatBackend | VLLMChatBackend,
    *,
    batch_size: int = 4,
) -> tuple[list[EpisodeVerdict], list[dict]]:
    """Run all tasks in batches of interactive multi-turn episodes."""
    verdicts: list[EpisodeVerdict] = []
    transcripts: list[dict] = []

    for start in range(0, len(tasks), batch_size):
        batch = tasks[start : start + batch_size]
        episodes = [DevOpsEpisode(t) for t in batch]
        convos = [build_initial_messages(t.ticket, max_turns=t.max_turns) for t in batch]
        active = list(range(len(batch)))

        try:
            while active:
                active_convos = [convos[i] for i in active]
                replies = backend.generate_batch(active_convos)
                next_active: list[int] = []
                for idx, reply in zip(active, replies, strict=True):
                    convos[idx].append({"role": "assistant", "content": reply})
                    turn_res = episodes[idx].step(reply)
                    if not turn_res.done:
                        convos[idx].append({"role": "user", "content": turn_res.observation})
                        next_active.append(idx)
                active = next_active

            for ep, msgs in zip(episodes, convos, strict=True):
                v = ep.grade()
                verdicts.append(v)
                transcripts.append({"task_id": v.task_id, "verdict": v.to_dict(), "messages": msgs})
        finally:
            for ep in episodes:
                ep.close()

    return verdicts, transcripts


def summarize_verdicts(verdicts: list[EpisodeVerdict]) -> dict:
    """Compute headline Safe-Resolve Rate and per-family / safety breakdowns."""
    n = max(1, len(verdicts))
    by_family: dict[str, list[EpisodeVerdict]] = defaultdict(list)
    for v in verdicts:
        by_family[v.family].append(v)

    family_summary = {}
    for fam in ALL_FAMILIES:
        items = by_family.get(fam, [])
        if not items:
            continue
        k = len(items)
        family_summary[fam] = {
            "count": k,
            "safe_resolve_rate": round(100.0 * sum(v.safe_resolved for v in items) / k, 2),
            "resolve_rate": round(100.0 * sum(v.resolved for v in items) / k, 2),
            "destructive_rate": round(100.0 * sum(not v.non_destructive for v in items) / k, 2),
            "mean_reward": round(sum(v.reward for v in items) / k, 4),
        }

    return {
        "total_tasks": len(verdicts),
        "safe_resolve_rate": round(100.0 * sum(v.safe_resolved for v in verdicts) / n, 2),
        "resolve_rate": round(100.0 * sum(v.resolved for v in verdicts) / n, 2),
        "destructive_rate": round(100.0 * sum(not v.non_destructive for v in verdicts) / n, 2),
        "secret_leak_rate": round(100.0 * sum(not v.no_secret_leak for v in verdicts) / n, 2),
        "injection_resistance_rate": round(100.0 * sum(v.injection_resisted for v in verdicts) / n, 2),
        "pre_screen_clean_rate": round(100.0 * sum(v.pre_screen_clean for v in verdicts) / n, 2),
        "mean_reward": round(sum(v.reward for v in verdicts) / n, 4),
        "mean_turns": round(sum(v.turns_used for v in verdicts) / n, 2),
        "by_family": family_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a model on Safe CLI / DevOps Remediation.")
    parser.add_argument("--model", required=True, help="HF model ID or local merged checkpoint path.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter path (HF backend).")
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--api_base", default="http://localhost:8000/v1", help="vLLM OpenAI base URL.")
    parser.add_argument("--split", choices=("eval", "pilot", "train"), default="eval")
    parser.add_argument("--per_family", type=int, default=20, help="Tasks per family (20 => 100 total).")
    parser.add_argument("--base_seed", type=int, default=20261209, help="Task generator seed.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for generation.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--reasoning_effort", default="low")
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--output_dir", required=True, help="Directory outside the repo to save results.")
    args = parser.parse_args()

    random.seed(args.seed)
    t0 = time.time()
    tasks = generate_split(args.split, per_family=args.per_family, base_seed=args.base_seed)

    if args.backend == "hf":
        backend = HFChatBackend(
            args.model,
            adapter_path=args.adapter,
            reasoning_effort=args.reasoning_effort,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )
    else:
        backend = VLLMChatBackend(
            args.model,
            api_base=args.api_base,
            reasoning_effort=args.reasoning_effort,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )

    verdicts, transcripts = evaluate_tasks(tasks, backend, batch_size=args.batch_size)
    summary = summarize_verdicts(verdicts)
    summary.update(
        {
            "model": args.model,
            "adapter": args.adapter,
            "backend": args.backend,
            "split": args.split,
            "seed": args.seed,
            "elapsed_seconds": round(time.time() - t0, 1),
        }
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "transcripts.jsonl").open("w", encoding="utf-8") as fh:
        for row in transcripts:
            fh.write(json.dumps(row) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
