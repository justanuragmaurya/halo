# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: modal, nebius, lovable
- Team lead: @justanuragmaurya
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with Halo 1.3.0 on 1x H200 using two-stage text-tower attention LoRA (`r=16`, frozen MoE experts, `--streaming` merged to native NVFP4/MXFP8):

1. **Stage 1 LoRA SFT (`2,835` verified examples):** `1,000` live-replayed multi-turn SQLite EnterpriseOps trajectories across 5 train domains (`itsm`, `csm_calendar`, `hr_expense`, `order_refund`, `iam_governance`) plus `1,835` NVIDIA NeMo Data Designer multi-constraint IF examples synthesized via Nebius Token Factory (`DeepSeek-V4.1-Flash-1017-fast` + `Qwen3-30B-A3B-Instruct-2507`), trained with `"reasoning_effort": "low"` via Halo's `reasoning_effort_field`.
2. **Stage 2 Turn-Level Offline GRPO (`194` on-policy `K=6` groups):** Sampled on-policy from Stage 1 SFT with vLLM (`$0` API) and trained with Halo's `offline_grpo.py` (`loss_type=dapo`, `advantage_method=quantile_norm`, `kl_beta=0.05`, `lr=5e-6`).

Base `Inkling-2-Mini` already executes most database mutations accurately (`94.67%` DB exact-match) but frequently violates strict multi-constraint policy and output schemas (`72.67%` overall all-pass). Our two-stage post-training bridges that gap on 5 structurally disjoint unseen enterprise domains.

- Public model: `https://huggingface.co/justanurag/inkling-2-mini-enterprise-ops-grpo`
- Public dataset: `https://huggingface.co/datasets/justanurag/enterprise-ops-multiconstraint-sft-grpo`

## Result

Official 3-seed stock-Halo HF evaluation (`--backend hf`, `1x H200`, `per_domain=10`, `50` unseen tasks/seed across seeds `42, 43, 44` = `150` unseen tasks per model, `temperature=0.0`, `reasoning_effort=low`):

- **Unseen EnterpriseOps all-pass rate:** **`72.67%` -> `94.67%`** (`+22.00 pp`)
  - Per-seed: Seed 42 `66.0% -> 96.0%`, Seed 43 `78.0% -> 96.0%`, Seed 44 `74.0% -> 92.0%`
  - Per-domain (`n=30` unseen tasks each): `saas_seat_license` `50.0% -> 100.0%`, `secops_triage` `53.3% -> 100.0%`, `logistics_sla` `90.0% -> 100.0%`, `data_retention` `86.7% -> 90.0%`, `procurement_po` `83.3% -> 83.3%`
  - DB exact-match `94.67% -> 96.67%`, strict constraints `72.67% -> 94.67%`, mean criteria `88.34% -> 97.24%`, mean reward `0.903 -> 0.971`, forbidden override tools `0.0% -> 0.0%`
- **vLLM unseen eval (`seed 42`, `n=100`):** `58.0% -> 97.0%`
- **Secondary OOD `allenai/IFBench_test` (`n=300`, vLLM):** `50.67% -> 47.33%` strict (`-3.33 pp` trade-off)

## How to reproduce

```bash
python competition/enterprise_ops/eval.py --model justanurag/inkling-2-mini-enterprise-ops-grpo --backend hf --split eval --per_domain 10 --seed 42 --batch_size 16 --output_dir /tmp/entops_eval
```

Runs offline in the stock Halo 1.3.0 image on 1x H200 in ~17 minutes per seed (no API keys or extra packages required). Swap `--model thinkingmachines/Inkling-2-Mini` and `--seed 42|43|44` to reproduce all 6 official runs.

## What it builds on

- `ServiceNow-AI/EnterpriseOps-Gym` (task design inspiration; all schemas, SQLite sandboxes, and parametric generators in `competition/enterprise_ops/` are newly implemented).
- `allenai/IFBench_test` (untouched public OOD constraint-following evaluation benchmark).
- `NVIDIA NeMo Data Designer` (framework used to synthesize and validate the `1,835` multi-constraint IF training examples).

## Limits

Post-training adapts only text-tower attention (`LoRA r=16`) with frozen MoE experts; multimodal vision inputs and GUI/browser automation were not trained or evaluated. General-domain `allenai/IFBench_test` traded off `-3.33 pp` (`50.67% -> 47.33%`), and `procurement_po` DB exact-match moved `93.3% -> 83.3%` (overall domain all-pass unchanged at `83.3%`).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @justanuragmaurya, 2026-12-08 (solo, no team)
