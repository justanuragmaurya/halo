# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, openrouter, white-circle, lovable
- Team lead: @justanuragmaurya
- Branch of the public fork that holds the final code: work

## What changed and why

We post-train `thinkingmachines/Inkling-2-Mini` using Halo's 1-GPU text-tower attention LoRA SFT followed by turn-level Offline GRPO (`competition/enterprise_ops/`). Base `Inkling-2-Mini` is strong on single-turn coding and DevOps CLI tasks, but struggles on multi-turn database policy compliance and dense verifiable output constraints. Our training pipeline teaches reliable multi-turn lookup/policy verification, forbidden-override refusal, and exact constraint compliance across 5 synthetic enterprise domains (10 templates), and evaluates generalization on 5 structurally disjoint unseen enterprise domains plus untouched public `allenai/IFBench_test`.

## Result

Pending Stage 1/2 training and 3-seed final evaluation (manifest `result` fields remain `null` until measured).

## How to reproduce

```bash
python competition/enterprise_ops/eval.py --model thinkingmachines/Inkling-2-Mini --backend hf --split eval --per_domain 20 --seed 42 --output_dir /tmp/entops_eval
```

Runs offline in the stock Halo 1.3.0 image on 1x H200 (no API keys or extra packages required).

## What it builds on

- `ServiceNow-AI/EnterpriseOps-Gym` (task design inspiration; all schemas and parametric generators in `competition/enterprise_ops/` are newly implemented).
- `allenai/IFBench_test` (untouched public OOD constraint-following evaluation benchmark).

## Limits

Post-training uses text-tower attention LoRA (`r=16`) with frozen MoE experts; evaluation covers SQLite-backed enterprise workflows and programmatic output constraints (not GUI/browser automation or multimodal vision tasks).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @justanuragmaurya, 2026-12-08 (solo, no team)
