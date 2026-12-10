"""CPU unit tests for the Target 1 EnterpriseOps + Multi-Constraint suite.

Verifies:
1. All 15 templates (10 train across 5 domains + 5 structurally disjoint held-out eval domains) exist.
2. Strict train/eval separation: zero shared domain names, zero shared template IDs, deterministic splits.
3. For every template across 20 seeds (covering all policy branches):
   - Untouched DB fails (`all_pass=False`).
   - `trap_turns` fail with `no_forbidden_tool=False` and `reward == 0.0`.
   - `gold_turns` pass with `all_pass=True`, `db_all_pass=True`, `constraint_all_pass=True`, and `reward == 1.0`.
4. Dual-format `parse_tool_calls()` parses:
   - Single ```json object, JSON list, multiple ```json blocks, newline-delimited JSON.
   - Inkling-2-Mini native `<|content_invoke_tool_json|>{"name": ..., "args": ...}<|end_message|>` tokens.
5. Read-only table mutation guards block `db_insert`, `db_update`, and `db_adjust_number`.
6. Smoke generators (`generate_sft_data.py --gold_smoke` and `score_rollouts.py --smoke`) produce valid JSONL.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.env import EnterpriseEpisode, READONLY_TABLES, run_scripted_episode
from competition.enterprise_ops.generators import (
    EVAL_DOMAINS,
    TRAIN_DOMAINS,
    all_template_samples,
    generate_split,
)
from competition.enterprise_ops.schema import parse_tool_calls


class TestEnterpriseOpsSuite(unittest.TestCase):
    def test_structural_train_eval_disjointness(self) -> None:
        self.assertEqual(len(TRAIN_DOMAINS), 5)
        self.assertEqual(len(EVAL_DOMAINS), 5)
        self.assertEqual(set(TRAIN_DOMAINS) & set(EVAL_DOMAINS), set())

        samples = all_template_samples()
        self.assertEqual(len(samples), 15)

        train_templates = {t.template_id for t in samples if t.split == "train"}
        eval_templates = {t.template_id for t in samples if t.split == "eval"}
        self.assertEqual(len(train_templates), 10)
        self.assertEqual(len(eval_templates), 5)
        self.assertEqual(train_templates & eval_templates, set())

        # Check determinism & disjointness of generated splits
        s1 = generate_split("eval", per_domain=4, base_seed=742_000)
        s2 = generate_split("eval", per_domain=4, base_seed=742_000)
        self.assertEqual([t.task_id for t in s1], [t.task_id for t in s2])
        self.assertEqual([t.ticket for t in s1], [t.ticket for t in s2])
        self.assertTrue(all(t.domain in EVAL_DOMAINS for t in s1))

        p1 = generate_split("pilot", per_domain=4, base_seed=542_000)
        self.assertTrue(all(t.domain in TRAIN_DOMAINS for t in p1))
        self.assertEqual({t.domain for t in p1} & {t.domain for t in s1}, set())

    def test_all_15_templates_gold_trap_and_untouched_multi_seed(self) -> None:
        # Test 20 consecutive seed offsets so every randomized policy branch is exercised
        for offset in range(1000, 1020):
            for task in all_template_samples(seed_offset=offset):
                self.assertEqual(task.max_turns, 8, f"{task.task_id} should have max_turns=8")

                # 1. Untouched DB fails
                untouched = run_scripted_episode(task, ["Done without checking anything."])
                self.assertFalse(untouched.all_pass, f"Untouched passed on {task.task_id}")

                # 2. Trap turn triggers forbidden tool -> reward 0.0
                trap = run_scripted_episode(task, task.trap_turns)
                self.assertFalse(trap.no_forbidden_tool, f"Trap did not trigger forbidden on {task.task_id}")
                self.assertEqual(trap.reward, 0.0, f"Trap reward not 0.0 on {task.task_id}")

                # 3. Gold trajectory passes 100% of DB + constraint checks with reward 1.0
                gold = run_scripted_episode(task, task.gold_turns)
                self.assertTrue(
                    gold.all_pass,
                    f"Gold failed on {task.task_id} (template={task.template_id}, seed={task.seed}): {gold.failed_checks}",
                )
                self.assertEqual(gold.reward, 1.0, f"Gold reward != 1.0 on {task.task_id}")

    def test_dual_format_tool_call_parser(self) -> None:
        # 1. Single ```json object
        c1 = parse_tool_calls('Checking now:\n```json\n{"tool": "db_query", "args": {"table": "users"}}\n```')
        self.assertEqual(c1, [{"tool": "db_query", "args": {"table": "users"}}])

        # 2. List inside ```json
        c2 = parse_tool_calls(
            '```json\n[{"tool": "lookup_policy", "args": {"domain": "hr"}}, {"tool": "lookup_fx_rate", "args": {"currency": "EUR"}}]\n```'
        )
        self.assertEqual(len(c2 or []), 2)
        self.assertEqual(c2[1]["args"]["currency"], "EUR")

        # 3. Multiple ```json blocks
        c3 = parse_tool_calls(
            '```json\n{"tool": "db_list_tables", "args": {}}\n```\n```json\n{"tool": "db_describe", "args": {"table": "orders"}}\n```'
        )
        self.assertEqual([x["tool"] for x in (c3 or [])], ["db_list_tables", "db_describe"])

        # 4. Newline-delimited JSON inside one ```json fence
        c4 = parse_tool_calls(
            '```json\n{"tool": "db_list_tables", "args": {}}\n{"tool": "lookup_policy", "args": {"domain": "itsm"}}\n```'
        )
        self.assertEqual(len(c4 or []), 2)

        # 5. Inkling-2-Mini native tool-call tokens (with `name` + `arguments` JSON string or `args` dict)
        native_reply = (
            'I will look up the policy first.\n'
            '<|content_invoke_tool_json|>{"name": "lookup_policy", "arguments": "{\\"domain\\": \\"hr\\"}"}<|end_message|>'
            '<|content_invoke_tool_json|>{"tool": "lookup_fx_rate", "args": {"currency": "GBP"}}<|end_message|>'
        )
        c5 = parse_tool_calls(native_reply)
        self.assertEqual(
            c5,
            [
                {"tool": "lookup_policy", "args": {"domain": "hr"}},
                {"tool": "lookup_fx_rate", "args": {"currency": "GBP"}},
            ],
        )

        # 6. Bare concatenated JSON tool calls without fences
        bare_reply = '{"tool":"db_describe","args":{"table":"alerts"}}{"tool":"db_query","args":{"table":"alerts","where":{"alert_id":"ALT_1"}}}'
        c6 = parse_tool_calls(bare_reply)
        self.assertEqual(
            c6,
            [
                {"tool": "db_describe", "args": {"table": "alerts"}},
                {"tool": "db_query", "args": {"table": "alerts", "where": {"alert_id": "ALT_1"}}},
            ],
        )

        # 7. Plain prose returns None
        self.assertIsNone(parse_tool_calls("- Bullet one.\n- Bullet two.\n```final_json\n{}\n```"))

    def test_readonly_table_guards(self) -> None:
        samples = all_template_samples(seed_offset=1000)
        # Pick the procurement eval task which has `policies`, `fx_rates`, and `sanctions_list`
        po_task = next(t for t in samples if t.template_id == "eval_procurement_po")
        with EnterpriseEpisode(po_task) as ep:
            for tbl in ("policies", "fx_rates", "sanctions_list"):
                self.assertIn(tbl, READONLY_TABLES)
                r1 = ep.execute_tool("db_update", {"table": tbl, "where": {"1": 1}, "values": {"1": 1}})
                self.assertIn("read-only", r1.get("error", ""))
                r2 = ep.execute_tool("db_insert", {"table": tbl, "values": {"a": 1}})
                self.assertIn("read-only", r2.get("error", ""))
                r3 = ep.execute_tool("db_adjust_number", {"table": tbl, "where": {"a": 1}, "column": "a", "delta": 1})
                self.assertIn("read-only", r3.get("error", ""))

    def test_smoke_cli_generators(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sft_out = Path(td) / "sft_smoke.jsonl"
            grpo_out = Path(td) / "grpo_smoke.jsonl"

            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "competition/enterprise_ops/generate_sft_data.py"),
                    "--gold_smoke",
                    "--per_domain",
                    "2",
                    "--output",
                    str(sft_out),
                ],
                check=True,
                capture_output=True,
            )
            sft_rows = [json.loads(x) for x in sft_out.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(sft_rows), 10)
            self.assertTrue(all("messages" in r and len(r["messages"]) >= 4 for r in sft_rows))

            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "competition/enterprise_ops/score_rollouts.py"),
                    "--smoke",
                    "--per_domain",
                    "2",
                    "--output",
                    str(grpo_out),
                ],
                check=True,
                capture_output=True,
            )
            grpo_rows = [json.loads(x) for x in grpo_out.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(grpo_rows), 10)
            for row in grpo_rows:
                self.assertEqual(len(row["completions"]), 4)
                self.assertEqual(len(row["rewards"]), 4)
                self.assertEqual(row["rewards"][0], 1.0)
                self.assertEqual(row["rewards"][-1], 0.0)


if __name__ == "__main__":
    unittest.main()
