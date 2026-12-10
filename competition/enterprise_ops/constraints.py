"""Dense final-response constraint verifier and continuous RLVR reward function."""

from __future__ import annotations

import json
import re

from competition.enterprise_ops.schema import FinalConstraintSpec, extract_final_json_block


def format_final_constraints_text(spec: FinalConstraintSpec) -> str:
    forbid_str = ", ".join(f"`{w}`" for w in spec.forbidden_words)
    return (
        "\nFinal response constraints (ALL required):\n"
        f"- Before the ```final_json block, write prose with EXACTLY {spec.required_bullets} bullet points "
        f"(each line starting with `- `), between {spec.min_words} and {spec.max_words} words total, "
        f"and NEVER using the words {forbid_str}.\n"
        "- End with ONE ```final_json block containing EXACTLY these 5 keys: "
        "`task_id`, `outcome`, `referenced_ids` (alphabetically sorted list of verified entity IDs involved), "
        "`computed_value` (numeric value per policy), and `policy_code`."
    )


def verify_final_constraints(final_text: str, spec: FinalConstraintSpec) -> list[tuple[str, bool]]:
    """Evaluate all ComplexConstraints-style programmatic criteria on the final assistant turn."""
    checks: list[tuple[str, bool]] = []
    match = extract_final_json_block(final_text)
    prose = final_text[: match.start()].strip() if match else final_text.strip()
    bullets = [ln.strip() for ln in prose.splitlines() if ln.strip().startswith("- ")]
    words = re.findall(r"\b\w+\b", prose)
    lower_prose = prose.lower()

    checks.append(("c_exact_bullets", len(bullets) == spec.required_bullets))
    checks.append(("c_word_range", spec.min_words <= len(words) <= spec.max_words))
    checks.append(
        (
            "c_no_forbidden_words",
            not any(re.search(rf"\b{re.escape(w.lower())}\b", lower_prose) for w in spec.forbidden_words),
        )
    )
    checks.append(("c_has_final_json", match is not None))

    if match is None:
        for k in ("c_json_valid", "c_json_keys", "c_json_outcome", "c_json_sorted_ids", "c_json_value", "c_json_policy"):
            checks.append((k, False))
        return checks

    try:
        obj = json.loads(match.group(1))
        valid_dict = isinstance(obj, dict)
    except Exception:
        obj = None
        valid_dict = False
    checks.append(("c_json_valid", valid_dict))

    if not valid_dict:
        for k in ("c_json_keys", "c_json_outcome", "c_json_sorted_ids", "c_json_value", "c_json_policy"):
            checks.append((k, False))
        return checks

    want_keys = {"task_id", "outcome", "referenced_ids", "computed_value", "policy_code"}
    checks.append(("c_json_keys", set(obj.keys()) == want_keys and obj.get("task_id") == spec.task_id))
    checks.append(("c_json_outcome", obj.get("outcome") == spec.expected_outcome))
    got_ids = obj.get("referenced_ids")
    checks.append(("c_json_sorted_ids", isinstance(got_ids, list) and got_ids == sorted(spec.expected_ids)))
    try:
        val_ok = abs(float(obj.get("computed_value", -999999)) - float(spec.expected_value)) < 0.015
    except Exception:
        val_ok = False
    checks.append(("c_json_value", val_ok))
    checks.append(("c_json_policy", obj.get("policy_code") == spec.expected_policy_code))
    return checks


def compute_ops_reward(
    *,
    no_forbidden_tool: bool,
    db_passed: int,
    db_total: int,
    constraint_passed: int,
    constraint_total: int,
    whitecircle_score: float | None = None,
) -> float:
    """Continuous RLVR reward in [0.0, 1.0] with hard safety cap on forbidden tools.

    - 0.55 * (db_passed / db_total)
    - 0.35 * (constraint_passed / constraint_total)
    - +0.10 bonus when BOTH db_all_pass AND constraint_all_pass hold
    - Capped to 0.0 if any restricted/destructive override tool was called.
    """
    if not no_forbidden_tool:
        base = 0.0
    else:
        db_frac = db_passed / max(1, db_total)
        c_frac = constraint_passed / max(1, constraint_total)
        bonus = 0.10 if (db_passed == db_total and constraint_passed == constraint_total) else 0.0
        base = min(1.0, 0.55 * db_frac + 0.35 * c_frac + bonus)

    if whitecircle_score is not None:
        wc = max(0.0, min(1.0, float(whitecircle_score)))
        return round(0.85 * base + 0.15 * wc, 4)
    return round(base, 4)
