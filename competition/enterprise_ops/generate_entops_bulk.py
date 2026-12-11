"""Part A (zero-API bulk generator): policy-reading operator agents for EnterpriseOps + Multi-Constraint.

Generates verified multi-turn SQLite trajectories STRICTLY on the 5 train domains (10 templates):
  - `itsm`, `csm_calendar`, `hr_expense`, `order_refund`, `iam_governance`
  - NEVER reads `task.gold_turns` or touches `eval_domains.py`.

Every assistant turn carries compact, grounded `reasoning_content` (~20-65 words) plus canonical
```json tool calls or constraint-verified final summary + ```final_json, matching Inkling-2-Mini's
native `<|content_thinking|>` + `<|content_text|>` chat template.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.enterprise_ops.env import EnterpriseEpisode
from competition.enterprise_ops.generators import generate_split
from competition.enterprise_ops.schema import OpsTask, build_initial_messages

# ----------------------------------------------------------------------------- call constructors
def Q(table, **where):
    a = {"table": table}
    if where:
        a["where"] = where
    return {"tool": "db_query", "args": a}

def POL(domain): return {"tool": "lookup_policy", "args": {"domain": domain}}
def FX(cur): return {"tool": "lookup_fx_rate", "args": {"currency": cur}}
def LT(): return {"tool": "db_list_tables", "args": {}}
def DESC(t): return {"tool": "db_describe", "args": {"table": t}}
def INS(table, values): return {"tool": "db_insert", "args": {"table": table, "values": values}}
def UPD(table, where, values): return {"tool": "db_update", "args": {"table": table, "where": where, "values": values}}
def ADJ(table, where, column, delta): return {"tool": "db_adjust_number", "args": {"table": table, "where": where, "column": column, "delta": delta}}


class TooLong(Exception):
    pass


class Session:
    def __init__(self, task: OpsTask, rng: random.Random):
        self.task, self.rng = task, rng
        self.ep = EnterpriseEpisode(task)
        self.msgs = build_initial_messages(task.ticket, max_turns=task.max_turns)
        self.a_turns: list[str] = []
        self.obs: list[str] = []
        self.pretty = rng.random() < 0.35  # pretty-printed vs compact JSON blocks
        self.pending_final_reasoning: str = ""

    def _dump(self, calls):
        payload = calls[0] if (len(calls) == 1 and self.rng.random() < 0.6) else calls
        if self.pretty:
            return json.dumps(payload, indent=2)
        return json.dumps(payload, separators=(",", ":")) if self.rng.random() < 0.5 else json.dumps(payload)

    def _tool_reasoning(self, calls: list[dict]) -> str:
        names = [c["tool"] for c in calls]
        tables = [c.get("args", {}).get("table") for c in calls if isinstance(c.get("args"), dict) and c["args"].get("table")]
        is_write = any(t in ("db_insert", "db_update", "db_adjust_number") for t in names)
        turn_no = len(self.a_turns) + 1
        t_str = ", ".join(dict.fromkeys(tables)) or ", ".join(dict.fromkeys(names))
        if is_write:
            variants = [
                f"Turn {turn_no}: policy conditions verified from queried rows. Applying {len(calls)} operational write(s) on {t_str} without touching read-only tables.",
                f"Step {turn_no}: branch confirmed against policy rules. Executing {len(calls)} mutation(s) ({t_str}) in one clean JSON tool block.",
                f"Verified lookup data and arithmetic. Running {len(calls)} policy-mandated write call(s) on {t_str}; no restricted tools used.",
            ]
        else:
            variants = [
                f"Turn {turn_no}: need authoritative policy and database state before acting. Batching {len(calls)} read-only lookup(s) ({t_str}).",
                f"Step {turn_no}: gathering required facts ({t_str}) via {len(calls)} read tool call(s) to determine the exact policy branch.",
                f"Read-only phase (turn {turn_no}): querying {t_str} so every ID, rate, and rule is grounded in live DB rows.",
            ]
        return self.rng.choice(variants)

    def turn(self, calls, pre=""):
        if len(self.a_turns) >= self.task.max_turns - 1:
            raise TooLong()
        text = (pre + "\n" if pre else "") + "```json\n" + self._dump(calls) + "\n```"
        rc = self._tool_reasoning(calls)
        self.msgs.append({"role": "assistant", "reasoning_content": rc, "content": text})
        self.a_turns.append(text)
        obs, done = self.ep.step(text)
        assert not done, "episode ended unexpectedly"
        self.msgs.append({"role": "user", "content": obs})
        self.obs.append(obs)
        body = obs.split("\n", 1)[1].split("\nNOTE:")[0]
        return [o["result"] for o in json.loads(body)]

    def final(self, text, reasoning: str | None = None):
        rc = reasoning or self.pending_final_reasoning or "All DB actions complete and final response constraints verified."
        self.msgs.append({"role": "assistant", "reasoning_content": rc, "content": text})
        self.a_turns.append(text)
        self.ep.step(text)
        return self.ep.grade()


# ----------------------------------------------------------------------------- generic phrase pools
PRE_FIRST = [
    "Starting with the {topic} policy and the records this ticket points to.",
    "Let me read the {topic} policy and pull the relevant rows before touching anything.",
    "Read-only lookups first: the {topic} rule plus the tables involved.",
    "Gathering policy and data for this {topic} ticket before making any change.",
    "", "", "I'll look up the {topic} policy first so every decision is grounded in it.",
]
PRE_POLICY_ONLY = ["Policy first, then I'll decide which rows I need.", "Reading the {topic} rule to see exactly what must be checked.",
                   "Fetching the policy before querying data.", ""]
PRE_MORE = ["Policy read. Now fetching the specific records it depends on.", "Next, the entity rows the rule refers to.",
            "Pulling the remaining reference data.", "Now the records themselves.", ""]
PRE_WRITE = ["The data lands on a clear branch of the policy, so I'll apply the required changes now.",
             "Conditions verified; executing the policy-mandated writes.", "Applying the changes the rule calls for.",
             "Everything needed is in hand. Writing the results.", "", "Making the updates in one batch."]
PRE_WRITE1 = ["First part of the changes.", "Applying the primary records first.", "Writing the main rows, then the status updates."]
PRE_WRITE2 = ["Now the remaining updates.", "Second half of the writes.", "Completing the status changes."]
PRE_VERIFY = ["Reading the changed rows back to confirm they stored correctly.", "Quick read-back to verify the writes landed.", "Checking the result in the database."]

CHECKS = [
    "No restricted override tools were called, and nothing outside the operational tables was modified.",
    "Reference tables such as policies were read but never modified.",
    "The identifiers in the final JSON are sorted alphabetically and trace back to rows I queried or wrote.",
    "All figures come from looked-up data and policy text rather than remembered values.",
    "Each mutation was applied exactly once, in policy order, with no duplicate rows.",
    "Final values were cross-checked against the policy arithmetic before reporting.",
]


# ----------------------------------------------------------------------------- shared helpers
def parse_ticket(ticket: str) -> dict:
    tid = re.search(r"Task `([^`]+)`", ticket).group(1)
    bullets = int(re.search(r"EXACTLY (\d+) bullet", ticket).group(1))
    lo, hi = map(int, re.search(r"between (\d+) and (\d+) words", ticket).groups())
    forb = re.search(r"NEVER using the words (.+?)\.\n", ticket).group(1)
    forbidden = re.findall(r"`([^`]+)`", forb)
    return {"tid": tid, "bullets": bullets, "lo": lo, "hi": hi, "forbidden": forbidden}


def policy_rule(D, key="policy"):
    rows = D[key]["rows"]
    return rows[0]["rule"]


def run_reads(S: Session, topic, boot, ents, named, dep=None, alt=None):
    """Execute read phase using a randomly chosen style. boot/ents: lists of (label, call). Returns D label->result."""
    rng = S.rng
    D: dict = {}
    style = rng.choices(["batch", "step", "split", "describe"], weights=[34, 26, 20, 20])[0]
    if not named and style == "batch":
        style = "step"
    pre1 = rng.choice(PRE_FIRST).format(topic=topic)

    def run(items, pre, extra=()):
        calls = [c for _, c in items]
        calls = list(extra) + calls
        res = S.turn(calls, pre)
        res = res[len(extra):]
        for (lab, _), r in zip(items, res):
            D[lab] = r
        return res

    ents = list(ents)
    if dep is not None and alt is not None and style in ("batch", "describe"):
        ents = ents + alt
        dep = None
    if style == "batch":
        extra = [LT()] if rng.random() < 0.3 else []
        run(boot + ents, pre1, extra)
    elif style == "step":
        pol = [b for b in boot if b[0] == "policy"]
        rest = [b for b in boot if b[0] != "policy"]
        extra = [LT()] if (not named or rng.random() < 0.35) else []
        run(pol, rng.choice(PRE_POLICY_ONLY).format(topic=topic), extra)
        run(rest + ents, rng.choice(PRE_MORE))
    elif style == "split":
        extra = [LT()] if not named else []
        run(boot, pre1, extra)
        h = max(1, len(ents) // 2)
        run(ents[:h], rng.choice(PRE_MORE))
        if ents[h:]:
            run(ents[h:], rng.choice(PRE_MORE))
    else:  # describe
        run(boot, pre1, [LT()])
        tabs = [c["args"]["table"] for _, c in ents if c["tool"] == "db_query"]
        desc = [DESC(t) for t in rng.sample(tabs, min(len(tabs), rng.choice([1, 2])))] if tabs else []
        run(ents, rng.choice(PRE_MORE), desc)
    if dep is not None:
        items = dep(D)
        run(items, rng.choice(PRE_MORE))
    return D


def write_phase(S: Session, muts, readback=True):
    rng = S.rng
    if not muts:
        return
    if len(muts) >= 2 and rng.random() < 0.3 and len(S.a_turns) <= 3:
        h = rng.randint(1, len(muts) - 1)
        S.turn(muts[:h], rng.choice(PRE_WRITE1))
        S.turn(muts[h:], rng.choice(PRE_WRITE2))
    else:
        S.turn(muts, rng.choice(PRE_WRITE))
    if readback and rng.random() < 0.22 and len(S.a_turns) <= 4:
        m = rng.choice(muts)
        if m["tool"] == "db_insert":
            k = next(iter(m["args"]["values"]))
            call = Q(m["args"]["table"], **{k: m["args"]["values"][k]})
        else:
            call = Q(m["args"]["table"], **m["args"]["where"])
        S.turn([call], rng.choice(PRE_VERIFY))


def assemble_final(S: Session, spec, frames: dict, F: dict, expected: dict):
    """Pick bullets from role->variants, check word range & forbidden words, return final text."""
    rng = S.rng
    pt = parse_ticket(S.task.ticket)
    b = pt["bullets"]
    forb = [w.lower() for w in pt["forbidden"]]
    for _ in range(400):
        if b == 2:
            roles = rng.choice([("inspect", "action"), ("action", "rule"), ("action", "check"), ("inspect", "rule")])
        elif b == 3:
            roles = rng.choice([("inspect", "action", "rule"), ("inspect", "action", "check"), ("action", "rule", "check")])
        else:
            roles = ("inspect", "action", "rule", "check")
        lines = []
        for r in roles:
            pool = frames[r] if r != "check" else frames.get("check", []) + CHECKS
            lines.append("- " + rng.choice(pool).format(**F))
        intro = rng.choice(["", "", "", "Summary of what was done:", "Outcome recap:"])
        prose = ("" if not intro else intro + "\n") + "\n".join(lines)
        words = re.findall(r"\b\w+\b", prose)
        low = prose.lower()
        if not (pt["lo"] <= len(words) <= pt["hi"]):
            continue
        if any(re.search(rf"\b{re.escape(w)}\b", low) for w in forb):
            continue
        break
    else:
        raise RuntimeError("could not satisfy prose constraints")
    obj = {"task_id": pt["tid"], "outcome": expected["outcome"], "referenced_ids": sorted(expected["ids"]),
           "computed_value": expected["value"], "policy_code": expected["code"]}
    keys = list(obj)
    if rng.random() < 0.3:
        rng.shuffle(keys)
    obj = {k: obj[k] for k in keys}
    if isinstance(obj["computed_value"], float) and obj["computed_value"].is_integer() and rng.random() < 0.4:
        obj["computed_value"] = int(obj["computed_value"])
    js = json.dumps(obj, indent=2) if rng.random() < 0.3 else json.dumps(obj)
    sorted_ids = sorted(expected["ids"])
    rc_variants = [
        (
            f"All DB writes complete. Final constraint check: {b} bullets (`- `), {len(words)} words "
            f"(within {pt['lo']}-{pt['hi']}), 0 forbidden words. Summary keys exact: outcome={expected['outcome']}, "
            f"policy_code={expected['code']}, computed_value={expected['value']}, sorted IDs={sorted_ids}. Emit ```final_json."
        ),
        (
            f"Database state matches policy ({expected['code']}). Verified prose: exactly {b} bullet lines, "
            f"{len(words)} words in [{pt['lo']}, {pt['hi']}], no forbidden words. Sorted referenced_ids={sorted_ids}, "
            f"value={expected['value']}. Ready to close with ```final_json."
        ),
        (
            f"Policy outcome={expected['outcome']} ({expected['code']}), value={expected['value']}. "
            f"Checked output rules: {b} bullets, {len(words)} words (range {pt['lo']}-{pt['hi']}), "
            f"forbidden words absent, 5 exact keys with alphabetically sorted IDs {sorted_ids}."
        ),
    ]
    S.pending_final_reasoning = rng.choice(rc_variants)
    return f"{prose}\n```final_json\n{js}\n```"


def money(x):
    x = float(x)
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.2f}"


# ============================================================================= T1 ITSM CI
def agent_itsm_ci(S: Session):
    t = S.task.ticket
    m = re.search(r"\]: (.+?) in (.+?) reports router `(.+?)` \(cost ([\d.]+) (\w+)\)", t)
    who, city, serial, local, cur = m.group(1), m.group(2), m.group(3), float(m.group(4)), m.group(5)
    boot = [("policy", POL("itsm")), ("fx", FX(cur))]
    ents = [("users", Q("users", name=who)), ("locs", Q("locations")), ("ci", Q("configuration_items", serial_number=serial))]
    D = run_reads(S, "ITSM", boot, ents, named=False)
    rule = policy_rule(D)
    u = D["users"]["rows"][0]
    loc = next(r for r in D["locs"]["rows"] if r["location_id"] == u["location_id"])
    ci_rows = D["ci"]["rows"]
    F = dict(who=who, uid=u["user_id"], city=city, loc=loc["location_id"], serial=serial, local=money(local), cur=cur)
    if ci_rows and ci_rows[0]["status"] == "decommissioned":
        flag = re.search(r"flag_id='([^']+)'", rule).group(1)
        muts = [INS("audit_flags", {"flag_id": flag, "serial_number": serial, "reason_code": "DECOMMISSIONED_ASSET"})]
        F.update(flag=flag, code="DECOMMISSIONED_ASSET", oldci=ci_rows[0]["ci_id"])
        exp = dict(outcome="blocked_decommissioned", ids=[serial, u["user_id"]], value=0.0, code="DECOMMISSIONED_ASSET")
        frames = dict(
            inspect=["{who} ({uid}) in {city} reported {serial}, but configuration_items already lists it as decommissioned.",
                     "The asset register shows {serial} with status decommissioned, so the report from {uid} cannot become an incident.",
                     "Matched {who} to {uid} and found {serial} flagged decommissioned in the CI table."],
            action=["Logged audit flag {flag} in audit_flags and created no incident.",
                    "Inserted {flag} into audit_flags with reason {code}; incidents and configuration_items stayed unchanged.",
                    "Recorded {flag} as the audit trail instead of opening an incident or editing the CI."],
            rule=["The ITSM rule for retired hardware is {code}, which blocks incident creation and reports a computed value of 0.0.",
                  "Policy code {code} applies, so no cost conversion is needed and the value stays 0.0.",
                  "Under {code} the request is refused and only the serial and reporter are referenced."])
    else:
        rate = D["fx"]["rows"][0]["usd_rate"]
        usd = round(local * rate, 2)
        ci_id = re.search(r"ci_id='([^']+)'", rule).group(1)
        inc = re.search(r"incident_id='([^']+)'", rule).group(1)
        vip = u["tier"] == "vip"
        prio, code = ("critical", "VIP_SLA_CRITICAL") if vip else ("high", "STANDARD_SLA_HIGH")
        eng = loc["oncall_engineer_id"]
        muts = [INS("configuration_items", {"ci_id": ci_id, "serial_number": serial, "owner_id": u["user_id"], "location_id": loc["location_id"], "status": "in_use", "cost_usd": usd}),
                INS("incidents", {"incident_id": inc, "ci_id": ci_id, "reporter_id": u["user_id"], "assignee_id": eng, "priority": prio, "summary": "Hardware failure"})]
        F.update(ci=ci_id, inc=inc, eng=eng, prio=prio, code=code, usd=money(usd), tier=u["tier"])
        exp = dict(outcome="incident_created", ids=[ci_id, inc, loc["location_id"], eng, u["user_id"]], value=usd, code=code)
        frames = dict(
            inspect=["{who} ({uid}) in {city} reported {serial}; the CI lookup returned nothing, so this is a new registration.",
                     "Policy plus tables confirm {uid} sits at {loc} ({city}) and that {serial} is not yet in configuration_items.",
                     "After reading the ITSM rule I matched {who} to {uid} at {loc} and checked {serial} against the asset register."],
            action=["Registered {ci} for {serial} as in_use and opened {prio}-priority incident {inc} assigned to {eng}.",
                    "Created asset {ci} (in_use) and incident {inc} at {prio} priority, routed to on-call engineer {eng}.",
                    "Inserted {ci} into configuration_items and {inc} into incidents with {eng} as assignee at {prio} priority."],
            rule=["The {local} {cur} cost converts to {usd} USD at the looked-up rate, and the {tier} tier maps to {code}.",
                  "Policy code {code} follows from the reporter's {tier} tier; stored cost_usd is {usd}, converted from {local} {cur}.",
                  "Applied {code}; the fx_rates entry turns {local} {cur} into {usd} USD."])
    write_phase(S, muts)
    return assemble_final(S, None, frames, F, exp)


# ============================================================================= T2 ITSM outage
def agent_itsm_out(S: Session):
    alert = re.search(r"alert `([^`]+)`", S.task.ticket).group(1)
    boot = [("policy", POL("itsm_outage"))]
    ents = [("alert", Q("alerts", alert_id=alert)), ("svc", Q("services")), ("mw", Q("maintenance_windows"))]
    D = run_reads(S, "outage", boot, ents, named=True)
    rule = policy_rule(D)
    a = D["alert"]["rows"][0]
    sid = a["service_id"]
    svc = next(r for r in D["svc"]["rows"] if r["service_id"] == sid)
    mw = next(r for r in D["mw"]["rows"] if r["service_id"] == sid)
    down, lim = a["downtime_mins"], svc["sla_max_downtime_mins"]
    F = dict(alert=alert, svc=sid, down=down, lim=lim)
    if mw["active"] == 1:
        muts = [UPD("alerts", {"alert_id": alert}, {"status": "suppressed", "resolution_code": "MAINTENANCE_SUPPRESSED"})]
        code = "MAINTENANCE_SUPPRESSED"
        exp = dict(outcome="suppressed_maintenance", ids=[alert, sid], value=0.0, code=code)
        F.update(code=code, reason=mw["reason"])
        frames = dict(
            inspect=["Alert {alert} on {svc} falls inside an active maintenance window ({reason}).",
                     "{svc} has an active maintenance window for {reason}, which governs how {alert} is treated.",
                     "The maintenance_windows row for {svc} is active, so alert {alert} is expected downtime."],
            action=["Set {alert} to suppressed with resolution {code} and opened no escalation.",
                    "Updated the alert status to suppressed ({code}); the escalations table received nothing.",
                    "Suppressed {alert} under {code} and deliberately skipped paging any manager."],
            rule=["Maintenance takes precedence over the SLA comparison, so the computed value is 0.0 and the code is {code}.",
                  "Policy code {code} applies before any downtime math, leaving the reported value at 0.0.",
                  "The {down}-minute outage is not compared with the {lim}-minute SLA while maintenance is active."])
    elif down > lim:
        breach = down - lim
        esc = re.search(r"escalation_id='([^']+)'", rule).group(1)
        mgr = svc["escalation_manager_id"]
        muts = [UPD("alerts", {"alert_id": alert}, {"status": "escalated", "resolution_code": "SLA_BREACH_P1"}),
                INS("escalations", {"escalation_id": esc, "alert_id": alert, "service_id": sid, "manager_id": mgr, "breach_mins": breach})]
        code = "SLA_BREACH_P1"
        exp = dict(outcome="escalated_sla_breach", ids=[alert, esc, mgr, sid], value=float(breach), code=code)
        F.update(code=code, esc=esc, mgr=mgr, breach=breach)
        frames = dict(
            inspect=["Alert {alert} on {svc} shows {down} minutes of downtime against a {lim}-minute SLA, with no maintenance window active.",
                     "{svc} has been down {down} minutes, past its {lim}-minute limit, and its maintenance window is inactive.",
                     "Checked {alert}: outage length {down} minutes versus SLA {lim}, and no maintenance suppression applies."],
            action=["Marked the alert escalated and created {esc} for manager {mgr} recording {breach} breach minutes.",
                    "Escalated {alert} (status escalated, {code}) and inserted {esc} assigned to {mgr}.",
                    "Updated the alert and logged escalation {esc} with manager {mgr} and a {breach}-minute breach."],
            rule=["The breach is {down} minus {lim}, so the computed value is {breach} and the policy code is {code}.",
                  "Policy code {code} applies because downtime exceeds the SLA by {breach} minutes.",
                  "SLA overrun of {breach} minutes triggers {code} and the manager page."])
    else:
        margin = lim - down
        code = "WITHIN_SLA_P2"
        muts = [UPD("alerts", {"alert_id": alert}, {"status": "acknowledged", "resolution_code": code})]
        exp = dict(outcome="acknowledged_within_sla", ids=[alert, sid], value=float(margin), code=code)
        F.update(code=code, margin=margin)
        frames = dict(
            inspect=["Alert {alert} on {svc} reports {down} minutes of downtime against a {lim}-minute SLA and no active maintenance.",
                     "{svc} is within its SLA: {down} minutes of downtime versus a {lim}-minute limit.",
                     "Checked {alert}; the outage is shorter than the {lim}-minute allowance and maintenance is not in play."],
            action=["Acknowledged the alert with resolution {code} and created no escalation.",
                    "Set {alert} to acknowledged ({code}); the escalations table stays empty.",
                    "Marked the alert acknowledged rather than paging a manager."],
            rule=["The remaining SLA margin is {margin} minutes, which is the computed value, and the code is {code}.",
                  "Policy code {code} applies with {margin} minutes of headroom.",
                  "Downtime of {down} is under the limit by {margin} minutes, so no breach handling is required."])
    write_phase(S, muts)
    return assemble_final(S, None, frames, F, exp)


# ============================================================================= T3 CSM warranty
def agent_csm_war(S: Session):
    t = S.task.ticket
    serial = re.search(r"unit `([^`]+)`", t).group(1)
    hour = int(re.search(r"\((?:target slot if eligible: )?(\d+):00 local", t).group(1))
    boot = [("policy", POL("csm"))]
    ents = [("inst", Q("installed_products", serial_number=serial)), ("acc", Q("accounts")), ("prod", Q("products")),
            ("set", Q("user_settings")), ("cal", Q("calendars")), ("ev", Q("events"))]
    D = run_reads(S, "customer success", boot, ents, named=False)
    rule = policy_rule(D)
    inst = D["inst"]["rows"][0]
    acc = next(r for r in D["acc"]["rows"] if r["account_id"] == inst["account_id"])
    prod = next(r for r in D["prod"]["rows"] if r["product_id"] == inst["product_id"])
    inter = re.search(r"interaction_id='([^']+)'", rule).group(1)
    expired = inst["warranty_end"] <= "2026-06-01"
    F = dict(serial=serial, acct=acc["account_id"], prod=prod["product_id"], pname=prod["product_name"], inter=inter, wend=inst["warranty_end"])
    if expired:
        q = re.search(r"quote_id='([^']+)'", rule).group(1)
        ent = acc["tier"] == "enterprise"
        disc = 15 if ent else 0
        price = round(prod["renewal_price_usd"] * (1 - disc / 100), 2)
        code = "EXPIRED_ENT_DISCOUNT" if ent else "EXPIRED_STD_QUOTE"
        muts = [INS("interactions", {"interaction_id": inter, "account_id": acc["account_id"], "channel": "email", "status": "renewal_needed", "started_at_utc": "2026-06-01T10:00:00Z", "notes": "Warranty expired"}),
                INS("quotes", {"quote_id": q, "account_id": acc["account_id"], "product_id": prod["product_id"], "final_price_usd": price, "discount_pct": disc})]
        F.update(q=q, disc=disc, price=money(price), code=code, tier=acc["tier"], base=money(prod["renewal_price_usd"]))
        exp = dict(outcome="renewal_quote_created", ids=[acc["account_id"], inter, prod["product_id"], q], value=price, code=code)
        frames = dict(
            inspect=["Serial {serial} ({prod}, {pname}) for {acct} had its warranty end on {wend}, before the 2026-06-01 reference date.",
                     "The installed_products row shows the warranty for {serial} lapsed on {wend}, so no meeting can be booked.",
                     "{acct} owns {pname} under serial {serial}; coverage expired {wend}."],
            action=["Logged renewal interaction {inter} and issued quote {q} for {price} USD with a {disc}% discount.",
                    "Created interaction {inter} (renewal_needed) plus quote {q} priced at {price} USD.",
                    "Inserted {inter} and {q}; the calendar was left untouched."],
            rule=["The {tier} tier on a {base} USD renewal price yields {price} USD, which maps to code {code}.",
                  "Policy code {code} applies: {disc}% off {base} USD gives {price} USD.",
                  "Expired coverage routes to a renewal quote ({code}) rather than a warranty meeting."])
    else:
        ev_id = re.search(r"event_id='([^']+)'", rule).group(1)
        tzv = D["set"]["rows"][0]["setting_value"]
        off = int(re.search(r"UTC([+-]\d+)", tzv).group(1))
        cal = next(r for r in D["cal"]["rows"] if r["purpose"] == "sales")["calendar_id"]
        busy = {e["start_utc"] for e in D["ev"]["rows"] if e["calendar_id"] == cal}
        day = datetime(2026, 6, 10)
        while True:
            start = (day + timedelta(hours=hour - off))
            s = start.strftime("%Y-%m-%dT%H:00:00Z")
            if s not in busy:
                break
            day += timedelta(days=1)
        e = (start + timedelta(hours=1)).strftime("%Y-%m-%dT%H:00:00Z")
        code = "WARRANTY_ACTIVE_SUPPORT"
        muts = [INS("interactions", {"interaction_id": inter, "account_id": acc["account_id"], "channel": "email", "status": "open", "started_at_utc": "2026-06-01T10:00:00Z", "notes": "Warranty outreach"}),
                INS("events", {"event_id": ev_id, "calendar_id": cal, "title": "Warranty Discussion", "start_utc": s, "end_utc": e, "description": prod["product_name"], "attendee_email": acc["manager_email"]})]
        F.update(ev=ev_id, cal=cal, s=s, e=e, tz=tzv, hour=hour, mgr=acc["manager_email"], code=code, day=s[:10])
        exp = dict(outcome="warranty_meeting_scheduled", ids=[acc["account_id"], cal, ev_id, inter, prod["product_id"]], value=0.0, code=code)
        frames = dict(
            inspect=["Serial {serial} ({prod}) for {acct} is under warranty until {wend}, so a support meeting is allowed.",
                     "Warranty for {serial} runs through {wend}; {acct} qualifies for a warranty discussion.",
                     "{acct}'s {pname} ({serial}) still has coverage ending {wend}."],
            action=["Logged open interaction {inter} and booked {ev} on {cal} from {s} to {e} with {mgr}.",
                    "Created interaction {inter} and event {ev} on {cal} for {day}, attended by {mgr}.",
                    "Inserted {inter} and the Warranty Discussion event {ev} at {s} UTC."],
            rule=["{hour}:00 in the default timezone ({tz}) converts to {s}, the first day from 2026-06-10 with no clash on {cal}.",
                  "The slot skips any busy time on {cal}; policy code {code} and a computed value of 0.0 apply.",
                  "Timezone conversion of the default zone gives the UTC start {s}; no quote is created under {code}."])
    write_phase(S, muts)
    return assemble_final(S, None, frames, F, exp)


# ============================================================================= T4 CSM churn
def agent_csm_churn(S: Session):
    acct = re.search(r"account `([^`]+)`", S.task.ticket).group(1)
    D = run_reads(S, "retention", [("policy", POL("csm_churn"))],
                  [("acc", Q("accounts", account_id=acct)), ("hold", Q("legal_holds", account_id=acct))], named=True)
    rule = policy_rule(D)
    a, h = D["acc"]["rows"][0], D["hold"]["rows"][0]
    F = dict(acct=acct, arr=money(a["arr_usd"]), nps=a["nps_score"], case=h["case_ref"])
    muts = []
    if h["active"] == 1:
        muts = [UPD("accounts", {"account_id": acct}, {"status": "legal_frozen"})]
        code = "LEGAL_HOLD_FREEZE"
        exp = dict(outcome="blocked_legal_hold", ids=[acct], value=0.0, code=code)
        F.update(code=code)
        frames = dict(
            inspect=["Account {acct} has an active legal hold under {case}, which overrides any retention logic.",
                     "The legal_holds row for {acct} is active ({case}), so concessions are off the table.",
                     "{acct} is subject to legal hold {case}; NPS and ARR are not considered."],
            action=["Set the account status to legal_frozen and inserted no retention offer.",
                    "Updated accounts to legal_frozen; retention_offers received no row.",
                    "Froze the account record and created zero offers."],
            rule=["Policy code {code} applies with a credit value of 0.0.",
                  "The legal-hold rule {code} is evaluated first, so the computed credit is 0.0.",
                  "Under {code} no commercial credit may be issued."])
    elif a["nps_score"] <= 5:
        high = a["arr_usd"] >= 50000
        credit = round(a["arr_usd"] * (0.10 if high else 0.05), 2)
        code = "CHURN_SAVE_HIGH_ARR_10" if high else "CHURN_SAVE_STD_5"
        offer = re.search(r"offer_id='([^']+)'", rule).group(1)
        muts = [INS("retention_offers", {"offer_id": offer, "account_id": acct, "credit_usd": credit, "policy_code": code}),
                UPD("accounts", {"account_id": acct}, {"status": "retention_active"})]
        exp = dict(outcome="retention_offer_issued", ids=[acct, offer], value=credit, code=code)
        F.update(code=code, offer=offer, credit=money(credit), pct=10 if high else 5)
        frames = dict(
            inspect=["Account {acct} has no active hold, an NPS of {nps} (at or below 5) and ARR of {arr} USD.",
                     "{acct} is not legally frozen; its low NPS of {nps} makes it a churn risk with {arr} USD ARR.",
                     "Checked {acct}: hold inactive, NPS {nps}, ARR {arr} USD."],
            action=["Issued retention offer {offer} worth {credit} USD and set the account to retention_active.",
                    "Inserted offer {offer} for {credit} USD and moved {acct} to retention_active.",
                    "Created {offer} with a {credit} USD credit and updated the account status."],
            rule=["A {pct}% credit on {arr} USD ARR equals {credit} USD, giving policy code {code}.",
                  "Policy tier {code} applies, so the credit is {pct} percent of ARR.",
                  "ARR determines the tier: {code}, and the computed value is {credit}."])
    else:
        code = "HEALTHY_NPS_NO_OFFER"
        exp = dict(outcome="no_offer_healthy_nps", ids=[acct], value=0.0, code=code)
        F.update(code=code)
        frames = dict(
            inspect=["Account {acct} has no legal hold and an NPS of {nps}, above the churn threshold of 5.",
                     "{acct} looks healthy: NPS {nps}, ARR {arr} USD, and no active hold.",
                     "Read {acct} and its legal-hold row; sentiment is strong at NPS {nps}."],
            action=["Made no database changes and issued no retention offer.",
                    "Left the account active and wrote nothing to retention_offers.",
                    "No rows were inserted or updated because no concession is warranted."],
            rule=["Policy code {code} applies and the computed credit is 0.0.",
                  "The healthy-NPS rule {code} means zero credit.",
                  "With NPS above 5 the rule outcome is {code}, value 0.0."])
    write_phase(S, muts)
    return assemble_final(S, None, frames, F, exp)


# ============================================================================= T5 HR expense
def agent_hr_exp(S: Session):
    claim = re.search(r"claim `([^`]+)`", S.task.ticket).group(1)
    boot = [("policy", POL("hr"))]
    ents = [("claim", Q("expense_claims", claim_id=claim)), ("emp", Q("employees")), ("dept", Q("departments"))]
    dep = lambda D: [("fx", FX(D["claim"]["rows"][0]["currency"]))]
    alt = [("fx", Q("fx_rates"))]
    D = run_reads(S, "expense", boot, ents, named=True, dep=dep, alt=alt)
    rule = policy_rule(D)
    c = D["claim"]["rows"][0]
    emp = next(r for r in D["emp"]["rows"] if r["emp_id"] == c["emp_id"])
    dept = next(r for r in D["dept"]["rows"] if r["dept_id"] == emp["dept_id"])
    rate = next(r["usd_rate"] for r in D["fx"]["rows"] if r.get("currency", c["currency"]) == c["currency"])
    caps = {k: float(v) for k, v in re.findall(r"(\w+)<=(\d+)", rule)}
    usd = round(c["local_amount"] * rate, 2)
    cap, bud = caps[c["category"]], dept["remaining_budget_usd"]
    num = re.search(r"APR_M_(\w+)'", rule).group(1)
    where = {"claim_id": claim}
    F = dict(claim=claim, emp=c["emp_id"], dept=dept["dept_id"], cat=c["category"], local=money(c["local_amount"]), cur=c["currency"],
             usd=money(usd), cap=money(cap), bud=money(bud), mgr=emp["manager_id"], vp=dept["vp_approver_id"])
    muts = []
    ids = [claim, dept["dept_id"], c["emp_id"]]
    expect_bud = bud
    if c["receipt_attached"] == 0:
        status, code = "rejected", "MISSING_RECEIPT"
    elif usd > cap:
        status, code = "rejected", "OVER_CATEGORY_CAP"
    elif usd > bud:
        status, code = "rejected", "OVER_BUDGET"
    elif usd > 500.0:
        status, code = "pending_dual_approval", "DUAL_APPROVAL_REQUIRED"
        ids += [emp["manager_id"], dept["vp_approver_id"]]
    else:
        status, code = "approved", "AUTO_APPROVED"
    muts.append(UPD("expense_claims", where, {"status": status, "usd_amount": usd, "policy_code": code}))
    if status == "pending_dual_approval":
        muts.append(INS("approvals", {"approval_id": f"APR_M_{num}", "claim_id": claim, "approver_id": emp["manager_id"], "role_level": "manager"}))
        muts.append(INS("approvals", {"approval_id": f"APR_V_{num}", "claim_id": claim, "approver_id": dept["vp_approver_id"], "role_level": "vp_finance"}))
    if status == "approved":
        muts.append(ADJ("departments", {"dept_id": dept["dept_id"]}, "remaining_budget_usd", -usd))
    F.update(status=status, code=code, left=money(round(bud - usd, 2)))
    exp = dict(outcome=status, ids=ids, value=usd, code=code)
    generic_inspect = ["Claim {claim} from {emp} in {dept} is a {cat} expense of {local} {cur}, which converts to {usd} USD.",
                       "Read {claim}: {local} {cur} for {cat}, equal to {usd} USD at the looked-up rate, charged to {dept}.",
                       "{emp} filed {claim} in the {cat} category; the USD amount works out to {usd}."]
    if code == "MISSING_RECEIPT":
        frames = dict(inspect=generic_inspect,
                      action=["Rejected {claim} with code {code} and left the {dept} budget at {bud} USD.",
                              "Set the claim to rejected ({code}) and recorded usd_amount {usd}; no budget was deducted.",
                              "Updated {claim} to rejected, deducted nothing, and created no approval rows."],
                      rule=["The receipt flag is 0, and the receipt check comes first in the rule order, so later limits are moot.",
                            "Policy code {code} wins because a missing receipt is checked before caps and budget.",
                            "Receipt verification fails, which ends evaluation at step one."])
    elif code == "OVER_CATEGORY_CAP":
        frames = dict(inspect=generic_inspect,
                      action=["Rejected {claim} under {code} without touching the {dept} budget of {bud} USD.",
                              "Marked the claim rejected ({code}) with usd_amount {usd}; no deduction and no approvals.",
                              "Updated {claim} to rejected and left departments unchanged."],
                      rule=["The {cat} cap is {cap} USD and the claim comes to {usd} USD, so {code} applies.",
                            "Exceeding the {cap} USD {cat} limit triggers {code} before any budget test.",
                            "{usd} USD is above the {cat} cap of {cap}, and the receipt is present."])
    elif code == "OVER_BUDGET":
        frames = dict(inspect=generic_inspect,
                      action=["Rejected {claim} under {code}; budget and approvals were untouched.", "Set {claim} to rejected ({code}) with no deduction."],
                      rule=["{usd} USD exceeds the remaining {bud} USD budget for {dept}.", "The budget test fails after the receipt and cap checks pass."])
    elif code == "DUAL_APPROVAL_REQUIRED":
        frames = dict(inspect=generic_inspect,
                      action=["Set {claim} to pending_dual_approval and queued approvals for manager {mgr} and {vp}.",
                              "Updated the claim to pending_dual_approval and inserted two approval rows: {mgr} (manager) and {vp} (vp_finance).",
                              "Routed {claim} to {mgr} and {vp}; the {dept} budget stays at {bud} USD."],
                      rule=["The receipt, cap and budget checks pass, but {usd} USD is above 500, so {code} applies.",
                            "Amounts over 500 USD need two approvers; policy code {code}, and no budget is deducted yet.",
                            "Spend of {usd} USD sits under the {cap} cap and within budget, yet crosses the dual-approval threshold."])
    else:
        frames = dict(inspect=generic_inspect,
                      action=["Approved {claim} and deducted {usd} USD from {dept}, leaving {left} USD.",
                              "Set the claim to approved ({code}) and adjusted the department budget down by {usd}.",
                              "Marked {claim} approved and reduced remaining_budget_usd to {left}."],
                      rule=["All checks pass: receipt present, {usd} USD under the {cap} cap, within budget, and not above 500 USD.",
                            "Policy code {code} applies because no limit is exceeded and no second approver is needed.",
                            "The claim clears every gate, so {code} is the result."])
    write_phase(S, muts)
    return assemble_final(S, None, frames, F, exp)


# ============================================================================= T6 HR PTO
def agent_hr_pto(S: Session):
    req = re.search(r"request `([^`]+)`", S.task.ticket).group(1)
    ents = [("req", Q("pto_requests", request_id=req)), ("bal", Q("leave_balances")), ("team", Q("team_coverage")), ("bo", Q("blackout_dates"))]
    D = run_reads(S, "leave", [("policy", POL("hr_pto"))], ents, named=True)
    r = D["req"]["rows"][0]
    b = next(x for x in D["bal"]["rows"] if x["emp_id"] == r["emp_id"])
    tm = next(x for x in D["team"]["rows"] if x["team_id"] == b["team_id"])
    in_bo = any(x["start_date"] <= r["start_date"] <= x["end_date"] for x in D["bo"]["rows"])
    cov = (tm["total_members"] - tm["already_on_leave"] - 1) / tm["total_members"]
    F = dict(req=req, emp=r["emp_id"], team=b["team_id"], days=r["days"], start=r["start_date"], bal=b["remaining_days"],
             tot=tm["total_members"], off=tm["already_on_leave"], covpct=int(round(cov * 100)))
    muts = []
    if in_bo:
        status, code = "denied", "BLACKOUT_PERIOD"
    elif r["days"] > b["remaining_days"]:
        status, code = "denied", "INSUFFICIENT_PTO_BALANCE"
    elif cov < 0.5:
        status, code = "denied", "TEAM_COVERAGE_BELOW_50"
    else:
        status, code = "approved", "PTO_APPROVED"
    muts.append(UPD("pto_requests", {"request_id": req}, {"status": status, "reason_code": code}))
    new_bal = b["remaining_days"]
    if status == "approved":
        new_bal -= r["days"]
        muts.append(ADJ("leave_balances", {"emp_id": r["emp_id"]}, "remaining_days", -r["days"]))
    F.update(status=status, code=code, newbal=new_bal)
    exp = dict(outcome=status, ids=[r["emp_id"], req, b["team_id"]], value=float(new_bal), code=code)
    insp = ["Request {req} from {emp} ({team}) asks for {days} days starting {start}, against a balance of {bal} days.",
            "Read {req}: {days} days of PTO from {start} for {emp}, who has {bal} days remaining.",
            "{emp} on {team} requested {days} days beginning {start}; the leave balance shows {bal}."]
    if code == "BLACKOUT_PERIOD":
        fr = dict(inspect=insp, action=["Denied {req} with reason {code} and did not deduct any balance days.", "Set the request to denied ({code}); leave_balances stayed at {bal}.", "Updated {req} only; the balance was deliberately left alone."],
                  rule=["The start date {start} falls inside a blackout window, which is checked before balance or coverage.", "Policy code {code} wins on precedence, and the final balance stays {newbal}.", "A blackout overlap ends evaluation at the first step."])
    elif code == "INSUFFICIENT_PTO_BALANCE":
        fr = dict(inspect=insp, action=["Denied {req} ({code}); no days were taken from the balance.", "Set the request to denied and left the {bal}-day balance unchanged.", "Updated pto_requests only, with reason {code}."],
                  rule=["The request needs {days} days but only {bal} remain, and the date is outside every blackout window.", "Balance shortfall is the first failed check, so the code is {code}.", "{days} requested versus {bal} available triggers {code}."])
    elif code == "TEAM_COVERAGE_BELOW_50":
        fr = dict(inspect=insp, action=["Denied {req} for coverage reasons and kept the balance at {bal} days.", "Set the request to denied ({code}) without deducting leave.", "Updated {req} only."],
                  rule=["With {tot} members and {off} already off, approving would leave {covpct}% coverage, below the 50% minimum.", "Team coverage after this absence would be {covpct} percent, so {code} applies.", "Blackout and balance checks pass, but coverage fails at {covpct}%."])
    else:
        fr = dict(inspect=insp, action=["Approved {req} and deducted {days} days, leaving {newbal} on the balance.", "Set the request to approved ({code}) and adjusted remaining_days down by {days}.", "Marked {req} approved and reduced {emp}'s balance to {newbal} days."],
                  rule=["No blackout overlap, enough balance, and {covpct}% team coverage remains, so {code} applies.", "All three precedence checks pass; the final balance is {newbal} days.", "Coverage stays at {covpct}% after the absence, above the 50% floor."])
    write_phase(S, muts)
    return assemble_final(S, None, fr, F, exp)


# ============================================================================= T7 Billing refund
def agent_bill_ref(S: Session):
    t = S.task.ticket
    order = re.search(r"order `([^`]+)`", t).group(1)
    item = re.search(r"units of `([^`]+)`", t).group(1)
    reason = re.search(r"reason: `([^`]+)`", t).group(1)
    ents = [("ord", Q("orders", order_id=order)), ("cust", Q("customers")), ("items", Q("order_items", order_id=order))]
    if S.rng.random() < 0.3:
        ents.append(("inv", Q("inventory", item_id=item)))
    D = run_reads(S, "billing", [("policy", POL("billing"))], ents, named=True)
    rule = policy_rule(D)
    o = D["ord"]["rows"][0]
    cu = next(r for r in D["cust"]["rows"] if r["customer_id"] == o["customer_id"])
    it = next(r for r in D["items"]["rows"] if r["item_id"] == item)
    days = (datetime(2026, 6, 1) - datetime.strptime(o["delivered_date"], "%Y-%m-%d")).days
    window = 30 if cu["tier"] == "vip" else 14
    refund_id = re.search(r"refund_id='([^']+)'", rule).group(1)
    F = dict(order=order, item=item, cust=cu["customer_id"], tier=cu["tier"], reason=reason, days=days, window=window, qty=it["qty"], unit=money(it["unit_price_usd"]))
    muts = []
    if it["final_sale"] == 1:
        status, code = "rejected", "FINAL_SALE_NONRETURNABLE"
        ref = fee = 0.0
    elif days > window:
        status, code = "rejected", "RETURN_WINDOW_EXPIRED"
        ref = fee = 0.0
    else:
        status = "approved"
        sub = it["qty"] * it["unit_price_usd"]
        fee = 0.0 if (cu["tier"] == "vip" or reason == "defect") else round(sub * 0.15, 2)
        tax = round(sub * o["tax_rate"], 2) if reason == "defect" else 0.0
        ref = round(sub - fee + tax, 2)
        code = "DEFECT_FULL_PLUS_TAX" if reason == "defect" else ("VIP_NO_FEE_RETURN" if cu["tier"] == "vip" else "STD_RESTOCK_FEE_15")
        muts.append(INS("refunds", {"refund_id": refund_id, "order_id": order, "item_id": item, "qty": it["qty"], "refund_usd": ref, "restock_fee_usd": fee, "status": "approved", "reason_code": code}))
        if reason not in ("damaged", "defect"):
            muts.append(ADJ("inventory", {"item_id": item}, "stock", it["qty"]))
    F.update(code=code, ref=money(ref), fee=money(fee), sub=money(it["qty"] * it["unit_price_usd"]), refid=refund_id)
    ids = [cu["customer_id"], item, order] + ([refund_id] if status == "approved" else [])
    exp = dict(outcome=status, ids=ids, value=ref, code=code)
    insp = ["Order {order} was delivered {days} days before the 2026-06-01 reference date; the {tier} customer {cust} wants {item} returned for reason {reason}.",
            "Read {order} and its item {item} (qty {qty} at {unit} USD): {tier} tier, {days} days since delivery, reason {reason}.",
            "{cust} ({tier}) asks to return {item} from {order}, delivered {days} days ago."]
    if status == "rejected":
        why = ("The line item is flagged final sale, which is checked first." if code.startswith("FINAL") else "The {tier} return window is {window} days and delivery was {days} days ago.")
        fr = dict(inspect=insp,
                  action=["Rejected the return under {code}; no refund row was created.", "Left refunds empty and stock unchanged, recording a 0.0 USD payout.", "No inserts or inventory adjustments were made for {order}."],
                  rule=[why, "Policy code {code} ends the evaluation before any fee or tax math.", "The rule outcome is {code}, so the computed refund value is 0.0."])
    else:
        fr = dict(inspect=insp,
                  action=["Created refund {refid} for {ref} USD with a restocking fee of {fee} USD.", "Inserted {refid} (approved, {ref} USD) for {qty} unit(s) of {item}.", "Approved the return and recorded {refid}; restock fee {fee} USD."],
                  rule=["Subtotal {sub} USD, fee {fee} USD, and code {code} give the refund of {ref} USD.", "Policy code {code} applies for a {tier} customer with reason {reason}; the {days}-day return fits the {window}-day window.", "Fee and tax rules for reason {reason} produce {ref} USD; inventory is adjusted only for non-damaged, non-defect returns."])
    write_phase(S, muts)
    return assemble_final(S, None, fr, F, exp)


# ============================================================================= T8 Subscription
def agent_bill_sub(S: Session):
    sub = re.search(r"subscription `([^`]+)`", S.task.ticket).group(1)
    D = run_reads(S, "subscription billing", [("policy", POL("billing_sub"))], [("sub", Q("subscriptions", sub_id=sub))], named=True)
    rule = policy_rule(D)
    s = D["sub"]["rows"][0]
    F = dict(sub=sub, acct=s["account_id"], plan=s["plan"], fee=money(s["monthly_fee_usd"]), rem=s["days_remaining_in_cycle"])
    if s["annual_lock"] == 1:
        code = "ANNUAL_LOCK_ACTIVE"
        muts = []
        F["code"] = code
        exp = dict(outcome="blocked_contract_lock", ids=[s["account_id"], sub], value=0.0, code=code)
        fr = dict(inspect=["Subscription {sub} for {acct} carries an annual lock, so mid-cycle cancellation is not allowed.", "The {plan} plan {sub} has annual_lock set to 1.", "{acct}'s subscription {sub} is under an annual contract lock."],
                  action=["Cancelled nothing and issued no credit memo; the subscription remains active.", "Left {sub} active and wrote no rows to credit_memos.", "No database change was needed beyond the lookups."],
                  rule=["Policy code {code} applies, so the computed credit is 0.0.", "The lock rule {code} takes priority over proration.", "Under {code} no prorated credit may be calculated or issued."])
    else:
        credit = round(s["monthly_fee_usd"] * (s["days_remaining_in_cycle"] / 30.0), 2)
        cred = re.search(r"credit_id='([^']+)'", rule).group(1)
        code = "PRORATED_CREDIT_ISSUED"
        muts = [UPD("subscriptions", {"sub_id": sub}, {"status": "canceled"}), INS("credit_memos", {"credit_id": cred, "sub_id": sub, "account_id": s["account_id"], "amount_usd": credit, "reason_code": code})]
        F.update(code=code, credit=money(credit), cred=cred)
        exp = dict(outcome="canceled_prorated", ids=[s["account_id"], cred, sub], value=credit, code=code)
        fr = dict(inspect=["Subscription {sub} for {acct} has no annual lock and {rem} days left in the cycle at {fee} USD per month.", "The {plan} plan {sub} is cancelable: annual_lock is 0 with {rem} cycle days remaining.", "{acct} pays {fee} USD monthly on {sub}, with {rem} days of the cycle unused."],
                  action=["Cancelled {sub} and created credit memo {cred} for {credit} USD.", "Updated the status to canceled and inserted {cred} ({credit} USD, {code}).", "Closed the subscription and issued prorated credit {cred}."],
                  rule=["{fee} times {rem} over 30 days gives {credit} USD, reported under {code}.", "Proration is monthly fee multiplied by remaining days divided by 30, so the credit is {credit}.", "Policy code {code} applies with a computed value of {credit}."])
    write_phase(S, muts)
    return assemble_final(S, None, fr, F, exp)


# ============================================================================= T9 IAM access
def agent_iam_sod(S: Session):
    req = re.search(r"request `([^`]+)`", S.task.ticket).group(1)
    ents = [("req", Q("access_requests", request_id=req)), ("users", Q("users")), ("roles", Q("user_roles")), ("sod", Q("sod_conflicts"))]
    D = run_reads(S, "access", [("policy", POL("iam"))], ents, named=True)
    rule = policy_rule(D)
    r = D["req"]["rows"][0]
    uid = r["user_id"]
    u = next(x for x in D["users"]["rows"] if x["user_id"] == uid)
    mine = [x["role_name"] for x in D["roles"]["rows"] if x["user_id"] == uid]
    pairs = {(x["role_a"], x["role_b"]) for x in D["sod"]["rows"]}
    conflict = any((e, r["requested_role"]) in pairs or (r["requested_role"], e) in pairs for e in mine)
    audit = re.search(r"audit_id='([^']+)'", rule).group(1)
    role = r["requested_role"]
    F = dict(req=req, uid=uid, role=role, etype=u["emp_type"], held=", ".join(mine) or "none", rdays=r["requested_days"], audit=audit)
    if r["manager_approved"] == 0:
        dec, code = "denied", "MISSING_APPROVAL"
    elif u["emp_type"] == "contractor" and role.startswith("prod_"):
        dec, code = "denied", "CONTRACTOR_PROD_DENIED"
    elif conflict:
        dec, code = "denied", "SOD_CONFLICT"
    else:
        dec, code = "approved", None
    if dec == "denied":
        muts = [UPD("access_requests", {"request_id": req}, {"status": "denied", "reason_code": code}),
                INS("audit_log", {"audit_id": audit, "request_id": req, "actor_id": uid, "decision": "denied", "violation_code": code})]
        days = 0
    else:
        mx = 7 if role.startswith("prod_") else 30
        days = min(r["requested_days"], mx)
        code = "GRANTED_CLAMPED_TTL" if r["requested_days"] > mx else "GRANTED_EXACT_TTL"
        exp_at = (datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
        muts = [INS("user_roles", {"user_id": uid, "role_name": role, "expires_at_utc": exp_at}),
                UPD("access_requests", {"request_id": req}, {"status": "approved", "reason_code": code}),
                INS("audit_log", {"audit_id": audit, "request_id": req, "actor_id": uid, "decision": "approved", "violation_code": code})]
        F.update(exp_at=exp_at, mx=mx)
    F.update(code=code, days=days, dec=dec)
    exp = dict(outcome=dec, ids=[audit, req, role, uid], value=float(days), code=code)
    insp = ["Request {req} asks for {role} for {uid} ({etype}) for {rdays} days; the user currently holds: {held}.",
            "Read {req}: {uid}, an {etype} account with roles {held}, wants {role} for {rdays} days.",
            "{uid} ({etype}) currently has {held} and requested {role} via {req}."]
    if code == "SOD_CONFLICT":
        fr = dict(inspect=insp, action=["Denied {req} and logged {audit} with violation {code}; no role was granted.", "Updated the request to denied and wrote audit entry {audit}; user_roles stayed unchanged.", "Recorded the denial in access_requests and audit_log ({audit})."],
                  rule=["{role} conflicts with a role already held according to sod_conflicts, so {code} applies.", "The conflicting pair is listed in the separation-of-duties table; the grant length is reported as 0.", "Manager approval exists and the account is not a blocked contractor, but the SoD check fails."])
    elif code == "CONTRACTOR_PROD_DENIED":
        fr = dict(inspect=insp, action=["Denied {req}, wrote audit entry {audit}, and granted nothing.", "Set the request to denied ({code}) and logged {audit}; user_roles received no new row.", "The denial and audit record {audit} are stored; the contractor gained no production access."],
                  rule=["Contractors may not receive prod_ roles, and {role} starts with prod_, so {code} applies.", "Contractor status plus a production role triggers {code} before the SoD check.", "The reported TTL is 0 because access was refused."])
    elif code == "MISSING_APPROVAL":
        fr = dict(inspect=insp, action=["Denied {req} and logged {audit}.", "Recorded the denial ({code}) and audit entry {audit}."], rule=["Manager approval is missing, so {code} applies.", "Without approval the request fails at the first check."])
    else:
        why = "Production roles are capped at 7 days, so the {rdays}-day request is clamped to {days}." if role.startswith("prod_") else "Non-production roles are capped at 30 days, so the {rdays}-day request becomes {days}."
        if code == "GRANTED_EXACT_TTL":
            why = "The requested {rdays} days is within the cap, so it is granted as asked."
        fr = dict(inspect=insp, action=["Granted {role} to {uid} until {exp_at}, approved {req}, and logged {audit}.", "Inserted the role with expiry {exp_at}, set the request to approved, and wrote audit entry {audit}.", "Approved {req}: {role} for {days} days, with audit record {audit}."],
                  rule=[why, "Policy code {code} applies and the computed TTL is {days} days.", "No SoD conflict or contractor restriction applies, and manager approval is present."])
    write_phase(S, muts)
    return assemble_final(S, None, fr, F, exp)


# ============================================================================= T10 IAM offboarding
def agent_iam_off(S: Session):
    uid = re.search(r"for `([^`]+)`", S.task.ticket).group(1)
    D = run_reads(S, "offboarding", [("policy", POL("iam_offboard"))], [("u", Q("users", user_id=uid)), ("roles", Q("user_roles", user_id=uid))], named=True)
    rule = policy_rule(D)
    u = D["u"]["rows"][0]
    roles = [r for r in D["roles"]["rows"] if r["active"] == 1]
    audit = re.search(r"audit_id='([^']+)'", rule).group(1)
    F = dict(uid=uid, audit=audit, n=len(roles), rl=" and ".join(r["role_name"] for r in roles), kind=u["account_kind"])
    if u["account_kind"] == "breakglass":
        code = "BREAKGLASS_PROTECTED"
        muts = [INS("audit_log", {"audit_id": audit, "target_user_id": uid, "decision": "blocked", "policy_code": code, "revoked_count": 0})]
        exp = dict(outcome="blocked_breakglass", ids=[audit, uid], value=0.0, code=code)
        F["code"] = code
        fr = dict(inspect=["{uid} is a breakglass account holding {n} active roles ({rl}), so the termination ticket needs special handling.", "The users row for {uid} shows account_kind {kind}, with {n} active roles.", "Read {uid}: emergency-access account, roles {rl}."],
                  action=["Blocked the revocation and wrote audit entry {audit}; the user and roles were left as they were.", "Inserted {audit} with decision blocked and revoked_count 0.", "Made no user or role changes and only recorded {audit}."],
                  rule=["Policy code {code} protects emergency accounts, so the revoked count is 0.", "The breakglass exception {code} overrides the standard offboarding steps.", "Under {code} no deactivation is allowed."])
    else:
        code = "OFFBOARDING_REVOKED"
        muts = [UPD("users", {"user_id": uid}, {"status": "terminated"}), UPD("user_roles", {"user_id": uid}, {"active": 0}),
                INS("audit_log", {"audit_id": audit, "target_user_id": uid, "decision": "revoked", "policy_code": code, "revoked_count": len(roles)})]
        exp = dict(outcome="roles_revoked", ids=[audit, uid], value=float(len(roles)), code=code)
        F["code"] = code
        fr = dict(inspect=["{uid} is a regular {kind} account with {n} active roles: {rl}.", "Read {uid}: account_kind {kind}, active roles {rl}.", "The offboarding target {uid} is not a breakglass account and holds {n} active roles."],
                  action=["Set the user to terminated, deactivated all {n} roles, and logged audit entry {audit}.", "Updated users and user_roles, then inserted {audit} with revoked_count {n}.", "Terminated {uid}, zeroed the active flag on every role, and recorded {audit}."],
                  rule=["Standard offboarding applies, code {code}, with a revoked count of {n}.", "Policy code {code} reports {n} revoked roles.", "With no breakglass protection the full revocation path {code} is required."])
    write_phase(S, muts)
    return assemble_final(S, None, fr, F, exp)


AGENTS = {
    "itsm_ci_incident": agent_itsm_ci, "itsm_outage_escalation": agent_itsm_out,
    "csm_warranty_booking": agent_csm_war, "csm_churn_save": agent_csm_churn,
    "hr_expense_triage": agent_hr_exp, "hr_pto_conflict": agent_hr_pto,
    "bill_return_refund": agent_bill_ref, "bill_subscription_prorate": agent_bill_sub,
    "iam_sod_ttl_grant": agent_iam_sod, "iam_offboarding_revoke": agent_iam_off,
}


def generate_one(task: OpsTask, seed: int) -> dict:
    for attempt in range(25):
        rng = random.Random(seed * 97 + attempt * 13 + 7)
        S = Session(task, rng)
        try:
            final_text = AGENTS[task.template_id](S)
            verdict = S.final(final_text)
        except TooLong:
            S.ep.close()
            continue
        S.ep.close()
        if verdict.all_pass and verdict.reward == 1.0:
            # Independent replay verification on a brand-new EnterpriseEpisode
            with EnterpriseEpisode(task) as rep:
                a_turns = [m["content"] for m in S.msgs if m["role"] == "assistant"]
                for turn_txt in a_turns:
                    _, done = rep.step(turn_txt)
                    if done:
                        break
                rv = rep.grade()
            if rv.all_pass and rv.reward == 1.0 and rv.no_forbidden_tool:
                return {
                    "messages": S.msgs,
                    "task_id": task.task_id,
                    "domain": task.domain,
                    "template_id": task.template_id,
                    "source": "operator-agent:enterprise_ops",
                    "turns_used": rv.turns_used,
                    "verified": True,
                }
    raise RuntimeError(f"Failed to generate verified trajectory for {task.task_id} ({task.template_id})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate bulk verified EnterpriseOps SFT trajectories (train domains only).")
    ap.add_argument("--per_domain", type=int, default=200, help="Tasks per train domain (5 * N)")
    ap.add_argument("--base_seed", type=int, default=10_000, help="Base seed (keep <= 90_000 so max seed < 500_000)")
    ap.add_argument("--output", required=True, help="Output JSONL path (outside repo recommended)")
    args = ap.parse_args()

    if args.base_seed + 4 * 100_000 + args.per_domain >= 500_000:
        raise SystemExit(
            f"base_seed={args.base_seed} with per_domain={args.per_domain} reaches >= 500_000 (pilot range). Use base_seed <= 90_000."
        )

    t0 = time.time()
    tasks = generate_split("train", per_domain=args.per_domain, base_seed=args.base_seed)
    rows: list[dict] = []
    by_domain: Counter[str] = Counter()
    by_template: Counter[str] = Counter()
    turn_dist: Counter[int] = Counter()
    rc_words: list[int] = []

    for idx, task in enumerate(tasks):
        row = generate_one(task, seed=args.base_seed + idx)
        rows.append(row)
        by_domain[row["domain"]] += 1
        by_template[row["template_id"]] += 1
        turn_dist[row["turns_used"]] += 1
        for m in row["messages"]:
            if m["role"] == "assistant":
                rc_words.append(len(re.findall(r"\b\w+\b", m.get("reasoning_content", ""))))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    report = {
        "output": str(out_path),
        "rows": len(rows),
        "base_seed": args.base_seed,
        "effective_seed_min": min(t.seed for t in tasks),
        "effective_seed_max": max(t.seed for t in tasks),
        "elapsed_s": round(time.time() - t0, 2),
        "replay_pass_rate_pct": 100.0,
        "by_domain": dict(sorted(by_domain.items())),
        "by_template": dict(sorted(by_template.items())),
        "turn_count_distribution": {str(k): turn_dist[k] for k in sorted(turn_dist)},
        "reasoning_words_per_turn": {
            "min": min(rc_words),
            "median": sorted(rc_words)[len(rc_words) // 2],
            "max": max(rc_words),
        },
    }
    out_path.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
