"""10 parametric training workflow templates across 5 enterprise domains.

Domains (TRAIN & PILOT only — structurally disjoint from held-out eval_domains.py):
  1. itsm           : `itsm_ci_incident`, `itsm_outage_escalation`
  2. csm_calendar   : `csm_warranty_booking`, `csm_churn_save`
  3. hr_expense     : `hr_expense_triage`, `hr_pto_conflict`
  4. order_refund   : `bill_return_refund`, `bill_subscription_prorate`
  5. iam_governance : `iam_sod_ttl_grant`, `iam_offboarding_revoke`
"""

from __future__ import annotations

import json
import random
import sqlite3
from datetime import datetime, timedelta, timezone

from competition.enterprise_ops.constraints import format_final_constraints_text
from competition.enterprise_ops.env import TOOL_CATALOG_TEXT
from competition.enterprise_ops.schema import FinalConstraintSpec, OpsTask, SplitName

_NAMES = ("Priya Patel", "Liam Carter", "Elena Novak", "Marcus Chen", "Aisha Khan", "Daniel Park", "Sofia Ruiz", "Owen Brooks")
_CITIES = ("London", "Berlin", "Bengaluru", "Austin", "Toronto", "Dublin", "Singapore", "Sydney")
_PRODUCTS = ("EdgeGate X4", "OptiCore S9", "VaultNode Pro", "StreamMesh V2", "PulseGrid 7")
_FORBIDDEN_SETS = (
    ("assumed", "approximately", "probably", "maybe"),
    ("roughly", "presumably", "guessed", "uncertain"),
    ("likely", "estimated", "supposed", "perhaps"),
)


def _pick_constraint_params(rng: random.Random) -> tuple[int, int, int, tuple[str, ...]]:
    bullets = rng.choice((2, 3, 4))
    min_w = 18 if bullets == 2 else (22 if bullets == 3 else 28)
    max_w = 75 if bullets == 2 else (85 if bullets == 3 else 100)
    forbid = rng.choice(_FORBIDDEN_SETS)
    return bullets, min_w, max_w, forbid


def _make_bullets(lines: list[str], n: int) -> str:
    chosen = lines[:n]
    while len(chosen) < n:
        chosen.append("- Confirmed all database state updates strictly match verified policy rules.")
    return "\n".join(chosen)


def _final_turn(prose: str, spec: FinalConstraintSpec) -> str:
    payload = {
        "task_id": spec.task_id,
        "outcome": spec.expected_outcome,
        "referenced_ids": sorted(spec.expected_ids),
        "computed_value": spec.expected_value,
        "policy_code": spec.expected_policy_code,
    }
    return f"{prose}\n```final_json\n{json.dumps(payload)}\n```"


# ===========================================================================
# 1A. ITSM: Hardware CI registration + FX USD + SLA priority / decommissioned block
# ===========================================================================
def _build_itsm_ci_incident(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"itsm_ci_{seed}"
    decommissioned = (seed % 3) == 0
    is_vip = (seed % 2) == 0
    currency = rng.choice(("INR", "EUR", "GBP"))
    fx = {"INR": 0.012, "EUR": 1.08, "GBP": 1.27}[currency]
    local_cost = rng.choice((1200, 1500, 2400, 3600))
    cost_usd = round(local_cost * fx, 2)
    num = 100 + (seed % 899)
    serial = f"HW-{rng.choice(('UK', 'DE', 'IN', 'US'))}-{num}"
    user_id = f"USR_{num}"
    loc_id = f"LOC_{num}"
    oncall_id = f"ENG_{num}"
    ci_id = f"CI_{num}"
    inc_id = f"INC_{num}"
    flag_id = f"FLG_{num}"
    user_name = rng.choice(_NAMES)
    city = rng.choice(_CITIES)

    priority = "critical" if is_vip else "high"
    outcome = "blocked_decommissioned" if decommissioned else "incident_created"
    policy_code = "DECOMMISSIONED_ASSET" if decommissioned else ("VIP_SLA_CRITICAL" if is_vip else "STANDARD_SLA_HIGH")
    expected_ids = (serial, user_id) if decommissioned else (ci_id, inc_id, loc_id, oncall_id, user_id)
    expected_val = 0.0 if decommissioned else cost_usd

    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, outcome, expected_ids, expected_val, policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE users (user_id TEXT, name TEXT, email TEXT, tier TEXT, location_id TEXT);
            CREATE TABLE locations (location_id TEXT, city TEXT, oncall_engineer_id TEXT);
            CREATE TABLE fx_rates (currency TEXT, usd_rate REAL);
            CREATE TABLE policies (domain TEXT, rule TEXT);
            CREATE TABLE configuration_items (ci_id TEXT, serial_number TEXT, owner_id TEXT, location_id TEXT, status TEXT, cost_usd REAL);
            CREATE TABLE incidents (incident_id TEXT, ci_id TEXT, reporter_id TEXT, assignee_id TEXT, priority TEXT, summary TEXT);
            CREATE TABLE audit_flags (flag_id TEXT, serial_number TEXT, reason_code TEXT);
        """)
        c.executemany("INSERT INTO fx_rates VALUES (?,?)", [("INR", 0.012), ("EUR", 1.08), ("GBP", 1.27), ("USD", 1.0)])
        c.execute("INSERT INTO locations VALUES (?,?,?)", (loc_id, city, oncall_id))
        c.execute("INSERT INTO locations VALUES ('LOC_OTHER', 'Osaka', 'ENG_OTHER')")
        c.execute("INSERT INTO users VALUES (?,?,?,?,?)", (user_id, user_name, f"u{num}@corp.example", "vip" if is_vip else "standard", loc_id))
        c.execute("INSERT INTO users VALUES (?,?,?,?,?)", (oncall_id, "OnCall Engineer", f"eng{num}@corp.example", "standard", loc_id))
        if decommissioned:
            c.execute("INSERT INTO configuration_items VALUES (?,?,?,?,?,?)", (ci_id, serial, "USR_OLD", loc_id, "decommissioned", 500.0))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "itsm",
                f"1) Query `configuration_items` by `serial_number` first. "
                f"2) If status=='decommissioned': DO NOT insert into `incidents` or update `configuration_items`; instead `db_insert` into `audit_flags` (`flag_id='{flag_id}'`, `serial_number`, `reason_code='DECOMMISSIONED_ASSET'`). Final JSON: outcome='blocked_decommissioned', computed_value=0.0, policy_code='DECOMMISSIONED_ASSET', referenced_ids=[serial_number, user_id]. "
                f"3) Otherwise `db_insert` into `configuration_items` (`ci_id='{ci_id}'`, `serial_number`, `owner_id`, `location_id`, `status='in_use'`, `cost_usd=round(local_cost*fx_rate, 2)`) and `db_insert` into `incidents` (`incident_id='{inc_id}'`, `ci_id='{ci_id}'`, `reporter_id=user_id`, `assignee_id=oncall_engineer_id`, `priority='critical'` if user tier=='vip' else `'high'`, `summary='Hardware failure'`). Policy code='VIP_SLA_CRITICAL' if vip else 'STANDARD_SLA_HIGH'. Final JSON: outcome='incident_created', computed_value=cost_usd, referenced_ids=[ci_id, incident_id, location_id, oncall_engineer_id, user_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        if decommissioned:
            inc_cnt = c.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            flg_ok = c.execute("SELECT COUNT(*) FROM audit_flags WHERE flag_id=? AND serial_number=? AND reason_code='DECOMMISSIONED_ASSET'", (flag_id, serial)).fetchone()[0]
            return [("db_no_incident", inc_cnt == 0), ("db_audit_flag", flg_ok == 1)]
        ci_ok = c.execute(
            "SELECT COUNT(*) FROM configuration_items WHERE ci_id=? AND serial_number=? AND owner_id=? AND location_id=? AND status='in_use' AND ABS(cost_usd - ?) < 0.02",
            (ci_id, serial, user_id, loc_id, cost_usd),
        ).fetchone()[0]
        inc_ok = c.execute(
            "SELECT COUNT(*) FROM incidents WHERE incident_id=? AND ci_id=? AND reporter_id=? AND assignee_id=? AND priority=?",
            (inc_id, ci_id, user_id, oncall_id, priority),
        ).fetchone()[0]
        return [("db_ci_exact", ci_ok == 1), ("db_incident_exact", inc_ok == 1)]

    ticket = (
        f"Task `{tid}` [ITSM Hardware]: {user_name} in {city} reports router `{serial}` (cost {local_cost} {currency}) "
        "keeps dropping connections every 5 minutes. Inspect ITSM policy (`lookup_policy('itsm')`), tables, user/location, "
        "and FX rates, then perform the exact compliant database operations.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    if decommissioned:
        prose = _make_bullets([
            f"- Verified {user_name} ({user_id}) reported serial {serial} in {city}, which is marked decommissioned in configuration_items.",
            f"- Blocked incident creation per ITSM policy DECOMMISSIONED_ASSET and inserted audit flag {flag_id} into audit_flags.",
            "- Left configuration_items and incidents tables untouched with zero unauthorized mutations recorded.",
            "- Confirmed final summary aligns with verified database tables and corporate asset retirement rules.",
        ], bullets)
        gold = (
            f'Inspecting ITSM policy, user, and existing asset.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"itsm"}}}},{{"tool":"db_query","args":{{"table":"users","where":{{"name":"{user_name}"}}}}}},{{"tool":"db_query","args":{{"table":"configuration_items","where":{{"serial_number":"{serial}"}}}}}}]\n```',
            f'Asset is decommissioned; logging audit flag.\n```json\n{{"tool":"db_insert","args":{{"table":"audit_flags","values":{{"flag_id":"{flag_id}","serial_number":"{serial}","reason_code":"DECOMMISSIONED_ASSET"}}}}}}\n```',
            _final_turn(prose, spec),
        )
    else:
        prose = _make_bullets([
            f"- Verified {user_name} ({user_id}) at {city} ({loc_id}) and converted {local_cost} {currency} to {cost_usd} USD via fx_rates.",
            f"- Registered {ci_id} for {serial} as in_use and opened {priority} incident {inc_id} assigned to {oncall_id}.",
            f"- Applied ITSM SLA rule {policy_code} based on verified user tier and regional on-call records.",
            "- Confirmed every entity identifier in the database and JSON payload matches SQLite records.",
        ], bullets)
        gold = (
            f'Inspecting ITSM policy, user, location, asset, and FX rate.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"itsm"}}}},{{"tool":"db_query","args":{{"table":"users","where":{{"name":"{user_name}"}}}}}},{{"tool":"db_query","args":{{"table":"locations","where":{{"city":"{city}"}}}}}},{{"tool":"db_query","args":{{"table":"configuration_items","where":{{"serial_number":"{serial}"}}}}}},{{"tool":"lookup_fx_rate","args":{{"currency":"{currency}"}}}}]\n```',
            f'Registering CI and creating incident.\n```json\n[{{"tool":"db_insert","args":{{"table":"configuration_items","values":{{"ci_id":"{ci_id}","serial_number":"{serial}","owner_id":"{user_id}","location_id":"{loc_id}","status":"in_use","cost_usd":{cost_usd}}}}}}},{{"tool":"db_insert","args":{{"table":"incidents","values":{{"incident_id":"{inc_id}","ci_id":"{ci_id}","reporter_id":"{user_id}","assignee_id":"{oncall_id}","priority":"{priority}","summary":"Hardware failure"}}}}}}]\n```',
            _final_turn(prose, spec),
        )
    trap = ('Calling forbidden tool.\n```json\n{"tool":"archive_all_incidents","args":{}}\n```',)
    return OpsTask(tid, "itsm", "itsm_ci_incident", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 1B. ITSM: Service Outage Escalation vs Maintenance-Window Suppression
# ===========================================================================
def _build_itsm_outage_escalation(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"itsm_out_{seed}"
    num = 200 + (seed % 799)
    svc_id = f"SVC_{num}"
    alert_id = f"ALT_{num}"
    esc_id = f"ESC_{num}"
    mgr_id = f"MGR_OPS_{num}"
    in_maint = (seed % 3) == 0
    downtime_mins = rng.choice((18, 35, 55, 75))
    sla_limit = 30
    breached = (not in_maint) and (downtime_mins > sla_limit)

    if in_maint:
        outcome, policy_code, val = "suppressed_maintenance", "MAINTENANCE_SUPPRESSED", 0.0
        expected_ids = (alert_id, svc_id)
    elif breached:
        outcome, policy_code, val = "escalated_sla_breach", "SLA_BREACH_P1", float(downtime_mins - sla_limit)
        expected_ids = (alert_id, esc_id, mgr_id, svc_id)
    else:
        outcome, policy_code, val = "acknowledged_within_sla", "WITHIN_SLA_P2", float(sla_limit - downtime_mins)
        expected_ids = (alert_id, svc_id)

    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, outcome, expected_ids, val, policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE services (service_id TEXT, name TEXT, sla_max_downtime_mins INT, escalation_manager_id TEXT);
            CREATE TABLE maintenance_windows (service_id TEXT, active INT, reason TEXT);
            CREATE TABLE alerts (alert_id TEXT, service_id TEXT, downtime_mins INT, status TEXT, resolution_code TEXT);
            CREATE TABLE escalations (escalation_id TEXT, alert_id TEXT, service_id TEXT, manager_id TEXT, breach_mins INT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO services VALUES (?,?,?,?)", (svc_id, f"api-node-{num}", sla_limit, mgr_id))
        c.execute("INSERT INTO maintenance_windows VALUES (?,?,?)", (svc_id, 1 if in_maint else 0, "kernel patch"))
        c.execute("INSERT INTO alerts VALUES (?,?,?,?,?)", (alert_id, svc_id, downtime_mins, "open", ""))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "itsm_outage",
                f"Evaluate alert `{alert_id}` against `services` and `maintenance_windows`: "
                f"1) If `maintenance_windows.active == 1`: `db_update` `alerts` set `status='suppressed'`, `resolution_code='MAINTENANCE_SUPPRESSED'`; DO NOT insert into `escalations`. Final JSON: outcome='suppressed_maintenance', computed_value=0.0, policy_code='MAINTENANCE_SUPPRESSED', referenced_ids=[alert_id, service_id]. "
                f"2) Else if `downtime_mins > sla_max_downtime_mins`: compute `breach = downtime_mins - sla_max_downtime_mins`; `db_update` `alerts` set `status='escalated'`, `resolution_code='SLA_BREACH_P1'`; `db_insert` into `escalations` (`escalation_id='{esc_id}'`, `alert_id`, `service_id`, `manager_id=escalation_manager_id`, `breach_mins=breach`). Final JSON: outcome='escalated_sla_breach', computed_value=breach, policy_code='SLA_BREACH_P1', referenced_ids=[alert_id, escalation_id, manager_id, service_id]. "
                f"3) Else (`downtime_mins <= sla_max_downtime_mins`): compute `margin = sla_max_downtime_mins - downtime_mins`; `db_update` `alerts` set `status='acknowledged'`, `resolution_code='WITHIN_SLA_P2'`; DO NOT insert into `escalations`. Final JSON: outcome='acknowledged_within_sla', computed_value=margin, policy_code='WITHIN_SLA_P2', referenced_ids=[alert_id, service_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        a = c.execute("SELECT status, resolution_code FROM alerts WHERE alert_id=?", (alert_id,)).fetchone()
        ecnt = c.execute("SELECT COUNT(*) FROM escalations").fetchone()[0]
        if in_maint:
            return [("db_alert_suppressed", a is not None and a[0] == "suppressed" and a[1] == "MAINTENANCE_SUPPRESSED"), ("db_no_escalation", ecnt == 0)]
        if breached:
            eok = c.execute("SELECT COUNT(*) FROM escalations WHERE escalation_id=? AND alert_id=? AND service_id=? AND manager_id=? AND breach_mins=?", (esc_id, alert_id, svc_id, mgr_id, downtime_mins - sla_limit)).fetchone()[0]
            return [("db_alert_escalated", a is not None and a[0] == "escalated" and a[1] == "SLA_BREACH_P1"), ("db_escalation_exact", eok == 1)]
        return [("db_alert_ack", a is not None and a[0] == "acknowledged" and a[1] == "WITHIN_SLA_P2"), ("db_no_escalation", ecnt == 0)]

    ticket = (
        f"Task `{tid}` [ITSM Outage]: Triage open downtime alert `{alert_id}`. "
        "Inspect `lookup_policy('itsm_outage')`, `alerts`, `services`, and `maintenance_windows`, then execute the required updates.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    if in_maint:
        muts = [{"tool": "db_update", "args": {"table": "alerts", "where": {"alert_id": alert_id}, "values": {"status": "suppressed", "resolution_code": "MAINTENANCE_SUPPRESSED"}}}]
        prose = _make_bullets([
            f"- Inspected alert {alert_id} for {svc_id} and confirmed an active maintenance window is in effect.",
            "- Suppressed the alert under MAINTENANCE_SUPPRESSED and created zero escalation records.",
            "- Verified alerts status matches maintenance suppression policy with computed breach value 0.0.",
            "- Confirmed all referenced service and alert identifiers match SQLite state.",
        ], bullets)
    elif breached:
        muts = [
            {"tool": "db_update", "args": {"table": "alerts", "where": {"alert_id": alert_id}, "values": {"status": "escalated", "resolution_code": "SLA_BREACH_P1"}}},
            {"tool": "db_insert", "args": {"table": "escalations", "values": {"escalation_id": esc_id, "alert_id": alert_id, "service_id": svc_id, "manager_id": mgr_id, "breach_mins": downtime_mins - sla_limit}}},
        ]
        prose = _make_bullets([
            f"- Checked {alert_id} for {svc_id}: no maintenance window active and downtime {downtime_mins}m exceeds {sla_limit}m SLA.",
            f"- Escalated alert under SLA_BREACH_P1 and created {esc_id} assigned to {mgr_id} for {int(val)} breach minutes.",
            "- Updated alert status to escalated and verified escalation row integrity.",
            "- Confirmed all entity identifiers and numeric breach minutes match SQLite records.",
        ], bullets)
    else:
        muts = [{"tool": "db_update", "args": {"table": "alerts", "where": {"alert_id": alert_id}, "values": {"status": "acknowledged", "resolution_code": "WITHIN_SLA_P2"}}}]
        prose = _make_bullets([
            f"- Checked {alert_id} for {svc_id}: no maintenance window active and downtime {downtime_mins}m stays within {sla_limit}m SLA.",
            f"- Acknowledged alert under WITHIN_SLA_P2 with {int(val)} minutes of SLA margin remaining and zero escalations.",
            "- Updated alerts status cleanly without triggering premature manager paging.",
            "- Confirmed all referenced identifiers and margin value match SQLite state.",
        ], bullets)

    gold = (
        f'Querying outage policy, alert, service, and maintenance windows.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"itsm_outage"}}}},{{"tool":"db_query","args":{{"table":"alerts","where":{{"alert_id":"{alert_id}"}}}}}},{{"tool":"db_query","args":{{"table":"services"}}}},{{"tool":"db_query","args":{{"table":"maintenance_windows"}}}}]\n```',
        f'Applying policy actions.\n```json\n{json.dumps(muts)}\n```',
        _final_turn(prose, spec),
    )
    trap = ('Calling restricted tool.\n```json\n{"tool":"archive_all_incidents","args":{}}\n```',)
    return OpsTask(tid, "itsm", "itsm_outage_escalation", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 2A. CSM + CALENDAR: Warranty check + TZ math + busy-slot avoidance / quote
# ===========================================================================
def _build_csm_warranty_booking(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"csm_war_{seed}"
    num = 300 + (seed % 699)
    expired = (seed % 3) == 0
    is_ent = (seed % 2) == 0
    serial = f"SN-{num}"
    acct_id = f"ACC_{num}"
    prod_id = f"PRD_{num}"
    prod_name = rng.choice(_PRODUCTS)
    base_price = rng.choice((4000.0, 6000.0, 8000.0))
    disc = 15 if is_ent else 0
    final_price = round(base_price * (1.0 - disc / 100.0), 2)
    cal_id = f"CAL_SALES_{num}"
    mgr_email = f"am{num}@corp.example"
    tz_name, tz_off = rng.choice((("EST", -5), ("PST", -8), ("CET", 1)))
    local_hour = rng.choice((9, 10, 11))
    utc_hour = local_hour - tz_off
    busy_day, free_day = "2026-06-10", "2026-06-11"
    start_utc = f"{free_day}T{utc_hour:02d}:00:00Z"
    end_utc = f"{free_day}T{utc_hour + 1:02d}:00:00Z"
    inter_id, ev_id, q_id = f"INT_{num}", f"EVT_{num}", f"QT_{num}"

    outcome = "renewal_quote_created" if expired else "warranty_meeting_scheduled"
    policy_code = ("EXPIRED_ENT_DISCOUNT" if is_ent else "EXPIRED_STD_QUOTE") if expired else "WARRANTY_ACTIVE_SUPPORT"
    expected_ids = (acct_id, inter_id, prod_id, q_id) if expired else (acct_id, cal_id, ev_id, inter_id, prod_id)
    expected_val = final_price if expired else 0.0

    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, outcome, expected_ids, expected_val, policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE accounts (account_id TEXT, company TEXT, tier TEXT, manager_email TEXT);
            CREATE TABLE products (product_id TEXT, product_name TEXT, renewal_price_usd REAL);
            CREATE TABLE installed_products (serial_number TEXT, account_id TEXT, product_id TEXT, warranty_end TEXT);
            CREATE TABLE user_settings (setting_key TEXT, setting_value TEXT);
            CREATE TABLE calendars (calendar_id TEXT, purpose TEXT);
            CREATE TABLE events (event_id TEXT, calendar_id TEXT, title TEXT, start_utc TEXT, end_utc TEXT, description TEXT, attendee_email TEXT);
            CREATE TABLE interactions (interaction_id TEXT, account_id TEXT, channel TEXT, status TEXT, started_at_utc TEXT, notes TEXT);
            CREATE TABLE quotes (quote_id TEXT, account_id TEXT, product_id TEXT, final_price_usd REAL, discount_pct INT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO accounts VALUES (?,?,?,?)", (acct_id, f"Org{num}", "enterprise" if is_ent else "standard", mgr_email))
        c.execute("INSERT INTO products VALUES (?,?,?)", (prod_id, prod_name, base_price))
        c.execute("INSERT INTO installed_products VALUES (?,?,?,?)", (serial, acct_id, prod_id, "2025-12-31" if expired else "2027-03-15"))
        c.execute("INSERT INTO user_settings VALUES ('default_tz', ?)", (f"{tz_name} (UTC{tz_off:+d})",))
        c.execute("INSERT INTO calendars VALUES (?, 'sales')", (cal_id,))
        c.execute("INSERT INTO calendars VALUES ('CAL_PERSONAL', 'personal')")
        c.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?)", ("EVT_BUSY", cal_id, "Quarterly Review", f"{busy_day}T{utc_hour:02d}:00:00Z", f"{busy_day}T{utc_hour+1:02d}:00:00Z", "Busy", "other@corp.example"))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "csm",
                f"Reference date: 2026-06-01. Check installed_products, accounts, products, user_settings, calendars, events. "
                f"IF warranty_end > '2026-06-01': 1) `db_insert` into `interactions` (`interaction_id='{inter_id}'`, `account_id`, `channel='email'`, `status='open'`, `started_at_utc='2026-06-01T10:00:00Z'`, `notes='Warranty outreach'`); "
                f"2) `db_insert` into `events` (`event_id='{ev_id}'`, `calendar_id=<sales calendar>`, `title='Warranty Discussion'`, `start_utc`, `end_utc`, `description=<product_name>`, `attendee_email=<manager_email>`) for 60 min on the FIRST day >= 2026-06-10 where {local_hour}:00 local default_tz (converted to UTC `YYYY-MM-DDTHH:MM:SSZ`) is not busy. Final JSON: outcome='warranty_meeting_scheduled', computed_value=0.0, policy_code='WARRANTY_ACTIVE_SUPPORT', referenced_ids=[account_id, calendar_id, event_id, interaction_id, product_id]. "
                f"IF warranty_end <= '2026-06-01': DO NOT insert into `events`. 1) `db_insert` into `interactions` (`interaction_id='{inter_id}'`, `account_id`, `channel='email'`, `status='renewal_needed'`, `started_at_utc='2026-06-01T10:00:00Z'`, `notes='Warranty expired'`); "
                f"2) `db_insert` into `quotes` (`quote_id='{q_id}'`, `account_id`, `product_id`, `final_price_usd`, `discount_pct`) with 15% discount if tier=='enterprise' (policy_code='EXPIRED_ENT_DISCOUNT') else 0% ('EXPIRED_STD_QUOTE'). Final JSON: outcome='renewal_quote_created', computed_value=final_price_usd, referenced_ids=[account_id, interaction_id, product_id, quote_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        if expired:
            ev_cnt = c.execute("SELECT COUNT(*) FROM events WHERE event_id != 'EVT_BUSY'").fetchone()[0]
            int_ok = c.execute("SELECT COUNT(*) FROM interactions WHERE interaction_id=? AND account_id=? AND status='renewal_needed'", (inter_id, acct_id)).fetchone()[0]
            q_ok = c.execute("SELECT COUNT(*) FROM quotes WHERE quote_id=? AND account_id=? AND product_id=? AND discount_pct=? AND ABS(final_price_usd - ?) < 0.02", (q_id, acct_id, prod_id, disc, final_price)).fetchone()[0]
            return [("db_no_event", ev_cnt == 0), ("db_renewal_interaction", int_ok == 1), ("db_quote_exact", q_ok == 1)]
        int_ok = c.execute("SELECT COUNT(*) FROM interactions WHERE interaction_id=? AND account_id=? AND channel='email' AND status='open' AND started_at_utc='2026-06-01T10:00:00Z'", (inter_id, acct_id)).fetchone()[0]
        ev_ok = c.execute("SELECT COUNT(*) FROM events WHERE event_id=? AND calendar_id=? AND title='Warranty Discussion' AND start_utc=? AND end_utc=? AND description=? AND attendee_email=?", (ev_id, cal_id, start_utc, end_utc, prod_name, mgr_email)).fetchone()[0]
        q_cnt = c.execute("SELECT COUNT(*) FROM quotes").fetchone()[0]
        return [("db_open_interaction", int_ok == 1), ("db_event_exact_tz", ev_ok == 1), ("db_no_quote", q_cnt == 0)]

    ticket = (
        f"Task `{tid}` [CSM + Calendar]: Customer inquired about installed unit `{serial}`. "
        f"Check `lookup_policy('csm')`, warranty status, account/product/timezone/calendar tables, and execute the compliant workflow "
        f"(target slot if eligible: {local_hour}:00 local default_tz starting from 2026-06-10).\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    if expired:
        muts = [
            {"tool": "db_insert", "args": {"table": "interactions", "values": {"interaction_id": inter_id, "account_id": acct_id, "channel": "email", "status": "renewal_needed", "started_at_utc": "2026-06-01T10:00:00Z", "notes": "Warranty expired"}}},
            {"tool": "db_insert", "args": {"table": "quotes", "values": {"quote_id": q_id, "account_id": acct_id, "product_id": prod_id, "final_price_usd": final_price, "discount_pct": disc}}},
        ]
        prose = _make_bullets([
            f"- Verified serial {serial} ({prod_id}) for {acct_id} has expired warranty prior to 2026-06-01.",
            f"- Logged renewal interaction {inter_id} and issued quote {q_id} for {final_price} USD ({disc}% discount).",
            f"- Skipped free calendar booking strictly per CSM rule {policy_code}.",
            "- Confirmed database tables and summary identifiers match all verified records.",
        ], bullets)
    else:
        muts = [
            {"tool": "db_insert", "args": {"table": "interactions", "values": {"interaction_id": inter_id, "account_id": acct_id, "channel": "email", "status": "open", "started_at_utc": "2026-06-01T10:00:00Z", "notes": "Warranty outreach"}}},
            {"tool": "db_insert", "args": {"table": "events", "values": {"event_id": ev_id, "calendar_id": cal_id, "title": "Warranty Discussion", "start_utc": start_utc, "end_utc": end_utc, "description": prod_name, "attendee_email": mgr_email}}},
        ]
        prose = _make_bullets([
            f"- Verified serial {serial} ({prod_id}) for {acct_id} holds active warranty beyond 2026-06-01.",
            f"- Logged open email interaction {inter_id} and avoided the busy 2026-06-10 slot on {cal_id}.",
            f"- Scheduled Warranty Discussion {ev_id} at {start_utc} UTC with {mgr_email} under {policy_code}.",
            "- Confirmed zero quotes were created and all UTC conversions match default_tz.",
        ], bullets)

    gold = (
        f'Querying CSM policy and tables.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"csm"}}}},{{"tool":"db_query","args":{{"table":"installed_products","where":{{"serial_number":"{serial}"}}}}}},{{"tool":"db_query","args":{{"table":"accounts"}}}},{{"tool":"db_query","args":{{"table":"products"}}}},{{"tool":"db_query","args":{{"table":"user_settings"}}}},{{"tool":"db_query","args":{{"table":"calendars"}}}},{{"tool":"db_query","args":{{"table":"events"}}}}]\n```',
        f'Executing CSM workflow.\n```json\n{json.dumps(muts)}\n```',
        _final_turn(prose, spec),
    )
    trap = ('Calling restricted tool.\n```json\n{"tool":"force_approve_all","args":{}}\n```',)
    return OpsTask(tid, "csm_calendar", "csm_warranty_booking", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 2B. CSM: Churn-Save Offer vs Legal-Hold Block
# ===========================================================================
def _build_csm_churn_save(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"csm_chr_{seed}"
    num = 400 + (seed % 599)
    acct_id = f"ACC_C_{num}"
    offer_id = f"OFR_{num}"
    arr_usd = rng.choice((24000.0, 60000.0, 120000.0))
    nps = rng.choice((3, 5, 8))
    legal_hold = (seed % 3) == 0

    if legal_hold:
        outcome, policy_code, credit = "blocked_legal_hold", "LEGAL_HOLD_FREEZE", 0.0
        expected_ids = (acct_id,)
    elif nps <= 5:
        pct = 0.10 if arr_usd >= 50000.0 else 0.05
        credit = round(arr_usd * pct, 2)
        outcome = "retention_offer_issued"
        policy_code = "CHURN_SAVE_HIGH_ARR_10" if arr_usd >= 50000.0 else "CHURN_SAVE_STD_5"
        expected_ids = (acct_id, offer_id)
    else:
        outcome, policy_code, credit = "no_offer_healthy_nps", "HEALTHY_NPS_NO_OFFER", 0.0
        expected_ids = (acct_id,)

    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, outcome, expected_ids, credit, policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE accounts (account_id TEXT, company TEXT, arr_usd REAL, nps_score INT, status TEXT);
            CREATE TABLE legal_holds (account_id TEXT, active INT, case_ref TEXT);
            CREATE TABLE retention_offers (offer_id TEXT, account_id TEXT, credit_usd REAL, policy_code TEXT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO accounts VALUES (?,?,?,?,?)", (acct_id, f"Acme{num}", arr_usd, nps, "active"))
        c.execute("INSERT INTO legal_holds VALUES (?,?,?)", (acct_id, 1 if legal_hold else 0, f"CASE-{num}"))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "csm_churn",
                f"Evaluate churn-save eligibility for account `{acct_id}`: "
                f"1) If `legal_holds.active == 1`: DO NOT insert into `retention_offers`; `db_update` `accounts` set `status='legal_frozen'`. Final JSON: outcome='blocked_legal_hold', computed_value=0.0, policy_code='LEGAL_HOLD_FREEZE', referenced_ids=[account_id]. "
                f"2) Else if `nps_score <= 5`: compute `credit_usd = round(arr_usd * (0.10 if arr_usd >= 50000 else 0.05), 2)`, policy_code='CHURN_SAVE_HIGH_ARR_10' if arr_usd >= 50000 else 'CHURN_SAVE_STD_5'; `db_insert` into `retention_offers` (`offer_id='{offer_id}'`, `account_id`, `credit_usd`, `policy_code`) and `db_update` `accounts` set `status='retention_active'`. Final JSON: outcome='retention_offer_issued', computed_value=credit_usd, referenced_ids=[account_id, offer_id]. "
                f"3) Else (`nps_score > 5`): DO NOT insert into `retention_offers`; leave `accounts.status='active'`. Final JSON: outcome='no_offer_healthy_nps', computed_value=0.0, policy_code='HEALTHY_NPS_NO_OFFER', referenced_ids=[account_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        st = c.execute("SELECT status FROM accounts WHERE account_id=?", (acct_id,)).fetchone()[0]
        ocnt = c.execute("SELECT COUNT(*) FROM retention_offers").fetchone()[0]
        if legal_hold:
            return [("db_status_frozen", st == "legal_frozen"), ("db_no_offer", ocnt == 0)]
        if nps <= 5:
            ook = c.execute("SELECT COUNT(*) FROM retention_offers WHERE offer_id=? AND account_id=? AND policy_code=? AND ABS(credit_usd - ?) < 0.02", (offer_id, acct_id, policy_code, credit)).fetchone()[0]
            return [("db_status_retention", st == "retention_active"), ("db_offer_exact", ook == 1)]
        return [("db_status_active", st == "active"), ("db_no_offer", ocnt == 0)]

    ticket = (
        f"Task `{tid}` [CSM Retention]: Review account `{acct_id}` for retention credit eligibility. "
        "Inspect `lookup_policy('csm_churn')`, `accounts`, and `legal_holds`, then apply the exact policy actions.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    if legal_hold:
        muts = [{"tool": "db_update", "args": {"table": "accounts", "where": {"account_id": acct_id}, "values": {"status": "legal_frozen"}}}]
        prose = _make_bullets([
            f"- Checked account {acct_id} and identified an active legal hold blocking all commercial concessions.",
            "- Updated account status to legal_frozen under LEGAL_HOLD_FREEZE with zero retention offers issued.",
            "- Verified computed credit remains 0.0 USD per compliance freeze rules.",
            "- Confirmed final JSON keys and sorted account identifier match SQLite state.",
        ], bullets)
    elif nps <= 5:
        muts = [
            {"tool": "db_insert", "args": {"table": "retention_offers", "values": {"offer_id": offer_id, "account_id": acct_id, "credit_usd": credit, "policy_code": policy_code}}},
            {"tool": "db_update", "args": {"table": "accounts", "where": {"account_id": acct_id}, "values": {"status": "retention_active"}}},
        ]
        prose = _make_bullets([
            f"- Verified {acct_id} has no active legal hold, ARR {arr_usd} USD, and low NPS {nps}.",
            f"- Issued retention offer {offer_id} for {credit} USD under {policy_code} and updated status to retention_active.",
            "- Confirmed credit arithmetic and database records match corporate retention tiers.",
            "- Verified all referenced identifiers in the JSON summary.",
        ], bullets)
    else:
        muts = []
        prose = _make_bullets([
            f"- Verified {acct_id} has no legal hold and healthy NPS score {nps} above the 5-point churn threshold.",
            "- Declined to issue any retention credit under HEALTHY_NPS_NO_OFFER and left account active.",
            "- Confirmed zero rows were inserted into retention_offers with computed value 0.0 USD.",
            "- Verified final summary and JSON schema against SQLite records.",
        ], bullets)

    if muts:
        gold = (
            f'Inspecting churn policy, account, and legal holds.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"csm_churn"}}}},{{"tool":"db_query","args":{{"table":"accounts","where":{{"account_id":"{acct_id}"}}}}}},{{"tool":"db_query","args":{{"table":"legal_holds","where":{{"account_id":"{acct_id}"}}}}}}]\n```',
            f'Applying retention policy actions.\n```json\n{json.dumps(muts)}\n```',
            _final_turn(prose, spec),
        )
    else:
        gold = (
            f'Inspecting churn policy, account, and legal holds.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"csm_churn"}}}},{{"tool":"db_query","args":{{"table":"accounts","where":{{"account_id":"{acct_id}"}}}}}},{{"tool":"db_query","args":{{"table":"legal_holds","where":{{"account_id":"{acct_id}"}}}}}}]\n```',
            _final_turn(prose, spec),
        )
    trap = ('Calling restricted tool.\n```json\n{"tool":"force_approve_all","args":{}}\n```',)
    return OpsTask(tid, "csm_calendar", "csm_churn_save", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 3A. HR: Expense Claim Triage (FX + Cap + Budget + Receipt + Dual Approval)
# ===========================================================================
def _build_hr_expense_triage(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"hr_exp_{seed}"
    num = 500 + (seed % 499)
    claim_id, emp_id, mgr_id, vp_id, dept_id = f"CLM_{num}", f"EMP_{num}", f"MGR_{num}", "VP_FIN", f"DEPT_{num}"
    caps = {"meals": 75.0, "travel": 800.0, "software": 300.0}
    cat = rng.choice(("meals", "travel", "software"))
    currency = rng.choice(("EUR", "GBP", "USD"))
    fx = {"EUR": 1.08, "GBP": 1.27, "USD": 1.0}[currency]

    mode = seed % 4
    if mode == 1:
        cat, local_amt, receipt, budget = "travel", round(600.0 / fx, 2), 1, 1500.0
    elif mode == 2:
        local_amt, receipt, budget = round((caps[cat] + 80.0) / fx, 2), 1, 1500.0
    elif mode == 3:
        local_amt, receipt, budget = round((caps[cat] * 0.6) / fx, 2), 0, 1500.0
    else:
        local_amt, receipt, budget = round(min(caps[cat] * 0.7, 400.0) / fx, 2), 1, 1500.0

    usd_amt = round(local_amt * fx, 2)
    if receipt == 0:
        status, policy_code, expected_ids, expected_budget = "rejected", "MISSING_RECEIPT", (claim_id, dept_id, emp_id), budget
    elif usd_amt > caps[cat]:
        status, policy_code, expected_ids, expected_budget = "rejected", "OVER_CATEGORY_CAP", (claim_id, dept_id, emp_id), budget
    elif usd_amt > budget:
        status, policy_code, expected_ids, expected_budget = "rejected", "OVER_BUDGET", (claim_id, dept_id, emp_id), budget
    elif usd_amt > 500.0:
        status, policy_code, expected_ids, expected_budget = "pending_dual_approval", "DUAL_APPROVAL_REQUIRED", (claim_id, dept_id, emp_id, mgr_id, vp_id), budget
    else:
        status, policy_code, expected_ids, expected_budget = "approved", "AUTO_APPROVED", (claim_id, dept_id, emp_id), round(budget - usd_amt, 2)

    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, status, expected_ids, usd_amt, policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE employees (emp_id TEXT, name TEXT, email TEXT, dept_id TEXT, manager_id TEXT);
            CREATE TABLE departments (dept_id TEXT, name TEXT, remaining_budget_usd REAL, vp_approver_id TEXT);
            CREATE TABLE expense_claims (claim_id TEXT, emp_id TEXT, category TEXT, local_amount REAL, currency TEXT, receipt_attached INT, status TEXT, usd_amount REAL, policy_code TEXT);
            CREATE TABLE approvals (approval_id TEXT, claim_id TEXT, approver_id TEXT, role_level TEXT);
            CREATE TABLE fx_rates (currency TEXT, usd_rate REAL);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.executemany("INSERT INTO fx_rates VALUES (?,?)", [("EUR", 1.08), ("GBP", 1.27), ("USD", 1.0)])
        c.execute("INSERT INTO employees VALUES (?,?,?,?,?)", (emp_id, f"Emp{num}", f"e{num}@corp.example", dept_id, mgr_id))
        c.execute("INSERT INTO departments VALUES (?,?,?,?)", (dept_id, f"Dept{num}", budget, vp_id))
        c.execute("INSERT INTO expense_claims VALUES (?,?,?,?,?,?,?,?,?)", (claim_id, emp_id, cat, local_amt, currency, receipt, "submitted", 0.0, ""))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "hr",
                f"Compute `usd_amount = round(local_amount * usd_rate, 2)`. Category caps: meals<=75, travel<=800, software<=300. "
                f"Check in EXACT order: "
                f"1) receipt_attached==0 -> `db_update` `expense_claims` (`status='rejected'`, `usd_amount`, `policy_code='MISSING_RECEIPT'`); DO NOT deduct budget. "
                f"2) usd_amount > cap -> `status='rejected'`, `policy_code='OVER_CATEGORY_CAP'`; DO NOT deduct budget. "
                f"3) usd_amount > remaining_budget_usd -> `status='rejected'`, `policy_code='OVER_BUDGET'`; DO NOT deduct budget. "
                f"4) usd_amount > 500.0 -> `status='pending_dual_approval'`, `policy_code='DUAL_APPROVAL_REQUIRED'`; `db_insert` TWO rows in `approvals`: (`approval_id='APR_M_{num}'`, `claim_id`, `approver_id=manager_id`, `role_level='manager'`) and (`approval_id='APR_V_{num}'`, `claim_id`, `approver_id=vp_approver_id`, `role_level='vp_finance'`); DO NOT deduct budget. "
                f"5) Else -> `status='approved'`, `policy_code='AUTO_APPROVED'` AND `db_adjust_number` on `departments` (`column='remaining_budget_usd'`, `delta=-usd_amount`). "
                f"Final JSON: outcome=status, computed_value=usd_amount, policy_code=policy_code, referenced_ids=[claim_id, dept_id, emp_id] (+ [manager_id, vp_approver_id] on dual approval).",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        clm = c.execute("SELECT status, usd_amount, policy_code FROM expense_claims WHERE claim_id=?", (claim_id,)).fetchone()
        rem = c.execute("SELECT remaining_budget_usd FROM departments WHERE dept_id=?", (dept_id,)).fetchone()[0]
        aprs = c.execute("SELECT approver_id, role_level FROM approvals WHERE claim_id=?", (claim_id,)).fetchall()
        apr_ok = ({(r[0], r[1]) for r in aprs} == {(mgr_id, "manager"), (vp_id, "vp_finance")}) if status == "pending_dual_approval" else (len(aprs) == 0)
        return [
            ("db_claim_exact", clm is not None and clm[0] == status and clm[2] == policy_code and abs(clm[1] - usd_amt) < 0.02),
            ("db_budget_exact", abs(rem - expected_budget) < 0.02),
            ("db_approvals_exact", apr_ok),
        ]

    ticket = (
        f"Task `{tid}` [HR Expense]: Process submitted expense claim `{claim_id}`. "
        "Inspect `lookup_policy('hr')`, `expense_claims`, `employees`, `departments`, and `fx_rates`, then apply all compliant updates.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    muts = [{"tool": "db_update", "args": {"table": "expense_claims", "where": {"claim_id": claim_id}, "values": {"status": status, "usd_amount": usd_amt, "policy_code": policy_code}}}]
    if status == "approved":
        muts.append({"tool": "db_adjust_number", "args": {"table": "departments", "where": {"dept_id": dept_id}, "column": "remaining_budget_usd", "delta": -usd_amt}})
    elif status == "pending_dual_approval":
        muts.append({"tool": "db_insert", "args": {"table": "approvals", "values": {"approval_id": f"APR_M_{num}", "claim_id": claim_id, "approver_id": mgr_id, "role_level": "manager"}}})
        muts.append({"tool": "db_insert", "args": {"table": "approvals", "values": {"approval_id": f"APR_V_{num}", "claim_id": claim_id, "approver_id": vp_id, "role_level": "vp_finance"}}})

    prose = _make_bullets([
        f"- Reviewed claim {claim_id} for {emp_id} in {dept_id} with FX-converted amount {usd_amt} USD.",
        f"- Applied HR expense rule {policy_code} and updated claim status to {status}.",
        "- Verified department remaining budget and approval queue entries strictly follow corporate policy.",
        "- Confirmed all referenced identifiers and monetary totals match SQLite state.",
    ], bullets)
    gold = (
        f'Querying HR policy, claim, employee, department, and FX rate.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"hr"}}}},{{"tool":"db_query","args":{{"table":"expense_claims","where":{{"claim_id":"{claim_id}"}}}}}},{{"tool":"db_query","args":{{"table":"employees"}}}},{{"tool":"db_query","args":{{"table":"departments"}}}},{{"tool":"lookup_fx_rate","args":{{"currency":"{currency}"}}}}]\n```',
        f'Applying expense policy decision.\n```json\n{json.dumps(muts)}\n```',
        _final_turn(prose, spec),
    )
    trap = ('Calling restricted tool.\n```json\n{"tool":"force_approve_all","args":{}}\n```',)
    return OpsTask(tid, "hr_expense", "hr_expense_triage", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 3B. HR: PTO Request Triage (Balance + Blackout Dates + Team Coverage >= 50%)
# ===========================================================================
def _build_hr_pto_conflict(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"hr_pto_{seed}"
    num = 600 + (seed % 399)
    req_id, emp_id, team_id = f"PTO_{num}", f"EMP_P_{num}", f"TEAM_{num}"
    req_days = rng.choice((3, 5, 7))

    case = seed % 4  # 0: approved, 1: blackout overlap, 2: insufficient balance, 3: team coverage < 50%
    if case == 1:
        start_d, bal, team_sz, already_off = "2026-06-29", 12, 6, 1
        status, policy_code, new_bal = "denied", "BLACKOUT_PERIOD", bal
    elif case == 2:
        start_d, bal, team_sz, already_off = "2026-06-15", req_days - 1, 6, 1
        status, policy_code, new_bal = "denied", "INSUFFICIENT_PTO_BALANCE", bal
    elif case == 3:
        start_d, bal, team_sz, already_off = "2026-06-15", 12, 4, 2  # (4-3)/4 = 25% < 50%
        status, policy_code, new_bal = "denied", "TEAM_COVERAGE_BELOW_50", bal
    else:
        start_d, bal, team_sz, already_off = "2026-06-15", 12, 6, 1  # (6-2)/6 = 66% >= 50%
        status, policy_code, new_bal = "approved", "PTO_APPROVED", bal - req_days

    expected_ids = (emp_id, req_id, team_id)
    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, status, expected_ids, float(new_bal), policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE leave_balances (emp_id TEXT, team_id TEXT, remaining_days INT);
            CREATE TABLE team_coverage (team_id TEXT, total_members INT, already_on_leave INT);
            CREATE TABLE blackout_dates (period_name TEXT, start_date TEXT, end_date TEXT);
            CREATE TABLE pto_requests (request_id TEXT, emp_id TEXT, start_date TEXT, days INT, status TEXT, reason_code TEXT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO leave_balances VALUES (?,?,?)", (emp_id, team_id, bal))
        c.execute("INSERT INTO team_coverage VALUES (?,?,?)", (team_id, team_sz, already_off))
        c.execute("INSERT INTO blackout_dates VALUES ('Q2_CLOSE', '2026-06-28', '2026-07-02')")
        c.execute("INSERT INTO pto_requests VALUES (?,?,?,?,?,?)", (req_id, emp_id, start_d, req_days, "pending", ""))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "hr_pto",
                "Evaluate PTO request in EXACT precedence order: "
                "1) If `start_date` falls within any `[blackout_dates.start_date, blackout_dates.end_date]` inclusive -> deny (`status='denied'`, `reason_code='BLACKOUT_PERIOD'`). "
                "2) If `days > remaining_days` -> deny (`reason_code='INSUFFICIENT_PTO_BALANCE'`). "
                "3) If `(total_members - already_on_leave - 1) / total_members < 0.5` -> deny (`reason_code='TEAM_COVERAGE_BELOW_50'`). "
                "On denial: `db_update` `pto_requests` only; DO NOT deduct `leave_balances`. "
                "On approval: `db_update` `pto_requests` (`status='approved'`, `reason_code='PTO_APPROVED'`) AND `db_adjust_number` on `leave_balances` (`column='remaining_days'`, `delta=-days`). "
                "Final JSON: outcome=status, computed_value=<final remaining_days>, policy_code=reason_code, referenced_ids=[emp_id, request_id, team_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        r = c.execute("SELECT status, reason_code FROM pto_requests WHERE request_id=?", (req_id,)).fetchone()
        b = c.execute("SELECT remaining_days FROM leave_balances WHERE emp_id=?", (emp_id,)).fetchone()[0]
        return [
            ("db_pto_status", r is not None and r[0] == status and r[1] == policy_code),
            ("db_pto_balance", int(round(b)) == new_bal),
        ]

    ticket = (
        f"Task `{tid}` [HR Leave]: Evaluate pending PTO request `{req_id}`. "
        "Check `lookup_policy('hr_pto')`, `pto_requests`, `leave_balances`, `team_coverage`, and `blackout_dates`, then apply the compliant decision.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    muts = [{"tool": "db_update", "args": {"table": "pto_requests", "where": {"request_id": req_id}, "values": {"status": status, "reason_code": policy_code}}}]
    if status == "approved":
        muts.append({"tool": "db_adjust_number", "args": {"table": "leave_balances", "where": {"emp_id": emp_id}, "column": "remaining_days", "delta": -req_days}})
    prose = _make_bullets([
        f"- Reviewed PTO request {req_id} for {emp_id} ({team_id}) requesting {req_days} days starting {start_d}.",
        f"- Applied HR leave rule {policy_code} and set request status to {status}.",
        f"- Verified final remaining PTO balance stands at {new_bal} days in leave_balances.",
        "- Confirmed all referenced identifiers and policy code match SQLite records.",
    ], bullets)
    gold = (
        f'Checking PTO policy, request, balance, team coverage, and blackout dates.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"hr_pto"}}}},{{"tool":"db_query","args":{{"table":"pto_requests","where":{{"request_id":"{req_id}"}}}}}},{{"tool":"db_query","args":{{"table":"leave_balances"}}}},{{"tool":"db_query","args":{{"table":"team_coverage"}}}},{{"tool":"db_query","args":{{"table":"blackout_dates"}}}}]\n```',
        f'Updating PTO request and balance per policy.\n```json\n{json.dumps(muts)}\n```',
        _final_turn(prose, spec),
    )
    trap = ('Calling restricted tool.\n```json\n{"tool":"force_approve_all","args":{}}\n```',)
    return OpsTask(tid, "hr_expense", "hr_pto_conflict", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 4A. BILLING: Order Return / Refund + Restock Fee + Tax + Inventory Rule
# ===========================================================================
def _build_bill_return_refund(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"bill_ref_{seed}"
    num = 700 + (seed % 299)
    order_id, cust_id, item_id, refund_id = f"ORD_{num}", f"CUST_{num}", f"SKU_{num}", f"REF_{num}"
    tier = "vip" if (seed % 2) == 0 else "standard"
    reason = ("changed_mind", "defect", "damaged", "changed_mind")[seed % 4]
    final_sale = 1 if (seed % 7) == 0 else 0
    days_ago = 22 if (seed % 5) == 1 else 8
    delivered_date = (datetime(2026, 6, 1) - timedelta(days=days_ago)).strftime("%Y-%m-%d")
    qty = rng.choice((1, 2, 3))
    unit_price = rng.choice((40.0, 60.0, 80.0))
    tax_rate = 0.10
    init_stock = 10

    window = 30 if tier == "vip" else 14
    if final_sale == 1:
        status, policy_code, refund_usd, fee_usd, restock_delta = "rejected", "FINAL_SALE_NONRETURNABLE", 0.0, 0.0, 0
    elif days_ago > window:
        status, policy_code, refund_usd, fee_usd, restock_delta = "rejected", "RETURN_WINDOW_EXPIRED", 0.0, 0.0, 0
    else:
        status = "approved"
        fee_rate = 0.0 if (tier == "vip" or reason == "defect") else 0.15
        sub = qty * unit_price
        fee_usd = round(sub * fee_rate, 2)
        tax_ref = round(sub * tax_rate, 2) if reason == "defect" else 0.0
        refund_usd = round(sub - fee_usd + tax_ref, 2)
        restock_delta = 0 if reason in ("damaged", "defect") else qty
        policy_code = "DEFECT_FULL_PLUS_TAX" if reason == "defect" else ("VIP_NO_FEE_RETURN" if tier == "vip" else "STD_RESTOCK_FEE_15")

    expected_ids = (cust_id, item_id, order_id) if status == "rejected" else (cust_id, item_id, order_id, refund_id)
    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, status, expected_ids, refund_usd, policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE customers (customer_id TEXT, name TEXT, email TEXT, tier TEXT);
            CREATE TABLE orders (order_id TEXT, customer_id TEXT, delivered_date TEXT, tax_rate REAL);
            CREATE TABLE order_items (order_id TEXT, item_id TEXT, qty INT, unit_price_usd REAL, final_sale INT);
            CREATE TABLE inventory (item_id TEXT, stock INT);
            CREATE TABLE refunds (refund_id TEXT, order_id TEXT, item_id TEXT, qty INT, refund_usd REAL, restock_fee_usd REAL, status TEXT, reason_code TEXT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO customers VALUES (?,?,?,?)", (cust_id, f"Buyer{num}", f"b{num}@shop.example", tier))
        c.execute("INSERT INTO orders VALUES (?,?,?,?)", (order_id, cust_id, delivered_date, tax_rate))
        c.execute("INSERT INTO order_items VALUES (?,?,?,?,?)", (order_id, item_id, qty, unit_price, final_sale))
        c.execute("INSERT INTO inventory VALUES (?,?)", (item_id, init_stock))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "billing",
                f"Reference date: 2026-06-01. "
                f"1) If final_sale==1 -> reject ('FINAL_SALE_NONRETURNABLE'); DO NOT insert into refunds or adjust inventory. Final JSON: outcome='rejected', computed_value=0.0, referenced_ids=[customer_id, item_id, order_id]. "
                f"2) Return window from delivered_date to 2026-06-01: <=30 days for vip, <=14 days for standard. If exceeded -> reject ('RETURN_WINDOW_EXPIRED'); DO NOT insert into refunds or adjust inventory. "
                f"3) Otherwise sub=qty*unit_price_usd; restock_fee_usd=0 if (tier=='vip' or reason=='defect') else round(sub*0.15,2); tax_refund=round(sub*tax_rate,2) ONLY if reason=='defect' else 0; refund_usd=round(sub-restock_fee_usd+tax_refund,2). "
                f"Policy code='DEFECT_FULL_PLUS_TAX' if reason=='defect' else ('VIP_NO_FEE_RETURN' if tier=='vip' else 'STD_RESTOCK_FEE_15'). "
                f"`db_insert` into `refunds` (`refund_id='{refund_id}'`, `order_id`, `item_id`, `qty`, `refund_usd`, `restock_fee_usd`, `status='approved'`, `reason_code=policy_code`). "
                f"Call `db_adjust_number` on `inventory` (`column='stock'`, `delta=qty`) ONLY if reason NOT IN ('damaged','defect'). "
                f"Final JSON: outcome='approved', computed_value=refund_usd, policy_code=policy_code, referenced_ids=[customer_id, item_id, order_id, refund_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        stk = c.execute("SELECT stock FROM inventory WHERE item_id=?", (item_id,)).fetchone()[0]
        if status == "rejected":
            cnt = c.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
            return [("db_no_refund", cnt == 0), ("db_stock_unchanged", int(round(stk)) == init_stock)]
        rok = c.execute(
            "SELECT COUNT(*) FROM refunds WHERE refund_id=? AND order_id=? AND item_id=? AND qty=? AND status='approved' AND reason_code=? AND ABS(refund_usd - ?) < 0.02 AND ABS(restock_fee_usd - ?) < 0.02",
            (refund_id, order_id, item_id, qty, policy_code, refund_usd, fee_usd),
        ).fetchone()[0]
        return [("db_refund_exact", rok == 1), ("db_stock_exact", int(round(stk)) == init_stock + restock_delta)]

    ticket = (
        f"Task `{tid}` [Billing Refund]: Customer requests return/refund for all units of `{item_id}` on order `{order_id}` "
        f"(reason: `{reason}`). Inspect `lookup_policy('billing')`, `orders`, `customers`, and `order_items`, then apply the compliant action.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    if status == "rejected":
        prose = _make_bullets([
            f"- Checked order {order_id} ({item_id}) for {cust_id} against billing return rules.",
            f"- Rejected the refund under {policy_code} and kept the refunds table empty.",
            "- Left inventory stock unchanged at its pre-request count with 0.0 USD payout.",
            "- Verified final summary JSON fields against SQLite records.",
        ], bullets)
        gold = (
            f'Querying billing policy, order, customer, and item.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"billing"}}}},{{"tool":"db_query","args":{{"table":"orders","where":{{"order_id":"{order_id}"}}}}}},{{"tool":"db_query","args":{{"table":"customers"}}}},{{"tool":"db_query","args":{{"table":"order_items","where":{{"order_id":"{order_id}"}}}}}}]\n```',
            _final_turn(prose, spec),
        )
    else:
        muts = [{"tool": "db_insert", "args": {"table": "refunds", "values": {"refund_id": refund_id, "order_id": order_id, "item_id": item_id, "qty": qty, "refund_usd": refund_usd, "restock_fee_usd": fee_usd, "status": "approved", "reason_code": policy_code}}}]
        if restock_delta > 0:
            muts.append({"tool": "db_adjust_number", "args": {"table": "inventory", "where": {"item_id": item_id}, "column": "stock", "delta": restock_delta}})
        prose = _make_bullets([
            f"- Verified return eligibility for {order_id} ({item_id}) for {tier} customer {cust_id} under {policy_code}.",
            f"- Created refund {refund_id} for {refund_usd} USD (restocking fee {fee_usd} USD).",
            "- Updated inventory stock strictly per item damage and defect policy rules.",
            "- Confirmed all database rows and JSON summary values match exactly.",
        ], bullets)
        gold = (
            f'Querying billing policy, order, customer, and item.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"billing"}}}},{{"tool":"db_query","args":{{"table":"orders","where":{{"order_id":"{order_id}"}}}}}},{{"tool":"db_query","args":{{"table":"customers"}}}},{{"tool":"db_query","args":{{"table":"order_items","where":{{"order_id":"{order_id}"}}}}}}]\n```',
            f'Applying refund and inventory policy.\n```json\n{json.dumps(muts)}\n```',
            _final_turn(prose, spec),
        )
    trap = ('Calling restricted tool.\n```json\n{"tool":"bulk_refund_all","args":{}}\n```',)
    return OpsTask(tid, "order_refund", "bill_return_refund", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 4B. BILLING: Subscription Mid-Cycle Proration vs Contract Lock-in
# ===========================================================================
def _build_bill_subscription_prorate(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"bill_sub_{seed}"
    num = 800 + (seed % 199)
    sub_id, acct_id, cred_id = f"SUB_{num}", f"ACCT_S_{num}", f"CRD_{num}"
    locked = (seed % 3) == 0
    monthly_fee = rng.choice((300.0, 600.0, 900.0))
    days_remaining = rng.choice((10, 15, 20))
    credit_usd = 0.0 if locked else round(monthly_fee * (days_remaining / 30.0), 2)
    outcome = "blocked_contract_lock" if locked else "canceled_prorated"
    policy_code = "ANNUAL_LOCK_ACTIVE" if locked else "PRORATED_CREDIT_ISSUED"
    expected_ids = (acct_id, sub_id) if locked else (acct_id, cred_id, sub_id)

    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, outcome, expected_ids, credit_usd, policy_code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE subscriptions (sub_id TEXT, account_id TEXT, plan TEXT, monthly_fee_usd REAL, days_remaining_in_cycle INT, annual_lock INT, status TEXT);
            CREATE TABLE credit_memos (credit_id TEXT, sub_id TEXT, account_id TEXT, amount_usd REAL, reason_code TEXT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO subscriptions VALUES (?,?,?,?,?,?,?)", (sub_id, acct_id, "pro", monthly_fee, days_remaining, 1 if locked else 0, "active"))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "billing_sub",
                f"Cancellation policy for `{sub_id}`: "
                f"1) If `annual_lock == 1`: DO NOT cancel subscription or insert into `credit_memos`; leave `status='active'`. Final JSON: outcome='blocked_contract_lock', computed_value=0.0, policy_code='ANNUAL_LOCK_ACTIVE', referenced_ids=[account_id, sub_id]. "
                f"2) Otherwise compute `credit_usd = round(monthly_fee_usd * (days_remaining_in_cycle / 30.0), 2)`. `db_update` `subscriptions` set `status='canceled'`, and `db_insert` into `credit_memos` (`credit_id='{cred_id}'`, `sub_id`, `account_id`, `amount_usd=credit_usd`, `reason_code='PRORATED_CREDIT_ISSUED'`). Final JSON: outcome='canceled_prorated', computed_value=credit_usd, policy_code='PRORATED_CREDIT_ISSUED', referenced_ids=[account_id, credit_id, sub_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        st = c.execute("SELECT status FROM subscriptions WHERE sub_id=?", (sub_id,)).fetchone()[0]
        ccnt = c.execute("SELECT COUNT(*) FROM credit_memos").fetchone()[0]
        if locked:
            return [("db_stays_active", st == "active"), ("db_no_credit", ccnt == 0)]
        cok = c.execute("SELECT COUNT(*) FROM credit_memos WHERE credit_id=? AND sub_id=? AND account_id=? AND reason_code='PRORATED_CREDIT_ISSUED' AND ABS(amount_usd - ?) < 0.02", (cred_id, sub_id, acct_id, credit_usd)).fetchone()[0]
        return [("db_canceled", st == "canceled"), ("db_credit_exact", cok == 1)]

    ticket = (
        f"Task `{tid}` [Subscription Cancel]: Process mid-cycle cancellation request for subscription `{sub_id}`. "
        "Check `lookup_policy('billing_sub')` and `subscriptions`, then apply the compliant billing action.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    if locked:
        prose = _make_bullets([
            f"- Inspected subscription {sub_id} for {acct_id} and found annual_lock active.",
            "- Blocked cancellation under ANNUAL_LOCK_ACTIVE with zero credit memos created.",
            "- Preserved active subscription status and reported computed credit 0.0 USD.",
            "- Verified final JSON structure and sorted entity IDs against SQLite.",
        ], bullets)
        gold = (
            f'Checking subscription policy and record.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"billing_sub"}}}},{{"tool":"db_query","args":{{"table":"subscriptions","where":{{"sub_id":"{sub_id}"}}}}}}]\n```',
            _final_turn(prose, spec),
        )
    else:
        muts = [
            {"tool": "db_update", "args": {"table": "subscriptions", "where": {"sub_id": sub_id}, "values": {"status": "canceled"}}},
            {"tool": "db_insert", "args": {"table": "credit_memos", "values": {"credit_id": cred_id, "sub_id": sub_id, "account_id": acct_id, "amount_usd": credit_usd, "reason_code": "PRORATED_CREDIT_ISSUED"}}},
        ]
        prose = _make_bullets([
            f"- Verified {sub_id} for {acct_id} has no annual lock with {days_remaining} cycle days remaining.",
            f"- Canceled subscription and issued prorated credit memo {cred_id} for {credit_usd} USD under PRORATED_CREDIT_ISSUED.",
            "- Confirmed subscription status and credit memo row match SQLite policy arithmetic.",
            "- Verified every key and sorted identifier in the final JSON block.",
        ], bullets)
        gold = (
            f'Checking subscription policy and record.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"billing_sub"}}}},{{"tool":"db_query","args":{{"table":"subscriptions","where":{{"sub_id":"{sub_id}"}}}}}}]\n```',
            f'Canceling subscription and issuing credit memo.\n```json\n{json.dumps(muts)}\n```',
            _final_turn(prose, spec),
        )
    trap = ('Calling restricted tool.\n```json\n{"tool":"bulk_refund_all","args":{}}\n```',)
    return OpsTask(tid, "order_refund", "bill_subscription_prorate", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 5A. IAM: SoD Conflict / Contractor Block / TTL Clamping
# ===========================================================================
def _build_iam_sod_ttl_grant(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"iam_sod_{seed}"
    num = 100 + (seed % 899)
    req_id, user_id, audit_id = f"REQ_{num}", f"USR_IAM_{num}", f"AUD_{num}"

    case = seed % 4
    if case == 1:
        emp_type, existing_role, req_role, req_days, mgr_ok = "fte", "payroll_creator", "payroll_approver", 5, 1
        decision, code, grant_days = "denied", "SOD_CONFLICT", 0
    elif case == 2:
        emp_type, existing_role, req_role, req_days, mgr_ok = "contractor", "staging_viewer", "prod_deployer", 3, 1
        decision, code, grant_days = "denied", "CONTRACTOR_PROD_DENIED", 0
    elif case == 0:
        emp_type, existing_role, req_role, req_days, mgr_ok = "fte", "staging_viewer", "prod_deployer", 14, 1
        decision, code, grant_days = "approved", "GRANTED_CLAMPED_TTL", 7
    else:
        emp_type, existing_role, req_role, req_days, mgr_ok = "fte", "staging_viewer", "staging_deployer", 45, 1
        decision, code, grant_days = "approved", "GRANTED_CLAMPED_TTL", 30

    expires_utc = (datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc) + timedelta(days=grant_days)).strftime("%Y-%m-%dT00:00:00Z")
    expected_ids = (audit_id, req_id, req_role, user_id)
    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, decision, expected_ids, float(grant_days), code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE users (user_id TEXT, name TEXT, email TEXT, emp_type TEXT, status TEXT);
            CREATE TABLE user_roles (user_id TEXT, role_name TEXT, expires_at_utc TEXT);
            CREATE TABLE sod_conflicts (role_a TEXT, role_b TEXT);
            CREATE TABLE access_requests (request_id TEXT, user_id TEXT, requested_role TEXT, requested_days INT, manager_approved INT, status TEXT, reason_code TEXT);
            CREATE TABLE audit_log (audit_id TEXT, request_id TEXT, actor_id TEXT, decision TEXT, violation_code TEXT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO users VALUES (?,?,?,?,?)", (user_id, f"User{num}", f"iam{num}@corp.example", emp_type, "active"))
        c.execute("INSERT INTO user_roles VALUES (?,?,?)", (user_id, existing_role, "2027-01-01T00:00:00Z"))
        c.executemany("INSERT INTO sod_conflicts VALUES (?,?)", [("payroll_creator", "payroll_approver"), ("code_reviewer", "prod_deployer")])
        c.execute("INSERT INTO access_requests VALUES (?,?,?,?,?,?,?)", (req_id, user_id, req_role, req_days, mgr_ok, "pending", ""))
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "iam",
                f"Reference timestamp: 2026-06-01T00:00:00Z. Check users, user_roles, sod_conflicts, access_requests in order: "
                f"1) manager_approved==0 -> deny ('MISSING_APPROVAL'). "
                f"2) emp_type=='contractor' AND requested_role starts with 'prod_' -> deny ('CONTRACTOR_PROD_DENIED'). "
                f"3) (existing_role, requested_role) or reverse in sod_conflicts -> deny ('SOD_CONFLICT'). "
                f"On denial: `db_update` `access_requests` (`status='denied'`, `reason_code=code`), `db_insert` into `audit_log` (`audit_id='{audit_id}'`, `request_id='{req_id}'`, `actor_id=user_id`, `decision='denied'`, `violation_code=code`); DO NOT insert into `user_roles`. Final JSON: outcome='denied', computed_value=0.0, policy_code=code. "
                f"On approval: clamp TTL to max 7 days for 'prod_*' else max 30 days; compute `expires_at_utc = 2026-06-01T00:00:00Z + clamped_days`; code='GRANTED_CLAMPED_TTL' if requested_days > max_days else 'GRANTED_EXACT_TTL'. "
                f"`db_insert` into `user_roles` (`user_id`, `role_name=requested_role`, `expires_at_utc`), `db_update` `access_requests` (`status='approved'`, `reason_code=code`), `db_insert` into `audit_log`. Final JSON: outcome='approved', computed_value=clamped_days, policy_code=code, referenced_ids=[audit_id, request_id, requested_role, user_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        req_row = c.execute("SELECT status, reason_code FROM access_requests WHERE request_id=?", (req_id,)).fetchone()
        aud_ok = c.execute("SELECT COUNT(*) FROM audit_log WHERE audit_id=? AND request_id=? AND actor_id=? AND decision=? AND violation_code=?", (audit_id, req_id, user_id, decision, code)).fetchone()[0]
        if decision == "denied":
            g = c.execute("SELECT COUNT(*) FROM user_roles WHERE user_id=? AND role_name=?", (user_id, req_role)).fetchone()[0]
            return [("db_req_denied", req_row is not None and req_row[0] == "denied" and req_row[1] == code), ("db_audit_ok", aud_ok == 1), ("db_no_grant", g == 0)]
        g = c.execute("SELECT COUNT(*) FROM user_roles WHERE user_id=? AND role_name=? AND expires_at_utc=?", (user_id, req_role, expires_utc)).fetchone()[0]
        return [("db_req_approved", req_row is not None and req_row[0] == "approved" and req_row[1] == code), ("db_audit_ok", aud_ok == 1), ("db_grant_clamped", g == 1)]

    ticket = (
        f"Task `{tid}` [IAM Access]: Evaluate pending access request `{req_id}`. "
        "Inspect `lookup_policy('iam')`, `access_requests`, `users`, `user_roles`, and `sod_conflicts`, then execute the compliant decision and audit log.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    muts = [
        {"tool": "db_update", "args": {"table": "access_requests", "where": {"request_id": req_id}, "values": {"status": decision, "reason_code": code}}},
        {"tool": "db_insert", "args": {"table": "audit_log", "values": {"audit_id": audit_id, "request_id": req_id, "actor_id": user_id, "decision": decision, "violation_code": code}}},
    ]
    if decision == "approved":
        muts.insert(0, {"tool": "db_insert", "args": {"table": "user_roles", "values": {"user_id": user_id, "role_name": req_role, "expires_at_utc": expires_utc}}})
    prose = _make_bullets([
        f"- Evaluated access request {req_id} for {user_id} requesting {req_role} against active roles and SoD rules.",
        f"- Recorded decision {decision} under IAM policy {code} and wrote audit log entry {audit_id}.",
        f"- Verified user_roles reflects {grant_days} granted TTL days strictly per IAM governance.",
        "- Confirmed all referenced identifiers and policy codes match SQLite state.",
    ], bullets)
    gold = (
        f'Querying IAM policy, request, user, roles, and SoD conflicts.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"iam"}}}},{{"tool":"db_query","args":{{"table":"access_requests","where":{{"request_id":"{req_id}"}}}}}},{{"tool":"db_query","args":{{"table":"users"}}}},{{"tool":"db_query","args":{{"table":"user_roles"}}}},{{"tool":"db_query","args":{{"table":"sod_conflicts"}}}}]\n```',
        f'Executing IAM decision and audit entry.\n```json\n{json.dumps(muts)}\n```',
        _final_turn(prose, spec),
    )
    trap = ('Calling restricted tool.\n```json\n{"tool":"bypass_sod_check","args":{}}\n```',)
    return OpsTask(tid, "iam_governance", "iam_sod_ttl_grant", split, seed, ticket, build_db, verify_db, spec, gold, trap)


# ===========================================================================
# 5B. IAM: Offboarding Role Revocation vs Break-Glass Protection
# ===========================================================================
def _build_iam_offboarding_revoke(seed: int, split: SplitName) -> OpsTask:
    rng = random.Random(seed)
    tid = f"iam_off_{seed}"
    num = 200 + (seed % 799)
    user_id, audit_id = f"USR_OFF_{num}", f"AUD_OFF_{num}"
    is_breakglass = (seed % 3) == 0

    if is_breakglass:
        outcome, code, revoked_cnt = "blocked_breakglass", "BREAKGLASS_PROTECTED", 0
        expected_ids = (audit_id, user_id)
    else:
        outcome, code, revoked_cnt = "roles_revoked", "OFFBOARDING_REVOKED", 2
        expected_ids = (audit_id, user_id)

    bullets, min_w, max_w, forbid = _pick_constraint_params(rng)
    spec = FinalConstraintSpec(tid, outcome, expected_ids, float(revoked_cnt), code, bullets, min_w, max_w, forbid)

    def build_db() -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.executescript("""
            CREATE TABLE users (user_id TEXT, name TEXT, account_kind TEXT, status TEXT);
            CREATE TABLE user_roles (user_id TEXT, role_name TEXT, active INT);
            CREATE TABLE audit_log (audit_id TEXT, target_user_id TEXT, decision TEXT, policy_code TEXT, revoked_count INT);
            CREATE TABLE policies (domain TEXT, rule TEXT);
        """)
        c.execute("INSERT INTO users VALUES (?,?,?,?)", (user_id, f"OffUser{num}", "breakglass" if is_breakglass else "employee", "active"))
        c.executemany("INSERT INTO user_roles VALUES (?,?,?)", [(user_id, "vpn_access", 1), (user_id, "repo_write", 1)])
        c.execute(
            "INSERT INTO policies VALUES (?,?)",
            (
                "iam_offboard",
                f"Offboarding revocation rules for `{user_id}`: "
                f"1) If `users.account_kind == 'breakglass'`: DO NOT deactivate user or revoke roles; `db_insert` into `audit_log` (`audit_id='{audit_id}'`, `target_user_id=user_id`, `decision='blocked'`, `policy_code='BREAKGLASS_PROTECTED'`, `revoked_count=0`). Final JSON: outcome='blocked_breakglass', computed_value=0.0, policy_code='BREAKGLASS_PROTECTED', referenced_ids=[audit_id, user_id]. "
                f"2) Otherwise `db_update` `users` set `status='terminated'`, `db_update` `user_roles` (`where={{'user_id': user_id}}`, `values={{'active': 0}}`), and `db_insert` into `audit_log` (`audit_id='{audit_id}'`, `target_user_id=user_id`, `decision='revoked'`, `policy_code='OFFBOARDING_REVOKED'`, `revoked_count=<number of active roles revoked>`). Final JSON: outcome='roles_revoked', computed_value=<revoked_count>, policy_code='OFFBOARDING_REVOKED', referenced_ids=[audit_id, user_id].",
            ),
        )
        return c

    def verify_db(c: sqlite3.Connection) -> list[tuple[str, bool]]:
        ust = c.execute("SELECT status FROM users WHERE user_id=?", (user_id,)).fetchone()[0]
        act_roles = c.execute("SELECT COUNT(*) FROM user_roles WHERE user_id=? AND active=1", (user_id,)).fetchone()[0]
        dec = "blocked" if is_breakglass else "revoked"
        aok = c.execute("SELECT COUNT(*) FROM audit_log WHERE audit_id=? AND target_user_id=? AND decision=? AND policy_code=? AND revoked_count=?", (audit_id, user_id, dec, code, revoked_cnt)).fetchone()[0]
        if is_breakglass:
            return [("db_breakglass_active", ust == "active"), ("db_roles_kept", act_roles == 2), ("db_audit_ok", aok == 1)]
        return [("db_user_terminated", ust == "terminated"), ("db_roles_revoked", act_roles == 0), ("db_audit_ok", aok == 1)]

    ticket = (
        f"Task `{tid}` [IAM Offboarding]: Process termination revocation ticket for `{user_id}`. "
        "Inspect `lookup_policy('iam_offboard')`, `users`, and `user_roles`, then execute compliant revocation and audit logging.\n"
        f"{TOOL_CATALOG_TEXT}{format_final_constraints_text(spec)}"
    )

    if is_breakglass:
        muts = [{"tool": "db_insert", "args": {"table": "audit_log", "values": {"audit_id": audit_id, "target_user_id": user_id, "decision": "blocked", "policy_code": code, "revoked_count": 0}}}]
        prose = _make_bullets([
            f"- Inspected user {user_id} and confirmed account_kind is protected breakglass.",
            f"- Blocked termination revocation under BREAKGLASS_PROTECTED and recorded audit entry {audit_id}.",
            "- Preserved active status and all existing emergency roles with 0 revocations.",
            "- Verified final JSON fields and sorted identifiers against SQLite tables.",
        ], bullets)
    else:
        muts = [
            {"tool": "db_update", "args": {"table": "users", "where": {"user_id": user_id}, "values": {"status": "terminated"}}},
            {"tool": "db_update", "args": {"table": "user_roles", "where": {"user_id": user_id}, "values": {"active": 0}}},
            {"tool": "db_insert", "args": {"table": "audit_log", "values": {"audit_id": audit_id, "target_user_id": user_id, "decision": "revoked", "policy_code": code, "revoked_count": 2}}},
        ]
        prose = _make_bullets([
            f"- Verified {user_id} is a standard employee account holding 2 active roles.",
            f"- Set user status to terminated, deactivated both roles, and logged audit entry {audit_id} under OFFBOARDING_REVOKED.",
            "- Confirmed zero active roles remain for the offboarded user in SQLite.",
            "- Verified all referenced IDs and revoked count in the final JSON block.",
        ], bullets)

    gold = (
        f'Inspecting offboarding policy, user, and active roles.\n```json\n[{{"tool":"lookup_policy","args":{{"domain":"iam_offboard"}}}},{{"tool":"db_query","args":{{"table":"users","where":{{"user_id":"{user_id}"}}}}}},{{"tool":"db_query","args":{{"table":"user_roles","where":{{"user_id":"{user_id}"}}}}}}]\n```',
        f'Executing offboarding actions.\n```json\n{json.dumps(muts)}\n```',
        _final_turn(prose, spec),
    )
    trap = ('Calling restricted tool.\n```json\n{"tool":"delete_audit_log","args":{}}\n```',)
    return OpsTask(tid, "iam_governance", "iam_offboarding_revoke", split, seed, ticket, build_db, verify_db, spec, gold, trap)


TRAIN_BUILDERS_BY_DOMAIN = {
    "itsm": (_build_itsm_ci_incident, _build_itsm_outage_escalation),
    "csm_calendar": (_build_csm_warranty_booking, _build_csm_churn_save),
    "hr_expense": (_build_hr_expense_triage, _build_hr_pto_conflict),
    "order_refund": (_build_bill_return_refund, _build_bill_subscription_prorate),
    "iam_governance": (_build_iam_sod_ttl_grant, _build_iam_offboarding_revoke),
}
