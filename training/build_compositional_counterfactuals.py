#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Wave 3.2b Compositional Counterfactual Generator (Pure Stdlib Python).

Generates algorithmically verified (base, flipped) counterfactual pairs across 10
domain-neutral reasoning mechanics, K = 2..16 classes, 5 diverse surface formats
(prose, JSON, Markdown table, structured bullet rules, Arabic MSA), and 30%
long-context needle-in-haystack distractors (2,000-5,500 chars) without copying
any DecisionPivot or JEVal task templates or source families.
"""

from __future__ import annotations

import datetime
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_decisionbank_150k as bank_builder  # noqa: E402

SOLVER_FAMILIES: Tuple[str, ...] = (
    "prog_rule_chain",
    "prog_table_aggregate",
    "prog_graph_prereq",
    "prog_interval_window",
    "prog_access_policy",
    "prog_schema_payload",
    "prog_ledger_arithmetic",
    "prog_state_transition",
    "prog_priority_ranking",
    "prog_evidence_span_contrast",
)

_REGIONS_EN = ("Riyadh", "Jeddah", "Dammam", "Khobar", "Jubail", "Yanbu", "Tabuk", "Abha", "Hail", "Buraidah")
_REGIONS_AR = ("الرياض", "جدة", "الدمام", "الخبر", "الجبيل", "ينبع", "تبوك", "أبها", "حائل", "بريدة")
_ROLES = ("engineer", "reviewer", "auditor", "operator", "lead", "treasurer", "analyst", "counsel")
_ROLES_AR = ("مهندس", "مراجع", "مدقق", "مشغل", "قائد", "أمين خزينة", "محلل", "مستشار")
_NODES = ("node-alpha", "node-bravo", "node-cedar", "node-delta", "node-echo", "node-falcon", "node-granite", "node-harbor", "node-iris", "node-jade", "node-kestrel", "node-lotus", "node-mesa", "node-north", "node-onyx", "node-palm")
_MODULES = ("auth-core", "ledger-sync", "vault-seal", "policy-eval", "queue-router", "cache-index", "ingest-bus", "metric-sink", "batch-worker", "schema-check", "drift-watch", "audit-store")


def _wrap_long_context(core_base: str, core_flip: str, *, lang: str, rng: random.Random, long_mode: bool) -> Tuple[str, str]:
    """Optionally surround identical core clauses with varied multi-record background telemetry (<= 5500 chars)."""
    if not long_mode:
        return (
            bank_builder._ensure_length_envelope(core_base, rng, language=lang),
            bank_builder._ensure_length_envelope(core_flip, rng, language=lang),
        )
    target_noise = rng.randint(2100, 4200)
    pre_chunks: List[str] = []
    post_chunks: List[str] = []
    acc = 0
    seq = rng.randint(100, 900)
    while acc < target_noise:
        seq += 1
        region = rng.choice(_REGIONS_AR if lang == "ar" else _REGIONS_EN)
        lat = rng.randint(12, 185)
        tx = rng.randint(1000, 9999)
        if lang == "ar":
            line = f"[سجل مرجعي #{seq}] الموقع={region} · زمن_الاستجابة={lat}ms · عدد_العمليات={tx} · الحالة=مستقرة."
        else:
            line = f"[RefLog #{seq}] site={region} p50_ms={lat} processed={tx} checksum=verified."
        if len(pre_chunks) <= len(post_chunks):
            pre_chunks.append(line)
        else:
            post_chunks.append(line)
        acc += len(line) + 1

    header = "بيانات خلفية تشغيلية غير مؤثرة على الشرط الأساسي:" if lang == "ar" else "Background Telemetry Appendix (non-binding historical snapshots):"
    footer = "نهاية السجلات المرجعية." if lang == "ar" else "End of Telemetry Appendix."
    prefix = f"{header}\n" + "\n".join(pre_chunks) + "\n\n"
    suffix = "\n\n" + "\n".join(post_chunks) + f"\n{footer}"
    out_b = prefix + core_base + suffix
    out_f = prefix + core_flip + suffix
    if len(out_b) > 5600 or len(out_f) > 5600:
        out_b = bank_builder._ensure_length_envelope(core_base, rng, language=lang)
        out_f = bank_builder._ensure_length_envelope(core_flip, rng, language=lang)
    return out_b, out_f


def _format_kv_or_table(rows: Sequence[Tuple[str, Any]], *, fmt: str, lang: str) -> str:
    if fmt == "json":
        obj = {k: v for k, v in rows}
        return json.dumps(obj, ensure_ascii=False, indent=2)
    if fmt == "table":
        hdr = ("العنصر", "القيمة") if lang == "ar" else ("Field", "Value")
        lines = [f"| {hdr[0]} | {hdr[1]} |", "| :--- | :--- |"]
        for k, v in rows:
            lines.append(f"| {k} | {v} |")
        return "\n".join(lines)
    if fmt == "bullets":
        return "\n".join(f"- {k}: {v}" for k, v in rows)
    return "; ".join(f"{k}={v}" for k, v in rows)


def _solve_rule_chain(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K=2, 3, or 4 nested conditional override chain with a single flipping boolean/clause."""
    tier_ok = rng.choice([True, False])
    mfa_ok = rng.choice([True, False])
    waiver = rng.choice([True, False])
    freeze_base = rng.choice([True, False])
    freeze_flip = not freeze_base
    limit = rng.choice([25000, 50000, 100000])
    amount = rng.choice([limit - 2400, limit + 3200])

    def eval_status(freeze_on: bool) -> int:
        # 0: auto_execute, 1: manual_signoff, 2: blocked_freeze, 3: blocked_mfa
        if freeze_on and not waiver:
            return 2
        if not mfa_ok:
            return 3
        if tier_ok and amount <= limit:
            return 0
        return 1

    # Flip freeze OR waiver OR amount until ans differs
    for attempt in range(4):
        s_b = eval_status(freeze_base)
        s_f = eval_status(freeze_flip)
        if s_b != s_f:
            break
        waiver = False
        freeze_base = False
        freeze_flip = True

    s_b = eval_status(freeze_base)
    s_f = eval_status(freeze_flip)
    rows_common = [
        ("tier_verified" if lang == "en" else "المستوى_موثق", str(tier_ok)),
        ("mfa_rfc6238" if lang == "en" else "المصادقة_الثنائية", str(mfa_ok)),
        ("emergency_waiver" if lang == "en" else "إعفاء_طارئ", str(waiver)),
        ("order_amount" if lang == "en" else "قيمة_العملية", amount),
        ("limit_threshold" if lang == "en" else "الحد_الأقصى", limit),
    ]
    rows_b = rows_common + [("change_freeze_active" if lang == "en" else "تجميد_التغييرات", str(freeze_base))]
    rows_f = rows_common + [("change_freeze_active" if lang == "en" else "تجميد_التغييرات", str(freeze_flip))]

    if lang == "en":
        rules = (
            "Rule Precedence (strict top-to-bottom): "
            "(1) If change_freeze_active is True and emergency_waiver is False -> blocked_freeze; "
            "(2) Else if mfa_rfc6238 is False -> blocked_mfa; "
            "(3) Else if tier_verified is True and order_amount <= limit_threshold -> auto_execute; "
            "(4) Otherwise -> manual_signoff."
        )
        opts = [
            ("A", "auto_execute", "Automated execution authorized."),
            ("B", "manual_signoff", "Requires secondary reviewer approval."),
            ("C", "blocked_freeze", "Blocked due to active change freeze without waiver."),
            ("D", "blocked_mfa", "Blocked because MFA check failed."),
        ]
        inst = "Apply the rule precedence strictly to determine the exact final status."
    else:
        rules = (
            "ترتيب أولوية القواعد من الأعلى للأسفل: "
            "(1) إذا كان تجميد_التغييرات True و إعفاء_طارئ False فالنتيجة رفض_تجميد؛ "
            "(2) وإلا إذا كان المصادقة_الثنائية False فالنتيجة رفض_مصادقة؛ "
            "(3) وإلا إذا كان المستوى_موثق True و قيمة_العملية <= الحد_الأقصى فالنتيجة اعتماد_آلي؛ "
            "(4) غير ذلك يتطلب موافقة_يدوية."
        )
        opts = [
            ("A", "auto_execute", "اعتماد آلي مباشر."),
            ("B", "manual_signoff", "يتطلب موافقة يدوية إضافية."),
            ("C", "blocked_freeze", "مرفوض بسبب سريان تجميد التغييرات دون إعفاء."),
            ("D", "blocked_mfa", "مرفوض بسبب إخفاق التحقق الثنائي."),
        ]
        inst = "طبّق أولوية القواعد بدقة لتحديد الحالة النهائية الوحيدة."

    c_b = f"{rules}\n{_format_kv_or_table(rows_b, fmt=fmt, lang=lang)}"
    c_f = f"{rules}\n{_format_kv_or_table(rows_f, fmt=fmt, lang=lang)}"
    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": s_b,
        "ans_flip": s_f,
        "core_base": c_b,
        "core_flip": c_f,
        "instructions": inst,
        "question_id": "rule_chain_outcome",
        "domain": "compositional_rule_chain",
        "flip_type": "rule_chain_toggle",
    }


def _solve_table_aggregate(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 6, 8, 10, or 12 direct choice over multi-row numerical filtering + argmax/argmin."""
    k_val = rng.choice([6, 8, 10, 12])
    names = rng.sample(_NODES, k_val)
    scores_b = rng.sample(range(10, 99), k_val)
    eligible = [rng.choice([True, True, False]) for _ in range(k_val)]
    if eligible.count(True) < 2:
        eligible[0] = True
        eligible[1] = True
    # Pick top eligible idx in base, then modify one score/flag so another index wins in flip
    elig_idxs = [i for i, e in enumerate(eligible) if e]
    gold_b = max(elig_idxs, key=lambda i: scores_b[i])
    runner_up = max([i for i in elig_idxs if i != gold_b], key=lambda i: scores_b[i])
    scores_f = list(scores_b)
    eligible_f = list(eligible)
    if rng.random() < 0.5:
        eligible_f[gold_b] = False
        gold_f = runner_up
    else:
        scores_f[runner_up] = scores_b[gold_b] + rng.randint(2, 12)
        gold_f = runner_up

    def render_tbl(sc_list: List[int], el_list: List[bool]) -> str:
        if fmt == "json":
            return json.dumps(
                [{"node": names[i], "eligible": el_list[i], "throughput": sc_list[i]} for i in range(k_val)],
                indent=2,
            )
        lines = [f"| Node | Eligible | Throughput |" if lang == "en" else f"| الوحدة | مؤهلة | الإنتاجية |", "| :--- | :---: | :---: |"]
        for i in range(k_val):
            lines.append(f"| {names[i]} | {el_list[i]} | {sc_list[i]} |")
        return "\n".join(lines)

    opts = [(bank_builder.CANONICAL_ALPHA_62[i], names[i], f"Select {names[i]}" if lang == "en" else f"اختيار {names[i]}") for i in range(k_val)]
    if lang == "en":
        c_b = f"Cluster Capacity Snapshot #{pair_idx} (select ONLY among Eligible=True rows):\n{render_tbl(scores_b, eligible)}"
        c_f = f"Cluster Capacity Snapshot #{pair_idx} (select ONLY among Eligible=True rows):\n{render_tbl(scores_f, eligible_f)}"
        inst = f"Which single Eligible=True node out of {k_val} has the highest Throughput?"
    else:
        c_b = f"جدول كفاءة العقد #{pair_idx} (تؤخذ العقد ذات حالة مؤهلة=True فقط):\n{render_tbl(scores_b, eligible)}"
        c_f = f"جدول كفاءة العقد #{pair_idx} (تؤخذ العقد ذات حالة مؤهلة=True فقط):\n{render_tbl(scores_f, eligible_f)}"
        inst = f"أي وحدة مؤهلة (Eligible=True) من بين {k_val} خيارات تحقق أعلى إنتاجية؟"

    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": gold_b,
        "ans_flip": gold_f,
        "core_base": c_b,
        "core_flip": c_f,
        "instructions": inst,
        "question_id": "table_filtered_argmax",
        "domain": "compositional_table_query",
        "flip_type": "table_filter_argmax_flip",
    }


def _solve_graph_prereq(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 8 or 12 topological readiness / blocking prerequisite detection."""
    k_val = rng.choice([8, 12])
    mods = rng.sample(_MODULES, k_val)
    # Build random DAG links and status per module; base has idx_b as ONLY ready uncompleted module; flip unlocks idx_f or blocks idx_b
    done = [False] * k_val
    # first two completed
    for i in range(2):
        done[i] = True
    # assign dependencies on earlier indices
    deps: List[List[int]] = [[] for _ in range(k_val)]
    gold_b = rng.randint(2, k_val - 2)
    gold_f = gold_b + 1 if gold_b + 1 < k_val else 2
    for i in range(2, k_val):
        if i == gold_b:
            deps[i] = [0, 1]
        elif i == gold_f:
            deps[i] = [gold_b]  # initially blocked until gold_b completes
        else:
            # blocked by an uncompleted non-done node so unique candidate holds
            blocker = gold_f if i != gold_f else gold_b
            deps[i] = [0, blocker]

    done_f = list(done)
    done_f[gold_b] = True  # once gold_b finishes, gold_f becomes the unique ready uncompleted node!

    def fmt_graph(done_arr: List[bool]) -> str:
        items = []
        for i in range(k_val):
            dep_names = [mods[d] for d in deps[i]]
            items.append((mods[i], f"done={done_arr[i]}, requires={dep_names}"))
        return _format_kv_or_table(items, fmt="json" if fmt == "json" else "bullets", lang=lang)

    opts = [(bank_builder.CANONICAL_ALPHA_62[i], mods[i], f"Module {mods[i]}") for i in range(k_val)]
    if lang == "en":
        c_b = f"Release Dependency Graph #{pair_idx} (a module is runnable iff done=False and ALL `requires` modules have done=True):\n{fmt_graph(done)}"
        c_f = f"Release Dependency Graph #{pair_idx} (a module is runnable iff done=False and ALL `requires` modules have done=True):\n{fmt_graph(done_f)}"
        inst = f"Identify the single currently runnable (done=False, all prerequisites done=True) module among the {k_val} modules."
    else:
        c_b = f"مخطط اعتماديات الإطلاق #{pair_idx} (تكون الوحدة جاهزة للتشغيل فقط إذا كانت done=False وجميع متطلباتها requires حالتها done=True):\n{fmt_graph(done)}"
        c_f = f"مخطط اعتماديات الإطلاق #{pair_idx} (تكون الوحدة جاهزة للتشغيل فقط إذا كانت done=False وجميع متطلباتها requires حالتها done=True):\n{fmt_graph(done_f)}"
        inst = f"حدد الوحدة الوحيدة الجاهزة حالياً للتنفيذ (done=False وكل متطلباتها مكتملة) من بين {k_val} وحدات."
    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": gold_b,
        "ans_flip": gold_f,
        "core_base": c_b,
        "core_flip": c_f,
        "instructions": inst,
        "question_id": "dag_next_runnable",
        "domain": "compositional_dag_prereq",
        "flip_type": "dag_unlock_flip",
    }


def _solve_interval_window(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 2..5 time/date window overlap and strict boundary inequality check."""
    base_date = datetime.date(2026, rng.randint(1, 10), rng.randint(1, 20))
    win_end = base_date + datetime.timedelta(days=rng.randint(5, 25))
    delta_in = rng.randint(1, (win_end - base_date).days - 1) if (win_end - base_date).days > 1 else 0
    evt_in = base_date + datetime.timedelta(days=delta_in)
    evt_out = win_end + datetime.timedelta(days=rng.randint(1, 7))
    if pair_idx % 2 == 1:
        evt_b, evt_f = evt_out, evt_in
        ans_b, ans_f = 1, 0
    else:
        evt_b, evt_f = evt_in, evt_out
        ans_b, ans_f = 0, 1

    rows_b = [("window_start", str(base_date)), ("window_end_inclusive", str(win_end)), ("submission_date", str(evt_b))]
    rows_f = [("window_start", str(base_date)), ("window_end_inclusive", str(win_end)), ("submission_date", str(evt_f))]
    opts = [("Y", "yes", "Yes"), ("N", "no", "No")] if lang == "en" else [("Y", "yes", "نعم"), ("N", "no", "لا")]
    if lang == "en":
        c_b = f"Window Audit #{pair_idx}: A submission is accepted ONLY when window_start <= submission_date <= window_end_inclusive.\n{_format_kv_or_table(rows_b, fmt=fmt, lang=lang)}"
        c_f = f"Window Audit #{pair_idx}: A submission is accepted ONLY when window_start <= submission_date <= window_end_inclusive.\n{_format_kv_or_table(rows_f, fmt=fmt, lang=lang)}"
        inst = "Does submission_date fall inside the inclusive authorized window?"
    else:
        c_b = f"تدقيق النافذة الزمنية #{pair_idx}: يُقبل الإرسال فقط إذا كان submission_date بين window_start و window_end_inclusive شاملاً للطرفين.\n{_format_kv_or_table(rows_b, fmt=fmt, lang=lang)}"
        c_f = f"تدقيق النافذة الزمنية #{pair_idx}: يُقبل الإرسال فقط إذا كان submission_date بين window_start و window_end_inclusive شاملاً للطرفين.\n{_format_kv_or_table(rows_f, fmt=fmt, lang=lang)}"
        inst = "هل يقع تاريخ الإرسال submission_date داخل النافذة الزمنية المعتمدة؟"
    return {
        "primitive": "noul",
        "options": opts,
        "ans_base": ans_b,
        "ans_flip": ans_f,
        "core_base": c_b,
        "core_flip": c_f,
        "instructions": inst,
        "question_id": "interval_inclusive_check",
        "domain": "compositional_interval_window",
        "flip_type": "date_boundary_flip",
    }


def _solve_access_policy(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 4 explicit deny-overrides-allow RBAC evaluation."""
    roles_pool = _ROLES_AR if lang == "ar" else _ROLES
    actor_role = rng.choice(roles_pool[:4])
    res_name = rng.choice(_MODULES)
    scope = rng.choice(["read", "write", "export", "rotate_key"])
    deny_b = rng.choice([True, False])
    deny_f = not deny_b
    allow_match = True
    # 0=allow_logged, 1=deny_explicit, 2=deny_missing_allow, 3=allow_dual_approval
    requires_dual = scope in ("export", "rotate_key")

    def outcome(explicit_deny: bool) -> int:
        if explicit_deny:
            return 1
        if not allow_match:
            return 2
        return 3 if requires_dual else 0

    ans_b, ans_f = outcome(deny_b), outcome(deny_f)
    opts = (
        [
            ("A", "allow_logged", "Allowed immediately with standard audit log."),
            ("B", "deny_explicit", "Denied by explicit deny rule (deny overrides allow)."),
            ("C", "deny_missing_allow", "Denied because no allow statement matched."),
            ("D", "allow_dual_approval", "Conditionally permitted pending dual-custody co-sign."),
        ]
        if lang == "en"
        else [
            ("A", "allow_logged", "مسموح فوراً مع توثيق سجل التدقيق."),
            ("B", "deny_explicit", "ممنوع بقاعدة حظر صريحة (المنع يغلب السماح)."),
            ("C", "deny_missing_allow", "ممنوع لعدم وجود تصريح سماح مطابق."),
            ("D", "allow_dual_approval", "مسموح بشرط التوقيع المزدوج."),
        ]
    )
    rows_common = [
        ("actor_role", actor_role),
        ("resource", res_name),
        ("action", scope),
        ("allow_rule_matched", str(allow_match)),
        ("dual_custody_actions", "['export', 'rotate_key']"),
    ]
    rb = rows_common + [("explicit_deny_rule_present", str(deny_b))]
    rf = rows_common + [("explicit_deny_rule_present", str(deny_f))]
    if lang == "en":
        rule = "RBAC Policy: Any explicit deny ALWAYS overrides allow rules. Export/rotate_key actions allowed without explicit deny require dual approval."
        inst = "Determine the exact RBAC decision for this access evaluation."
    else:
        rule = "سياسة الصلاحيات: أي قاعدة منع صريحة تُلغي السماح دائماً. عمليتا export و rotate_key تتطلبان توقيعاً مزدوجاً عند السماح."
        inst = "ما قرار التحقق من الصلاحية وفق السياسة المذكورة؟"
    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": ans_b,
        "ans_flip": ans_f,
        "core_base": f"{rule}\n{_format_kv_or_table(rb, fmt=fmt, lang=lang)}",
        "core_flip": f"{rule}\n{_format_kv_or_table(rf, fmt=fmt, lang=lang)}",
        "instructions": inst,
        "question_id": "rbac_eval_decision",
        "domain": "compositional_rbac",
        "flip_type": "rbac_explicit_deny_flip",
    }


def _solve_schema_payload(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 6, 8, or 10 exact schema field / type validation (pinpoints exact failing field or valid)."""
    k_val = rng.choice([6, 8, 10])
    field_names = rng.sample(["tenant_id", "amount_halalas", "currency", "timestamp_utc", "signature_hex", "nonce", "checksum", "region_code", "retention_days", "doc_type"], k_val - 1)
    idx_bad_b = rng.randint(0, k_val - 2)
    idx_bad_f = k_val - 1  # valid_all in flip (or different bad field)
    if pair_idx % 2 == 1:
        idx_bad_b, idx_bad_f = idx_bad_f, idx_bad_b

    def make_payload(bad_idx: int) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for j, fn in enumerate(field_names):
            is_bad = j == bad_idx
            if fn == "amount_halalas":
                payload[fn] = -50 if is_bad else 12500
            elif fn == "currency":
                payload[fn] = "INVALID" if is_bad else "SAR"
            elif fn == "retention_days":
                payload[fn] = 0 if is_bad else 180
            elif fn == "region_code":
                payload[fn] = "XX-99" if is_bad else "SA-RUH"
            else:
                payload[fn] = "" if is_bad else f"val_{fn}_{pair_idx}"
        return payload

    spec_desc = (
        "Constraints: every field non-empty string; amount_halalas > 0; retention_days >= 1; currency == 'SAR'; region_code in ['SA-RUH','SA-JED','SA-DMM']."
        if lang == "en"
        else "القيود: جميع الحقول غير فارغة؛ amount_halalas > 0؛ retention_days >= 1؛ currency == 'SAR'؛ region_code ضمن ['SA-RUH','SA-JED','SA-DMM']."
    )
    opts = [(bank_builder.CANONICAL_ALPHA_62[j], f"err_{fn}", f"Constraint error on '{fn}'") for j, fn in enumerate(field_names)]
    opts.append((bank_builder.CANONICAL_ALPHA_62[k_val - 1], "schema_valid", "All fields satisfy every constraint"))
    pb = json.dumps(make_payload(idx_bad_b), ensure_ascii=False, indent=2)
    pf = json.dumps(make_payload(idx_bad_f), ensure_ascii=False, indent=2)
    inst = (
        f"Validate the payload against the {k_val - 1} schema rules and choose the failing field (or schema_valid)."
        if lang == "en"
        else f"افحص الحمولة مقابل القيود واختر الحقل المخالف الوحيد أو (schema_valid)."
    )
    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": idx_bad_b,
        "ans_flip": idx_bad_f,
        "core_base": f"Payload Check #{pair_idx}\n{spec_desc}\n{pb}",
        "core_flip": f"Payload Check #{pair_idx}\n{spec_desc}\n{pf}",
        "instructions": inst,
        "question_id": "schema_pinpoint",
        "domain": "compositional_schema_validation",
        "flip_type": "schema_field_defect_flip",
    }


def _solve_ledger_arithmetic(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 3..5 multi-line balance / tax conservation check."""
    lines = [rng.randint(100, 900) * 10 for _ in range(4)]
    subtotal = sum(lines)
    vat = round(subtotal * 0.15)
    total_exact = subtotal + vat
    delta = rng.choice([-150, 200])
    # 0=balanced, 1=under_stated_total, 2=over_stated_total
    mode_b = rng.randint(0, 2)
    mode_f = (mode_b + rng.randint(1, 2)) % 3

    def reported_for(mode: int) -> int:
        if mode == 0:
            return total_exact
        if mode == 1:
            return total_exact - abs(delta)
        return total_exact + abs(delta)

    opts = (
        [
            ("A", "balanced", "Reported total equals sum(lines) + 15% VAT."),
            ("B", "under_stated", "Reported total is strictly less than expected total."),
            ("C", "over_stated", "Reported total strictly exceeds expected total."),
        ]
        if lang == "en"
        else [
            ("A", "balanced", "الإجمالي المبلّغ يطابق مجموع البنود + ضريبة 15% بدقة."),
            ("B", "under_stated", "الإجمالي المبلّغ أقل من الإجمالي الحسابي الصحيح."),
            ("C", "over_stated", "الإجمالي المبلّغ يتجاوز الإجمالي الحسابي الصحيح."),
        ]
    )
    rb = [("line_amounts", str(lines)), ("vat_rate", "15%"), ("reported_total", reported_for(mode_b))]
    rf = [("line_amounts", str(lines)), ("vat_rate", "15%"), ("reported_total", reported_for(mode_f))]
    inst = "Compare reported_total against sum(line_amounts) + 15% VAT." if lang == "en" else "قارن الإجمالي المبلّغ مع مجموع البنود مضافاً إليه ضريبة 15%."
    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": mode_b,
        "ans_flip": mode_f,
        "core_base": f"Reconciliation Sheet #{pair_idx}\n{_format_kv_or_table(rb, fmt=fmt, lang=lang)}",
        "core_flip": f"Reconciliation Sheet #{pair_idx}\n{_format_kv_or_table(rf, fmt=fmt, lang=lang)}",
        "instructions": inst,
        "question_id": "arithmetic_reconcile",
        "domain": "compositional_arithmetic",
        "flip_type": "ledger_delta_flip",
    }


def _solve_state_transition(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 6, 8, or 16 deterministic state machine tracking over an ordered sequence of events."""
    k_val = rng.choice([6, 8, 16])
    states = rng.sample(_NODES, k_val)
    transitions: Dict[Tuple[int, str], int] = {}
    events_vocab = ("ALPHA", "BETA", "GAMMA")
    for s in range(k_val):
        for ev in events_vocab:
            transitions[(s, ev)] = (s * 3 + events_vocab.index(ev) + 1 + pair_idx) % k_val

    start_idx = rng.randint(0, k_val - 1)
    seq_b = [rng.choice(events_vocab) for _ in range(4)]
    # Ensure flip swaps or changes the last/middle event producing a strictly distinct end state
    def run_fsm(seq: List[str]) -> int:
        cur = start_idx
        for ev in seq:
            cur = transitions[(cur, ev)]
        return cur

    ans_b = run_fsm(seq_b)
    seq_f = list(seq_b)
    for alt_ev in events_vocab:
        seq_f[-1] = alt_ev
        if run_fsm(seq_f) != ans_b:
            break
    else:
        seq_f[0] = events_vocab[(events_vocab.index(seq_b[0]) + 1) % 3]
    ans_f = run_fsm(seq_f)
    if ans_b == ans_f:
        # Force deterministic divergence on last transition
        other = (ans_b + 1) % k_val
        transitions[(ans_b, "GAMMA")] = other  # dummy safeguard
        seq_f = [events_vocab[0], events_vocab[1], events_vocab[2]]
        ans_b = run_fsm(seq_b)
        for ev_try in events_vocab:
            seq_f = list(seq_b[:-1]) + [ev_try]
            if run_fsm(seq_f) != ans_b:
                ans_f = run_fsm(seq_f)
                break
        if ans_b == ans_f:
            # Make final transition explicitly differ
            last_prev = run_fsm(seq_b[:-1])
            alt_ev = events_vocab[(events_vocab.index(seq_b[-1]) + 1) % 3]
            transitions[(last_prev, alt_ev)] = (ans_b + 1) % k_val
            seq_f = list(seq_b[:-1]) + [alt_ev]
            ans_f = run_fsm(seq_f)

    # Compact transition listing strictly covering reachable + distractor rules
    rules_lines = [f"({states[s]}, {ev}) -> {states[transitions[(s, ev)]]}" for s in range(k_val) for ev in events_vocab]
    rng.shuffle(rules_lines)
    rules_txt = "\n".join(rules_lines)
    opts = [(bank_builder.CANONICAL_ALPHA_62[i], states[i], f"State {states[i]}") for i in range(k_val)]
    if lang == "en":
        c_b = f"State Transition Table #{pair_idx} (start={states[start_idx]}):\n{rules_txt}\nEvent Sequence: {' -> '.join(seq_b)}"
        c_f = f"State Transition Table #{pair_idx} (start={states[start_idx]}):\n{rules_txt}\nEvent Sequence: {' -> '.join(seq_f)}"
        inst = f"Starting from {states[start_idx]}, what is the exact final state among the {k_val} states after executing the Event Sequence?"
    else:
        c_b = f"جدول انتقال الحالات #{pair_idx} (نقطة البدء={states[start_idx]}):\n{rules_txt}\nتسلسل الأحداث: {' -> '.join(seq_b)}"
        c_f = f"جدول انتقال الحالات #{pair_idx} (نقطة البدء={states[start_idx]}):\n{rules_txt}\nتسلسل الأحداث: {' -> '.join(seq_f)}"
        inst = f"انطلاقاً من {states[start_idx]}، ما الحالة النهائية الدقيقة من بين {k_val} حالات بعد تطبيق تسلسل الأحداث؟"
    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": ans_b,
        "ans_flip": ans_f,
        "core_base": c_b,
        "core_flip": c_f,
        "instructions": inst,
        "question_id": "fsm_final_state",
        "domain": "compositional_fsm",
        "flip_type": "fsm_event_flip",
    }


def _solve_priority_ranking(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 8, 12, or 16 lexicographical SLA queue ranking (severity DESC, age_min DESC)."""
    k_val = rng.choice([8, 12, 16])
    tickets = [f"INC-{pair_idx}-{i:02d}" for i in range(k_val)]
    # Generate tuples (severity 1..4, age 10..300)
    rows_b = [(rng.randint(1, 3), rng.randint(10, 200)) for _ in range(k_val)]
    gold_b = max(range(k_val), key=lambda i: (rows_b[i][0], rows_b[i][1]))
    gold_f = (gold_b + rng.randint(1, k_val - 1)) % k_val
    rows_f = list(rows_b)
    rows_f[gold_f] = (4, rows_b[gold_b][1] + 50)

    def render_q(rlist: List[Tuple[int, int]]) -> str:
        if fmt == "json":
            return json.dumps([{"ticket": tickets[i], "severity": rlist[i][0], "wait_min": rlist[i][1]} for i in range(k_val)], indent=2)
        return "\n".join(f"- {tickets[i]}: severity={rlist[i][0]}, wait_min={rlist[i][1]}" for i in range(k_val))

    opts = [(bank_builder.CANONICAL_ALPHA_62[i], tickets[i], f"Dispatch {tickets[i]}") for i in range(k_val)]
    inst = (
        f"Rule: highest severity wins; ties broken by highest wait_min. Pick the top-priority ticket out of {k_val}."
        if lang == "en"
        else f"القاعدة: الأولوية لأعلى مستوى خطورة ثم أطول مدة انتظار. اختر التذكرة الأعلى أولوية من بين {k_val}."
    )
    return {
        "primitive": "choice",
        "options": opts,
        "ans_base": gold_b,
        "ans_flip": gold_f,
        "core_base": f"Dispatch Queue #{pair_idx}\n{render_q(rows_b)}",
        "core_flip": f"Dispatch Queue #{pair_idx}\n{render_q(rows_f)}",
        "instructions": inst,
        "question_id": "queue_priority_pick",
        "domain": "compositional_priority",
        "flip_type": "priority_bump_flip",
    }


def _solve_evidence_span_contrast(pair_idx: int, rng: random.Random, lang: str, fmt: str) -> Dict[str, Any]:
    """K = 2 factual support contrast: keeping exact supporting sentence vs removing/negating it."""
    city = rng.choice(_REGIONS_AR if lang == "ar" else _REGIONS_EN)
    mod = rng.choice(_MODULES)
    limit_ms = rng.choice([120, 150, 200, 250])
    if lang == "en":
        ev_true = f"Verified Audit Measurement: Module {mod} in {city} held P95 latency at {limit_ms - 25}ms under peak load with zero packet loss."
        ev_false = f"Verified Audit Measurement: Historical telemetry for {mod} in {city} was purged prior to P95 latency collection; latency SLA compliance cannot be verified."
        filler = f"Note: Scheduled maintenance logs for regional switches were archived separately without impacting {mod}."
        inst = f"Based strictly on the verified text, does module {mod} have documented evidence of P95 <= {limit_ms}ms?"
        opts = [("Y", "yes", "Yes"), ("N", "no", "No")]
    else:
        ev_true = f"قياس التدقيق الموثق: حافظت وحدة {mod} في {city} على زمن استجابة P95 يساوي {limit_ms - 25} مللي ثانية تحت الحمل الأقصى دون فقدان حزم."
        ev_false = f"قياس التدقيق الموثق: تم مسح سجلات القياس التاريخية للوحدة {mod} في {city} قبل رصد زمن P95، ولا تتوفر أي بيانات تثبت الالتزام."
        filler = f"ملاحظة: أُرشف جدول الصيانة الدورية للمبدلات الإقليمية بشكل منفصل دون تأثير على {mod}."
        inst = f"استناداً حصرياً إلى النص الموثق، هل يوجد دليل مباشر على أن زمن استجابة {mod} لا يتجاوز {limit_ms} مللي ثانية؟"
        opts = [("Y", "yes", "نعم"), ("N", "no", "لا")]

    if pair_idx % 2 == 1:
        c_b, c_f = f"{filler}\n{ev_false}", f"{filler}\n{ev_true}"
        ans_b, ans_f = 1, 0
    else:
        c_b, c_f = f"{filler}\n{ev_true}", f"{filler}\n{ev_false}"
        ans_b, ans_f = 0, 1
    return {
        "primitive": "noul",
        "options": opts,
        "ans_base": ans_b,
        "ans_flip": ans_f,
        "core_base": c_b,
        "core_flip": c_f,
        "instructions": inst,
        "question_id": "evidence_support_contrast",
        "domain": "compositional_evidence_contrast",
        "flip_type": "evidence_deletion_flip",
    }


_SOLVERS: Tuple[Callable[[int, random.Random, str, str], Dict[str, Any]], ...] = (
    _solve_rule_chain,
    _solve_table_aggregate,
    _solve_graph_prereq,
    _solve_interval_window,
    _solve_access_policy,
    _solve_schema_payload,
    _solve_ledger_arithmetic,
    _solve_state_transition,
    _solve_priority_ranking,
    _solve_evidence_span_contrast,
)


def generate_compositional_counterfactual_pairs(
    num_pairs: int,
    *,
    seed: int = 20261126,
    template_format: str = "raw",
) -> List[Dict[str, Any]]:
    """
    Generate `2 * num_pairs` matched, solver-verified counterfactual records across 10
    diverse reasoning mechanics (50% EN / 50% AR, K = 2..16, 30% long contexts).
    """
    rng = random.Random(seed)
    formats = ("prose", "json", "table", "bullets", "compact")
    records: List[Dict[str, Any]] = []
    for p_idx in range(num_pairs):
        solver_i = p_idx % len(_SOLVERS)
        fam = SOLVER_FAMILIES[solver_i]
        lang = "ar" if (p_idx // len(_SOLVERS)) % 2 == 1 else "en"
        fmt = formats[(p_idx // (2 * len(_SOLVERS))) % len(formats)]
        long_mode = (p_idx % 10) in (2, 6, 9)  # 30% long context 2K-5.5K chars

        res = _SOLVERS[solver_i](p_idx, rng, lang, fmt)
        assert res["ans_base"] != res["ans_flip"], f"Solver {fam} failed distinctness at {p_idx}"

        ctx_b, ctx_f = _wrap_long_context(
            res["core_base"],
            res["core_flip"],
            lang=lang,
            rng=rng,
            long_mode=long_mode,
        )
        cid = f"cc32b-{p_idx:06d}"
        sg = f"comp_grp_{fam}_{p_idx // 3}"
        r_a = bank_builder._make_record(
            rec_id=f"db32b-cc-{p_idx:06d}-a",
            track="track_c_contrast_radix",
            slice_name=fam,
            source_family=fam,
            language=lang,
            primitive=res["primitive"],
            domain=res["domain"],
            context_text=ctx_b,
            instructions=res["instructions"],
            question_id=res["question_id"],
            options=res["options"],
            target_index=int(res["ans_base"]),
            split_group=sg,
            template_format=template_format,
            pair_role="contrast",
            contrast_pair_id=cid,
            contrast_variant="base",
            contrast_flip_type=res["flip_type"],
        )
        r_b = bank_builder._make_record(
            rec_id=f"db32b-cc-{p_idx:06d}-b",
            track="track_c_contrast_radix",
            slice_name=fam,
            source_family=fam,
            language=lang,
            primitive=res["primitive"],
            domain=res["domain"],
            context_text=ctx_f,
            instructions=res["instructions"],
            question_id=res["question_id"],
            options=res["options"],
            target_index=int(res["ans_flip"]),
            split_group=sg,
            template_format=template_format,
            pair_role="contrast",
            contrast_pair_id=cid,
            contrast_variant="flipped",
            contrast_flip_type=res["flip_type"],
        )
        records.extend((r_a, r_b))
    return records
