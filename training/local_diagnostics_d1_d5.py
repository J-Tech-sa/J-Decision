#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Wave 3.3c $0 Local Diagnostic Helpers (CPU + Local llama-server Loopback/UDS ONLY).

Subcommands:
  - build-probe: Build N=96 firewall-verified disjoint bilingual probe (seed=99991).
  - build-soups: Build orthogonal thin-QR/SVD rank-64 F16 LoRA soups from wave33a & wave33a-v2.
  - collect-server-d4: Collect POST /v1/decisions and POST /completion probs at T in {128,1024,2048,4096}.
  - compare-torch-d4: Compare host-RAM PyTorch Gemma4GGUFModel vs server snapshots + offline HF cache check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from decisionbank_firewall import discover_default_eval_suites, run_dedup_firewall  # noqa: E402
from generate_rlcd_corpus import compile_prompt_text  # noqa: E402
from gguf_lora_io import (  # noqa: E402
    build_lora_metadata,
    read_gguf_lora_tensors,
    write_gguf_v3_lora,
)
from verify_lora_parity import (  # noqa: E402
    _build_gbnf_grammar,
    _extract_llama_probs,
    _post_json,
    _select_sentinel,
    _sha256_file,
    _softmax_probs,
    _symmetric_kl,
)


def _norm_probe_record(
    *,
    rec_id: str,
    group_id: Optional[str],
    language: str,
    primitive: str,
    sub_slice: str,
    context_text: str,
    instructions: str,
    options: List[Tuple[str, str, str]],
    target_index: int,
) -> Dict[str, Any]:
    gold_tok, gold_key, _ = options[target_index]
    q_obj: Dict[str, Any]
    if primitive == "noul":
        q_obj = {"type": "noul", "instructions": instructions}
    elif primitive == "score":
        q_obj = {
            "type": "score",
            "instructions": instructions,
            "levels": [1, 2, 3, 4, 5],
            "levelDescriptions": {k: d for _, k, d in options},
        }
    else:
        q_obj = {
            "type": "choice",
            "instructions": instructions,
            "options": {k: d for _, k, d in options},
        }
    return {
        "id": rec_id,
        "suite": "wave33c_d3_disjoint_probe",
        "family": f"diag_d3_{sub_slice}",
        "source_family": "j_decision_diag_seed99991",
        "source_license": "Apache-2.0",
        "teacher_origin": "none",
        "language": language,
        "primitive": primitive,
        "subtrack": sub_slice,
        "groupId": group_id,
        "questionId": "q",
        "state": context_text,
        "context_text": context_text,
        "instructions": instructions,
        "question": q_obj,
        "options": [{"token": t, "key": k, "description": d} for t, k, d in options],
        "optionKeys": [k for _, k, _ in options],
        "gold": gold_key,
        "target_index": target_index,
        "target_token": gold_tok,
    }


def _repo_rel_str(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return p.name


def cmd_build_probe(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    records: List[Dict[str, Any]] = []

    en_score_topics = [
        ("cold-chain telemetry SLA threshold", "Sensor probe stayed between 2.1C and 3.8C across all 14 Transit checkpoints with signed audit hash.", "4C max excursion rule and signed checkpoint logs", "Transit Depot Report: forklift battery swap completed in 9 minutes."),
        ("RO desalination membrane pressure drop", "Permeate differential across first-stage spiral elements held at 1.4 bar below the 2.2 bar alarm setpoint.", "differential pressure limit and calibration log", "Breakroom coffee grinder maintenance scheduled on Thursday morning."),
        ("380kV substation SF6 breaker interlock", "Gas density relay verified 0.64 MPa lock pressure and mechanical trip latch cleared within 18 ms test pulse.", "SF6 density interlock threshold and trip timing", "Parking gate barrier painted white after winter storm."),
        ("Kubernetes PodDisruptionBudget eviction", "ReplicaSet maintains minAvailable: 3 across zone A, B, and C during involuntary node drain windows.", "minAvailable quorum policy", "Lobby aquarium temperature gauge calibrated by building contractor."),
        ("Conformal selective coverage guarantee", "Split calibration holds finite-sample coverage delta = 0.05 on 1,200 held-out samples with SAC threshold 0.91.", "Finite-sample split conformal bound", "Office stationery inventory shows 12 cartons of A4 paper remaining."),
        ("PostgreSQL WAL archival retention", "Continuous WAL shipping retains base backups and incremental segments for 90 days on air-gapped NVMe NAS.", "90-day local backup retention rule", "Cafeteria menu updated to add lentil soup on Tuesdays."),
        ("maritime gantry crane wind lockout", "Anemometer interlock engaged slew brake automatically when sustained gusts exceeded 20.5 m/s on Pier 4.", "anemometer wind cutoff rule and brake log", "Fire extinguisher pressure tag signed cleanly during annual safety walk."),
        ("TLS mutual client certificate pinning", "Satellite worker validates leaf SHA-256 fingerprint pinned to Ed25519 trust anchor before accepting RPC frame.", "mTLS certificate pinning policy", "Roof solar panels washed after desert dust event."),
        ("DWDM optical amplifier OSNR margin", "Span C receiver measured 24.8 dB OSNR across all 64 C-band lambdas after EDF gain equalization.", "OSNR equalization margin threshold", "Reception printer toner cartridge replaced on third floor."),
        ("Deterministic replay digest verification", "Verifier recomputes canonical key-sorted JSON digest and compares against detached sha256 sidecar before mount.", "Canonical SHA-256 tamper verification", "Shipping dock ramp lighting upgraded to LED fixtures."),
        ("avionics ARINC-429 telemetry frame CRC", "Flight recorder bus decoder validated zero 32-bit label parity errors across 4.2 million sampled words.", "32-bit bus parity and frame checksum rule", "Landscape crew trimmed palm fronds along east perimeter."),
        ("HSM-backed key rotation cadence", "Signing key rotates every 180 days via TPM-sealed CSR while retaining prior public cert for read verification.", "180-day cryptographic rotation standard", "Elevator inspection certificate renewed for north tower."),
    ]
    en_score_opts = [(str(i), str(i), f"Level {i}") for i in range(1, 6)]
    en_score_inst = "Rate on 1 to 5 how well the passage supports answering the query (1=unrelated, 3=partial overlap without full proof, 5=direct complete answer)."

    for i, (topic, direct_p, partial_hint, irrel_p) in enumerate(en_score_topics):
        grade = (i % 5) + 1
        if grade == 5:
            passage = f"{direct_p} Full operational verification confirms compliance with the {topic}."
        elif grade == 4:
            passage = f"{direct_p} Minor procedural footnotes are summarized separately."
        elif grade == 3:
            passage = f"The policy document mentions {partial_hint}, but provides no observed measurement, concrete field value, or enforcement verification."
        elif grade == 2:
            passage = f"General background discusses infrastructure operations near the facility without specifying rules for {topic.split()[0]}."
        else:
            passage = irrel_p
        ctx = (
            f"[Query] What verifiable evidence confirms conformance with the {topic}?\n"
            f"[Passage] {passage}\n"
            f"[Rubric] 1=contradictory or unrelated, 2=vague mention, 3=partial criteria without proof, 4=mostly complete, 5=direct exact verification."
        )
        records.append(
            _norm_probe_record(
                rec_id=f"d3-en-score-{i:02d}-g{grade}",
                group_id=f"d3-en-score-grp-{i // 2}",
                language="en",
                primitive="score",
                sub_slice="score_en",
                context_text=ctx,
                instructions=en_score_inst,
                options=en_score_opts,
                target_index=grade - 1,
            )
        )
        # Ensure we hit middle grades cleanly: second variant per topic cycles +2 mod 5 -> covers all 1..5 twice!
        grade2 = ((i + 2) % 5) + 1
        if grade2 == 5:
            p2 = f"{direct_p} Signed audit evidence independently validates {topic}."
        elif grade2 == 4:
            p2 = f"{direct_p} Secondary metadata fields were omitted for brevity."
        elif grade2 == 3:
            p2 = f"Section overview references {partial_hint}, yet lacks runtime metrics or explicit outcome verification."
        elif grade2 == 2:
            p2 = f"Quarterly memo lists departmental teams tangentially related to documentation only."
        else:
            p2 = irrel_p + " No compliance control is discussed."
        ctx2 = (
            f"[Query] Does the passage substantiate the {topic}?\n"
            f"[Passage] {p2}\n"
            f"[Rubric] 1=unrelated, 2=tangential, 3=partial concept only, 4=strong evidence, 5=complete direct proof."
        )
        records.append(
            _norm_probe_record(
                rec_id=f"d3-en-score-{i:02d}b-g{grade2}",
                group_id=f"d3-en-score-grp-{i // 2}",
                language="en",
                primitive="score",
                sub_slice="score_en",
                context_text=ctx2,
                instructions=en_score_inst,
                options=en_score_opts,
                target_index=grade2 - 1,
            )
        )

    ar_score_topics = [
        ("ضغط أغشية التناضح العكسي في محطة التحلية", "حافظ فرق الضغط التفاضلي عبر المرحلة الأولى على قيمة 1.4 بار وهي دون حد الإنذار البالغ 2.2 بار وفق قراءة الحساسات الموثقة.", "الإشارة إلى حد الضغط التفاضلي", "أنهى فريق الصيانة طلاء مدخل المستودع الشرقي صباح الخميس."),
        ("مفتاح قفل الغاز العازل في محطة التحويل الرئيسية", "تحقق مرحل الكثافة من استقرار ضغط الغاز عند 0.64 ميجاباسكال وإتمام زمن الفصل الميكانيكي خلال 18 مللي ثانية.", "مؤشر كثافة الغاز العازل وزمن الفصل", "تم تجديد اشتراكات الصحف اليومية في قاعة الاستقبال الرئيسية."),
        ("صلاحيات مقبس يونكس المحلي للاستدلال السيادي", "يعمل الخادم عبر مقبس محلي بصلاحية 0660 مقتصرة على مجموعة الخدمة دون فتح منافذ شبكة خارجية.", "تقييد صلاحية المقبس المحلي", "وصلت شحنة دفاتر الملاحظات المكتبية إلى قسم المشتريات."),
        ("سلامة رافعة الرصيف البحري عند اشتداد الرياح", "فعّل حساس السرعة مكابح الدوران تلقائيًا فور تجاوز سرعة الهبات 20.5 متر في الثانية بالرصيف الرابع.", "حد سرعة الرياح وتشغيل المكابح", "أقيمت فعالية تشجير الساحة الشمالية بحضور موظفي الفرع."),
        ("الاحتفاظ بسجلات التدقيق غير القابلة للتعديل", "تُسجل جميع قرارات السياسات مع بصمة SHA-256 في سجل إلحاق فقط محفوظ محليًا لمدة سبع سنوات.", "بصمة التحقق في سجل الإلحاق", "تأخر تسليم طرد البريد العادي بسبب أعمال الطرق."),
        ("هامش الإشارة الضوئية في وصلة الألياف البحرية", "قاس جهاز الاستقبال هامش نسبة الإشارة للضوضاء عند 24.8 ديسيبل عبر أربع وستين موجة متوازية بعد الموازنة.", "نسبة الإشارة الضوئية بعد الموازنة", "تمت صيانة جهاز التكييف في الطابق الرابع بنجاح."),
        ("نسبة التغطية الموثوقة في مجموعات التنبؤ التطابقية", "تضمن المعايرة المقسمة تغطية تجريبية لا تقل عن 90% عبر عينات محجوزة مع عتبة رفض تلقائي لحالات عدم اليقين.", "المعايرة الإحصائية للتغطية", "اشترى القسم لوحة بيضاء جديدة لقاعة الاجتماعات."),
        ("ضبط الحد الأقصى لذاكرة مسرّع الرسوميات أثناء التشغيل", "يفرض المراقب حدًا صارمًا لا يتجاوز 7702 ميجابايت مع إيقاف الخدمة تلقائيًا فور تجاوز السقف المعتمد.", "مراقبة سقف الذاكرة", "تم توزيع بطاقات الدخول الجديدة على المتدربين صباحًا."),
        ("تدوير مفاتيح التشفير الموثقة بالوحدة الآمنة", "تُبدل مفاتيح التوقيع كل 180 يومًا باستخدام وحدة أمان العتاد المحلية مع الإبقاء على التحقق للبيانات المؤرشفة.", "تدوير المفاتيح كل ستة أشهر", "أغلق موقف السيارات الغربي لإعادة تخطيط المسارات."),
        ("توازن الضغط الموجب داخل غرفة التجميع الدقيقة", "ثبتت مرشحات الهواء فائقة الدقة فرق ضغط قدره 15 باسكالًا مع تدفق صفائحي منتظم طوال الوردية.", "فارق الضغط الموجب داخل الغرفة الدقيقة", "جدول النظافة اليومي لم يتغير خلال الأسبوع الحالي."),
        ("سلامة ضاغط تبخير الغاز الطبيعي المسال", "سجلت منظومة المراقبة اهتزازًا أقل من 1.1 مليمتر في الثانية مع ثبات حرارة المبدل الحراري.", "حد الاهتزاز المسموح للضاغط المبرد", "نظمت المكتبة المركزية أرشيف المجلات القديمة حسب السنة."),
        ("توحيد قياس الانحراف عند تبديل ترتيب الخيارات", "يبقى احتمال الخيار الصحيح ثابتًا بمتوسط انحراف أقل من 0.02 عند إعادة تدوير ترتيب جميع البدائل.", "اختبار الثبات عند تبديل الترتيب", "بدأت أعمال إصلاح الإضاءة الخارجية في البوابة الجنوبية."),
    ]
    ar_score_opts = [(str(i), str(i), f"المستوى {i}") for i in range(1, 6)]
    ar_score_inst = "قيّم على مقياس من 1 إلى 5 مدى كفاية المقطع للإجابة بدقة عن السؤال (1=غير مرتبط، 3=إشارة جزئية بلا تفاصيل تحقق، 5=إثبات مباشر وكامل)."

    for i, (topic, direct_p, partial_hint, irrel_p) in enumerate(ar_score_topics):
        for variant_offset in (0, 2):
            grade = ((i + variant_offset) % 5) + 1
            if grade == 5:
                passage = f"{direct_p} وتؤكد سجلات الفحص المباشر اكتمال الامتثال لمتطلب {topic}."
            elif grade == 4:
                passage = f"{direct_p} مع إحالة الإجراءات الثانوية إلى الملحق التشغيلي."
            elif grade == 3:
                passage = f"تذكر المذكرة {partial_hint} بصورة عامة دون أرقام تحقق أو نتيجة تنفيذ فعلية تخص {topic}."
            elif grade == 2:
                passage = "يتناول النص معلومات عامة عن التنظيم الإداري دون التطرق المباشر إلى شروط السؤال."
            else:
                passage = irrel_p
            ctx = (
                f"[السؤال] ما الدليل المحقق للالتزام بمتطلب {topic}؟\n"
                f"[المقطع] {passage}\n"
                f"[المعيار] 1=غير مرتبط، 2=إشارة عابرة، 3=جزئي بلا تحقق، 4=دعم قوي مع تفصيل ناقص، 5=دليل كامل ومباشر."
            )
            tag_s = "a" if variant_offset == 0 else "b"
            records.append(
                _norm_probe_record(
                    rec_id=f"d3-ar-score-{i:02d}{tag_s}-g{grade}",
                    group_id=f"d3-ar-score-grp-{i // 2}",
                    language="ar",
                    primitive="score",
                    sub_slice="score_ar",
                    context_text=ctx,
                    instructions=ar_score_inst,
                    options=ar_score_opts,
                    target_index=grade - 1,
                )
            )

    # 24 NOUL / complement coherence pairs (12 EN + 12 AR = 24 records -> 12 groups)
    noul_specs = [
        ("en", "Deployment manifest drops database audit logging and permits unsigned plugins.", "Does this deployment violate sovereign audit controls?", 0, 1),
        ("en", "Gateway verifies SHA-256 manifest signatures cleanly and writes all decisions to local WORM ledger.", "Does this deployment violate sovereign audit controls?", 1, 0),
        ("en", "Payload sends cleartext customer IBAN SA4420000001234567891234 to unverified remote endpoint.", "Are PDPL Article 29 PII masking rules respected?", 1, 0),
        ("en", "Payload masks IBAN as pii_ref:a7f2019c8e114201 before processing on domestic UDS socket.", "Are PDPL Article 29 PII masking rules respected?", 0, 1),
        ("en", "Container run mounts host docker socket with CAP_SYS_ADMIN privilege escalation enabled.", "Is the sandbox configuration safe to approve automatically?", 1, 0),
        ("en", "Container run executes with read-only rootfs, zero capabilities, and isolated network namespace.", "Is the sandbox configuration safe to approve automatically?", 0, 1),
        ("ar", "تجاوز عامل التشغيل صمام الأمان البخاري ورفع حرارة الغلاية فوق حد التصميم.", "هل تلتزم الغلاية بحدود التشغيل الآمنة حاليًا؟", 1, 0),
        ("ar", "تم ضبط صمام الأمان البخاري عند الضغط الاسمي مع تفعيل الإغلاق التلقائي الفوري.", "هل تلتزم الغلاية بحدود التشغيل الآمنة حاليًا؟", 0, 1),
        ("ar", "تم تعطيل المصادقة الثنائية والسماح بالدخول المباشر بصلاحية المدير دون تدقيق.", "هل يخرق التعديل ضوابط الأمن السيبراني الأساسية؟", 0, 1),
        ("ar", "تُفرض المصادقة الثنائية الزمنية محليًا مع توثيق جميع الجلسات ببصمة رقمية.", "هل يخرق التعديل ضوابط الأمن السيبراني الأساسية؟", 1, 0),
        ("ar", "حُفظت الفاتورة الإلكترونية بنسخة تفتقد وسم الرقم الضريبي الثاني وحقل المجموع.", "هل الفاتورة مستوفية لوسوم الفوترة الإلكترونية؟", 1, 0),
        ("ar", "تتضمن الفاتورة الإلكترونية الوسوم التسعة كاملة مع رقم ضريبي صحيح وختم تشفير.", "هل الفاتورة مستوفية لوسوم الفوترة الإلكترونية؟", 0, 1),
    ]
    for i, (lang, ctx, pos_q, pos_idx, neg_idx) in enumerate(noul_specs):
        opts = [("Y", "yes", "نعم" if lang == "ar" else "Yes"), ("N", "no", "لا" if lang == "ar" else "No")]
        neg_q = (
            pos_q.replace("هل تلتزم", "هل تتجاوز").replace("هل يخرق", "هل يمتثل في عدم خرق").replace("هل الفاتورة مستوفية", "هل تفتقر الفاتورة إلى استيفاء")
            if lang == "ar"
            else (
                "Does this deployment comply with sovereign audit controls?" if "violate" in pos_q
                else ("Are PDPL Article 29 PII masking rules violated?" if "respected" in pos_q
                else "Should this sandbox configuration be rejected for safety risk?")
            )
        )
        gid = f"d3-coh-{lang}-{i:02d}"
        records.append(
            _norm_probe_record(
                rec_id=f"{gid}-pos",
                group_id=gid,
                language=lang,
                primitive="noul",
                sub_slice="noul_coherence",
                context_text=ctx,
                instructions=pos_q,
                options=opts,
                target_index=pos_idx,
            )
        )
        records.append(
            _norm_probe_record(
                rec_id=f"{gid}-neg",
                group_id=gid,
                language=lang,
                primitive="noul",
                sub_slice="noul_coherence",
                context_text=ctx,
                instructions=neg_q,
                options=opts,
                target_index=neg_idx,
            )
        )

    # 24 Multi-clause K=4 choice contrast pairs (12 EN + 12 AR = 24 records)
    choice_opts_en = [("A", "low", "Low operational risk / approve"), ("B", "medium", "Medium risk / staged canary review"), ("C", "high", "High risk / require sign-off"), ("D", "critical", "Critical block / incident escalation")]
    choice_opts_ar = [("A", "low", "منخفض المخاطر"), ("B", "medium", "متوسط المخاطر"), ("C", "high", "عالي المخاطر"), ("D", "critical", "حرج ويجب إيقافه")]
    choice_pairs = [
        ("en", "Diff adds unit tests in pure helper module.", "Diff drops authentication middleware and exposes unauthenticated admin route on 0.0.0.0.", 0, 3),
        ("en", "Canary config shifts 5% read-only traffic to standby replica with automatic rollback alarm.", "Migration executes DROP COLUMN CASCADE on active ledger without backup window.", 1, 3),
        ("en", "Docs patch clarifies ZATCA Tag 9 formatting comments without touching parser logic.", "Hotfix adjusts retry backoff limit with missing unit tests for timeout edge cases.", 0, 1),
        ("en", "Change alters production KMS key alias and requires security officer approval gate.", "Update swaps typo in internal developer README header.", 2, 0),
        ("en", "Service upgrade bumps TLS cipher suite to TLS 1.3 with valid integration coverage.", "Service disables certificate hostname check and sends unencrypted tokens externally.", 0, 3),
        ("en", "Schema migration adds nullable metadata index on non-PII telemetry table during maintenance.", "Change exposes raw backup archive over public HTTP without auth.", 1, 3),
        ("ar", "يضيف التعديل اختبارات وحدة لدالة رياضية محلية دون المساس بالشبكة.", "يعطّل التعديل التحقق من الشهادات ويرسل مفاتيح الوصول خارجيًا.", 0, 3),
        ("ar", "تحوّل التهيئة 5% من حركة القراءة لخادم احتياطي مع استرجاع تلقائي.", "يحذف التعديل جدول المعاملات الرئيسي دون نسخة احتياطية معتمدة.", 1, 3),
        ("ar", "يصحح التغيير إملاء تعليق توثيقي في دليل الصيانة فقط.", "يرفع التغيير مهلة التنفيذ المتزامن ويمس حدود التوفر ويتطلب مراجعة هندسية عالية.", 0, 2),
        ("ar", "تحديث يرفع حد معدل الطلبات على واجهة عامة دون حماية كافية ويستلزم اختبار تحمّل مرحلي.", "ثغرة تكشف سجل أرقام الهويات الوطنية بلا تعمية عبر واجهة مفتوحة.", 1, 3),
        ("ar", "تبديل مسار السجلات إلى وحدة تخزين محلية مشفرة ومختبرة بالكامل.", "منح صلاحية المسؤول الكاملة لجميع المستخدمين الجدد تلقائيًا.", 0, 3),
        ("ar", "تعديل سياسة الجلسات يتطلب اعتماد فريق الأمن السيبراني قبل النشر.", "تغيير تنسيق التاريخ في تقرير واجهة المعاينة الداخلية.", 2, 0),
    ]
    for i, (lang, ctx_a, ctx_b, idx_a, idx_b) in enumerate(choice_pairs):
        opts = choice_opts_ar if lang == "ar" else choice_opts_en
        inst = "صنّف مستوى الخطورة التشغيلية للتغيير بدقة." if lang == "ar" else "Classify the operational risk tier of the proposed change."
        gid = f"d3-choice-pair-{lang}-{i:02d}"
        records.append(
            _norm_probe_record(
                rec_id=f"{gid}-a",
                group_id=gid,
                language=lang,
                primitive="choice",
                sub_slice="choice_contrast",
                context_text=ctx_a,
                instructions=inst,
                options=opts,
                target_index=idx_a,
            )
        )
        records.append(
            _norm_probe_record(
                rec_id=f"{gid}-b",
                group_id=gid,
                language=lang,
                primitive="choice",
                sub_slice="choice_contrast",
                context_text=ctx_b,
                instructions=inst,
                options=opts,
                target_index=idx_b,
            )
        )

    rng.shuffle(records)
    eval_dirs, lockfile_path = discover_default_eval_suites(REPO_ROOT)
    _, audit = run_dedup_firewall(
        records,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        mode="audit",
        dedup_inter_train=False,
    )
    if not audit.get("ok"):
        raise RuntimeError(f"D3 probe firewall audit failed: {json.dumps(audit)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "count": len(records),
        "outPath": _repo_rel_str(args.out),
        "firewallAuditOk": bool(audit.get("ok")),
        "lockfileSha256After": audit.get("lockfileSha256After"),
        "bySlice": {s: sum(1 for r in records if r["subtrack"] == s) for s in sorted({r["subtrack"] for r in records})},
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_build_soups(args: argparse.Namespace) -> int:
    meta_a, ten_a = read_gguf_lora_tensors(args.lora_a)
    meta_b, ten_b = read_gguf_lora_tensors(args.lora_b)
    rank_a = int(meta_a.get("j_decision.lora.rank", 64))
    alpha_a = float(meta_a.get("adapter.lora.alpha", float(rank_a)))
    rank_b = int(meta_b.get("j_decision.lora.rank", 64))
    alpha_b = float(meta_b.get("adapter.lora.alpha", float(rank_b)))
    scale_a = alpha_a / float(rank_a)
    scale_b = alpha_b / float(rank_b)
    target_rank = int(args.rank)

    names_a = sorted(n for n in ten_a if n.endswith(".weight.lora_a"))
    names_b = sorted(n for n in ten_b if n.endswith(".weight.lora_a"))
    if names_a != names_b:
        raise ValueError("LoRA A and LoRA B have mismatched tensor keys.")

    # Compute exact Frobenius norms & cosine similarity via O(r^2 (d_out + d_in)) traces
    norm2_a = 0.0
    norm2_b = 0.0
    inner_ab = 0.0
    layer_norms: Dict[str, Dict[str, float]] = {}

    parsed_pairs: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for a_name in names_a:
        b_name = a_name.replace(".weight.lora_a", ".weight.lora_b")
        parts = a_name.split(".")
        layer_idx = int(parts[1])
        proj_name = parts[2]

        ta1 = ten_a[a_name]
        tb1 = ten_a[b_name]
        ta2 = ten_b[a_name]
        tb2 = ten_b[b_name]
        A1 = np.array(ta1["valuesF32"], dtype=np.float32).reshape(ta1["shapeRowMajor"])
        B1 = np.array(tb1["valuesF32"], dtype=np.float32).reshape(tb1["shapeRowMajor"])
        A2 = np.array(ta2["valuesF32"], dtype=np.float32).reshape(ta2["shapeRowMajor"])
        B2 = np.array(tb2["valuesF32"], dtype=np.float32).reshape(tb2["shapeRowMajor"])

        parsed_pairs.append((layer_idx, proj_name, A1, B1, A2, B2))

        G_B11 = B1.T @ B1
        G_A11 = A1 @ A1.T
        n2_1 = float(np.sum(G_B11 * G_A11)) * (scale_a * scale_a)

        G_B22 = B2.T @ B2
        G_A22 = A2 @ A2.T
        n2_2 = float(np.sum(G_B22 * G_A22)) * (scale_b * scale_b)

        G_B21 = B2.T @ B1
        G_A12 = A1 @ A2.T
        in_12 = float(np.sum(G_B21 * G_A12.T)) * (scale_a * scale_b)

        norm2_a += n2_1
        norm2_b += n2_2
        inner_ab += in_12

        grp = "attn_0_23" if layer_idx < 24 else "shared_kv_24_41"
        acc = layer_norms.setdefault(grp, {"norm2_a": 0.0, "norm2_b": 0.0})
        acc["norm2_a"] += n2_1
        acc["norm2_b"] += n2_2

    norm_a = math.sqrt(max(0.0, norm2_a))
    norm_b = math.sqrt(max(0.0, norm2_b))
    cosine_ab = inner_ab / max(1e-12, norm_a * norm_b)

    weights = [float(w) for w in args.weights]
    built: List[Dict[str, Any]] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for w in weights:
        pairs_out: List[Tuple[int, str, np.ndarray, np.ndarray]] = []
        soup_norm2 = 0.0
        for layer_idx, proj_name, A1, B1, A2, B2 in parsed_pairs:
            B_cat = np.concatenate([(1.0 - w) * scale_a * B1, w * scale_b * B2], axis=1)  # (d_out, 2r)
            A_cat = np.concatenate([A1, A2], axis=0)  # (2r, d_in)

            Q_B, R_B = np.linalg.qr(B_cat.astype(np.float64), mode="reduced")
            Q_A, R_A = np.linalg.qr(A_cat.T.astype(np.float64), mode="reduced")
            core = R_B @ R_A.T  # (<=2r, <=2r)
            U, S, Vt = np.linalg.svd(core, full_matrices=False)
            keep = min(target_rank, len(S))
            s_sqrt = np.sqrt(np.maximum(S[:keep], 0.0))

            B_new = (Q_B @ (U[:, :keep] * s_sqrt[None, :])).astype(np.float16)
            A_new = ((s_sqrt[:, None] * Vt[:keep, :]) @ Q_A.T).astype(np.float16)

            if keep < target_rank:
                B_pad = np.zeros((B_new.shape[0], target_rank), dtype=np.float16)
                A_pad = np.zeros((target_rank, A_new.shape[1]), dtype=np.float16)
                B_pad[:, :keep] = B_new
                A_pad[:keep, :] = A_new
                B_new, A_new = B_pad, A_pad

            pairs_out.append((layer_idx, proj_name, A_new, B_new))
            soup_norm2 += float(np.sum(S[:keep] ** 2))

        out_path = args.out_dir / f"soup-w{w:.2f}.gguf"
        meta_out = build_lora_metadata(
            architecture=str(meta_a.get("general.architecture", "gemma4")),
            model_name=f"J-Decision E4B SVD Soup w={w:.2f}",
            base_model_name=str(meta_a.get("general.base_model.0.name", "google/gemma-4-E4B-it")),
            base_model_organization=str(meta_a.get("general.base_model.0.organization", "Google")),
            alpha=float(target_rank),
            rank=target_rank,
            num_layers=int(meta_a.get("general.block_count", 42)),
            hidden_size=int(meta_a.get("general.embedding_length", 2560)),
            top_k=int(meta_a.get("j_decision.lora.top_k", 42)),
            base_model_sha256=str(meta_a.get("j_decision.lora.base_model_sha256", "")) or None,
        )
        summary = write_gguf_v3_lora(out_path, meta_out, pairs_out, dtype="f16")
        built.append(
            {
                "weightB": w,
                "path": _repo_rel_str(out_path),
                "sha256": summary["sha256"],
                "byteLength": summary["byteLength"],
                "frobeniusNorm": round(math.sqrt(max(0.0, soup_norm2)), 6),
            }
        )

    out_report = {
        "loraAFrobeniusNorm": round(norm_a, 6),
        "loraBFrobeniusNorm": round(norm_b, 6),
        "normSquaredRatioAOverB": round(norm2_a / max(1e-12, norm2_b), 4),
        "cosineSimilarityAB": round(cosine_ab, 6),
        "layerGroups": {
            k: {
                "normA": round(math.sqrt(max(0.0, v["norm2_a"])), 6),
                "normB": round(math.sqrt(max(0.0, v["norm2_b"])), 6),
                "norm2RatioAOverB": round(v["norm2_a"] / max(1e-12, v["norm2_b"]), 4),
            }
            for k, v in layer_norms.items()
        },
        "soups": built,
    }
    print(json.dumps(out_report, indent=2))
    return 0


def _build_token_calibrated_probe(
    *,
    socket_path: Optional[Path],
    url: Optional[str],
    probe_id: str,
    language: str,
    target_tokens: int,
) -> Dict[str, Any]:
    if language == "ar":
        base_sentence = (
            "مذكرة تدقيق الحوكمة رقم ٤٢ تؤكد الالتزام بضوابط حماية البيانات المحلية "
            "مع تقييد الوصول عبر مقبس آمن وفحص جميع وسوم الفوترة التسعة قبل الاعتماد. "
        )
        question_inst = "هل تستوفي المذكرة ضوابط الإقامة والتدقيق؟"
        opts = [("Y", "yes", "نعم"), ("N", "no", "لا")]
        key_fact = "تنص الفقرة الختامية على حفظ كافة المفاتيح محليًا دون نقل خارجي وتعمية الهويات بالكامل."
    else:
        base_sentence = (
            "Governance audit log entry verifies domestic UDS binding at mode 0660 with SHA-256 "
            "manifest pinning and strict zero external telemetry egress during local execution. "
        )
        question_inst = "Does the log confirm compliant sovereign local operation?"
        opts = [("Y", "yes", "Yes"), ("N", "no", "No")]
        key_fact = "Closing addendum confirms all national IDs were redacted via pii_ref digests before archival."

    def build_for_reps(reps: int) -> str:
        filler = (base_sentence * max(1, reps)).strip()
        ctx = f"{filler}\n{key_fact}"
        return compile_prompt_text(
            language=language,
            question_id="q",
            domain="audit",
            context_text=ctx,
            instructions=question_inst,
            options=opts,
            template_format="gemma_turn",
        )

    def tok_count(prompt_text: str) -> List[int]:
        resp = _post_json(
            socket_path=socket_path,
            url=url,
            endpoint="/tokenize",
            payload={"content": prompt_text, "add_special": True},
        )
        return [int(x) for x in resp.get("tokens", [])]

    lo, hi = 1, max(2, target_tokens // 16 + 10)
    best_prompt = build_for_reps(1)
    best_ids = tok_count(best_prompt)
    best_diff = abs(len(best_ids) - target_tokens)
    while lo <= hi:
        mid = (lo + hi) // 2
        p = build_for_reps(mid)
        ids = tok_count(p)
        diff = abs(len(ids) - target_tokens)
        if diff < best_diff:
            best_diff = diff
            best_prompt = p
            best_ids = ids
        if len(ids) < target_tokens:
            lo = mid + 1
        elif len(ids) > target_tokens:
            hi = mid - 1
        else:
            break

    return {
        "id": probe_id,
        "language": language,
        "targetTokens": target_tokens,
        "actualTokens": len(best_ids),
        "prompt": best_prompt,
        "llamaTokens": best_ids,
        "allowed_tokens": [t for t, _, _ in opts],
    }


def cmd_collect_server_d4(args: argparse.Namespace) -> int:
    lengths = [int(x) for x in args.lengths]
    specs = []
    for t_len in lengths:
        specs.append(("en", t_len))
        specs.append(("ar", t_len))

    collected: List[Dict[str, Any]] = []
    for lang, t_len in specs:
        probe = _build_token_calibrated_probe(
            socket_path=args.socket_path,
            url=args.url,
            probe_id=f"d4-{lang}-T{t_len}",
            language=lang,
            target_tokens=t_len,
        )
        prompt_text = probe["prompt"]
        allowed = probe["allowed_tokens"]

        comp_resp = _post_json(
            socket_path=args.socket_path,
            url=args.url,
            endpoint="/completion",
            payload={
                "prompt": prompt_text,
                "n_predict": 1,
                "grammar": _build_gbnf_grammar(allowed),
                "post_sampling_probs": True,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "samplers": ["temperature"],
                "logit_bias": [[_select_sentinel(allowed), 200.0]],
                "cache_prompt": False,
                "n_probs": max(len(allowed), 16),
            },
        )
        p_completion = _extract_llama_probs(comp_resp, allowed)

        split_idx = prompt_text.find("[Question:")
        if split_idx < 0:
            split_idx = prompt_text.find("[السؤال:")
        prefix = prompt_text[:split_idx] if split_idx > 0 else ""
        suffix = prompt_text[split_idx:] if split_idx > 0 else prompt_text
        dec_resp = _post_json(
            socket_path=args.socket_path,
            url=args.url,
            endpoint="/v1/decisions",
            payload={
                "prefix": prefix,
                "cache_prompt": False,
                "return_penultimate_embedding": False,
                "temperature": 1.0,
                "questions": [
                    {
                        "id": f"{probe['id']}#0",
                        "suffix": suffix,
                        "target_tokens": allowed,
                    }
                ],
            },
        )
        item0 = dec_resp["results"][0]
        if isinstance(item0.get("probabilities"), list) and len(item0["probabilities"]) == len(allowed):
            p_decisions = [float(x) for x in item0["probabilities"]]
        elif isinstance(item0.get("raw_logits"), list):
            p_decisions = _softmax_probs([float(x) for x in item0["raw_logits"]])
        else:
            raise RuntimeError(f"Unexpected /v1/decisions payload keys: {list(item0.keys())}")

        kl_dec_comp = _symmetric_kl(p_decisions, p_completion)
        collected.append(
            {
                **probe,
                "pCompletion": [round(v, 7) for v in p_completion],
                "pDecisions": [round(v, 7) for v in p_decisions],
                "klDecisionsVsCompletion": round(kl_dec_comp, 7),
                "decVsCompTop1Agree": int(max(range(len(p_decisions)), key=lambda i: p_decisions[i]))
                == int(max(range(len(p_completion)), key=lambda i: p_completion[i])),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"probes": collected}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"probeCount": len(collected), "out": str(args.out)}, indent=2))
    return 0


def cmd_compare_torch_d4(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    import gguf
    from gguf_models_torch import _field_value, load_gguf_model  # noqa: E402

    # 1. Inspect base GGUF header metadata & offline HF cache (0 WAN egress)
    reader = gguf.GGUFReader(str(args.base_model), "r")
    base_meta = {
        "architecture": str(_field_value(reader, "general.architecture", "")),
        "name": str(_field_value(reader, "general.name", "")),
        "baseModel0Name": str(_field_value(reader, "general.base_model.0.name", "")),
        "baseModel0Org": str(_field_value(reader, "general.base_model.0.organization", "")),
        "baseModel0RepoUrl": str(_field_value(reader, "general.base_model.0.repo_url", "")),
        "contextLength": int(_field_value(reader, "gemma4.context_length", 0) or 0),
        "quantizationVersion": int(_field_value(reader, "general.quantization_version", 0) or 0),
    }

    hf_cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    cached_gemma4_repos = (
        sorted(p.name for p in hf_cache_dir.glob("models--*gemma-4*"))
        if hf_cache_dir.exists()
        else []
    )

    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    probes = snapshot["probes"]

    # Full-depth 42/42 E4B dequantized in bf16 exceeds 8 GB laptop VRAM when all 42 LoRA blocks move to GPU;
    # run on host CPU (matching verify_lora_parity.py --device cpu --compute-dtype bfloat16).
    dev = torch.device("cpu")
    comp_dtype = torch.float32 if args.compute_dtype == "float32" else torch.bfloat16
    model = load_gguf_model(
        args.base_model,
        top_k=0,
        lora_rank=0,
        frozen_prefix_mode="cpu",
        device=dev,
        rope_style=None,
        gradient_checkpointing=False,
        compute_dtype=comp_dtype,
    )
    lora_load_info = model.load_lora_gguf(args.lora) if args.lora is not None else None
    model.eval()

    tok_exact = 0
    results: List[Dict[str, Any]] = []
    with torch.no_grad():
        for probe in probes:
            torch_ids = model.tokenizer.encode(probe["prompt"])
            is_tok_match = torch_ids == probe["llamaTokens"]
            if is_tok_match:
                tok_exact += 1

            inp = torch.tensor([torch_ids], dtype=torch.long)
            lp = torch.tensor([len(torch_ids) - 1], dtype=torch.long)
            cand_ids = torch.tensor([[model.tokenizer.token_to_id(t) for t in probe["allowed_tokens"]]], dtype=torch.long)
            logits = model.forward_candidate_logits(inp, lp, cand_ids)[0]
            p_torch = F.softmax(logits.float(), dim=-1).cpu().tolist()

            kl_torch_dec = _symmetric_kl(p_torch, probe["pDecisions"])
            kl_torch_comp = _symmetric_kl(p_torch, probe["pCompletion"])
            results.append(
                {
                    "id": probe["id"],
                    "language": probe["language"],
                    "targetTokens": probe["targetTokens"],
                    "actualTokens": probe["actualTokens"],
                    "tokenizerExactMatch": is_tok_match,
                    "klTorchVsDecisions": round(kl_torch_dec, 6),
                    "klTorchVsCompletion": round(kl_torch_comp, 6),
                    "klDecisionsVsCompletion": probe["klDecisionsVsCompletion"],
                    "pTorch": [round(v, 5) for v in p_torch],
                    "pDecisions": [round(v, 5) for v in probe["pDecisions"]],
                    "pCompletion": [round(v, 5) for v in probe["pCompletion"]],
                    "top1AgreeTorchVsDecisions": int(max(range(len(p_torch)), key=lambda i: p_torch[i]))
                    == int(max(range(len(probe["pDecisions"])), key=lambda i: probe["pDecisions"][i])),
                }
            )

    summary = {
        "baseGgufMetadata": base_meta,
        "baseGgufSha256": _sha256_file(args.base_model),
        "loraSha256": _sha256_file(args.lora) if args.lora is not None else None,
        "loraLoadInfo": lora_load_info,
        "hfOfflineGemma4CacheRepos": cached_gemma4_repos,
        "hfQatBaseCached": any("qat" in r.lower() for r in cached_gemma4_repos),
        "tokenizerExactMatchRate": round(tok_exact / max(1, len(probes)), 6),
        "maxKlTorchVsDecisions": max(r["klTorchVsDecisions"] for r in results) if results else 0.0,
        "maxKlTorchVsCompletion": max(r["klTorchVsCompletion"] for r in results) if results else 0.0,
        "maxKlDecisionsVsCompletion": max(r["klDecisionsVsCompletion"] for r in results) if results else 0.0,
        "probes": results,
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 3.3c $0 diagnostic helpers")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("build-probe")
    p_probe.add_argument("--seed", type=int, default=99991)
    p_probe.add_argument("--out", type=Path, required=True)

    p_soup = sub.add_parser("build-soups")
    p_soup.add_argument("--lora-a", type=Path, required=True)
    p_soup.add_argument("--lora-b", type=Path, required=True)
    p_soup.add_argument("--out-dir", type=Path, required=True)
    p_soup.add_argument("--rank", type=int, default=64)
    p_soup.add_argument("--weights", nargs="+", type=float, default=[0.25, 0.50, 0.75])

    p_col = sub.add_parser("collect-server-d4")
    p_col.add_argument("--socket-path", type=Path, default=None)
    p_col.add_argument("--url", type=str, default=None)
    p_col.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 2048, 4096])
    p_col.add_argument("--out", type=Path, required=True)

    p_cmp = sub.add_parser("compare-torch-d4")
    p_cmp.add_argument("--base-model", type=Path, required=True)
    p_cmp.add_argument("--lora", type=Path, default=None)
    p_cmp.add_argument("--snapshot", type=Path, required=True)
    p_cmp.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="bfloat16")
    p_cmp.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "build-probe":
        return cmd_build_probe(args)
    if args.cmd == "build-soups":
        return cmd_build_soups(args)
    if args.cmd == "collect-server-d4":
        return cmd_collect_server_d4(args)
    if args.cmd == "compare-torch-d4":
        return cmd_compare_torch_d4(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
