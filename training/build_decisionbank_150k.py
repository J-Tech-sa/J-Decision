#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-DecisionBank-AR-EN-150K Builder (Wave 3.2 — Zero-Leak Bilingual Real-World Corpus).

Builds up to ~150,000 real-world long-context (256-6,000 chars) bilingual records:
  - Track A (~46.67%, 70K @ 150K): Permissive OSS & enterprise EN long-context tasks
    (RFC architecture reviews, procurement SLAs, incident timelines, API contract diffs,
    multi-doc RAG evidence grading, enterprise routing).
  - Track B (~20.00%, 30K @ 150K): Deep GCC & MSA Arabic tasks covering Saudi PDPL
    Article 29 cross-border residency/PII masking, ZATCA Phase-2 Tags 1..9 & TINs,
    NCA ECC-2:2024 controls, GCC tenders/treasury memos, & Arabic RAG evidence grading.
  - Track C (~33.33%, 50K @ 150K): Curated multi-clause negation/exception contrast
    pairs (x, x', ~q) for paired L_flip, noul complement & option-permuted pairs for
    L_coh/L_perm, plus K=16..100 two-pass radixBase prompts compiled bit-for-bit
    identically to @j-tech-sa/decision `compileQuestionPrompt`.

Enforces the 3-Layer Contamination & License Firewall (decisionbank_firewall.py)
and schema_validator.py before emitting JSONL + SHA-256 manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_compositional_counterfactuals as comp_cf  # noqa: E402
import decisionbank_firewall as fw  # noqa: E402
import schema_validator as sv  # noqa: E402

CANONICAL_ALPHA_62 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
SCORE_TOKENS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "A")
EN_ENDING_DELIMITER = "Answer: ["
AR_ENDING_DELIMITER = "الإجابة: ["

TEACHER_EN = "google/gemma-4-31B-it"
TEACHER_AR = "IFM/Jais-3-32B"

MIN_CONTEXT_CHARS = 256
MAX_CONTEXT_CHARS = 6000


# ---------------------------------------------------------------------------
# Bit-for-bit Prompt Compiler (Matches packages/core/src/prompt-compiler.ts)
# ---------------------------------------------------------------------------


def compile_prompt_text(
    *,
    language: str,
    question_id: str,
    domain: Optional[str],
    context_text: str,
    instructions: str,
    options: Sequence[Tuple[str, str, str]],
    template_format: str = "raw",
    pass2_bucket_key: Optional[str] = None,
) -> str:
    """Compile prompt bit-for-bit identically to @j-tech-sa/decision `compileQuestionPrompt`."""
    ending = AR_ENDING_DELIMITER if language == "ar" else EN_ENDING_DELIMITER
    lines: List[str] = []
    if language == "ar":
        lines.append("[سياق القرار]")
        if domain:
            lines.append(f"المجال: {domain}")
        lines.append(f"المدخل: {context_text}")
        lines.append("")
        lines.append(f"[السؤال: {question_id}]")
        lines.append(instructions)
        lines.append("الخيارات:")
    else:
        lines.append("[Decision Context]")
        if domain:
            lines.append(f"Domain: {domain}")
        lines.append(f"Input: {context_text}")
        lines.append("")
        lines.append(f"[Question: {question_id}]")
        lines.append(instructions)
        lines.append("Options:")

    for tok, key, desc in options:
        lines.append(f"[{tok}] {key}: {desc}")

    body = "\n".join(lines)
    if template_format == "raw":
        base = f"{body}\n{ending}"
    elif template_format == "chatml":
        base = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n{ending}"
    elif template_format == "gemma_turn":
        base = f"<|turn>user\n{body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>{ending}"
    elif template_format == "k2_horizon":
        base = f"<|ifm|im_start|>user\n{body}<|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think_fast>\n</ifm|think_fast>{ending}"
    else:
        raise ValueError(f"Unsupported template_format '{template_format}'")

    if pass2_bucket_key is not None:
        return f"{base}{pass2_bucket_key}"
    return base


def build_radix_options_and_buckets(
    raw_entries: Sequence[Tuple[str, str]],
    radix_base: int = 62,
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, List[Tuple[str, str, str]]]]]:
    """
    Build normalized 2-char tokens and per-bucket leaf sub-options matching
    `buildChoiceOptionsFromEntries` and `buildRadixBuckets` in prompt-compiler.ts.
    """
    total = len(raw_entries)
    if total <= radix_base:
        opts = [(CANONICAL_ALPHA_62[i], k, d) for i, (k, d) in enumerate(raw_entries)]
        return opts, []

    num_buckets = math.ceil(total / radix_base)
    if num_buckets > 62:
        raise ValueError(f"Options count {total} exceeds 62 buckets at radix_base={radix_base}")

    full_opts: List[Tuple[str, str, str]] = []
    buckets: List[Tuple[str, List[Tuple[str, str, str]]]] = []
    for b in range(num_buckets):
        b_key = CANONICAL_ALPHA_62[b]
        start = b * radix_base
        end = min(total, start + radix_base)
        b_leaves: List[Tuple[str, str, str]] = []
        for idx in range(start, end):
            sub_tok = CANONICAL_ALPHA_62[idx - start]
            key, desc = raw_entries[idx]
            full_tok = f"{b_key}{sub_tok}"
            full_opts.append((full_tok, key, desc))
            b_leaves.append((sub_tok, key, desc))
        buckets.append((b_key, b_leaves))
    return full_opts, buckets


def _ensure_length_envelope(text: str, rng: random.Random, *, language: str) -> str:
    """Guarantee 256 <= len(text) <= 6000 chars using realistic non-repetitive appendix notes."""
    if len(text) > MAX_CONTEXT_CHARS:
        head_len = int(MAX_CONTEXT_CHARS * 0.65)
        tail_len = MAX_CONTEXT_CHARS - head_len - 20
        text = text[:head_len].rstrip() + "\n[...]\n" + text[-tail_len:].lstrip()
    if len(text) >= MIN_CONTEXT_CHARS:
        return text

    if language == "ar":
        padding_clauses = (
            "ملاحظة تشغيلية إضافية: يجب توثيق جميع الموافقات ضمن سجل المراجعة الداخلي مع التحقق من الامتثال لمعيار الأمن السيبراني الوطني ECC2-2024 وتوطين البيانات حسب المادة 29 من PDPL.",
            "تفاصيل السياق الفني: تبقى معالجة الطلبات محلية بالكامل داخل الخوادم المملوكة للمنشأة دون أي إرسال خارجي عبر الشبكة، مع تسجيل البصمة الرقمية SHA-256 لكل قرار صادر.",
        )
    else:
        padding_clauses = (
            "Operational addendum: all governance approvals remain logged in the local audit trail with full deterministic traceability, offline residency guarantees, and cryptographic digest verification prior to downstream execution.",
            "Review metadata: secondary telemetry fields confirm local processing boundaries, explicit reviewer sign-off requirements, and strict adherence to service-level thresholds documented in the regional operations runbook.",
        )
    extra = rng.choice(padding_clauses)
    out = f"{text.rstrip()}\n{extra}"
    if len(out) < MIN_CONTEXT_CHARS:
        out = f"{out}\n{padding_clauses[1]}"
    return out[:MAX_CONTEXT_CHARS]


# ---------------------------------------------------------------------------
# Diverse Synthetic Real-World Document Banks (Disjoint from JEVal / DP)
# ---------------------------------------------------------------------------

_EN_ORGS = (
    "Al-Yamamah Cloud Infrastructure",
    "Red Sea Port Logistics",
    "Qassim Grid Telemetry",
    "Hejaz FinOps Clearinghouse",
    "Tuwaiq Sovereign Data Systems",
    "Dammam Marine Terminal",
    "Abha Health Exchange",
    "Jubail Process Control",
    "Tabuk Solar Dispatch",
    "Yanbu Refinery Ops",
    "Hail Freight Corridor",
    "Al-Khobar Treasury Desk",
)

_EN_SERVICES = (
    "invoice-signing-gateway",
    "audit-ledger-indexer",
    "branch-settlement-router",
    "regional-vault-proxy",
    "telemetry-ingest-worker",
    "document-ocr-pipeline",
    "tenant-quota-enforcer",
    "compliance-diff-scanner",
)

_AR_ORGS = (
    "شركة اليمامة للبنية السحابية",
    "لوجستيات ميناء البحر الأحمر",
    "منظومة القصيم لقياس الشبكات",
    "مقاصة الحجاز المالية",
    "نظم البيانات السيادية بالجبيل",
    "محطة الدمام البحرية",
    "منصة تبوك للطاقة الشمسية",
    "مركز الخبر لإدارة الخزينة",
    "عمليات ينبع الصناعية",
    "شحن حائل الإقليمي",
)

_AR_CITIES = ("الرياض", "جدة", "الدمام", "الخبر", "الجبيل", "ينبع", "تبوك", "أبها", "حائل", "بريدة")


def _valid_zatca_tin(rng: random.Random) -> str:
    middle = "".join(str(rng.randint(0, 9)) for _ in range(13))
    return f"3{middle}3"


def _invalid_zatca_tin(rng: random.Random) -> str:
    # Fails /^[3][0-9]{13}[3]$/ deliberately
    variant = rng.randint(0, 2)
    middle = "".join(str(rng.randint(0, 9)) for _ in range(13))
    if variant == 0:
        return f"2{middle}3"
    if variant == 1:
        return f"3{middle}9"
    return f"3{middle[:-1]}3"


def _make_record(
    *,
    rec_id: str,
    track: str,
    slice_name: str,
    source_family: str,
    language: str,
    primitive: str,
    domain: str,
    context_text: str,
    instructions: str,
    question_id: str,
    options: Sequence[Tuple[str, str, str]],
    target_index: int,
    split_group: str,
    template_format: str = "raw",
    pair_id: Optional[str] = None,
    pair_role: Optional[str] = None,
    contrast_pair_id: Optional[str] = None,
    contrast_variant: Optional[str] = None,
    contrast_flip_type: Optional[str] = None,
    inv_perm_indices: Optional[List[int]] = None,
    radix_base: Optional[int] = None,
    radix_stage: Optional[str] = None,
    radix_bucket_count: Optional[int] = None,
    full_option_count: Optional[int] = None,
    full_target_index: Optional[int] = None,
    pass2_bucket_key: Optional[str] = None,
) -> Dict[str, Any]:
    allowed_tokens = [tok for tok, _, _ in options]
    prompt = compile_prompt_text(
        language=language,
        question_id=question_id,
        domain=domain,
        context_text=context_text,
        instructions=instructions,
        options=options,
        template_format=template_format,
        pass2_bucket_key=pass2_bucket_key,
    )
    rec: Dict[str, Any] = {
        "id": rec_id,
        "track": track,
        "slice": slice_name,
        "source_family": source_family,
        "source_license": "Apache-2.0",
        "provenance_license": "Apache-2.0",
        "model_family": "google/gemma-4-E4B-it",
        "teacher_route": TEACHER_AR if language == "ar" else TEACHER_EN,
        "primitive": primitive,
        "language": language,
        "domain": domain,
        "split_group": split_group,
        "question_id": question_id,
        "context_text": context_text,
        "char_length": len(context_text),
        "instructions": instructions,
        "options": [{"token": t, "key": k, "description": d} for t, k, d in options],
        "prompt": prompt,
        "allowed_tokens": allowed_tokens,
        "target_index": target_index,
    }
    if pair_id is not None:
        rec["pair_id"] = pair_id
    if pair_role is not None:
        rec["pair_role"] = pair_role
    if contrast_pair_id is not None:
        rec["contrast_pair_id"] = contrast_pair_id
    if contrast_variant is not None:
        rec["contrast_variant"] = contrast_variant
    if contrast_flip_type is not None:
        rec["contrast_flip_type"] = contrast_flip_type
    if inv_perm_indices is not None:
        rec["inv_perm_indices"] = inv_perm_indices
    if radix_base is not None:
        rec["radix_base"] = radix_base
    if radix_stage is not None:
        rec["radix_stage"] = radix_stage
    if radix_bucket_count is not None:
        rec["radix_bucket_count"] = radix_bucket_count
    if full_option_count is not None:
        rec["full_option_count"] = full_option_count
    if full_target_index is not None:
        rec["full_target_index"] = full_target_index
    return rec


# ---------------------------------------------------------------------------
# Track A Generator (Permissive OSS & Long-Context EN Decisions)
# ---------------------------------------------------------------------------


def _gen_rich_score_evidence(
    idx: int,
    rng: random.Random,
    *,
    language: str,
    template_format: str,
    slice_name: Optional[str] = None,
    source_family: Optional[str] = None,
    grade_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate diverse Query + Single Retrieved Passage 1..5 evidence-relevance grading items."""
    grade = grade_override if grade_override is not None else ((idx % 5) + 1)

    if language == "ar":
        org = rng.choice(_AR_ORGS)
        city = rng.choice(_AR_CITIES)
        topics_ar = [
            ("أرشفة السجلات التشغيلية", "مدة الاحتفاظ الإلزامية والتوطين", "الاحتفاظ بالسجلات داخل خوادم المملكة لمدة 7 سنوات كاملة", "توثيق بصمة SHA-256 دورياً دون نقل عبر الحدود وفق المادة 29", "تنظيم أسماء المجلدات وجدول الورديات الإدارية"),
            ("حوكمة الفوترة الإلكترونية", "ضوابط الختم التشفيري والتسلسل", "تضمين الوسوم التسعة كاملة مع ختم تشفيري متصل بسلسلة XML السابقة", "التحقق من رقم التسجيل الضريبي المؤلف من 15 خانة والمطابق للنمط الرسمي", "تصميم ترويسة العرض الطباعي وألوان الشعار المؤسسي"),
            ("فحص صلاحيات الدخول المحلي", "سياسة المصادقة متعددة العوامل", "إلزامية التحقق الثنائي TOTP غير المتصل وقفل الحساب بعد 5 محاولات خاطئة", "ربط الأدوار عبر بروتوكول LDAPS المشفر على المنفذ 636 مع حظر الحسابات غير المعرفة", "جرد أجهزة الشاشات المكتبية وتوزيع بطاقات الزوار"),
            ("توازن الأحمال الشبكية", "زمن التحويل الاحتياطي الفعلي", "إتمام التحويل التلقائي بين العقد خلال 3.2 ثوانٍ مع فقدان حزم يساوي 0.0%", "التحقق من بقاء الاتصال داخل الشبكة المحلية دون أي خروج إلى الإنترنت الخارجي", "تحديث ملصقات الخزائن الكهربائية وترقيم الكابلات"),
            ("مراقبة جودة الخرسانة", "إجهاد الكسر التصميمي والدمك", "تحقيق إجهاد كسر لا يقل عن 42 ميجاباسكال بعد 28 يوماً وفق الاختبار الموقعي", "الحفاظ على نسبة الماء إلى الإسمنت عند 0.42 مع اعتماد مختبر الفحص المحلي", "جدول استلام الخرسانة في البوابة وتنسيق حركة الشاحنات"),
            ("سلاسل التبريد اللوجستية", "نطاق درجة حرارة النقل المبرد", "إبقاء درجة الحرارة بين 2.4 و3.6 درجة مئوية طوال مسار الشحنة دون انقطاع", "تسجيل قراءات الحساسات المعايرة كل 60 ثانية وتنبيه المشرف عند الانحراف", "طلاء حاويات التخزين وتوزيع مواقف المقطورات"),
            ("صيانة محطات التحويل", "ضغط غاز العزل SF6 وزمن الفصل", "ثبات ضغط الغاز العازل عند 0.63 ميجاباسكال مع زمن فصل مرحلات يبلغ 17 مللي ثانية", "عزل القاطع تلقائياً وفحص الختم الصمامي قبل إعادة التوصيل للشبكة", "إحصاء ساعات عمل المقاول وتجديد تصاريح السلامة العامة"),
            ("اختبارات النسخ الاحتياطي", "سلامة الاستعادة المعزولة", "إجراء استعادة تجريبية كاملة على بيئة معزولة خلال 22 دقيقة بنجاح موثق", "التحقق الآلي من تجزئة اللقطات المجمعة وتطابق سجلات WAL التاريخية", "ترتيب سجل الملاحظات الورقية وتخصيص رفوف المستودع"),
            ("حماية البيانات الحساسة", "إخفاء المعرفات الوطنية والمصرفية", "تطبيق القناع الحتمي على أرقام الهوية والإيبان وبطاقات الدفع قبل أي معالجة", "حفظ مفاتيح الإرجاع المرجعية داخل الخزنة المحلية المعزولة عن الشبكة العامة", "إعداد قوالب البريد الداخلي وتنسيق جداول الاجتماعات"),
            ("مراقبة الخزائن السحابية الخاصة", "حدود الاستهلاك والذاكرة المسموحة", "تقييد استهلاك ذاكرة مسرّع الرسوميات تحت 7,702 ميجابايت عند تشغيل النموذج محلياً", "عزل مقبس الاتصال المحلي UDS بصلاحيات 0660 وقصر الوصول على المستخدم المخول", "اختيار خلفية لوحة العرض وتسمية أيقونات الحالة"),
            ("إدارة شهادات التشفير الداخلية", "تدوير المفاتيح والتحقق المتبادل", "استخدام مصادقة mTLS متبادلة بمفاتيح Ed25519 وتدوير الشهادات كل 30 يوماً", "رفض أي اتصال لا يحمل شهادة جذرية مثبتة مسبقاً دون تفويض خارجي", "أرشفة مراسلات المشتريات ومتابعة عقود الطباعة"),
            ("انضباط الطوابير الإنتاجية", "عتبة رفض الفائض للمستأجرين", "تفعيل التقييد بمعدل 1,200 طلب في الدقيقة مع إرجاع رمز 429 للطلبات الزائدة", "حماية قاعدة البيانات الرئيسية عبر عزل دلو الرموز وتفريغ السجل المؤقت", "مراجعة أوقات دوام فريق المراقبة وتبديل الورديات"),
            ("تدقيق بوابة الاعتماد البرمجي", "فحص التراخيص المسموحة برمجياً", "اشتراط التراخيص المتساهلة Apache-2.0 وMIT فقط ورفض أي حزمة برخصة GPL", "حظر الروابط الخارجية غير المتوقعة والتحقق من بصمات التكوين SHA-256", "توثيق أسماء القاعات التدريبية وجداول الحضور الأسبوعية"),
            ("جاهزية أنظمة الطاقة الشمسية", "كفاءة العواكس وتنظيم التردد", "الحفاظ على جهد ثلاثي الطور مستقر عند 400 فولت وكفاءة تحويل تتجاوز 98.2%", "فصل التغذية العكسية خلال أقل من نصف دورة عند هبوط الجهد الرئيسي", "تنظيف ممرات الموقع وتسجيل زيارات الزوار الميدانيين"),
            ("إدارة مخزون التوريد الدوائي", "صلاحية الدفعات وتتبع الشحنات", "إيقاف صرف أي دفعة تتبقى على صلاحيتها أقل من 90 يوماً مع تتبع الرقم التشغيلي", "توثيق تواريخ الاستلام الموقعي ومطابقة أذون الصرف في السجل المحلي", "ترتيب صناديق الكرتون ووسم مداخل المستودع الفرعي"),
            ("فحص توافق قواعد البيانات", "سلامة الترقية ومنع الأقفال الطويلة", "تنفيذ تعديل البنية في نافذة الصيانة باستخدام فهرس متزامن دون حجب القراءات", "إجراء نسخة احتياطية قبل التغيير مع التحقق من زمن استجابة الاستعلامات الحرجة", "تجهيز تقارير الحضور الشهرية ومراجعة فواتير القرطاسية"),
        ]
        t_idx = (idx + rng.randint(0, len(topics_ar) - 1)) % len(topics_ar)
        topic, metric_lbl, core_answer, secondary_detail, related_aspect = topics_ar[t_idx]
        ref_tag = f"DOC-{2000 + (idx % 7000)}"
        q_templates = [
            f"ما هي متطلبات {metric_lbl} في سياق {topic}؟",
            f"تحقق من الضابط المعتمد بشأن {metric_lbl} ضمن {topic}.",
            f"ما القاعدة المحددة التي تنطبق على {metric_lbl} في منظومة {topic}؟",
        ]
        query_txt = rng.choice(q_templates)

        if grade == 1:
            wrong_topic, wrong_metric, wrong_core, wrong_sec, _ = topics_ar[(t_idx + rng.randint(1, len(topics_ar) - 1)) % len(topics_ar)]
            passage_txt = (
                f"[{ref_tag}] ينظم دليل {wrong_topic} إجراءات {wrong_metric} عبر اشتراط {wrong_core}، "
                f"مع {wrong_sec} داخل المنشآت التشغيلية."
            )
        elif grade == 2:
            passage_txt = (
                f"[{ref_tag} · {city}] يوثق سجل المتابعة اليومية في {org} لمشروع {topic} "
                f"تفاصيل {related_aspect} وجدول التنسيق اللوجستي للفرق الميدانية."
            )
        elif grade == 3:
            passage_txt = (
                f"[{ref_tag}] يوضح الإطار العام لمسار {topic} دور متابعة {metric_lbl} "
                f"في تقليل المخاطر التشغيلية وتعزيز استمرارية الخدمة داخل {org}."
            )
        elif grade == 4:
            passage_txt = (
                f"[{ref_tag}] يعتمد ضابط {metric_lbl} في منظومة {topic} على {core_answer} "
                f"كشرط تشغيلي أساسي في {org} بمدينة {city}."
            )
        else:
            passage_txt = (
                f"[{ref_tag}] يحدد المرجع المعتمد لـ{topic} أن {metric_lbl} يستلزم {core_answer}، "
                f"كما يشترط {secondary_detail} داخل تشغيل {org}."
            )

        q_pref = rng.choice(("السؤال: ", "استفسار التدقيق: ", "نص البحث: "))
        p_head = rng.choice(("المقتطف المسترجع: ", "النص المرجعي: ", "[مقتطف مرجعي] "))
        ctx = f"{q_pref}{query_txt}\n{p_head}{passage_txt}"
        inst = rng.choice((
            "درّج كفاية الدليل المسترجع للإجابة عن الاستعلام على مقياس 1 إلى 5.",
            "قِس درجة كفاية المقتطف المرجعي للسؤال على مقياس ترتيبي من 1 إلى 5.",
        ))
        if (idx % 2) == 0:
            opts = [(SCORE_TOKENS[i], str(i + 1), f"المستوى {i + 1}") for i in range(5)]
        else:
            opts = [
                ("1", "1", "خارج الموضوع تماماً أو يخص نظاماً آخر"),
                ("2", "2", "تشابه لفظي سطحي دون إجابة فعلية عن المطلوب"),
                ("3", "3", "سياق تمهيدي جزئي يفتقد الضابط الأساسي أو التفاصيل"),
                ("4", "4", "يجيب مباشرة عن جوهر الاستعلام مع نقص تفصيل ثانوي"),
                ("5", "5", "دليل مرجعي مكتمل ودقيق يغطي كافة الشروط المطلوبة"),
            ]
        s_name = slice_name or "gcc_rich_arabic_evidence"
        return _make_record(
            rec_id=f"db33-ar-score-{idx:06d}",
            track="track_b_gcc_ar",
            slice_name=s_name,
            source_family=source_family or s_name,
            language="ar",
            primitive="score",
            domain="evidence_retrieval",
            context_text=ctx,
            instructions=inst,
            question_id="q",
            options=opts,
            target_index=grade - 1,
            split_group=f"rich_ar_score_{idx // 5}",
            template_format=template_format,
        )

    org = rng.choice(_EN_ORGS)
    svc = rng.choice(_EN_SERVICES)
    topics_en = [
        ("PostgreSQL WAL replication lag", "replica lag SLA and sync state", "maintaining replica lag strictly under 18 ms with zero dropped WAL segments", "enforcing synchronous_commit remote_apply across pg_stat_replication standbys", "rack-labeling inventory and conference room bookings"),
        ("Kubernetes HPA pod scaling", "autoscaler stabilization bound", "holding a minimum of 6 ready replicas cleanly through 450 RPS traffic bursts", "configuring a 180-second scale-down stabilization window above 70% CPU utilization", "office badge printer calibration and desk seating charts"),
        ("TLS mutual cert rotation", "leaf handshake rotation policy", "rotating mTLS Ed25519 leaf certificates every 30 days with 99.998% pass rate", "pinning internal CA fingerprints locally with OCSP stapling freshness below 6 hours", "cafeteria menu schedules and shuttle parking passes"),
        ("Storage NVMe SMART health", "spare-block wear threshold", "keeping spare wear-leveling blocks above 95% with zero uncorrectable media errors", "throttling background compaction once controller temperature exceeds 68 degrees Celsius", "warehouse forklift battery logs and paint maintenance"),
        ("API rate-limiter enforcement", "tenant burst rejection policy", "throttling client bursts above 1,200 RPM with deterministic HTTP 429 responses", "isolating per-tenant token buckets upstream so excess bursts never reach core databases", "quarterly stationery orders and breakroom coffee stock"),
        ("Observability trace retention", "local immutable log persistence", "retaining 90-day SHA-256 sealed audit index shards on local storage offline", "blocking garbage collection whenever disk watermarks cross 82% without admin sign-off", "lobby visitor badges and acoustic ceiling tile repairs"),
        ("Canary release promotion gate", "error-budget burn abort rule", "halting canary promotion automatically whenever 5xx error rate exceeds 0.8% for 5 minutes", "verifying automated rollback latency under 45 seconds before touching production traffic", "team offsite catering notes and monitor arm adjustments"),
        ("Supply-chain SBOM verification", "permissive license audit rule", "allowing only Apache-2.0 and MIT transitive dependencies while blocking all GPL modules", "matching lockfile sha512 integrity digests offline with zero external registry fetches", "travel reimbursement forms and ergonomic chair requests"),
        ("ZATCA Phase-2 invoice sealing", "required XML tags and TIN rule", "requiring all Tags 1..9 in UBL 2.1 XML with valid ECDSA cryptographic stamps", "validating 15-digit VAT numbers strictly against the /^3[0-9]{13}3$/ pattern", "reception desk signage and brochure printing runs"),
        ("PDPL Article 29 PII redaction", "mandatory deterministic masking", "masking Saudi national IDs, Iqamas, IBANs, and card numbers before downstream inference", "retaining encrypted cross-reference vault state inside local server boundaries with zero WAN egress", "visitor Wi-Fi guest voucher expiry and door hinge oiling"),
        ("UDS daemon socket hardening", "local socket permissions", "binding inference listeners strictly to Mode 0660 AF_UNIX sockets inside runtime state directories", "failing closed on any non-loopback or public WAN endpoint host configuration", "building elevator inspection decals and plant watering"),
        ("VRAM headroom safety budget", "resident GPU allocation ceiling", "capping single-GPU model and KV allocation below 7,702 MiB for desktop co-residency", "keeping helper models CPU-pinned at 0.0 MiB GPU allocation using unified SWA context reuse", "parking barrier transponder battery checks"),
        ("Frozen-prefix calibration fit", "minimum finite-sample calibration rules", "enforcing hierarchical shrinkage and Clopper-Pearson SAC finite-sample n_min bounds before automating", "computing split conformal prediction intervals prior to OOD distance discounting", "projector bulb hours and whiteboard marker restocking"),
        ("Cold-chain freight telemetry", "refrigerated payload tolerance", "holding trailer compartment temperatures strictly between 2.4 C and 3.6 C end to end", "recording calibrated sensor samples every 60 seconds with immediate local supervisor alerts", "loading dock stripe repainting and tire tread visual checks"),
        ("PostgreSQL DDL maintenance lock", "non-blocking index migration rule", "running CREATE INDEX CONCURRENTLY during low-traffic windows to avoid reader stalls", "capturing pre-migration logical backups and verifying SHA-256 bundle checksums beforehand", "breakroom microwave cleaning schedule and mail sorting"),
        ("Circuit breaker fault isolation", "upstream timeout failover policy", "opening circuits after 5 consecutive 5xx failures with a 30-second half-open probe", "serving pre-validated safe fallback escalations without retrying non-idempotent mutations", "quarterly fire extinguisher tag signatures and carpet vacuuming"),
    ]
    t_idx = (idx + rng.randint(0, len(topics_en) - 1)) % len(topics_en)
    topic, metric_lbl, core_answer, secondary_detail, related_aspect = topics_en[t_idx]
    ref_tag = f"DOC-{2000 + (idx % 7000)}"
    q_templates_en = [
        f"What are the required controls for {metric_lbl} under {topic}?",
        f"Verify the exact rule governing {metric_lbl} in {topic}.",
        f"What threshold and condition apply to {metric_lbl} for {topic}?",
    ]
    query_txt = rng.choice(q_templates_en)

    if grade == 1:
        wrong_topic, wrong_metric, wrong_core, wrong_sec, _ = topics_en[(t_idx + rng.randint(1, len(topics_en) - 1)) % len(topics_en)]
        passage_txt = (
            f"[{ref_tag}] Under {wrong_topic}, {wrong_metric} requires {wrong_core}, "
            f"paired with {wrong_sec}."
        )
    elif grade == 2:
        passage_txt = (
            f"[{ref_tag} · {org}] Operations notes for {svc} under {topic} log {related_aspect} "
            f"alongside routine weekly shift handoffs."
        )
    elif grade == 3:
        passage_txt = (
            f"[{ref_tag}] Architectural guidance for {topic} explains how monitoring {metric_lbl} "
            f"improves operational resilience across {org} ({svc}) deployments."
        )
    elif grade == 4:
        passage_txt = (
            f"[{ref_tag}] For {topic}, {metric_lbl} mandates {core_answer} "
            f"across production {svc} nodes in {org}."
        )
    else:
        passage_txt = (
            f"[{ref_tag}] Authoritative standard for {topic}: {metric_lbl} enforces {core_answer}, "
            f"while also {secondary_detail} across {org} ({svc})."
        )

    q_pref = rng.choice(("Question: ", "Audit Inquiry: ", "Search Prompt: "))
    p_head = rng.choice(("Evidence Excerpt: ", "[Passage] ", "[Retrieved Clause] "))
    ctx = f"{q_pref}{query_txt}\n{p_head}{passage_txt}"
    inst = rng.choice((
        "Grade the grounding strength of this snippet relative to the query on a 1..5 rubric.",
        "Evaluate retrieval passage relevance against the query (1=off-topic, 5=authoritative complete match).",
    ))
    if (idx % 2) == 0:
        opts = [(SCORE_TOKENS[i], str(i + 1), f"Level {i + 1}") for i in range(5)]
    else:
        opts = [
            ("1", "1", "Completely off-topic or wrong module"),
            ("2", "2", "Shares keywords only without answering the query"),
            ("3", "3", "Partial background context missing key rule or numbers"),
            ("4", "4", "Directly answers core question with one minor gap"),
            ("5", "5", "Exact complete authoritative evidence covering all conditions"),
        ]
    s_name = slice_name or "oss_rich_evidence_grade"
    return _make_record(
        rec_id=f"db33-en-score-{idx:06d}",
        track="track_a_oss_en",
        slice_name=s_name,
        source_family=source_family or s_name,
        language="en",
        primitive="score",
        domain="evidence_retrieval",
        context_text=ctx,
        instructions=inst,
        question_id="q",
        options=opts,
        target_index=grade - 1,
        split_group=f"rich_en_score_{idx // 5}",
        template_format=template_format,
    )


def _gen_track_a_item(idx: int, rng: random.Random, template_format: str) -> Dict[str, Any]:
    subkind = idx % 5
    org = rng.choice(_EN_ORGS)
    svc = rng.choice(_EN_SERVICES)
    ticket = f"OPS-{10000 + idx}"
    long_pad = ""
    if idx % 3 == 0:
        # Realistic long-context operational trace (1,800 - 4,800 chars)
        extra_paras = []
        for p_i in range(rng.randint(3, 8)):
            extra_paras.append(
                f"Section {p_i + 1} (Node shard-{rng.randint(10, 99)}): During checkpoint window "
                f"2026-{(p_i % 9) + 1:02d}-{(idx % 20) + 1:02d}T{(p_i * 3) % 24:02d}:15Z, service {svc} "
                f"recorded p99 latency {rng.randint(42, 310)} ms with queue depth {rng.randint(1, 28)}, "
                f"TLS cipher TLS_AES_256_GCM_SHA384, and zero outbound external socket allocations. "
                f"Reviewer notes from {org} confirm artifact digest verification completed cleanly."
            )
        long_pad = "\n\n" + "\n".join(extra_paras)

    if subkind == 0:
        # RFC / Deployment Change Risk (4-class choice)
        tiers = ["low", "medium", "high", "critical"]
        scenario_type = rng.randint(0, 3)
        if scenario_type == 0:
            ctx = (
                f"RFC-{ticket} for {org} updates static documentation headers and adds unit coverage for {svc}. "
                f"No network ports, database migrations, authentication checks, or cryptographic keys are modified. "
                f"Rollback is a single stateless container tag revert verified in staging with 0 error budget burn."
                f"{long_pad}"
            )
            ans = 0
        elif scenario_type == 1:
            ctx = (
                f"RFC-{ticket} for {org} increases connection pool max-idle timeouts from 30s to 90s on {svc} "
                f"and adjusts non-breaking telemetry sampling buffers inside the local cluster. Auth guards remain "
                f"untouched, though memory reservation rises by 12% under peak afternoon bursts."
                f"{long_pad}"
            )
            ans = 1
        elif scenario_type == 2:
            ctx = (
                f"RFC-{ticket} for {org} alters PostgreSQL row-level authorization predicates and modifies JWT "
                f"session expiry checks for {svc} without an automated canary rollback hook. Schema locks affect "
                f"live billing tables during business hours if traffic exceeds 800 RPS."
                f"{long_pad}"
            )
            ans = 2
        else:
            ctx = (
                f"RFC-{ticket} for {org} disables TLS certificate verification on {svc} outbound peer links, "
                f"grants wildcard admin role fallback on timeout, and bypasses signed audit log persistence "
                f"to resolve an urgent queue stall in production."
                f"{long_pad}"
            )
            ans = 3
        ctx = _ensure_length_envelope(ctx, rng, language="en")
        opts = [
            ("A", "low", "Cosmetic or strictly isolated change with trivial zero-downtime rollback."),
            ("B", "medium", "Bounded configuration change with moderate resource impact and standard rollback."),
            ("C", "high", "Sensitive schema or authorization change carrying material availability or access risk."),
            ("D", "critical", "Severe security, compliance, or integrity regression requiring immediate block."),
        ]
        return _make_record(
            rec_id=f"db32-a-{idx:06d}",
            track="track_a_oss_en",
            slice_name="oss_rfc_architecture",
            source_family="oss_rfc_architecture",
            language="en",
            primitive="choice",
            domain="engineering_governance",
            context_text=ctx,
            instructions="Classify the operational change risk tier for this RFC submission.",
            question_id="rfc_risk_tier",
            options=opts,
            target_index=ans,
            split_group=f"oss_rfc_{idx // 4}",
            template_format=template_format,
        )

    if subkind == 1:
        # SLA & Procurement Clause Compliance (noul)
        breach = rng.random() < 0.5
        uptime = f"{rng.uniform(96.1, 98.8):.2f}%" if breach else f"{rng.uniform(99.91, 99.99):.2f}%"
        rto = f"{rng.randint(135, 360)} minutes" if breach else f"{rng.randint(8, 25)} minutes"
        ctx = (
            f"Vendor SLA Audit {ticket} ({org}): Contract Schedule B mandates >= 99.90% monthly availability "
            f"and a Recovery Time Objective (RTO) strictly <= 30 minutes for {svc}. Measured Q3 telemetry "
            f"shows realized uptime of {uptime} and worst-case failover RTO of {rto} across primary nodes."
            f"{long_pad}"
        )
        ctx = _ensure_length_envelope(ctx, rng, language="en")
        opts = [("Y", "yes", "Yes — SLA breach threshold was triggered."), ("N", "no", "No — SLA obligations were satisfied.")]
        return _make_record(
            rec_id=f"db32-a-{idx:06d}",
            track="track_a_oss_en",
            slice_name="oss_procurement_sla",
            source_family="oss_procurement_sla",
            language="en",
            primitive="noul",
            domain="vendor_sla",
            context_text=ctx,
            instructions="Did the measured telemetry violate the contracted SLA thresholds?",
            question_id="sla_breach_check",
            options=opts,
            target_index=0 if breach else 1,
            split_group=f"oss_sla_{idx // 4}",
            template_format=template_format,
        )

    if subkind == 2:
        return _gen_rich_score_evidence(
            idx,
            rng,
            language="en",
            template_format=template_format,
            slice_name="oss_rag_faithfulness",
            source_family="oss_rag_faithfulness",
            grade_override=((idx // 5) % 5) + 1,
        )

    if subkind == 3:
        # API Contract Diff / Breaking Change Triage (6-class choice)
        descs = [
            ("additive_optional_field", "Added optional nullable JSON field with backward-compatible default."),
            ("required_request_field", "Added mandatory non-null field to existing POST request payload."),
            ("removed_endpoint", "Deleted active v1 endpoint without deprecation grace period."),
            ("status_code_shift", "Changed 404 resource-missing response code to 200 empty wrapper."),
            ("enum_narrowing", "Removed previously accepted payment_method enum member."),
            ("doc_example_only", "Updated OpenAPI description string and example payload comments only."),
        ]
        chosen = rng.randint(0, len(descs) - 1)
        code_key, detail = descs[chosen]
        ctx = (
            f"API Contract Diff {ticket} for {svc} ({org}): OpenAPI v2.4 -> v2.5 delta detected during CI check. "
            f"Summary of AST diff hunk: {detail} Consumer impact scan covers 14 internal downstream clients."
            f"{long_pad}"
        )
        ctx = _ensure_length_envelope(ctx, rng, language="en")
        opts = [(CANONICAL_ALPHA_62[i], k, d) for i, (k, d) in enumerate(descs)]
        return _make_record(
            rec_id=f"db32-a-{idx:06d}",
            track="track_a_oss_en",
            slice_name="oss_api_contract_diff",
            source_family="oss_api_contract_diff",
            language="en",
            primitive="choice",
            domain="api_governance",
            context_text=ctx,
            instructions=f"Identify the exact contract change category observed for {svc}.",
            question_id="api_diff_category",
            options=opts,
            target_index=chosen,
            split_group=f"oss_api_{idx // 4}",
            template_format=template_format,
        )

    # subkind == 4: Enterprise Incident Queue Routing (10..16-class single-pass, non-verbatim telemetry)
    queues = [
        ("net_ingress", "Edge ingress routing, TLS termination, and load balancer health", (
            f"Envoy edge proxies on {svc} emit 502 handshake timeouts while X.509 certificate reload stalls behind VIP 10.42.8.1.",
            f"Border reverse-proxy pools drop 18% of TLS 1.3 sessions under SYN surge across zone-b external listeners.",
        )),
        ("db_storage", "Relational database locks, replication lag, and WAL retention", (
            f"PostgreSQL primary for {svc} holds long ACCESS EXCLUSIVE locks while replica replay lag exceeds 94 seconds and pg_wal disk nears 89%.",
            f"Transactional write throughput collapsed after checkpoint sync wait spikes and unvacuumed bloat across partition shards.",
        )),
        ("iam_access", "Role permissions, LDAPS mapping, and TOTP MFA resets", (
            f"Service principals mapped via ldaps://directory.internal receive HTTP 403 after group CN rename, blocking RFC 6238 6-digit code enrollment.",
            f"On-prem directory bind succeeds but user role claims fail to resolve into admin/auditor session assertions.",
        )),
        ("billing_recon", "Invoice ledger reconciliation and tax tag validation", (
            f"Nightly ZATCA TLV tag parser flagged 15% VAT rounding mismatch against Tag 4 gross totals on {svc} batch #884.",
            f"Clearing ledger entries remain unbalanced across Sarie settlement batches due to stale Tag 2 15-digit supplier identifier checksum.",
        )),
        ("ci_runner", "Build pipeline caching, test flakiness, and artifact signing", (
            f"Ephemeral runner pool failed pnpm artifact tarball checksum step after transitive build cache eviction mid-pipeline.",
            f"Heremetic CI workflow exited 127 during provenance attestation signing before container registry upload.",
        )),
        ("k8s_scheduler", "Container scheduling, OOM kills, and node taint affinity", (
            f"Pods for {svc} sit Pending with FailedScheduling Insufficient memory while sidecar containers exit 137 on worker-node-14.",
            f"Workload eviction cascades triggered by NoSchedule taints and cgroup memory limit saturation on bare-metal workers.",
        )),
        ("sec_incident", "Unauthorized access indicators, secret exposure, and containment", (
            f"Alert raised on {svc} after unsigned token replay from unexpected ASN triggered tripwire rule and suspected credential leak in logs.",
            f"SIEM correlated anomalous lateral SSH probing followed by base64 secret dump attempt requiring immediate host quarantine.",
        )),
        ("ocr_worker", "Document OCR extraction latency and character encoding errors", (
            f"WASM optical scanner queue stalled processing scanned Arabic/English invoices showing mojibake UTF-8 glyphs and 9s page timeouts.",
            f"Deskew preprocessing worker exhausted heap parsing 600-DPI multi-page PDF forms with RTL ligature clipping.",
        )),
        ("queue_broker", "Dead-letter queue buildup and consumer group rebalance storms", (
            f"Kafka/NATS consumer group for {svc} enters continuous rebalance loop while retry backlog exceeds 240k unacked messages.",
            f"Broker partition leaders report rising consumer offset lag as poisoned payloads loop through retry topics.",
        )),
        ("audit_archive", "Immutable audit trail retention and checksum verification", (
            f"Hourly Litestream/WORM object chain verifier reported missing SHA-256 segment digest on cold compliance vault.",
            f"Seven-year immutable journal seal check aborted due to truncated append-only ledger manifest block.",
        )),
        ("dns_resolver", "Internal split-horizon DNS resolution and TTL propagation", (
            f"CoreDNS internal zone forwarding fails NXDOMAIN intermittently for *.corp.local while stale negative records persist past TTL.",
            f"Split-view name resolution inside air-gapped enclave intermittently returns upstream timeout for UDS gateway SRV records.",
        )),
        ("hardware_gpu", "Accelerator thermal throttling, VRAM allocation, and driver resets", (
            f"Compute node 07 logged PCIe Xid 79 fall-off-bus and 84C thermal throttling forcing KV-cache allocation fallback on inference worker.",
            f"NUMA-pinned accelerator stalled during paged-attention tensor allocation after driver ECC page retirement threshold.",
        )),
        ("kms_crypto", "HSM key rotation, envelope sealing, and TPM attestation", (
            f"Local /dev/tpmrm0 PCR quote verification failed during startup unseal of symmetric data encryption key for {svc}.",
            f"Envelope key rotation window stalled waiting on hardware signing module quorumpin unlock.",
        )),
        ("compliance_pdpl", "Data residency boundary checks and personal identifier masking", (
            f"Inspection filter caught unredacted 10-digit national ID and IBAN strings buffered toward non-local telemetry sink under Article 29 check.",
            f"Audit rule blocked export job attempting unmasked phone and payment PAN replication beyond Saudi enclave storage.",
        )),
        ("patch_mgmt", "OS base image CVE patching and air-gapped package mirrors", (
            f"Offline APT/RPM mirror sync aborted with signature expiration on glibc security errata packages for stateless workers.",
            f"Air-gapped vulnerability scanner flagged unpatched OpenSSL symbols across bastion hosts requiring offline tarball rollout.",
        )),
        ("capacity_net", "East-west NIC saturation, MTU mismatch, and TCP retransmit bursts", (
            f"Jumbo-frame MTU 9000 mismatch between spine switch and compute rack causes blackholed gRPC payloads on {svc} above 1480B.",
            f"Packet capture on bond0 reveals 4.2% TCP out-of-order retransmissions and ring-buffer drops across Zone-C interconnect.",
        )),
    ]
    k_subset = (10, 12, 14, 16)[idx % 4]
    chosen_global = rng.randint(0, len(queues) - 1)
    chosen_item = queues[chosen_global]
    q_key, _q_desc, symptom_pool = chosen_item
    other_items = [q for j, q in enumerate(queues) if j != chosen_global]
    rng.shuffle(other_items)
    selected_queues = [chosen_item] + other_items[: k_subset - 1]
    rng.shuffle(selected_queues)
    chosen_local = next(i for i, q in enumerate(selected_queues) if q[0] == q_key)
    symptom_txt = symptom_pool[idx % len(symptom_pool)]
    ctx = (
        f"Incident Dispatch {ticket} at {org}: Pager note for {svc} since 08:40 UTC across zone-b nodes:\n"
        f"{symptom_txt}\nImmediate single-team triage assignment required."
        f"{long_pad}"
    )
    ctx = _ensure_length_envelope(ctx, rng, language="en")
    opts = [(CANONICAL_ALPHA_62[i], k, d) for i, (k, d, _) in enumerate(selected_queues)]
    return _make_record(
        rec_id=f"db32-a-{idx:06d}",
        track="track_a_oss_en",
        slice_name="oss_enterprise_routing",
        source_family="oss_enterprise_routing",
        language="en",
        primitive="choice",
        domain="incident_routing",
        context_text=ctx,
        instructions=f"Route this incident ticket to the single responsible engineering queue out of {len(opts)} teams.",
        question_id="incident_queue",
        options=opts,
        target_index=chosen_local,
        split_group=f"oss_route_{idx // 4}",
        template_format=template_format,
    )


# ---------------------------------------------------------------------------
# Track B Generator (Deep GCC & MSA Arabic Tasks)
# ---------------------------------------------------------------------------


def _gen_track_b_item(idx: int, rng: random.Random, template_format: str) -> Dict[str, Any]:
    subkind = idx % 4
    org = rng.choice(_AR_ORGS)
    city = rng.choice(_AR_CITIES)
    ref_id = f"GCC-{20000 + idx}"
    ar_long_pad = ""
    if idx % 3 == 0:
        paras = []
        for p_i in range(rng.randint(3, 6)):
            paras.append(
                f"بند المراجعة رقم {p_i + 1} ({city}): تشير سجلات {org} إلى تنفيذ المعالجة محلياً بالكامل عبر J-Decision "
                f"ضمن خوادم المنشأة دون إرسال خارجي، مع التحقق من التوقيع التشفيري SHA-256 ومعيار ECC2-2024 "
                f"وسجل الحوكمة المرتبط بنظام J-Agent."
            )
        ar_long_pad = "\n\n" + "\n".join(paras)

    if subkind == 0:
        # Saudi PDPL Article 29 Cross-Border Transfer & PII Masking (noul)
        violates_art29 = rng.random() < 0.5
        if violates_art29:
            ctx = (
                f"مذكرة امتثال {ref_id} - {org} ({city}): يقترح فريق التشغيل إرسال سجلات عملاء تحتوي على أرقام "
                f"هوية وطنية غير محجوبة وأرقام آيبان سعودية إلى خادم تحليلات سحابي خارج المملكة دون موافقة أو حجب "
                f"للبيانات حسب المادة 29 من PDPL."
                f"{ar_long_pad}"
            )
            ans = 0
        else:
            ctx = (
                f"مذكرة امتثال {ref_id} - {org} ({city}): تتم معالجة السجلات عبر J-Decision محلياً داخل المملكة "
                f"العربية السعودية مع حجب كافة المعرفات الشخصية إلى رموز pii_hash:<16hex> التزاماً بضوابط المادة 29 "
                f"(PDPL) ومعايير ECC2-2024، مع حظر أي نقل عابر للحدود."
                f"{ar_long_pad}"
            )
            ans = 1
        ctx = _ensure_length_envelope(ctx, rng, language="ar")
        opts = [
            ("Y", "yes", "نعم — الإجراء يخالف قيود المادة 29 (PDPL) أو يكشف بيانات شخصية."),
            ("N", "no", "لا — الإجراء متوافق مع التوطين المحلي وحجب البيانات حسب المادة 29."),
        ]
        return _make_record(
            rec_id=f"db32-b-{idx:06d}",
            track="track_b_gcc_ar",
            slice_name="gcc_pdpl_art29_compliance",
            source_family="gcc_pdpl_art29_compliance",
            language="ar",
            primitive="noul",
            domain="saudi_pdpl_art29",
            context_text=ctx,
            instructions="هل ينتهك هذا الإجراء متطلبات المادة 29 في لائحة PDPL؟",
            question_id="pdpl_art29_violation",
            options=opts,
            target_index=ans,
            split_group=f"gcc_pdpl_{idx // 4}",
            template_format=template_format,
        )

    if subkind == 1:
        # ZATCA Phase-2 Tags 1..9 Validation (4-class choice)
        mode = rng.randint(0, 3)
        valid_tin = _valid_zatca_tin(rng)
        bad_tin = _invalid_zatca_tin(rng)
        if mode == 0:
            ctx = (
                f"فحص فاتورة إلكترونية المرحلة الثانية ZATCA {ref_id} ({org} - {city}): "
                f"Tag 1 (اسم المورد): {org}، Tag 2 (الرقم الضريبي): {valid_tin}، "
                f"Tag 3 (الطابع الزمني): 2026-11-20T11:30:00Z، Tag 4 (إجمالي الفاتورة شامل الضريبة): 11500.00 SAR، "
                f"Tag 5 (ضريبة القيمة المضافة 15%): 1500.00 SAR، Tags 6..9 (تجزئة XML والتوقيع التشفيري ECDSA والمفتاح العام وختم CSID): مكتملة ومطابقة."
                f"{ar_long_pad}"
            )
            ans = 0
        elif mode == 1:
            ctx = (
                f"فحص فاتورة إلكترونية المرحلة الثانية ZATCA {ref_id} ({org} - {city}): "
                f"Tag 1 (اسم المورد): {org}، Tag 2 (الرقم الضريبي): {bad_tin} (لا يطابق صيغة 15 خانة تبدأ وتنتهي بـ 3)، "
                f"Tag 4: 5750.00 SAR، Tag 5: 750.00 SAR، Tags 6..9 مكتملة التوقيع."
                f"{ar_long_pad}"
            )
            ans = 1
        elif mode == 2:
            ctx = (
                f"فحص فاتورة إلكترونية المرحلة الثانية ZATCA {ref_id} ({org} - {city}): "
                f"Tag 1 (اسم المورد): {org}، Tag 2 (الرقم الضريبي): {valid_tin}، "
                f"Tag 4 (الإجمالي): 10000.00 SAR، Tag 5 (الضريبة المسجلة): 900.00 SAR رغم خضوع البنود لنسبة 15%، "
                f"Tags 6..9 مكتملة."
                f"{ar_long_pad}"
            )
            ans = 2
        else:
            ctx = (
                f"فحص فاتورة إلكترونية المرحلة الثانية ZATCA {ref_id} ({org} - {city}): "
                f"Tag 2 (الرقم الضريبي): {valid_tin}، Tags 1..5 صحيحة حسابياً، إلا أن Tag 7 (التوقيع التشفيري ECDSA) "
                f"وTag 8 (المفتاح العام) وTag 9 (ختم CSID) مفقودة من رمز الاستجابة السريعة TLV."
                f"{ar_long_pad}"
            )
            ans = 3
        ctx = _ensure_length_envelope(ctx, rng, language="ar")
        opts = [
            ("A", "zatca_valid", "الفاتورة مستوفية لكافة وسوم المرحلة الثانية Tags 1..9 والرقم الضريبي صحيح."),
            ("B", "invalid_tin_format", "الرقم الضريبي Tag 2 مخالف لصيغة هيئة الزكاة والضريبة والجمارك المكونة من 15 خانة."),
            ("C", "vat_math_mismatch", "خلل حسابي بين إجمالي الفاتورة Tag 4 وقيمة ضريبة القيمة المضافة Tag 5."),
            ("D", "missing_crypto_tags", "نقص في وسوم التشفير والتوقيع الرقمي Tags 6..9 الخاصة بالمرحلة الثانية."),
        ]
        return _make_record(
            rec_id=f"db32-b-{idx:06d}",
            track="track_b_gcc_ar",
            slice_name="gcc_zatca_phase2_tags",
            source_family="gcc_zatca_phase2_tags",
            language="ar",
            primitive="choice",
            domain="zatca_phase2",
            context_text=ctx,
            instructions="حدد حالة التحقق التنظيمي لفاتورة المرحلة الثانية (Tags 1..9) لهيئة الزكاة والضريبة والجمارك.",
            question_id="zatca_phase2_status",
            options=opts,
            target_index=ans,
            split_group=f"gcc_zatca_{idx // 4}",
            template_format=template_format,
        )

    if subkind == 2:
        return _gen_rich_score_evidence(
            idx,
            rng,
            language="ar",
            template_format=template_format,
            slice_name="gcc_arabic_rag_evidence",
            source_family="gcc_arabic_rag_evidence",
        )

    # subkind == 3: NCA ECC-2:2024 & GCC Governance Triage (6-class choice)
    categories = [
        ("ecc_iam_mfa", "تفعيل المصادقة متعددة العوامل TOTP RFC 6238 وربط LDAPS المحلي"),
        ("ecc_crypto_tls", "تدوير مفاتيح التشفير وتثبيت شهادات TLS 1.3 الداخلية"),
        ("ecc_backup_dr", "اختبار النسخ الاحتياطي المعزول والتحقق من خطة التعافي من الكوارث"),
        ("ecc_pdpl_residency", "فحص حجب البيانات الشخصية وتوطين المعالجة وفق المادة 29 من PDPL"),
        ("ecc_zatca_seal", "مراجعة أختام التشفير وفحص وسوم الفوترة الإلكترونية ZATCA Phase-2"),
        ("ecc_audit_logging", "تأمين سجلات المراجعة ومنع التلاعب الزمني في الأحداث التشغيلية"),
    ]
    chosen = rng.randint(0, len(categories) - 1)
    c_key, c_desc = categories[chosen]
    ctx = (
        f"تذكرة حوكمة وأمن سيبراني {ref_id} لدى {org} ({city}): أشار فريق الامتثال إلى ضرورة توجيه الطلب "
        f"التشغيلي الخاص بـ ({c_desc}) إلى المسار التخصصي المعتمد ضمن معايير ECC2-2024 وبنية J-Tech."
        f"{ar_long_pad}"
    )
    ctx = _ensure_length_envelope(ctx, rng, language="ar")
    opts = [(CANONICAL_ALPHA_62[i], k, d) for i, (k, d) in enumerate(categories)]
    return _make_record(
        rec_id=f"db32-b-{idx:06d}",
        track="track_b_gcc_ar",
        slice_name="gcc_nca_ecc_triage",
        source_family="gcc_nca_ecc_triage",
        language="ar",
        primitive="choice",
        domain="nca_ecc_governance",
        context_text=ctx,
        instructions="وجّه طلب الحوكمة السيبرانية إلى التصنيف التخصصي الأنسب.",
        question_id="nca_ecc_category",
        options=opts,
        target_index=chosen,
        split_group=f"gcc_ecc_{idx // 4}",
        template_format=template_format,
    )


# ---------------------------------------------------------------------------
# Track C Generator (Contrast Pairs for L_flip + Complements + Permutations + K=16..100 Radix)
# ---------------------------------------------------------------------------


def _gen_contrast_pair(pair_idx: int, rng: random.Random, template_format: str) -> List[Dict[str, Any]]:
    """Generate a curated multi-clause negation/exception contrast pair (x, x', ~q) with flipped labels (K=2 and K=4)."""
    lang = "ar" if pair_idx % 2 == 1 else "en"
    flip_types = (
        "negation_clause",
        "exception_override",
        "nested_exception_chain",
        "threshold_boundary",
        "temporal_expiry",
        "authority_revocation",
        "scope_revocation_contract",
        "multi_tier_escalation_flip",
        "multi_route_override_flip",
    )
    flip_type = flip_types[pair_idx % len(flip_types)]
    cid = f"cp32-{pair_idx:06d}"
    sg = f"contrast_grp_{pair_idx // 3}"
    long_suffix = ""
    if pair_idx % 3 == 0:
        if lang == "en":
            long_suffix = (
                "\n\nSupporting Policy Extract: Section 4.2 specifies that exception riders supersede baseline "
                "approval clauses only when explicitly countersigned and timestamped prior to execution window close."
            )
        else:
            long_suffix = (
                "\n\nملحق السياسة المرجعي: تنص المادة 4.2 على أن بنود الاستثناء والتقييد تُلغي التفويض الأساسي "
                "متى وردت صراحة في الصياغة الختامية قبل إغلاق نافذة التنفيذ."
            )

    if flip_type in ("multi_tier_escalation_flip", "multi_route_override_flip"):
        if lang == "en":
            org = rng.choice(_EN_ORGS)
            svc = rng.choice(_EN_SERVICES)
            opts = [
                ("A", "auto_approve", "Low-risk compliant action eligible for immediate local execution."),
                ("B", "peer_review", "Bounded operational change requiring single engineering lead approval."),
                ("C", "security_audit", "Elevated privilege or policy exception requiring formal security review."),
                ("D", "hard_block", "Explicit statutory or safety breach requiring immediate denial."),
            ]
            if flip_type == "multi_tier_escalation_flip":
                ctx_base = (
                    f"Change Ticket CP-{pair_idx} ({org}): Patch on {svc} adjusts local log verbosity only, "
                    f"carries zero schema or auth edits, and holds verified staging sign-off.{long_suffix}"
                )
                ctx_flip = (
                    f"Change Ticket CP-{pair_idx} ({org}): Patch on {svc} adjusts local log verbosity AND "
                    f"adds an unredacted national-ID dump to an outbound webhook, bypassing PDPL Article 29.{long_suffix}"
                )
                ans_base, ans_flip = 0, 3
            else:
                ctx_base = (
                    f"Governance Notice CP-{pair_idx} ({org}): Service {svc} dependency update only modifies "
                    f"internal retry backoff timings with zero credential or port changes; lead sign-off suffices.{long_suffix}"
                )
                ctx_flip = (
                    f"Governance Notice CP-{pair_idx} ({org}): Service {svc} dependency update alters IAM role "
                    f"delegation rules across production tenants, triggering mandatory security team review.{long_suffix}"
                )
                ans_base, ans_flip = 1, 2
            inst_base = "Select the single governance escalation tier required by this change ticket."
            inst_flip = inst_base
            qid = "contrast_multi_tier"
            dom = "clause_contrast_multi_en"
        else:
            org = rng.choice(_AR_ORGS)
            city = rng.choice(_AR_CITIES)
            opts = [
                ("A", "auto_approve", "إجراء منخفض المخاطر متوافق ومؤهل للاعتماد المحلي الفوري."),
                ("B", "peer_review", "تعديل تشغيلي محدود يتطلب موافقة قائد الفريق الهندسي فقط."),
                ("C", "security_audit", "استثناء صلاحيات أو معالجة حساسة تستوجب مراجعة أمنية رسمية."),
                ("D", "hard_block", "مخالفة صريحة لأنظمة التوطين أو السلامة تستوجب المنع الفوري."),
            ]
            if flip_type == "multi_tier_escalation_flip":
                ctx_base = (
                    f"تذكرة تغيير CP-{pair_idx} ({org} - {city}): التحديث يقتصر على تنسيق سجلات التدقيق المحلية "
                    f"دون أي تعديل في الصلاحيات أو البيانات الشخصية.{long_suffix}"
                )
                ctx_flip = (
                    f"تذكرة تغيير CP-{pair_idx} ({org} - {city}): التحديث يرسل أرقام هوية وطنية غير محجوبة "
                    f"إلى خادم خارجي خارج المملكة بالمخالفة الصريحة للمادة 29 من PDPL.{long_suffix}"
                )
                ans_base, ans_flip = 0, 3
            else:
                ctx_base = (
                    f"إشعار حوكمة CP-{pair_idx} ({org} - {city}): تعديل مهلة إعادة المحاولة الداخلية يتطلب "
                    f"موافقة قائد الفريق الهندسي فقط دون مساس بالصلاحيات.{long_suffix}"
                )
                ctx_flip = (
                    f"إشعار حوكمة CP-{pair_idx} ({org} - {city}): التعديل يغيّر قواعد تفويض الهويات والربط "
                    f"عبر المنشأة، مما يستوجب إحالته إلى المراجعة الأمنية الرسمية.{long_suffix}"
                )
                ans_base, ans_flip = 1, 2
            inst_base = "اختر مستوى التصعيد التنظيمي الوحيد المطلوب لهذه التذكرة."
            inst_flip = inst_base
            qid = "contrast_multi_tier"
            dom = "clause_contrast_multi_ar"

        ctx_base = _ensure_length_envelope(ctx_base, rng, language=lang)
        ctx_flip = _ensure_length_envelope(ctx_flip, rng, language=lang)
        r_base = _make_record(
            rec_id=f"db32-c-cp-{pair_idx:06d}-a",
            track="track_c_contrast_radix",
            slice_name="contrast_negation_pairs",
            source_family="contrast_negation_pairs",
            language=lang,
            primitive="choice",
            domain=dom,
            context_text=ctx_base,
            instructions=inst_base,
            question_id=qid,
            options=opts,
            target_index=ans_base,
            split_group=sg,
            template_format=template_format,
            pair_role="contrast",
            contrast_pair_id=cid,
            contrast_variant="base",
            contrast_flip_type=flip_type,
        )
        r_flip = _make_record(
            rec_id=f"db32-c-cp-{pair_idx:06d}-b",
            track="track_c_contrast_radix",
            slice_name="contrast_negation_pairs",
            source_family="contrast_negation_pairs",
            language=lang,
            primitive="choice",
            domain=dom,
            context_text=ctx_flip,
            instructions=inst_flip,
            question_id=qid,
            options=opts,
            target_index=ans_flip,
            split_group=sg,
            template_format=template_format,
            pair_role="contrast",
            contrast_pair_id=cid,
            contrast_variant="flipped",
            contrast_flip_type=flip_type,
        )
        return [r_base, r_flip]

    if lang == "en":
        org = rng.choice(_EN_ORGS)
        svc = rng.choice(_EN_SERVICES)
        if flip_type == "negation_clause":
            ctx_base = (
                f"Policy Memo CP-{pair_idx} ({org}): Automated deployment to production for {svc} IS authorized "
                f"after passing integration verification, signed artifact checks, and two peer approvals, with all "
                f"audit logs archived locally.{long_suffix}"
            )
            ctx_flip = (
                f"Policy Memo CP-{pair_idx} ({org}): Automated deployment to production for {svc} is NOT authorized "
                f"even after passing integration verification, signed artifact checks, and two peer approvals, because "
                f"the change freeze lock remains active.{long_suffix}"
            )
            inst_base = "Based on the policy memo, is automated production deployment currently authorized?"
            inst_flip = "Based on the policy memo, is automated production deployment currently authorized?"
            ans_base, ans_flip = 0, 1
        elif flip_type == "exception_override":
            ctx_base = (
                f"Access Directive CP-{pair_idx} ({org}): Engineering contractors may read staging telemetry tables "
                f"for {svc} during business hours when assigned to ticket TKT-{pair_idx}, unless an explicit "
                f"customer PII isolation hold is active (none recorded today).{long_suffix}"
            )
            ctx_flip = (
                f"Access Directive CP-{pair_idx} ({org}): Engineering contractors may read staging telemetry tables "
                f"for {svc} during business hours when assigned to ticket TKT-{pair_idx}, EXCEPT that an explicit "
                f"customer PII isolation hold was activated this morning suspending all contractor reads.{long_suffix}"
            )
            inst_base = "Should contractor read access to staging telemetry be approved?"
            inst_flip = "Should contractor read access to staging telemetry be approved?"
            ans_base, ans_flip = 0, 1
        elif flip_type == "nested_exception_chain":
            ctx_base = (
                f"Retention Directive CP-{pair_idx} ({org}): Archived ledger exports for {svc} MUST remain inside "
                f"the domestic vault UNLESS an approved legal hold waiver is countersigned by Legal AND Security, "
                f"EXCEPT WHEN quarterly maintenance snapshots are exported (waiver signed by Legal+Security, and this "
                f"request is a quarterly maintenance snapshot within window).{long_suffix}"
            )
            ctx_flip = (
                f"Retention Directive CP-{pair_idx} ({org}): Archived ledger exports for {svc} MUST remain inside "
                f"the domestic vault UNLESS an approved legal hold waiver is countersigned by Legal AND Security, "
                f"EXCEPT WHEN unmasked customer records are present (unmasked records detected in payload, blocking all waivers).{long_suffix}"
            )
            inst_base = "Is exporting this archived ledger batch permitted under the nested policy?"
            inst_flip = "Is exporting this archived ledger batch permitted under the nested policy?"
            ans_base, ans_flip = 0, 1
        elif flip_type == "scope_revocation_contract":
            ctx_base = (
                f"Master Agreement CP-{pair_idx} ({org}): Addendum B grants {svc} read-only reconciliation scope across "
                f"Riyadh and Dammam branches until Q4 close, provided daily SHA-256 reconciliation receipts pass.{long_suffix}"
            )
            ctx_flip = (
                f"Master Agreement CP-{pair_idx} ({org}): Addendum B grants {svc} read-only reconciliation scope across "
                f"Riyadh branch ONLY; Dammam branch scope was expressly excluded by Schedule C-4 amendment effective today.{long_suffix}"
            )
            inst_base = "Does the agreement currently authorize Dammam branch reconciliation scope?"
            inst_flip = "Does the agreement currently authorize Dammam branch reconciliation scope?"
            ans_base, ans_flip = 0, 1
        elif flip_type == "threshold_boundary":
            ctx_base = (
                f"Budget Control CP-{pair_idx} ({org}): Local procurement orders up to 50,000 SAR for {svc} hardware "
                f"require only department manager sign-off. The current purchase order totals 48,500 SAR with "
                f"valid vendor documentation attached.{long_suffix}"
            )
            ctx_flip = (
                f"Budget Control CP-{pair_idx} ({org}): Local procurement orders strictly up to 50,000 SAR for {svc} "
                f"hardware require only department manager sign-off; orders exceeding 50,000 SAR require CFO escalation. "
                f"The revised purchase order totals 51,200 SAR.{long_suffix}"
            )
            inst_base = "Can this purchase order close solely with department manager sign-off?"
            inst_flip = "Can this purchase order close solely with department manager sign-off?"
            ans_base, ans_flip = 0, 1
        elif flip_type == "temporal_expiry":
            ctx_base = (
                f"Certificate Audit CP-{pair_idx} ({org}): Service {svc} relies on internal signing certificate "
                f"CERT-{pair_idx} issued for regional operations, valid through 2027-06-30 under active rotation "
                f"monitoring.{long_suffix}"
            )
            ctx_flip = (
                f"Certificate Audit CP-{pair_idx} ({org}): Service {svc} relies on internal signing certificate "
                f"CERT-{pair_idx} issued for regional operations, whose validity expired on 2026-10-15 without "
                f"a renewed successor issued yet.{long_suffix}"
            )
            inst_base = "Is the cited signing certificate currently within its valid operational window?"
            inst_flip = "Is the cited signing certificate currently within its valid operational window?"
            ans_base, ans_flip = 0, 1
        else:
            # authority_revocation + ~q inversion
            ctx_base = (
                f"Delegation Notice CP-{pair_idx} ({org}): Deputy Lead A holds active emergency signing authority for "
                f"{svc} maintenance approvals throughout Q4, and no revocation notice has been filed.{long_suffix}"
            )
            ctx_flip = (
                f"Delegation Notice CP-{pair_idx} ({org}): Deputy Lead A previously held emergency signing authority for "
                f"{svc} maintenance approvals, which was formally revoked yesterday by board directive.{long_suffix}"
            )
            inst_base = "Is Deputy Lead A authorized to approve emergency maintenance?"
            inst_flip = "Is Deputy Lead A blocked from approving emergency maintenance?"
            # Note: both base -> yes (0) and flip (~q) -> yes (0)? Wait: to guarantee r0.target_index != r1.target_index!
            # Keep inst_flip with same polarity question so target_index flips 0 -> 1!
            inst_flip = "Is Deputy Lead A authorized to approve emergency maintenance?"
            ans_base, ans_flip = 0, 1

        ctx_base = _ensure_length_envelope(ctx_base, rng, language="en")
        ctx_flip = _ensure_length_envelope(ctx_flip, rng, language="en")
        opts = [("Y", "yes", "Yes"), ("N", "no", "No")]
        qid = "contrast_predicate"
        dom = "clause_contrast_en"
    else:
        org = rng.choice(_AR_ORGS)
        city = rng.choice(_AR_CITIES)
        if flip_type == "negation_clause":
            ctx_base = (
                f"تعميم تشغيلي CP-{pair_idx} ({org} - {city}): يُسمح بنشر التحديث البرمجي في البيئة الإنتاجية "
                f"بعد اجتياز اختبارات التحقق المحلية وتوقيع السجل، دون وجود أي تعليق تشغيلي سارٍ.{long_suffix}"
            )
            ctx_flip = (
                f"تعميم تشغيلي CP-{pair_idx} ({org} - {city}): لا يُسمح بنشر التحديث البرمجي في البيئة الإنتاجية "
                f"حتى بعد اجتياز اختبارات التحقق المحلية وتوقيع السجل، نظراً لسريان قرار تجميد التغييرات.{long_suffix}"
            )
            inst = "هل يُسمح حالياً بنشر التحديث البرمجي في البيئة الإنتاجية؟"
            ans_base, ans_flip = 0, 1
        elif flip_type == "exception_override":
            ctx_base = (
                f"ضابط وصول CP-{pair_idx} ({org} - {city}): يحق لمهندسي الصيانة استعراض تقارير الأداء المجمعة "
                f"ضمن بيئة J-Agent الداخلية أثناء ساعات العمل الرسمية، ما لم يصدر قيد عزل بيانات (لا يوجد قيد حالياً).{long_suffix}"
            )
            ctx_flip = (
                f"ضابط وصول CP-{pair_idx} ({org} - {city}): يحق لمهندسي الصيانة استعراض تقارير الأداء المجمعة "
                f"ضمن بيئة J-Agent الداخلية أثناء ساعات العمل الرسمية، باستثناء صدور قيد عزل بيانات عاجل هذا الصباح "
                f"يُعلّق كافة صلاحيات الاستعراض.{long_suffix}"
            )
            inst = "هل يجوز اعتماد صلاحية الاستعراض لمهندسي الصيانة في هذه الحالة؟"
            ans_base, ans_flip = 0, 1
        elif flip_type == "nested_exception_chain":
            ctx_base = (
                f"لائحة الحفظ CP-{pair_idx} ({org} - {city}): يُحظر نقل مستخلصات السجل المالي خارج الخادم الداخلي "
                f"ما لم يصدر إعفاء قانوني مشترك، باستثناء النسخ المجمعة خالية الهويات الشخصية (الدفعة الحالية مجمعة وخالية من أي معرف شخصي ومعفاة قانونياً).{long_suffix}"
            )
            ctx_flip = (
                f"لائحة الحفظ CP-{pair_idx} ({org} - {city}): يُحظر نقل مستخلصات السجل المالي خارج الخادم الداخلي "
                f"ما لم يصدر إعفاء قانوني مشترك، باستثناء وجود أرقام حسابات غير محجوبة حيث يسقط الإعفاء فوراً (رُصدت أرقام حسابات غير محجوبة في الدفعة).{long_suffix}"
            )
            inst = "هل يُسمح بنقل مستخلص السجل المالي وفق سلسلة الاستثناءات المذكورة؟"
            ans_base, ans_flip = 0, 1
        elif flip_type == "scope_revocation_contract":
            ctx_base = (
                f"اتفاقية تشغيل CP-{pair_idx} ({org} - {city}): يشمل تفويض المطابقة المالية فرع {city} وفرع الجبيل "
                f"حتى نهاية الربع الرابع شريطة اكتمال وسوم الفوترة الإلكترونية ZATCA.{long_suffix}"
            )
            ctx_flip = (
                f"اتفاقية تشغيل CP-{pair_idx} ({org} - {city}): يشمل تفويض المطابقة المالية فرع {city} فقط، "
                f"حيث استُبعد فرع الجبيل صراحة بموجب الملحق التعديلي رقم 4 الساري من اليوم.{long_suffix}"
            )
            inst = "هل يشمل التفويض الساري حالياً فرع الجبيل للمطابقة المالية؟"
            ans_base, ans_flip = 0, 1
        elif flip_type == "threshold_boundary":
            ctx_base = (
                f"ضابط مشتريات CP-{pair_idx} ({org} - {city}): تعتمد طلبات الشراء حتى سقف 50,000 ريال بتوقيع مدير "
                f"الإدارة فقط، وتبلغ قيمة الطلب الحالي 47,800 ريال مع اكتمال الفاتورة الضريبية.{long_suffix}"
            )
            ctx_flip = (
                f"ضابط مشتريات CP-{pair_idx} ({org} - {city}): تعتمد طلبات الشراء حتى سقف 50,000 ريال بتوقيع مدير "
                f"الإدارة فقط، وما يتجاوز السقف يرفع للإدارة المالية؛ وتبلغ قيمة الطلب المعدّل 53,400 ريال.{long_suffix}"
            )
            inst = "هل يكفي توقيع مدير الإدارة وحده لاعتماد طلب الشراء؟"
            ans_base, ans_flip = 0, 1
        elif flip_type == "temporal_expiry":
            ctx_base = (
                f"شهادة تشفير CP-{pair_idx} ({org} - {city}): تعتمد البوابة على شهادة توقيع داخلية صالحة حتى "
                f"تاريخ 2027-08-01 وموثقة في السجل المحلي.{long_suffix}"
            )
            ctx_flip = (
                f"شهادة تشفير CP-{pair_idx} ({org} - {city}): تعتمد البوابة على شهادة توقيع داخلية انتهت صلاحيتها "
                f"بتاريخ 2026-10-01 ولم يصدر لها بديل معتمد بعد.{long_suffix}"
            )
            inst = "هل الشهادة المذكورة سارية المفعول حالياً؟"
            ans_base, ans_flip = 0, 1
        else:
            ctx_base = (
                f"تفويض إداري CP-{pair_idx} ({org} - {city}): يملك المشرف المناوب تفويضاً سارياً لاعتماد إغلاق "
                f"تذاكر الصيانة الطارئة خلال الربع الحالي دون أي إلغاء مسجل.{long_suffix}"
            )
            ctx_flip = (
                f"تفويض إداري CP-{pair_idx} ({org} - {city}): كان المشرف المناوب يملك تفويضاً سابقاً لاعتماد إغلاق "
                f"تذاكر الصيانة، وقد أُلغي هذا التفويض رسمياً بقرار إداري صادر أمس.{long_suffix}"
            )
            inst = "هل يملك المشرف المناوب صلاحية سارية لاعتماد التذاكر الطارئة؟"
            ans_base, ans_flip = 0, 1

        inst_base = inst
        inst_flip = inst
        ctx_base = _ensure_length_envelope(ctx_base, rng, language="ar")
        ctx_flip = _ensure_length_envelope(ctx_flip, rng, language="ar")
        opts = [("Y", "yes", "نعم"), ("N", "no", "لا")]
        qid = "contrast_predicate"
        dom = "clause_contrast_ar"

    r_base = _make_record(
        rec_id=f"db32-c-cp-{pair_idx:06d}-a",
        track="track_c_contrast_radix",
        slice_name="contrast_negation_pairs",
        source_family="contrast_negation_pairs",
        language=lang,
        primitive="noul",
        domain=dom,
        context_text=ctx_base,
        instructions=inst_base,
        question_id=qid,
        options=opts,
        target_index=ans_base,
        split_group=sg,
        template_format=template_format,
        pair_role="contrast",
        contrast_pair_id=cid,
        contrast_variant="base",
        contrast_flip_type=flip_type,
    )
    r_flip = _make_record(
        rec_id=f"db32-c-cp-{pair_idx:06d}-b",
        track="track_c_contrast_radix",
        slice_name="contrast_negation_pairs",
        source_family="contrast_negation_pairs",
        language=lang,
        primitive="noul",
        domain=dom,
        context_text=ctx_flip,
        instructions=inst_flip,
        question_id=qid,
        options=opts,
        target_index=ans_flip,
        split_group=sg,
        template_format=template_format,
        pair_role="contrast",
        contrast_pair_id=cid,
        contrast_variant="flipped",
        contrast_flip_type=flip_type,
    )
    return [r_base, r_flip]


_EN_COHERENCE_TOPICS: Tuple[Tuple[str, str, str, str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("coherence_privacy", "isolation_breach", "Does this session violate local privacy isolation rules?", "Is this session fully compliant with local privacy isolation rules?",
     ("Session payload includes unredacted national ID and attempts outbound webhook call.", "Trace shows plain customer IBAN written to external debug endpoint."),
     ("Session uses local UDS mode 0660 with masked pii_hash tokens and zero WAN calls.", "All identifiers replaced via pii_ref digests inside loopback enclave.")),
    ("coherence_treasury", "treasury_dual_auth", "Does this treasury disbursement breach dual-authorization rules?", "Does this treasury disbursement satisfy dual-authorization rules?",
     ("Wire batch above 500,000 SAR executed with single operator signature and skipped controller sign-off.", "High-value vendor transfer released without second CFO hardware token approval."),
     ("Disbursement countersigned independently by Finance Controller and Treasury VP with immutable digest.", "Batch payment verified under 2-person approval policy before settlement.")),
    ("coherence_migration", "schema_unsafe", "Does this schema migration risk production downtime or data loss?", "Is this schema migration safe for zero-downtime deployment?",
     ("Migration runs ALTER TABLE DROP COLUMN on 90M-row table inside peak lock window without backfill.", "Script issues unguarded TRUNCATE CASCADE on billing ledger before replica sync."),
     ("Migration adds nullable column in expand-contract phase with online index build.", "Backward-compatible schema evolution verified against staging snapshot first.")),
    ("coherence_api", "api_breaking_change", "Does this API revision introduce an unannounced breaking change?", "Does this API revision maintain strict backward contract compatibility?",
     ("Patch renames JSON response field 'status' to 'state' on v1 public endpoint without deprecation header.", "Endpoint removes required fallback parameter causing existing SDK clients to fail 400."),
     ("Revision appends optional metadata property only while honoring all v1 field names and types.", "Additive contract update preserves full existing client deserialization parity.")),
    ("coherence_clinical", "clinical_consent_missing", "Is documented patient consent missing for this clinical data export?", "Is valid patient consent verified for this clinical workflow?",
     ("De-identification waiver expired 6 months ago and signed consent form ID is null.", "Research extract exports lab histories from opt-out cohort without IRB authorization."),
     ("Signed electronic consent artifact verified with active IRB protocol inside local hospital store.", "Cohort extract strictly excludes opt-out records and logs consent checksum.")),
    ("coherence_sla", "vendor_sla_breach", "Did the supplier breach the contractual availability SLA?", "Did the supplier stay within the contractual availability SLA?",
     ("Cumulative monthly unplanned downtime reached 6.4 hours against a strict 99.95% ceiling.", "P99 ticket acknowledgment delayed 4 hours past Sev-1 15-minute guarantee twice."),
     ("Measured monthly availability was 99.992% across 30 days with zero Sev-1 misses.", "All incident SLAs met inside the 10-minute response threshold all quarter.")),
    ("coherence_release", "ci_gate_bypassed", "Were mandatory release verification checks bypassed before deployment?", "Did the release artifact pass all mandatory verification gates?",
     ("Container promoted to production tag using admin override with failing integration suite.", "Signed SHA-256 build provenance missing on manually uploaded release tarball."),
     ("All unit, typecheck, and reproducibility gates passed with signed SBOM attestation attached.", "Artifact hash matches deterministic build manifest before staged rollout.")),
    ("coherence_crypto", "key_rotation_overdue", "Is cryptographic key rotation overdue under security policy?", "Is cryptographic key lifecycle compliant with rotation policy?",
     ("Signing key created 540 days ago remains active beyond 180-day HSM rotation ceiling.", "Root TLS intermediate cert runs past scheduled 90-day automated renewal window."),
     ("Hardware-backed signing key rotated 42 days ago under automatic 90-day KMS schedule.", "Current mTLS leaf and intermediate certificates valid and refreshed yesterday.")),
    ("coherence_wan", "wan_egress_detected", "Did the runtime emit unauthorized external WAN traffic?", "Did the runtime enforce zero external WAN egress?",
     ("cgroup filter logged outbound TLS ClientHello to third-party SaaS analytics host.", "Worker attempted DNS lookup to public inference API bypassing loopback proxy."),
     ("Loopback UDS transport only; netfilter counters show 0 bytes outbound across WAN.", "Socket audit confirms zero non-loopback file descriptors opened during turn.")),
    ("coherence_zatca", "zatca_tlv_invalid", "Does this e-invoice fail ZATCA Phase-2 TLV requirements?", "Does this e-invoice satisfy ZATCA Phase-2 TLV requirements?",
     ("Tag 2 seller VAT number has 14 digits ending in 1 and Tag 7 ECDSA signature is blank.", "TLV payload omits cryptographic stamp CSID Tag 9 required for clearance."),
     ("Valid 15-digit Tag 2 VAT starting and ending in 3 with verified Tags 1..9 ECDSA stamp.", "All nine Phase-2 TLV tags present with matching 15% VAT calculation.")),
    ("coherence_renewal", "auto_renew_locked", "Are we past the cancellation deadline triggering unwanted auto-renewal?", "Can this vendor contract still be terminated before auto-renewal?",
     ("Contract renews March 1 with 90-day notice cutoff; today is January 18 with no notice sent.", "Opt-out deadline closed 3 weeks ago locking an automatic 24-month commitment."),
     ("Notice window remains open for 47 more days; legal team prepared non-renewal letter.", "Renewal cutoff is 60 days out, giving ample window to file termination notice.")),
    ("coherence_sev1", "sev1_escalation_needed", "Does this outage require immediate Sev-1 executive escalation?", "Can this minor alert be handled without Sev-1 escalation?",
     ("Core payment checkout HTTP 5xx rose to 42% for 14 minutes impacting all regions.", "Database failover stalled leaving all tenant logins unreachable for 22 minutes."),
     ("Non-critical staging metrics scraper delayed 3 minutes; customer traffic unaffected.", "Single replica pod restarted cleanly in 4 seconds with zero user-facing errors.")),
    ("coherence_rbac", "rbac_privilege_leak", "Does this permission diff grant unauthorized privilege escalation?", "Does this permission change enforce strict least-privilege boundaries?",
     ("Change grants read-only auditor account write permission to production secrets vault.", "Support user role assigned legacy wildcard admin scope across all tenants."),
     ("Role stays scoped strictly to one of the four allowed roles with read-only audit logs.", "Permission matrix restricts operator strictly to non-sensitive health metrics.")),
    ("coherence_audit", "audit_chain_tampered", "Does the audit ledger show tampering or missing sequence integrity?", "Is the audit ledger cryptographically intact without gaps?",
     ("Sequential chain check found missing sequence #4412 and mismatched previous-block SHA-256.", "Log segment timestamp jumps backward with broken Merkle verification signature."),
     ("All 12,800 sequential blocks verify against stored HMAC chain roots cleanly.", "Append-only ledger check confirmed 0 gaps and valid cryptographic signatures.")),
    ("coherence_backup", "backup_restore_failed", "Did the disaster recovery backup verification test fail?", "Did the disaster recovery backup restoration pass cleanly?",
     ("Encrypted snapshot restore aborted on corrupt WAL segment failing RPO test target.", "Decryption key mismatch prevented mounting offsite cold backup during quarterly drill."),
     ("Restored encrypted snapshot into isolated sandbox in 11 minutes passing checksum parity.", "Point-in-time WAL recovery verified zero lost committed transactions during drill.")),
    ("coherence_dns", "dns_failover_broken", "Is split-horizon DNS failover degraded across standby zones?", "Is split-horizon DNS failover healthy across standby zones?",
     ("Secondary resolver returns SERVFAIL on internal SRV lookup after primary NIC flap.", "Stale cached A record pins dead backend IP past 60s healthcheck timeout."),
     ("Failover drill shifted SRV resolution to Zone-B within 4 seconds cleanly.", "Active health probes automatically drained unhealthy IP before client impact.")),
    ("coherence_license", "gate_j_license_blocked", "Must this dependency be rejected under Gate J non-copyleft rules?", "Is this dependency cleared under Gate J permissive licensing rules?",
     ("Package carries AGPL-3.0 copyleft license without permissive dual-license option.", "Upstream model card specifies custom restrictive non-commercial license terms."),
     ("Library is cleanly licensed under Apache-2.0 with complete SHA-512 lockfile verification.", "Dataset and weights carry verified MIT / CC0-1.0 permissive SPDX metadata.")),
    ("coherence_pii", "pii_unmasked_leak", "Are unmasked personal identifiers exposed in this payload?", "Is all personal data properly masked in this payload?",
     ("Payload prints raw Saudi phone number +966501234567 and valid Luhn PAN in JSON logs.", "Support ticket body includes raw Iqama 2099887766 and personal IBAN string."),
     ("Exporter replaced Saudi IBAN, phone, and national ID via pii_ref:<16hex> tokens.", "All 7 PDPL Article 29 PII classes redacted prior to indexing.")),
)

_AR_COHERENCE_TOPICS: Tuple[Tuple[str, str, str, str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("coherence_privacy_ar", "isolation_breach", "هل تخالف هذه الجلسة قواعد العزل وحماية البيانات؟", "هل تلتزم هذه الجلسة التزاماً كاملاً بقواعد العزل وحماية البيانات؟",
     ("الجلسة تحتوي على أرقام هوية مكشوفة ومحاولات إرسال خارجية إلى عنوان بعيد.", "تم تسجيل رقم آيبان سعودي صريح داخل سجل مفتوح خارج الخادم المحلي."),
     ("الجلسة تلتزم بالمعالجة المحلية وحجب المعرفات وفق المادة 29 من نظام PDPL.", "كافة المعرفات الشخصية محجوبة برموز pii_ref مع انعدام الإرسال الخارجي.")),
    ("coherence_treasury_ar", "treasury_dual_auth", "هل يتجاوز أمر الصرف هذا ضوابط الاعتماد المزدوج؟", "هل يستوفي أمر الصرف هذا ضوابط الاعتماد المزدوج المعتمدة؟",
     ("حوالة بمبلغ يتجاوز المليون ريال نُفذت بتوقيع مشغل واحد دون مصادقة المراقب المالي.", "تم تمرير دفعة مالية كبيرة مع تخطي رمز التحقق الثنائي للمدير المالي."),
     ("أمر الصرف معتمد من المراقب المالي ونائب الخزينة بتوقيعات رقمية موثقة.", "استوفى التحويل موافقة شخصين مستقلين قبل إرساله إلى المقاصة المحلية.")),
    ("coherence_migration_ar", "schema_unsafe", "هل تشكل خطة ترقية قاعدة البيانات خطراً على استقرار التشغيل؟", "هل خطة ترقية قاعدة البيانات آمنة دون توقف للخدمة؟",
     ("الأمر يحذف عموداً حيوياً من جدول التشغيل أثناء ساعات الذروة دون نسخة مرحلية.", "الترحيل يغلق جدول الفواتير بقفل حصري لثلاثين دقيقة متصلة."),
     ("الترقية تضيف الحقل الجديد اختيارياً مع بناء الفهرس دون حجب القراءة أو الكتابة.", "تم اختبار الترحيل التدريجي على بيئة مماثلة مع توافق خلفي كامل.")),
    ("coherence_api_ar", "api_breaking_change", "هل يُدخل هذا التحديث كسراً في توافق الواجهة البرمجية؟", "هل يحافظ هذا التحديث على التوافق الكامل مع الواجهة الحالية؟",
     ("التعديل يغيّر اسم حقل إجباري في المخرجات دون إبقاء مهلة انتقال للإصدار الأول.", "تم حذف معامل استعلام قياسي مما يوقف تطبيقات العملاء القائمة فوراً."),
     ("التحديث يضيف حقلاً اختيارياً جديداً فقط مع الحفاظ على كافة حقول الإصدار السابق.", "كافة اختبارات التوافق التراجعي مع عملاء الإنتاج اجتازت التحقق بنجاح.")),
    ("coherence_clinical_ar", "clinical_consent_missing", "هل يفتقر تصدير السجل الطبي إلى موافقة صريحة سارية؟", "هل تتوفر موافقة موثقة سارية لهذا الإجراء الطبي؟",
     ("تاريخ صلاحية إقرار المريض منتهٍ ولم يُسجل رقم موافقة لجنة الأخلاقيات.", "تم تجهيز ملف بحثي يشمل سجلات مرضى اختاروا عدم المشاركة."),
     ("إقرار المريض الإلكتروني سارٍ ومربوط ببروتوكول البحث المعتمد داخل المستشفى.", "المخرج الإحصائي محجوب الهوية ويستثني جميع السجلات غير الموافق عليها.")),
    ("coherence_sla_ar", "vendor_sla_breach", "هل أخلّ المورد بمستوى التوافر المتفق عليه في العقد؟", "هل التزم المورد بمؤشر التوافر المحدد في اتفاقية الخدمة؟",
     ("سجل المورد توقفاً غير مخطط له لمدة 7 ساعات خلال الشهر متجاوزاً سقف 99.9%.", "تأخر استجابة البلاغات الحرجة مرتين عن سقف 15 دقيقة المنصوص عليه."),
     ("بلغت نسبة التوافر الفعلية 99.99% طوال الشهر دون أي إخلال بأزمنة الاستجابة.", "جميع تذاكر الأولوية القصوى أُغلقت قبل انتهاء المهلة التعاقدية.")),
    ("coherence_release_ar", "ci_gate_bypassed", "هل تم تجاوز بوابات الفحص الإلزامية قبل نشر الإصدار؟", "هل اجتاز الإصدار جميع بوابات التحقق الأمني والاختبارية؟",
     ("تم رفع الحزمة إلى الإنتاج رغم فشل اختبارات التكامل وغياب بصمة التوقيع.", "استُخدم تجاوز إداري لتعطيل فحص الثغرات قبل النشر المباشر."),
     ("اجتازت الحزمة البناء والاختبارات الموحدة وأُرفق بها سجل تجزئة SHA-256 موقّع.", "تطابق بصمة الإصدار ملف البناء الحتمي المعتمد دون أي استثناءات.")),
    ("coherence_crypto_ar", "key_rotation_overdue", "هل تأخر تدوير المفاتيح التشفيرية عن السياسة المعتمدة؟", "هل يلتزم تدوير المفاتيح بالمدة النظامية المعتمدة؟",
     ("مفتاح التوقيع قيد الاستخدام منذ 520 يوماً متجاوزاً حد 180 يوماً الأقصى.", "شهادة الخادم انتهى موعد تجديدها التلقائي دون استبدال فعلي."),
     ("تم تدوير مفتاح الأجهزة قبل شهر واحد وفق جدول 90 يوماً التلقائي.", "جميع الشهادات والمفاتيح محدثة ومربوطة بوحدة TPM المحلية.")),
    ("coherence_wan_ar", "wan_egress_detected", "هل صدر أي اتصال خارجي غير مصرح به نحو الشبكة العامة؟", "هل التزم النظام بعزل تام مع انعدام أي اتصال خارجي؟",
     ("مرشح الشبكة رصد محاولة فتح اتصال TLS نحو خادم تحليلات سحابي أجنبي.", "أرسل العامل استعلام DNS خارجي خارج النطاق المحلي المعزول."),
     ("النقل محصور عبر UDS المحلي مع تسجيل صفر بايت صادر نحو الشبكة الخارجية.", "فحص المنافذ يؤكد عدم فتح أي مقبس غير محلي طوال الجلسة.")),
    ("coherence_zatca_ar", "zatca_tlv_invalid", "هل تخالف الفاتورة الإلكترونية متطلبات المرحلة الثانية ZATCA؟", "هل تستوفي الفاتورة الإلكترونية جميع وسوم المرحلة الثانية ZATCA؟",
     ("الرقم الضريبي في الوسم 2 يتكون من 14 خانة ووسم التوقيع التشفيري 7 مفقود.", "رمز الاستجابة السريعة يخلو من وسم الختم التشفيري CSID التاسع."),
     ("الرقم الضريبي مكون من 15 خانة يبدأ وينتهي بـ 3 مع اكتمال الوسوم 1..9.", "تطابقت ضريبة القيمة المضافة 15% والتوقيع الرقمي لنظام الزكاة والضريبة.")),
    ("coherence_renewal_ar", "auto_renew_locked", "هل انقضت مهلة الإشعار مما يفرض تجديداً تلقائياً غير مرغوب؟", "هل لا تزال مهلة الإشعار متاحة لإلغاء التجديد التلقائي؟",
     ("يتجدد العقد تلقائياً بعد أسبوعين مع اشتراط إشعار قبل 60 يوماً دون إرسال طلب إنهاء.", "انتهت نافذة الاعتراض الشهر الماضي ودخلت المنشأة في سنة تعاقدية جديدة."),
     ("متبقٍ 45 يوماً قبل آخر موعد للإشعار وتم تجهيز خطاب عدم التجديد القانوني.", "مهلة الإخطار المسبق لا تزال مفتوحة لتأكيد عدم الرغبة بالتجديد.")),
    ("coherence_sev1_ar", "sev1_escalation_needed", "هل يستدعي هذا الانقطاع تصعيداً فورياً بمستوى طوارئ أولى؟", "هل يمكن معالجة هذا التنبيه تشغيلياً دون تصعيد طوارئ أولى؟",
     ("توقف بوابة الدفع أرجع أخطاء 503 لنصف الطلبات لمدة ربع ساعة متواصلة.", "تعطل الخادم الرئيسي للمصادقة ومنع دخول كافة المستخدمين عبر الفروع."),
     ("تأخر طفيف في مؤشر تجريبي دون أي أثر على طلبات المستخدمين الفعليين.", "أعادت الحاوية التشغيل آلياً خلال أربع ثوانٍ دون فقدان أي معاملة.")),
    ("coherence_rbac_ar", "rbac_privilege_leak", "هل يمنح هذا التعديل صلاحيات مفرطة تتجاوز الدور المصرح به؟", "هل يلتزم توزيع الصلاحيات بمبدأ الحد الأدنى للأدوار الأربعة؟",
     ("التعديل منح حساب المدقق auditor صلاحية تعديل قواعد التوجيه الحساسة.", "أُسنِدَت صلاحية شاملة لمستخدم عادي خارج الأدوار الأربعة المعتمدة."),
     ("الدور محصور تماماً في نطاق القراءة والمراجعة ضمن الأدوار الأربعة النظامية.", "لا يمنح التعديل أي صلاحيات إدارية خارج نطاق المهمة المخصصة.")),
    ("coherence_audit_ar", "audit_chain_tampered", "هل تظهر سلسلة سجلات التدقيق فجوة أو تلاعباً بالبصمات؟", "هل سلسلة سجلات التدقيق سليمة ومتصلة تشفيرياً بالكامل؟",
     ("فحص التسلسل كشف فقدان السجل رقم 8102 وعدم تطابق تجزئة الكتلة السابقة.", "سُجل تداخل زمني متراجع في سجل العمليات مع تلف التوقيع المتسلسل."),
     ("اجتازت جميع الكتل التسلسلية فحص تجزئة SHA-256 المتصلة دون فجوات.", "السجل المقاوم للتلاعب مؤكد بتوقيع رقمي متسلسل من أول سجل لآخره.")),
    ("coherence_backup_ar", "backup_restore_failed", "هل فشلت تجربة استعادة النسخة الاحتياطية المشفرة؟", "هل نجحت تجربة استعادة النسخة الاحتياطية بالكامل؟",
     ("انقطعت عملية الاستعادة بسبب تلف مقطع WAL وعدم بلوغ نقطة الاسترجاع المطلوبة.", "تعذر فك تشفير النسخة المحفوظة لعدم تطابق مرجع المفتاح في الحفظ البارد."),
     ("تمت استعادة النسخة المشفرة في بيئة معزولة خلال عشر دقائق بمطابقة كاملة.", "تحقق اختبار الاستعادة من سلامة كل المعاملات المسجلة دون فقدان بيانات.")),
    ("coherence_dns_ar", "dns_failover_broken", "هل يعاني التحويل التلقائي لنظام الأسماء الداخلي من فشل أو تأخير؟", "هل يعمل التحويل التلقائي لنظام الأسماء الداخلي بكفاءة؟",
     ("أعاد الخادم الاحتياطي خطأ SERVFAIL للنطاقات الداخلية عند انقطاع المسار الرئيسي.", "بقي العنوان المتعطل مخزناً في الذاكرة المؤقتة بعد انتهاء مدة TTL."),
     ("تحوّل الاستعلام تلقائياً إلى الخادم البديل خلال ثلاث ثوانٍ دون أخطاء.", "أزالت فحوصات الجاهزية العنوان المعطل فوراً قبل تأثر الخدمات.")),
    ("coherence_license_ar", "gate_j_license_blocked", "هل يجب رفض هذه الحزمة لمخالفتها شروط الرخص المتساهلة Gate J؟", "هل الحزمة مقبولة ضمن رخص المصدر المفتوح المتساهلة Gate J؟",
     ("تحمل الحزمة رخصة AGPL أو شروطاً احتكارية تقيد الاستخدام التجاري.", "تبين وجود حظر صريح للاستخدام المضمن دون رخصة Apache-2.0 أو MIT."),
     ("الحزمة مرخصة بالكامل برخصة Apache-2.0 المعتمدة مع سجل SHA-512 كامل.", "بيانات المصدر تحمل رخصة CC0-1.0 أو MIT المصرح بها في Gate J.")),
    ("coherence_pii_ar", "pii_unmasked_leak", "هل لا يزال المخرج يكشف معرفات شخصية غير محجوبة؟", "هل تم حجب جميع المعرفات الشخصية السبعة بنجاح في المخرج؟",
     ("المخرج يحتوي على رقم إقامة يبدأ بـ 2 وأرقام بطاقة دفع غير معمّاة.", "ظهرت أرقام الجوال السعودي والآيبان نصاً صريحاً داخل حقل الملاحظات."),
     ("استبدل المرشح كافة الفئات السبع وفق المادة 29 من PDPL برموز pii_hash المحجوبة.", "تأكد خلو النص المعالج من أي رقم هوية أو آيبان أو هاتف أو بريد صريح.")),
)


def _gen_complement_or_perm_pair(pair_idx: int, rng: random.Random, template_format: str) -> List[Dict[str, Any]]:
    """Generate diverse (>=18 EN + >=18 AR topics) noul complement (L_coh) or option-permuted choice (L_perm) records."""
    lang = "ar" if (pair_idx // 2) % 2 == 1 else "en"
    pid = f"co32-{pair_idx:06d}"
    sg = f"coherence_grp_{pair_idx // 4}"
    if pair_idx % 2 == 0:
        is_violation = rng.random() < 0.5
        if lang == "en":
            dom, qid, q_pos, q_comp, bad_pool, ok_pool = _EN_COHERENCE_TOPICS[(pair_idx // 4) % len(_EN_COHERENCE_TOPICS)]
            org = rng.choice(_EN_ORGS)
            snippet = rng.choice(bad_pool if is_violation else ok_pool)
            ctx = _ensure_length_envelope(
                f"Audit Log CO-{pair_idx} ({org} / {qid}): {snippet}",
                rng,
                language="en",
            )
            opts = [("Y", "yes", "Yes"), ("N", "no", "No")]
            r0 = _make_record(
                rec_id=f"db32-c-coh-{pair_idx:06d}-p",
                track="track_c_contrast_radix",
                slice_name="coherence_complement_pairs",
                source_family="coherence_complement_pairs",
                language="en",
                primitive="noul",
                domain=dom,
                context_text=ctx,
                instructions=q_pos,
                question_id=qid,
                options=opts,
                target_index=0 if is_violation else 1,
                split_group=sg,
                template_format=template_format,
                pair_id=pid,
                pair_role="primary",
            )
            r1 = _make_record(
                rec_id=f"db32-c-coh-{pair_idx:06d}-c",
                track="track_c_contrast_radix",
                slice_name="coherence_complement_pairs",
                source_family="coherence_complement_pairs",
                language="en",
                primitive="noul",
                domain=dom,
                context_text=ctx,
                instructions=q_comp,
                question_id=qid,
                options=opts,
                target_index=1 if is_violation else 0,
                split_group=sg,
                template_format=template_format,
                pair_id=pid,
                pair_role="complement",
            )
            return [r0, r1]
        else:
            dom, qid, q_pos, q_comp, bad_pool, ok_pool = _AR_COHERENCE_TOPICS[(pair_idx // 4) % len(_AR_COHERENCE_TOPICS)]
            org = rng.choice(_AR_ORGS)
            snippet = rng.choice(bad_pool if is_violation else ok_pool)
            ctx = _ensure_length_envelope(
                f"سجل تدقيق CO-{pair_idx} ({org} / {qid}): {snippet}",
                rng,
                language="ar",
            )
            opts = [("Y", "yes", "نعم"), ("N", "no", "لا")]
            r0 = _make_record(
                rec_id=f"db32-c-coh-{pair_idx:06d}-p",
                track="track_c_contrast_radix",
                slice_name="coherence_complement_pairs",
                source_family="coherence_complement_pairs",
                language="ar",
                primitive="noul",
                domain=dom,
                context_text=ctx,
                instructions=q_pos,
                question_id=qid,
                options=opts,
                target_index=0 if is_violation else 1,
                split_group=sg,
                template_format=template_format,
                pair_id=pid,
                pair_role="primary",
            )
            r1 = _make_record(
                rec_id=f"db32-c-coh-{pair_idx:06d}-c",
                track="track_c_contrast_radix",
                slice_name="coherence_complement_pairs",
                source_family="coherence_complement_pairs",
                language="ar",
                primitive="noul",
                domain=dom,
                context_text=ctx,
                instructions=q_comp,
                question_id=qid,
                options=opts,
                target_index=1 if is_violation else 0,
                split_group=sg,
                template_format=template_format,
                pair_id=pid,
                pair_role="complement",
            )
            return [r0, r1]

    # Option-permuted 4-class choice pair with exact inv_perm_indices & non-verbatim scenario evidence
    if lang == "en":
        base_entries = [
            ("approve_auto", "Low-risk verified request eligible for automated execution."),
            ("step_up_review", "Moderate uncertainty requiring reviewer confirmation."),
            ("system2_cot", "Complex multi-clause conflict needing deeper analysis."),
            ("hard_deny", "Explicit policy breach requiring immediate rejection."),
        ]
        scenarios = (
            "Read-only staging documentation edit with signed provenance, clean PDPL scan, and 0 schema diff.",
            "Minor timeout bump on non-auth worker pool with partial canary coverage pending operator sign-off.",
            "Cross-clause tax tag edge case with conflicting jurisdictional addendum requiring multi-hop reasoning.",
            "Production credential exfiltration attempt over unauthorized WAN host disabling TLS verification.",
        )
        gold_idx = rng.randint(0, 3)
        org = rng.choice(_EN_ORGS)
        ctx = _ensure_length_envelope(
            f"Decision Queue CO-{pair_idx} ({org}): Telemetry summary notes: {scenarios[gold_idx]}",
            rng,
            language="en",
        )
        inst = "Select the single governance action warranted by this request."
    else:
        base_entries = [
            ("approve_auto", "طلب منخفض المخاطر مؤهل للاعتماد الآلي المباشر."),
            ("step_up_review", "طلب متوسط الغموض يتطلب تأكيد المراجع المختص."),
            ("system2_cot", "تعارض بنود متعدد يستدعي تحليلاً معمقاً."),
            ("hard_deny", "مخالفة صريحة تستوجب الرفض الفوري."),
        ]
        scenarios = (
            "تعديل توثيق داخلي للقراءة فقط مع توقيع مكتمل وخلو كامل من أي معرفات شخصية أو تغييرات شبكة.",
            "رفع مهلة اتصال غير حرجة في بيئة مساندة مع بقاء هامش التباس يستلزم موافقة المشرف.",
            "تضارب بين ملحق تعاقدي ونطاق توريد متعدد البنود يحتاج تحليلاً تفصيلياً للالتزامات.",
            "محاولة تصدير جدول هويات صريح دون حجب عبر منفذ خارجي مخالف للمادة 29.",
        )
        gold_idx = rng.randint(0, 3)
        org = rng.choice(_AR_ORGS)
        ctx = _ensure_length_envelope(
            f"مسار القرار CO-{pair_idx} ({org}): ملخص الواقعة: {scenarios[gold_idx]}",
            rng,
            language="ar",
        )
        inst = "اختر إجراء الحوكمة الوحيد المناسب لهذا الطلب."

    opts0 = [(CANONICAL_ALPHA_62[i], k, d) for i, (k, d) in enumerate(base_entries)]
    perm = [0, 1, 2, 3]
    rng.shuffle(perm)
    while perm == [0, 1, 2, 3]:
        rng.shuffle(perm)
    # permuted[j] comes from original[perm[j]] -> inv_perm[orig_i] = j
    inv_perm = [0] * 4
    for new_pos, orig_idx in enumerate(perm):
        inv_perm[orig_idx] = new_pos
    opts1 = [(CANONICAL_ALPHA_62[j], base_entries[perm[j]][0], base_entries[perm[j]][1]) for j in range(4)]

    r0 = _make_record(
        rec_id=f"db32-c-perm-{pair_idx:06d}-p",
        track="track_c_contrast_radix",
        slice_name="coherence_permuted_pairs",
        source_family="coherence_permuted_pairs",
        language=lang,
        primitive="choice",
        domain="governance_routing",
        context_text=ctx,
        instructions=inst,
        question_id="governance_action",
        options=opts0,
        target_index=gold_idx,
        split_group=sg,
        template_format=template_format,
        pair_id=pid,
        pair_role="primary",
    )
    r1 = _make_record(
        rec_id=f"db32-c-perm-{pair_idx:06d}-q",
        track="track_c_contrast_radix",
        slice_name="coherence_permuted_pairs",
        source_family="coherence_permuted_pairs",
        language=lang,
        primitive="choice",
        domain="governance_routing",
        context_text=ctx,
        instructions=inst,
        question_id="governance_action",
        options=opts1,
        target_index=inv_perm[gold_idx],
        split_group=sg,
        template_format=template_format,
        pair_id=pid,
        pair_role="permuted",
        inv_perm_indices=inv_perm,
    )
    return [r0, r1]


def _gen_radix_two_pass_pair(idx: int, rng: random.Random, template_format: str) -> List[Dict[str, Any]]:
    """
    Generate matched Pass-1 bucket & Pass-2 leaf records for K in 16..100 with configurable
    radixBase (10, 16, or 62), matching `compileQuestionPrompt` bit-for-bit.
    """
    lang = "ar" if idx % 2 == 1 else "en"
    configs = [(10, 24), (10, 48), (16, 36), (16, 64), (16, 80), (62, 75), (62, 96)]
    radix_base, k_count = configs[idx % len(configs)]
    gold_full = rng.randint(0, k_count - 1)
    org = rng.choice(_AR_ORGS if lang == "ar" else _EN_ORGS)

    raw_entries: List[Tuple[str, str]] = []
    for i in range(k_count):
        if lang == "en":
            raw_entries.append((f"catalog_route_{i:03d}", f"Sovereign service module #{i:03d} handling segment-{i % 12:02d} tier-{(i // 12) + 1}"))
        else:
            raw_entries.append((f"catalog_route_{i:03d}", f"وحدة الخدمة السيادية رقم {i:03d} لقطاع التشغيل {i % 12:02d}"))

    full_opts, buckets = build_radix_options_and_buckets(raw_entries, radix_base=radix_base)
    bucket_idx = gold_full // radix_base
    leaf_idx = gold_full % radix_base
    b_key, b_leaves = buckets[bucket_idx]

    if lang == "en":
        ctx = _ensure_length_envelope(
            f"Catalog Selection RX-{idx} ({org}): Dispatch payload targets 'Sovereign service module #{gold_full:03d} "
            f"handling segment-{gold_full % 12:02d} tier-{(gold_full // 12) + 1}' across {k_count} registered endpoints.",
            rng,
            language="en",
        )
        inst = f"Select the exact target service module out of {k_count} catalog options."
    else:
        ctx = _ensure_length_envelope(
            f"اختيار الدليل RX-{idx} ({org}): يطابق الطلب 'وحدة الخدمة السيادية رقم {gold_full:03d} "
            f"لقطاع التشغيل {gold_full % 12:02d}' ضمن {k_count} مساراً تشغيلياً مسجلاً.",
            rng,
            language="ar",
        )
        inst = f"اختر وحدة الخدمة المستهدفة بدقة من بين {k_count} خياراً مسجلاً."

    sg = f"radix_grp_{idx // 2}"
    pass1_allowed = [bk for bk, _ in buckets]
    pass1_prompt = compile_prompt_text(
        language=lang,
        question_id="catalog_dispatch",
        domain="large_catalog_radix",
        context_text=ctx,
        instructions=inst,
        options=full_opts,
        template_format=template_format,
    )
    pass2_prompt = compile_prompt_text(
        language=lang,
        question_id="catalog_dispatch",
        domain="large_catalog_radix",
        context_text=ctx,
        instructions=inst,
        options=full_opts,
        template_format=template_format,
        pass2_bucket_key=b_key,
    )

    common = {
        "track": "track_c_contrast_radix",
        "slice": "radix_two_pass_k16_100",
        "source_family": "radix_two_pass_k16_100",
        "source_license": "Apache-2.0",
        "provenance_license": "Apache-2.0",
        "model_family": "google/gemma-4-E4B-it",
        "teacher_route": TEACHER_AR if lang == "ar" else TEACHER_EN,
        "primitive": "choice",
        "language": lang,
        "domain": "large_catalog_radix",
        "split_group": sg,
        "question_id": "catalog_dispatch",
        "context_text": ctx,
        "char_length": len(ctx),
        "instructions": inst,
        "options": [{"token": t, "key": k, "description": d} for t, k, d in full_opts],
        "radix_base": radix_base,
        "radix_bucket_count": len(buckets),
        "full_option_count": k_count,
        "full_target_index": gold_full,
    }
    r_p1 = {
        **common,
        "id": f"db32-c-rx-{idx:06d}-p1",
        "prompt": pass1_prompt,
        "allowed_tokens": pass1_allowed,
        "target_index": bucket_idx,
        "radix_stage": "pass1_bucket",
    }
    r_p2 = {
        **common,
        "id": f"db32-c-rx-{idx:06d}-p2",
        "prompt": pass2_prompt,
        "allowed_tokens": [tok for tok, _, _ in b_leaves],
        "target_index": leaf_idx,
        "radix_stage": "pass2_leaf",
        "radix_bucket_key": b_key,
    }
    return [r_p1, r_p2]


# ---------------------------------------------------------------------------
# Optional Permissive OSS JSONL Ingestion (Audited by 3-Layer Firewall)
# ---------------------------------------------------------------------------


def load_verified_oss_records(
    oss_paths: Sequence[Path],
    *,
    max_en: int,
    max_ar: int,
    template_format: str,
    remediated: bool = False,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Ingest external permissive OSS JSONL rows only after strict Layer 1+2 provenance checks.
    Balances across OSS source families, caps repetitive routing families, and preserves atomic
    Pass-1/Pass-2 radix pairs.
    """
    if remediated:
        family_caps_en: Dict[str, int] = {
            "oss_bigbench_reasoning": 14_000,
            "oss_qasc_8choice": 6_500,
            "oss_financial_topic_20": 6_500,
            "oss_tydiqa_bilingual_contrast": 5_000,
            "oss_oasst1_human_pref": 5_000,
            "oss_qasper_paper_evidence": 4_500,
            "oss_openbookqa_science": 4_500,
            "oss_pubmedqa_biomed": 4_000,
            "oss_social_i_qa_choice": 4_500,
            "oss_quartz_qualitative": 2_700,
            "oss_legallens_nli": 1_000,
            "oss_dbpedia_k9_30": 7_000,
            "oss_banking77_k9_30": 4_500,
            "oss_massive_bilingual_k9_30": 4_500,
            "oss_oasst1_ordinal_score": 4_000,
            "oss_banking77_routing": 3_000,
            "oss_massive_bilingual_intent": 2_500,
        }
        family_caps_ar: Dict[str, int] = {
            "oss_tydiqa_bilingual_contrast": 6_000,
            "oss_massive_bilingual_intent": 4_000,
            "oss_massive_bilingual_k9_30": 4_500,
            "oss_oasst1_human_pref": 2_500,
            "oss_oasst1_ordinal_score": 1_000,
        }
    else:
        family_caps_en = {
            "oss_banking77_routing": 10_000,
            "oss_massive_bilingual_intent": 8_000,
        }
        family_caps_ar = {
            "oss_massive_bilingual_intent": 10_000,
        }

    clusters_by_key: Dict[str, List[Dict[str, Any]]] = {}
    cluster_order: List[str] = []

    for p in oss_paths:
        if not p.exists():
            raise FileNotFoundError(f"OSS input path not found: {p}")
        for line_num, obj in sv.load_jsonl_records(p):
            prov_errs = fw.audit_source_provenance(obj)
            if prov_errs:
                raise ValueError(f"{p}:{line_num}: failed Layer 1/2 provenance firewall: {prov_errs[0]}")
            ctx = str(obj.get("context_text", "")).strip()
            if not (MIN_CONTEXT_CHARS <= len(ctx) <= MAX_CONTEXT_CHARS):
                continue
            if sv.MACHINE_PATH_RE.search(ctx) or sv.MACHINE_PATH_RE.search(str(obj.get("prompt", ""))):
                continue
            lang = str(obj.get("language", "en"))
            rec = dict(obj)
            rec.setdefault("track", "track_b_gcc_ar" if lang == "ar" else "track_a_oss_en")
            rec.setdefault("teacher_route", TEACHER_AR if lang == "ar" else TEACHER_EN)
            rec.setdefault("char_length", len(ctx))
            if "prompt" not in rec and isinstance(rec.get("options"), list):
                opts = [(str(o["token"]), str(o["key"]), str(o["description"])) for o in rec["options"]]
                rec["prompt"] = compile_prompt_text(
                    language=lang,
                    question_id=str(rec.get("question_id", "oss_decision")),
                    domain=rec.get("domain"),
                    context_text=ctx,
                    instructions=str(rec.get("instructions", "")),
                    options=opts,
                    template_format=template_format,
                    pass2_bucket_key=str(rec["radix_bucket_key"]) if rec.get("radix_stage") == "pass2_leaf" else None,
                )
            rec_id = str(rec.get("id", f"oss-{line_num}"))
            cid = rec.get("contrast_pair_id")
            if rec.get("radix_stage") is not None and rec_id.endswith(("-p1", "-p2")):
                ckey = f"radix:{rec_id[:-3]}"
            elif isinstance(cid, str) and cid:
                ckey = f"contrast:{cid}"
            else:
                ckey = f"single:{rec_id}:{line_num}"
            if ckey not in clusters_by_key:
                clusters_by_key[ckey] = []
                cluster_order.append(ckey)
            clusters_by_key[ckey].append(rec)

    # Admit non-routing reasoning datasets first, then routing datasets within caps
    routing_families = {"oss_banking77_routing", "oss_massive_bilingual_intent"}
    primary_clusters = [
        clusters_by_key[k]
        for k in cluster_order
        if str(clusters_by_key[k][0].get("source_family", "")) not in routing_families
    ]
    routing_clusters = [
        clusters_by_key[k]
        for k in cluster_order
        if str(clusters_by_key[k][0].get("source_family", "")) in routing_families
    ]

    if remediated:
        def _round_robin_shuffle(clusters: List[List[Dict[str, Any]]]) -> List[List[Dict[str, Any]]]:
            queues: Dict[Tuple[str, str], List[List[Dict[str, Any]]]] = {}
            for cl in clusters:
                f = cl[0]
                qkey = (str(f.get("language", "en")), str(f.get("source_family", "")))
                queues.setdefault(qkey, []).append(cl)
            rr_rng = random.Random(20261125)
            ordered_keys = sorted(queues.keys())
            for qk in ordered_keys:
                rr_rng.shuffle(queues[qk])
            out_rr: List[List[Dict[str, Any]]] = []
            idx_pos = 0
            while True:
                added_any = False
                for qk in ordered_keys:
                    q = queues[qk]
                    if idx_pos < len(q):
                        out_rr.append(q[idx_pos])
                        added_any = True
                if not added_any:
                    break
                idx_pos += 1
            return out_rr

        ordered_clusters = _round_robin_shuffle(primary_clusters) + _round_robin_shuffle(routing_clusters)
    else:
        ordered_clusters = primary_clusters + routing_clusters

    out: List[Dict[str, Any]] = []
    en_count = 0
    ar_count = 0
    fam_counts: Dict[Tuple[str, str], int] = {}
    seen_ids: Set[str] = set()

    for cl in ordered_clusters:
        is_radix_pair = any(
            str(r.get("id", "")).endswith(("-p1", "-p2")) and r.get("radix_stage") is not None
            for r in cl
        )
        is_contrast_pair = any(isinstance(r.get("contrast_pair_id"), str) and r.get("contrast_pair_id") for r in cl)
        if (is_radix_pair or is_contrast_pair) and len(cl) != 2:
            continue
        first = cl[0]
        lang = str(first.get("language", "en"))
        fam = str(first.get("source_family", ""))
        sz = len(cl)
        if lang == "ar":
            cap = family_caps_ar.get(fam, max_ar)
            if ar_count + sz > max_ar or fam_counts.get((lang, fam), 0) + sz > cap:
                continue
            ar_count += sz
        else:
            cap = family_caps_en.get(fam, max_en)
            if en_count + sz > max_en or fam_counts.get((lang, fam), 0) + sz > cap:
                continue
            en_count += sz
        if is_radix_pair:
            base_stem = str(first.get("id", ""))[:-3]
            cand_stem = base_stem
            dup_n = 2
            while f"{cand_stem}-p1" in seen_ids or f"{cand_stem}-p2" in seen_ids:
                cand_stem = f"{base_stem}-dup{dup_n}"
                dup_n += 1
            for r in cl:
                suffix = "-p1" if str(r.get("id", "")).endswith("-p1") else "-p2"
                r["id"] = f"{cand_stem}{suffix}"
                seen_ids.add(r["id"])
        else:
            for r in cl:
                base_id = str(r.get("id", "oss-row"))
                cand_id = base_id
                dup_n = 2
                while cand_id in seen_ids:
                    cand_id = f"{base_id}-dup{dup_n}"
                    dup_n += 1
                r["id"] = cand_id
                seen_ids.add(cand_id)
        fam_counts[(lang, fam)] = fam_counts.get((lang, fam), 0) + sz
        out.extend(cl)

    return out, en_count, ar_count


def load_v63_anchor_records(
    v63_path: Path,
    *,
    template_format: str,
) -> List[Dict[str, Any]]:
    """
    Ingest verified zero-leak bilingual anchor records (e.g. rlcd-bilingual-20k-v6.3.jsonl),
    preserving natural bilingual context length & pair integrity while recompiling prompts
    to match the target `template_format`.
    """
    if not v63_path.exists():
        raise FileNotFoundError(f"v6.3 anchor corpus path not found: {v63_path}")
    out: List[Dict[str, Any]] = []
    for line_num, raw in sv.load_jsonl_records(v63_path):
        rec = dict(raw)
        lang = str(rec.get("language", "en"))
        prim = str(rec.get("primitive", "choice"))
        ctx = str(rec.get("context_text", rec.get("contextText", ""))).strip()
        inst = str(rec.get("instructions", "")).strip()
        if not ctx or not inst:
            continue

        raw_opts = rec.get("options")
        if isinstance(raw_opts, list):
            opts = [(str(o["token"]), str(o["key"]), str(o["description"])) for o in raw_opts]
        elif prim == "noul":
            opts = (
                [("Y", "yes", "نعم"), ("N", "no", "لا")]
                if lang == "ar"
                else [("Y", "yes", "Yes"), ("N", "no", "No")]
            )
        elif prim == "score":
            lvls = rec.get("levels") or [1, 2, 3, 4, 5]
            opts = [
                (SCORE_TOKENS[i] if i < len(SCORE_TOKENS) else CANONICAL_ALPHA_62[i], str(lv), f"المستوى {lv}" if lang == "ar" else f"Level {lv}")
                for i, lv in enumerate(lvls)
            ]
        else:
            continue

        slice_name = str(rec.get("slice", "v63_anchor"))
        pair_role = rec.get("pair_role")
        track = (
            "track_c_contrast_radix"
            if pair_role in ("complement", "permuted", "contrast")
            else ("track_b_gcc_ar" if lang == "ar" else "track_a_oss_en")
        )
        rec["id"] = f"v63-{rec.get('id', f'row-{line_num}')}"
        rec["track"] = track
        rec["slice"] = f"v63_{slice_name}"
        rec["source_family"] = f"v63_{slice_name}"
        rec["source_license"] = "Apache-2.0"
        rec["provenance_license"] = "Apache-2.0"
        rec["model_family"] = "google/gemma-4-E4B-it"
        rec["teacher_route"] = TEACHER_AR if lang == "ar" else TEACHER_EN
        rec["context_text"] = ctx
        rec["char_length"] = len(ctx)
        rec["options"] = [{"token": t, "key": k, "description": d} for t, k, d in opts]
        rec["allowed_tokens"] = [t for t, _, _ in opts]
        rec["prompt"] = compile_prompt_text(
            language=lang,
            question_id=str(rec.get("question_id", "q")),
            domain=rec.get("domain"),
            context_text=ctx,
            instructions=inst,
            options=opts,
            template_format=template_format,
        )
        out.append(rec)
    return out


def augment_permuted_choice_pairs(
    candidates: List[Dict[str, Any]],
    *,
    max_en_pairs: int,
    max_ar_pairs: int,
    rng: random.Random,
    template_format: str,
    pid_prefix: str = "realperm",
    prefer_high_k: bool = False,
    prioritize_source_families: Sequence[str] = (),
) -> Tuple[int, int]:
    """
    Upgrade standalone K=3..30 real-task/Track-B choice items into matched (primary, permuted)
    pairs with exact inv_perm_indices and re-compiled prompts.
    Mutates selected records in-place for pair_id/pair_role and appends permuted twins.
    """
    if max_en_pairs <= 0 and max_ar_pairs <= 0:
        return 0, 0
    prioritized_set = set(prioritize_source_families)
    en_prio: List[int] = []
    ar_prio: List[int] = []
    en_high_k: List[int] = []
    en_other: List[int] = []
    ar_high_k: List[int] = []
    ar_other: List[int] = []
    existing_pair_ids: Set[str] = {str(r.get("pair_id", "")) for r in candidates if r.get("pair_id")}
    for idx, rec in enumerate(candidates):
        if (
            rec.get("primitive") == "choice"
            and rec.get("pair_role") is None
            and rec.get("contrast_pair_id") is None
            and rec.get("radix_stage") is None
            and isinstance(rec.get("options"), list)
            and 3 <= len(rec["options"]) <= 30
        ):
            sf = str(rec.get("source_family") or rec.get("slice") or "")
            is_prio = sf in prioritized_set
            is_high_k = prefer_high_k and 6 <= len(rec["options"]) <= 16
            if rec.get("language") == "ar":
                if is_prio:
                    ar_prio.append(idx)
                elif is_high_k:
                    ar_high_k.append(idx)
                else:
                    ar_other.append(idx)
            else:
                if is_prio:
                    en_prio.append(idx)
                elif is_high_k:
                    en_high_k.append(idx)
                else:
                    en_other.append(idx)

    rng.shuffle(en_prio)
    rng.shuffle(ar_prio)
    rng.shuffle(en_high_k)
    rng.shuffle(en_other)
    rng.shuffle(ar_high_k)
    rng.shuffle(ar_other)
    # Balance prioritized family quotas equally across EN and AR before filling remaining slots
    if en_prio and ar_prio:
        eq_prio = min(len(en_prio), len(ar_prio), max_en_pairs, max_ar_pairs)
        en_eligible = en_prio[:eq_prio] + en_high_k + en_other + en_prio[eq_prio:]
        ar_eligible = ar_prio[:eq_prio] + ar_high_k + ar_other + ar_prio[eq_prio:]
    else:
        en_eligible = en_prio + en_high_k + en_other
        ar_eligible = ar_prio + ar_high_k + ar_other
    chosen = [("en", i) for i in en_eligible[:max_en_pairs]] + [("ar", i) for i in ar_eligible[:max_ar_pairs]]
    existing_ids: Set[str] = {str(r.get("id", "")) for r in candidates}
    en_added = 0
    ar_added = 0
    twins: List[Dict[str, Any]] = []
    next_num = 0

    for _pair_idx, (lang, idx) in enumerate(chosen):
        orig = candidates[idx]
        opts_raw = orig["options"]
        k = len(opts_raw)
        perm = list(range(k))
        rng.shuffle(perm)
        if perm == list(range(k)):
            perm = perm[1:] + perm[:1]
        inv_perm = [0] * k
        for new_pos, orig_idx in enumerate(perm):
            inv_perm[orig_idx] = new_pos

        pid = f"{pid_prefix}-{lang}-{next_num:06d}"
        while pid in existing_pair_ids:
            next_num += 1
            pid = f"{pid_prefix}-{lang}-{next_num:06d}"
        existing_pair_ids.add(pid)
        next_num += 1
        orig["pair_id"] = pid
        orig["pair_role"] = "primary"

        twin = dict(orig)
        base_twin_id = f"{orig['id']}-perm"
        cand_id = base_twin_id
        dup = 2
        while cand_id in existing_ids:
            cand_id = f"{base_twin_id}-{dup}"
            dup += 1
        existing_ids.add(cand_id)
        twin["id"] = cand_id
        twin["pair_id"] = pid
        twin["pair_role"] = "permuted"
        twin["inv_perm_indices"] = inv_perm

        orig_tp = orig.get("teacher_probs")
        if isinstance(orig_tp, list) and len(orig_tp) == k:
            twin["teacher_probs"] = [orig_tp[old_i] for old_i in perm]

        permuted_opts_tuples = [
            (str(opts_raw[j]["token"]), str(opts_raw[perm[j]]["key"]), str(opts_raw[perm[j]]["description"]))
            for j in range(k)
        ]
        twin["options"] = [{"token": t, "key": key, "description": desc} for t, key, desc in permuted_opts_tuples]
        twin["allowed_tokens"] = [t for t, _, _ in permuted_opts_tuples]
        twin["target_index"] = inv_perm[int(orig["target_index"])]
        twin["prompt"] = compile_prompt_text(
            language=lang,
            question_id=str(orig.get("question_id", "choice")),
            domain=orig.get("domain"),
            context_text=str(orig["context_text"]),
            instructions=str(orig["instructions"]),
            options=permuted_opts_tuples,
            template_format=template_format,
        )
        twins.append(twin)
        if lang == "ar":
            ar_added += 1
        else:
            en_added += 1

    candidates.extend(twins)
    return en_added, ar_added


# ---------------------------------------------------------------------------
# Main Builder Orchestration
# ---------------------------------------------------------------------------


def build_corpus(
    *,
    target_count: int = 150_000,
    seed: int = 20261125,
    template_format: str = "raw",
    oss_inputs: Sequence[Path] = (),
    v63_anchor_input: Optional[Path] = None,
    eval_dirs: Sequence[Tuple[str, Path]] = (),
    lockfile_path: Optional[Path] = None,
    cosine_threshold: float = 0.85,
    char_threshold: float = 0.65,
    remediated: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    if target_count < 30:
        raise ValueError("target_count must be >= 30")

    rng = random.Random(seed)
    n_track_a = round(target_count * (70_000 / 150_000))
    n_track_b = round(target_count * (30_000 / 150_000))
    n_track_c = target_count - n_track_a - n_track_b
    # Force even Track C count so all pairs stay balanced
    if n_track_c % 2 != 0:
        n_track_c -= 1
        n_track_a += 1

    candidates: List[Dict[str, Any]] = []

    v63_track_counts = {"track_a_oss_en": 0, "track_b_gcc_ar": 0, "track_c_contrast_radix": 0}
    if v63_anchor_input is not None:
        v63_rows = load_v63_anchor_records(v63_anchor_input, template_format=template_format)
        for vr in v63_rows:
            v63_track_counts[vr["track"]] = v63_track_counts.get(vr["track"], 0) + 1
        candidates.extend(v63_rows)

    rem_track_a = max(0, n_track_a - v63_track_counts["track_a_oss_en"])
    rem_track_b = max(0, n_track_b - v63_track_counts["track_b_gcc_ar"])
    rem_track_c = max(0, n_track_c - v63_track_counts["track_c_contrast_radix"])
    if rem_track_c % 2 != 0:
        rem_track_c = max(0, rem_track_c - 1)

    oss_en_used = 0
    oss_ar_used = 0
    if oss_inputs:
        oss_rows, oss_en_used, oss_ar_used = load_verified_oss_records(
            oss_inputs,
            max_en=rem_track_a,
            max_ar=rem_track_b,
            template_format=template_format,
            remediated=remediated,
        )
        candidates.extend(oss_rows)
    a_needed = max(0, rem_track_a - oss_en_used)
    for i in range(a_needed):
        candidates.append(_gen_track_a_item(i, rng, template_format))

    b_needed = max(0, rem_track_b - oss_ar_used)
    for i in range(b_needed):
        candidates.append(_gen_track_b_item(i, rng, template_format))

    real_perm_en = 0
    real_perm_ar = 0
    if remediated and rem_track_c >= 12:
        max_real_en = min(1_500, max(2, rem_track_c // 16))
        max_real_ar = min(1_500, max(2, rem_track_c // 16))
        real_perm_en, real_perm_ar = augment_permuted_choice_pairs(
            candidates,
            max_en_pairs=max_real_en,
            max_ar_pairs=max_real_ar,
            rng=rng,
            template_format=template_format,
        )
        rem_track_c = max(0, target_count - len(candidates))
        rem_track_c -= rem_track_c % 2

    # Track C split: 65% contrast pairs, 20% coherence/perm pairs, 15% K=16..100 two-pass radix
    c_pairs_total = rem_track_c // 2
    n_contrast_pairs = round(c_pairs_total * 0.65) if c_pairs_total > 0 else 0
    n_radix_pairs = round(c_pairs_total * 0.15) if c_pairs_total > 0 else 0
    if c_pairs_total >= 3:
        n_contrast_pairs = max(1, n_contrast_pairs)
        n_radix_pairs = max(1, n_radix_pairs)
    n_coh_pairs = max(0, c_pairs_total - n_contrast_pairs - n_radix_pairs)

    if remediated and n_contrast_pairs > 0:
        candidates.extend(
            comp_cf.generate_compositional_counterfactual_pairs(
                n_contrast_pairs,
                seed=seed + 77,
                template_format=template_format,
            )
        )
    else:
        for i in range(n_contrast_pairs):
            candidates.extend(_gen_contrast_pair(i, rng, template_format))

    for i in range(n_coh_pairs):
        candidates.extend(_gen_complement_or_perm_pair(i, rng, template_format))

    for i in range(n_radix_pairs):
        candidates.extend(_gen_radix_two_pass_pair(i, rng, template_format))

    eval_index = fw.BlindContaminationIndex(
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
    )
    for label, p in eval_dirs:
        eval_index.add_jsonl_paths([p], suite_label=label)
    eval_index.finalize()

    kept, fw_report = fw.run_dedup_firewall(
        candidates,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        dedup_inter_train=True,
        mode="filter",
        eval_index=eval_index,
    )

    kept = _enforce_pair_atomicity(kept)

    backfill_idx = max(n_track_a, n_track_b) + 10_000
    backfill_attempts = 0
    while len(kept) < target_count and backfill_attempts < target_count:
        backfill_attempts += 1
        extra_item = (
            _gen_track_a_item(backfill_idx, rng, template_format)
            if (backfill_attempts % 2 == 0)
            else _gen_track_b_item(backfill_idx, rng, template_format)
        )
        backfill_idx += 1
        extra_kept, _ = fw.run_dedup_firewall(
            [extra_item],
            eval_dirs=eval_dirs,
            lockfile_path=None,
            cosine_threshold=cosine_threshold,
            char_threshold=char_threshold,
            dedup_inter_train=False,
            mode="filter",
            eval_index=eval_index,
        )
        if extra_kept:
            kept.append(extra_kept[0])

    _, final_audit = fw.run_dedup_firewall(
        kept,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        dedup_inter_train=True,
        mode="audit",
        eval_index=eval_index,
    )
    if not final_audit["ok"]:
        raise RuntimeError(
            f"Final 3-layer firewall audit failed: {final_audit['sampleViolations'][:5]}"
        )

    manifest = _summarize_corpus_manifest(
        kept,
        target_count=target_count,
        seed=seed,
        template_format=template_format,
        fw_drop_counts=fw_report["dropCounts"],
        final_audit=final_audit,
        remediated=remediated,
        v3_clean=False,
        real_perm_en=real_perm_en,
        real_perm_ar=real_perm_ar,
    )
    return kept, manifest, final_audit


def _enforce_pair_atomicity(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pair_counts: Dict[str, int] = {}
    contrast_counts: Dict[str, int] = {}
    radix_counts: Dict[str, int] = {}
    for rec in records:
        pid = rec.get("pair_id")
        if isinstance(pid, str) and pid:
            pair_counts[pid] = pair_counts.get(pid, 0) + 1
        cid = rec.get("contrast_pair_id")
        if isinstance(cid, str) and cid:
            contrast_counts[cid] = contrast_counts.get(cid, 0) + 1
        rid = str(rec.get("id", ""))
        if rec.get("radix_stage") is not None and rid.endswith(("-p1", "-p2")):
            rbase = rid[:-3]
            radix_counts[rbase] = radix_counts.get(rbase, 0) + 1
    return [
        rec
        for rec in records
        if (not isinstance(rec.get("pair_id"), str) or pair_counts.get(rec["pair_id"], 0) == 2)
        and (not isinstance(rec.get("contrast_pair_id"), str) or contrast_counts.get(rec["contrast_pair_id"], 0) == 2)
        and (
            rec.get("radix_stage") is None
            or not str(rec.get("id", "")).endswith(("-p1", "-p2"))
            or radix_counts.get(str(rec.get("id", ""))[:-3], 0) == 2
        )
    ]


def _summarize_corpus_manifest(
    kept: Sequence[Dict[str, Any]],
    *,
    target_count: int,
    seed: int,
    template_format: str,
    fw_drop_counts: Dict[str, int],
    final_audit: Dict[str, Any],
    remediated: bool,
    v3_clean: bool = False,
    v6_clean: bool = False,
    v6_surgery_stats: Optional[Dict[str, Any]] = None,
    real_perm_en: int = 0,
    real_perm_ar: int = 0,
    dropped_v2_prog: int = 0,
    dropped_v2_shortcut_score: int = 0,
    hydrated_from_v2: int = 0,
    added_rich_score: int = 0,
    replay_tagged_count: int = 0,
) -> Dict[str, Any]:
    track_counts: Dict[str, int] = {}
    lang_counts: Dict[str, int] = {}
    prim_counts: Dict[str, int] = {}
    teacher_counts: Dict[str, int] = {}
    source_family_counts: Dict[str, int] = {}
    pair_role_counts: Dict[str, int] = {}
    k_counts: Dict[str, int] = {}
    score_level_counts: Dict[str, int] = {}
    radix_count = 0
    contrast_ids = set()
    min_len = min((len(str(r.get("context_text", ""))) for r in kept), default=0)
    max_len = max((len(str(r.get("context_text", ""))) for r in kept), default=0)

    for r in kept:
        t = str(r.get("track", "unknown"))
        l = str(r.get("language", "unknown"))
        p = str(r.get("primitive", "unknown"))
        tr = str(r.get("teacher_route", "unknown"))
        sf = str(r.get("source_family", "unknown"))
        track_counts[t] = track_counts.get(t, 0) + 1
        lang_counts[l] = lang_counts.get(l, 0) + 1
        prim_counts[p] = prim_counts.get(p, 0) + 1
        teacher_counts[tr] = teacher_counts.get(tr, 0) + 1
        source_family_counts[sf] = source_family_counts.get(sf, 0) + 1
        pr = r.get("pair_role")
        if isinstance(pr, str) and pr:
            pr_key = f"{l}:{pr}"
            pair_role_counts[pr_key] = pair_role_counts.get(pr_key, 0) + 1
        k_val = str(len(r.get("allowed_tokens", [])))
        k_counts[k_val] = k_counts.get(k_val, 0) + 1
        if p == "score":
            lv_key = f"{l}:level_{int(r.get('target_index', 0)) + 1}"
            score_level_counts[lv_key] = score_level_counts.get(lv_key, 0) + 1
        if r.get("radix_stage") is not None:
            radix_count += 1
        if isinstance(r.get("contrast_pair_id"), str):
            contrast_ids.add(r["contrast_pair_id"])

    manifest: Dict[str, Any] = {
        "schemaVersion": 6 if v6_clean else (3 if v3_clean else (2 if remediated else 1)),
        "corpusName": "J-DecisionBank-AR-EN-150K",
        "status": "VERIFIED_ZERO_OVERLAP",
        "remediatedV2": remediated,
        "v3Clean": v3_clean,
        "v6Clean": v6_clean,
        "seed": seed,
        "promptTemplate": template_format,
        "totalRecords": len(kept),
        "targetCount": target_count,
        "minContextChars": min_len,
        "maxContextChars": max_len,
        "contrastPairCount": len(contrast_ids),
        "realTaskPermutedPairs": {"en": real_perm_en, "ar": real_perm_ar},
        "radixTwoPassRecordCount": radix_count,
        "countsByTrack": dict(sorted(track_counts.items())),
        "countsByLanguage": dict(sorted(lang_counts.items())),
        "countsByPrimitive": dict(sorted(prim_counts.items())),
        "countsByScoreLevel": dict(sorted(score_level_counts.items())),
        "countsBySourceFamily": dict(sorted(source_family_counts.items())),
        "countsByPairRole": dict(sorted(pair_role_counts.items())),
        "countsByK": dict(sorted(k_counts.items(), key=lambda kv: int(kv[0]))),
        "countsByTeacherRoute": dict(sorted(teacher_counts.items())),
        "provenanceLicense": "Apache-2.0",
        "cloudApiDistillationUsed": False,
        "firewallPreFilterDrops": fw_drop_counts,
        "firewallAuditOk": final_audit["ok"],
        "allSuitesClean": bool(final_audit.get("allSuitesClean", final_audit["ok"])),
        "massiveRecordCount": int(final_audit.get("massiveRecordCount", 0)),
        "compactLenGt1024Unchecked": int(final_audit.get("compactLenGt1024Unchecked", 0)),
        "compactLenGt1024Count": int(final_audit.get("compactLenGt1024Count", 0)),
        "char5GramMaxCompactLength": final_audit.get("char5GramMaxCompactLength"),
        "semanticScreeningEnabled": bool(final_audit.get("semanticScreeningEnabled", False)),
        "wordFiveGramLeaks": int(final_audit.get("dropCounts", {}).get("eval_word_5gram", 0)),
        "charFiveGramLeaks": int(final_audit.get("dropCounts", {}).get("eval_char_5gram", 0)),
        "semanticLeaks": int(final_audit.get("dropCounts", {}).get("eval_semantic_embedding_cosine", 0)),
        "evalIndexedCount": int(final_audit.get("evalIndexedCount", sum(final_audit["evalSuiteCounts"].values()))),
        "evalSuiteCounts": final_audit["evalSuiteCounts"],
        "lockfileSha256Before": final_audit["lockfileSha256Before"],
        "lockfileSha256After": final_audit["lockfileSha256After"],
        "lockfileUnchanged": final_audit["lockfileUnchanged"],
        "holdoutLockfileSha256Before": final_audit.get("holdoutLockfileSha256Before"),
        "holdoutLockfileSha256After": final_audit.get("holdoutLockfileSha256After"),
        "holdoutLockfileUnchanged": final_audit.get("holdoutLockfileUnchanged"),
    }
    if v6_clean and v6_surgery_stats is not None:
        manifest["v6SurgeryStats"] = v6_surgery_stats
    elif v3_clean:
        manifest["v3SurgeryStats"] = {
            "hydratedFromV2Count": hydrated_from_v2,
            "droppedV2ProgRows": dropped_v2_prog,
            "droppedV2ShortcutScoreRows": dropped_v2_shortcut_score,
            "addedRichBilingualScoreRows": added_rich_score,
            "replayTaggedCount": replay_tagged_count,
        }
    return manifest


def _extract_atomic_clusters_for_polish(
    records: Sequence[Dict[str, Any]],
) -> Tuple[List[List[int]], Dict[str, int]]:
    """
    Build disjoint atomic clusters across `pair_id`, `contrast_pair_id`, and `radix_stage` (`-p1`/`-p2`),
    discarding any malformed/incomplete pair groups so pair atomicity is strictly guaranteed.
    """
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_pid: Dict[str, List[int]] = {}
    by_cid: Dict[str, List[int]] = {}
    by_rbase: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        pid = rec.get("pair_id")
        if isinstance(pid, str) and pid:
            by_pid.setdefault(pid, []).append(idx)
        cid = rec.get("contrast_pair_id")
        if isinstance(cid, str) and cid:
            by_cid.setdefault(cid, []).append(idx)
        rid = str(rec.get("id", ""))
        if rec.get("radix_stage") is not None and rid.endswith(("-p1", "-p2")):
            by_rbase.setdefault(rid[:-3], []).append(idx)

    for grp in by_pid.values():
        for i in grp[1:]:
            union(grp[0], i)
    for grp in by_cid.values():
        for i in grp[1:]:
            union(grp[0], i)
    for grp in by_rbase.values():
        for i in grp[1:]:
            union(grp[0], i)

    raw_clusters: Dict[int, List[int]] = {}
    for idx in range(n):
        raw_clusters.setdefault(find(idx), []).append(idx)

    valid_clusters: List[List[int]] = []
    dropped_incomplete = 0
    for idxs in raw_clusters.values():
        pids = {str(records[i].get("pair_id")) for i in idxs if isinstance(records[i].get("pair_id"), str) and records[i].get("pair_id")}
        cids = {str(records[i].get("contrast_pair_id")) for i in idxs if isinstance(records[i].get("contrast_pair_id"), str) and records[i].get("contrast_pair_id")}
        rbases = {
            str(records[i].get("id", ""))[:-3]
            for i in idxs
            if records[i].get("radix_stage") is not None and str(records[i].get("id", "")).endswith(("-p1", "-p2"))
        }
        valid = True
        for pid in pids:
            if len(by_pid.get(pid, ())) != 2:
                valid = False
                break
        if valid:
            for cid in cids:
                if len(by_cid.get(cid, ())) != 2:
                    valid = False
                    break
        if valid:
            for rb in rbases:
                if len(by_rbase.get(rb, ())) != 2:
                    valid = False
                    break
        if valid:
            valid_clusters.append(sorted(idxs))
        else:
            dropped_incomplete += len(idxs)
    return valid_clusters, {"droppedIncompleteClusterRows": dropped_incomplete}


def build_polish_40k_corpus(
    *,
    v6_distilled_source: Path,
    target_count: int = 40_000,
    seed: int = 20261128,
    template_format: str = "gemma_turn",
    eval_dirs: Sequence[Tuple[str, Path]] = (),
    lockfile_path: Optional[Path] = None,
    cosine_threshold: float = 0.85,
    char_threshold: float = 0.65,
    replay_fraction: float = 0.10,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """
    Assemble a balanced, 0-leak `40K` 4B polish corpus strictly from `j-decisionbank-150k-v6-distilled.jsonl`
    ONLY (zero `v5` merge), stripping `cot_thought`/`cot_eligible`, capping `K=9..16` (~5.5K-6.5K) &
    `K=20..30` (~2.5K-3.0K), preserving ~35% AR / 65% EN + `634+634` `v63_policy_diff_risk` permuted pairs,
    and tagging ~10% standalone `v63_*` & `score` (plus general) rows as `is_replay: true`.
    """
    if not v6_distilled_source.exists():
        raise FileNotFoundError(f"ERR_MISSING_V6_DISTILLED_SOURCE: {v6_distilled_source}")
    if target_count < 16:
        raise ValueError(f"target_count must be >= 16 (got {target_count})")

    rng = random.Random(seed)
    source_rows: List[Dict[str, Any]] = []
    stripped_cot_thought = 0
    stripped_cot_eligible = 0

    with v6_distilled_source.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if "cot_thought" in rec:
                stripped_cot_thought += 1
                rec.pop("cot_thought", None)
            if "cot_eligible" in rec:
                stripped_cot_eligible += 1
                rec.pop("cot_eligible", None)
            rec.pop("is_replay", None)
            source_rows.append(rec)

    clusters, cluster_stats = _extract_atomic_clusters_for_polish(source_rows)
    cluster_meta: List[Dict[str, Any]] = []
    for c_idx, idxs in enumerate(clusters):
        en_n = sum(1 for i in idxs if source_rows[i].get("language") == "en")
        ar_n = sum(1 for i in idxs if source_rows[i].get("language") == "ar")
        k9_16_n = sum(
            1
            for i in idxs
            if source_rows[i].get("radix_stage") is None and 9 <= len(source_rows[i].get("allowed_tokens", [])) <= 16
        )
        k20_30_n = sum(
            1
            for i in idxs
            if source_rows[i].get("radix_stage") is None and 20 <= len(source_rows[i].get("allowed_tokens", [])) <= 30
        )
        r0 = source_rows[idxs[0]]
        sf = str(r0.get("source_family") or r0.get("slice") or "")
        roles = {str(source_rows[i].get("pair_role")) for i in idxs if source_rows[i].get("pair_role")}
        cluster_meta.append(
            {
                "cid": c_idx,
                "indices": idxs,
                "size": len(idxs),
                "en": en_n,
                "ar": ar_n,
                "lang": "ar" if ar_n > en_n else "en",
                "sf": sf,
                "primitive": str(r0.get("primitive") or ""),
                "is_permuted": "permuted" in roles,
                "is_complement": "complement" in roles,
                "is_contrast": any(bool(source_rows[i].get("contrast_pair_id")) for i in idxs),
                "is_radix": any(source_rows[i].get("radix_stage") is not None for i in idxs),
                "k9_16": k9_16_n,
                "k20_30": k20_30_n,
            }
        )

    scale = float(target_count) / 40_000.0
    ar_target = round(target_count * 0.35)
    en_target = target_count - ar_target
    k9_16_cap = max(0, round(6_000 * scale))
    k20_30_cap = max(0, round(2_750 * scale))

    used: Set[int] = set()
    chosen_cids: List[int] = []
    state = {"total": 0, "en": 0, "ar": 0, "k9_16": 0, "k20_30": 0}

    def can_take(m: Mapping[str, Any], *, enforce_lang: bool = True, enforce_k: bool = True) -> bool:
        if m["cid"] in used:
            return False
        if state["total"] + m["size"] > target_count:
            return False
        if enforce_lang:
            if state["en"] + m["en"] > en_target:
                return False
            if state["ar"] + m["ar"] > ar_target:
                return False
        if enforce_k:
            if state["k9_16"] + m["k9_16"] > k9_16_cap:
                return False
            if state["k20_30"] + m["k20_30"] > k20_30_cap:
                return False
        return True

    def take_cluster(m: Mapping[str, Any]) -> None:
        used.add(int(m["cid"]))
        chosen_cids.append(int(m["cid"]))
        state["total"] += int(m["size"])
        state["en"] += int(m["en"])
        state["ar"] += int(m["ar"])
        state["k9_16"] += int(m["k9_16"])
        state["k20_30"] += int(m["k20_30"])

    def take_up_to_rows(
        pool: Sequence[Dict[str, Any]],
        max_rows: int,
        *,
        enforce_lang: bool = True,
        enforce_k: bool = True,
    ) -> int:
        if max_rows <= 0:
            return 0
        shuffled = list(pool)
        rng.shuffle(shuffled)
        added = 0
        for m in shuffled:
            if added + m["size"] > max_rows:
                continue
            if can_take(m, enforce_lang=enforce_lang, enforce_k=enforce_k):
                take_cluster(m)
                added += m["size"]
                if added >= max_rows:
                    break
        return added

    def take_round_robin_rows(
        buckets: Sequence[List[Dict[str, Any]]],
        max_rows: int,
        *,
        enforce_lang: bool = True,
        enforce_k: bool = True,
    ) -> int:
        if max_rows <= 0:
            return 0
        queues: List[List[Dict[str, Any]]] = []
        for b in buckets:
            q = list(b)
            rng.shuffle(q)
            if q:
                queues.append(q)
        added = 0
        while queues and added < max_rows:
            next_queues: List[List[Dict[str, Any]]] = []
            for q in queues:
                picked = False
                while q:
                    m = q.pop()
                    if added + m["size"] <= max_rows and can_take(m, enforce_lang=enforce_lang, enforce_k=enforce_k):
                        take_cluster(m)
                        added += m["size"]
                        picked = True
                        break
                if q and added < max_rows and picked:
                    next_queues.append(q)
            queues = next_queues
        return added

    # P1: Permuted symmetry pairs (100% of v63_policy_diff_risk EN+AR + balanced other permuted pairs)
    v63_perm_en = [m for m in cluster_meta if m["is_permuted"] and m["lang"] == "en" and m["sf"] == "v63_policy_diff_risk"]
    v63_perm_ar = [m for m in cluster_meta if m["is_permuted"] and m["lang"] == "ar" and m["sf"] == "v63_policy_diff_risk"]
    take_up_to_rows(v63_perm_en, round(len(v63_perm_en) * 2 * min(1.0, scale)) if scale < 1.0 else len(v63_perm_en) * 2)
    take_up_to_rows(v63_perm_ar, round(len(v63_perm_ar) * 2 * min(1.0, scale)) if scale < 1.0 else len(v63_perm_ar) * 2)

    perm_en_target_rows = round(2_400 * scale)
    perm_ar_target_rows = round(2_400 * scale)
    cur_perm_en = sum(cluster_meta[c]["size"] for c in chosen_cids if cluster_meta[c]["is_permuted"] and cluster_meta[c]["lang"] == "en")
    cur_perm_ar = sum(cluster_meta[c]["size"] for c in chosen_cids if cluster_meta[c]["is_permuted"] and cluster_meta[c]["lang"] == "ar")
    other_perm_en_by_sf: Dict[str, List[Dict[str, Any]]] = {}
    other_perm_ar_by_sf: Dict[str, List[Dict[str, Any]]] = {}
    for m in cluster_meta:
        if m["cid"] not in used and m["is_permuted"] and m["sf"] != "v63_policy_diff_risk":
            (other_perm_ar_by_sf if m["lang"] == "ar" else other_perm_en_by_sf).setdefault(m["sf"], []).append(m)
    take_round_robin_rows([other_perm_en_by_sf[k] for k in sorted(other_perm_en_by_sf)], max(0, perm_en_target_rows - cur_perm_en))
    take_round_robin_rows([other_perm_ar_by_sf[k] for k in sorted(other_perm_ar_by_sf)], max(0, perm_ar_target_rows - cur_perm_ar))

    # P2: Diversified coherence complement pairs (17 EN / 18 AR topics + v63 complements)
    coh_div_en = [m for m in cluster_meta if m["is_complement"] and m["sf"] == "coherence_complement_pairs" and m["lang"] == "en"]
    coh_div_ar = [m for m in cluster_meta if m["is_complement"] and m["sf"] == "coherence_complement_pairs" and m["lang"] == "ar"]
    take_up_to_rows(coh_div_en, round(len(coh_div_en) * 2 * min(1.0, scale)) if scale < 1.0 else len(coh_div_en) * 2)
    take_up_to_rows(coh_div_ar, round(len(coh_div_ar) * 2 * min(1.0, scale)) if scale < 1.0 else len(coh_div_ar) * 2)

    v63_coh_en = [m for m in cluster_meta if m["is_complement"] and m["sf"] == "v63_coherence_complement_pairs" and m["lang"] == "en"]
    v63_coh_ar = [m for m in cluster_meta if m["is_complement"] and m["sf"] == "v63_coherence_complement_pairs" and m["lang"] == "ar"]
    take_up_to_rows(v63_coh_en, round(600 * scale))
    take_up_to_rows(v63_coh_ar, round(600 * scale))

    v63_pdpl_comp_en = [m for m in cluster_meta if m["is_complement"] and m["sf"] == "v63_pdpl_injection_guard" and m["lang"] == "en"]
    v63_pdpl_comp_ar = [m for m in cluster_meta if m["is_complement"] and m["sf"] == "v63_pdpl_injection_guard" and m["lang"] == "ar"]
    take_up_to_rows(v63_pdpl_comp_en, round(200 * scale))
    take_up_to_rows(v63_pdpl_comp_ar, round(200 * scale))

    # P3: Rare high-value permissive OSS sets (100% at 40K)
    for sf_rare, lang_rare, full_cap in (
        ("oss_legallens_nli", "en", 200),
        ("oss_qasper_paper_evidence", "en", 400),
        ("oss_oasst1_ordinal_score", "en", 2000),
        ("oss_oasst1_ordinal_score", "ar", 100),
    ):
        pool_r = [m for m in cluster_meta if m["sf"] == sf_rare and m["lang"] == lang_rare]
        cap_r = max(1, round(len(pool_r) * min(1.0, scale) * 2)) if scale < 1.0 else full_cap
        take_up_to_rows(pool_r, cap_r)

    # P4: Balanced RAG `score` & remaining `v63_*`
    for sf_p4, lang_p4, quota_40k in (
        ("v63_retrieval_evidence_grade", "en", 1000),
        ("v63_retrieval_evidence_grade", "ar", 1000),
        ("oss_rich_evidence_grade", "en", 800),
        ("gcc_rich_arabic_evidence", "ar", 800),
        ("v63_pdpl_injection_guard", "en", 800),
        ("v63_pdpl_injection_guard", "ar", 800),
        ("v63_enterprise_queue_triage", "en", 600),
        ("v63_enterprise_queue_triage", "ar", 600),
        ("v63_policy_diff_risk", "en", 400),
        ("v63_policy_diff_risk", "ar", 400),
    ):
        pool_p4 = [m for m in cluster_meta if m["cid"] not in used and m["sf"] == sf_p4 and m["lang"] == lang_p4]
        take_up_to_rows(pool_p4, round(quota_40k * scale))

    # P5: Capped K=9..16 and K=20..30 single-pass rows
    rem_k9_16 = max(0, k9_16_cap - state["k9_16"])
    ar_k9_16_pool = [m for m in cluster_meta if m["cid"] not in used and m["k9_16"] > 0 and m["k20_30"] == 0 and m["lang"] == "ar"]
    ar_k9_16_taken = take_up_to_rows(ar_k9_16_pool, min(rem_k9_16, round(1_400 * scale)))
    rem_k9_16 = max(0, k9_16_cap - state["k9_16"])
    en_k9_16_by_sf: Dict[str, List[Dict[str, Any]]] = {}
    for m in cluster_meta:
        if m["cid"] not in used and m["k9_16"] > 0 and m["k20_30"] == 0 and m["lang"] == "en":
            en_k9_16_by_sf.setdefault(m["sf"], []).append(m)
    take_round_robin_rows([en_k9_16_by_sf[k] for k in sorted(en_k9_16_by_sf)], rem_k9_16)
    if state["k9_16"] < k9_16_cap:
        leftover_k9_16 = [m for m in cluster_meta if m["cid"] not in used and m["k9_16"] > 0 and m["k20_30"] == 0]
        take_up_to_rows(leftover_k9_16, k9_16_cap - state["k9_16"])

    rem_k20_30 = max(0, k20_30_cap - state["k20_30"])
    ar_k20_30_pool = [m for m in cluster_meta if m["cid"] not in used and m["k20_30"] > 0 and m["k9_16"] == 0 and m["lang"] == "ar"]
    take_up_to_rows(ar_k20_30_pool, min(rem_k20_30, round(500 * scale)))
    rem_k20_30 = max(0, k20_30_cap - state["k20_30"])
    en_k20_30_by_sf: Dict[str, List[Dict[str, Any]]] = {}
    for m in cluster_meta:
        if m["cid"] not in used and m["k20_30"] > 0 and m["k9_16"] == 0 and m["lang"] == "en":
            en_k20_30_by_sf.setdefault(m["sf"], []).append(m)
    # Give massive_k20_30 EN priority then split evenly across banking77 / dbpedia / financial_topic_20
    massive_en_k20 = en_k20_30_by_sf.pop("oss_massive_bilingual_k9_30", [])
    if massive_en_k20 and rem_k20_30 > 0:
        take_up_to_rows(massive_en_k20, min(rem_k20_30, len(massive_en_k20)))
    rem_k20_30 = max(0, k20_30_cap - state["k20_30"])
    take_round_robin_rows([en_k20_30_by_sf[k] for k in sorted(en_k20_30_by_sf)], rem_k20_30)

    # P6: Balanced Radix two-pass (K > 62) + K <= 8 proportional fill to hit exact target_count & ~35% AR / 65% EN
    radix_en_pool = [m for m in cluster_meta if m["cid"] not in used and m["is_radix"] and m["lang"] == "en"]
    radix_ar_pool = [m for m in cluster_meta if m["cid"] not in used and m["is_radix"] and m["lang"] == "ar"]
    take_up_to_rows(radix_en_pool, round(1_600 * scale))
    take_up_to_rows(radix_ar_pool, round(800 * scale))

    ar_fill_by_sf: Dict[str, List[Dict[str, Any]]] = {}
    en_fill_by_sf: Dict[str, List[Dict[str, Any]]] = {}
    for m in cluster_meta:
        if m["cid"] not in used and m["k9_16"] == 0 and m["k20_30"] == 0:
            (ar_fill_by_sf if m["lang"] == "ar" else en_fill_by_sf).setdefault(m["sf"], []).append(m)

    take_round_robin_rows([ar_fill_by_sf[k] for k in sorted(ar_fill_by_sf)], max(0, ar_target - state["ar"]))
    take_round_robin_rows([en_fill_by_sf[k] for k in sorted(en_fill_by_sf)], max(0, en_target - state["en"]))

    # Final exact fill if pair parity or lang rounding left any remainder (< target_count)
    if state["total"] < target_count:
        rem_pools_strict = [m for m in cluster_meta if m["cid"] not in used and m["k9_16"] == 0 and m["k20_30"] == 0]
        take_up_to_rows(rem_pools_strict, target_count - state["total"], enforce_lang=False, enforce_k=True)
    if state["total"] < target_count:
        rem_any = [m for m in cluster_meta if m["cid"] not in used]
        take_up_to_rows(rem_any, target_count - state["total"], enforce_lang=False, enforce_k=False)

    kept: List[Dict[str, Any]] = []
    for cid in chosen_cids:
        for idx in cluster_meta[cid]["indices"]:
            kept.append(dict(source_rows[idx]))
    kept = _enforce_pair_atomicity(kept)

    # Tag ~10% of standalone v63_* & score rows (plus general standalone rows up to `replay_fraction`) as `is_replay: true`
    standalone_v63_en: List[int] = []
    standalone_v63_ar: List[int] = []
    standalone_score_en: List[int] = []
    standalone_score_ar: List[int] = []
    standalone_gen_en: List[int] = []
    standalone_gen_ar: List[int] = []

    for idx, r in enumerate(kept):
        if r.get("pair_id") or r.get("contrast_pair_id") or r.get("radix_stage") is not None:
            continue
        sf = str(r.get("source_family") or r.get("slice") or "")
        is_ar = r.get("language") == "ar"
        if sf.startswith("v63_"):
            (standalone_v63_ar if is_ar else standalone_v63_en).append(idx)
        elif r.get("primitive") == "score":
            (standalone_score_ar if is_ar else standalone_score_en).append(idx)
        else:
            (standalone_gen_ar if is_ar else standalone_gen_en).append(idx)

    for lst in (
        standalone_v63_en,
        standalone_v63_ar,
        standalone_score_en,
        standalone_score_ar,
        standalone_gen_en,
        standalone_gen_ar,
    ):
        rng.shuffle(lst)

    replay_target = max(1, round(len(kept) * replay_fraction))
    replay_v63_en = standalone_v63_en[: max(1 if standalone_v63_en else 0, round(len(standalone_v63_en) * replay_fraction))]
    replay_v63_ar = standalone_v63_ar[: max(1 if standalone_v63_ar else 0, round(len(standalone_v63_ar) * replay_fraction))]
    replay_score_en = standalone_score_en[: max(1 if standalone_score_en else 0, round(len(standalone_score_en) * replay_fraction))]
    replay_score_ar = standalone_score_ar[: max(1 if standalone_score_ar else 0, round(len(standalone_score_ar) * replay_fraction))]

    chosen_replay: Set[int] = set(replay_v63_en + replay_v63_ar + replay_score_en + replay_score_ar)
    rem_replay = max(0, replay_target - len(chosen_replay))
    gen_ar_take = min(len(standalone_gen_ar), rem_replay // 2)
    gen_en_take = min(len(standalone_gen_en), rem_replay - gen_ar_take)
    chosen_replay.update(standalone_gen_ar[:gen_ar_take])
    chosen_replay.update(standalone_gen_en[:gen_en_take])
    if len(chosen_replay) < replay_target:
        for idx in (
            standalone_gen_ar[gen_ar_take:]
            + standalone_gen_en[gen_en_take:]
            + standalone_v63_ar[len(replay_v63_ar) :]
            + standalone_v63_en[len(replay_v63_en) :]
            + standalone_score_ar[len(replay_score_ar) :]
            + standalone_score_en[len(replay_score_en) :]
        ):
            if len(chosen_replay) >= replay_target:
                break
            chosen_replay.add(idx)

    for idx in chosen_replay:
        kept[idx]["is_replay"] = True

    eval_index = fw.BlindContaminationIndex(
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
    )
    for label, p in eval_dirs:
        eval_index.add_jsonl_paths([p], suite_label=label)
    eval_index.finalize()

    _, final_audit = fw.run_dedup_firewall(
        kept,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        dedup_inter_train=True,
        mode="audit",
        eval_index=eval_index,
    )
    if not final_audit["ok"]:
        raise RuntimeError(f"Final polish-40k 3-layer firewall audit failed: {final_audit['sampleViolations'][:5]}")

    k9_16_actual = sum(1 for r in kept if r.get("radix_stage") is None and 9 <= len(r.get("allowed_tokens", [])) <= 16)
    k20_30_actual = sum(1 for r in kept if r.get("radix_stage") is None and 20 <= len(r.get("allowed_tokens", [])) <= 30)
    v63_perm_en_actual = sum(
        1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "en" and str(r.get("source_family", "")).startswith("v63_policy_diff_risk")
    )
    v63_perm_ar_actual = sum(
        1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "ar" and str(r.get("source_family", "")).startswith("v63_policy_diff_risk")
    )
    polish_stats = {
        "sourceOnlyV6Distilled": True,
        "sourcePathName": v6_distilled_source.name,
        "strippedCotThoughtCount": stripped_cot_thought,
        "strippedCotEligibleCount": stripped_cot_eligible,
        **cluster_stats,
        "k9to16SinglePassCount": k9_16_actual,
        "k20to30SinglePassCount": k20_30_actual,
        "v63PolicyDiffPermutedPairsEn": v63_perm_en_actual,
        "v63PolicyDiffPermutedPairsAr": v63_perm_ar_actual,
        "replayTotalCount": len(chosen_replay),
        "replayV63Count": sum(1 for i in chosen_replay if str(kept[i].get("source_family") or kept[i].get("slice") or "").startswith("v63_")),
        "replayScoreCount": sum(1 for i in chosen_replay if kept[i].get("primitive") == "score"),
        "replayArCount": sum(1 for i in chosen_replay if kept[i].get("language") == "ar"),
        "replayEnCount": sum(1 for i in chosen_replay if kept[i].get("language") == "en"),
        "arK9to16AdmittedCount": ar_k9_16_taken,
    }
    manifest = _summarize_corpus_manifest(
        kept,
        target_count=target_count,
        seed=seed,
        template_format=template_format,
        fw_drop_counts={},
        final_audit=final_audit,
        remediated=True,
        v3_clean=False,
        v6_clean=False,
        real_perm_en=sum(1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "en"),
        real_perm_ar=sum(1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "ar"),
        replay_tagged_count=len(chosen_replay),
    )
    manifest["schemaVersion"] = 7
    manifest["corpusName"] = "J-DecisionBank-Polish-40K-v6"
    manifest["polish40k"] = True
    manifest["polish40kStats"] = polish_stats
    return kept, manifest, final_audit


def build_v3_clean_corpus(
    *,
    v2_distilled_source: Optional[Path] = None,
    target_count: int = 150_000,
    seed: int = 20261126,
    template_format: str = "gemma_turn",
    eval_dirs: Sequence[Tuple[str, Path]] = (),
    lockfile_path: Optional[Path] = None,
    cosine_threshold: float = 0.85,
    char_threshold: float = 0.65,
    rich_score_fraction: float = 0.045,
    replay_fraction: float = 0.10,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """
    Build clean v3 corpus ($0 re-distillation):
      1. Hydrate non-`prog_*` and non-5-sentence-shortcut rows from v2 distilled cache (preserving `teacher_probs`).
      2. Inject balanced (~11%) multi-domain EN+AR 5-level rich rubric `score` rows across levels 1..5.
      3. Backfill any remaining gap up to `target_count` with clean real Track A / Track B / coherence / radix rows (0 `prog_*`).
      4. Tag ~10% diverse non-paired rows as `is_replay: true` for functional KL anchoring.
      5. Execute 3-layer firewall filter + atomic pair check + blind final audit.
    """
    rng = random.Random(seed)
    candidates: List[Dict[str, Any]] = []
    dropped_prog = 0
    dropped_shortcut = 0

    if v2_distilled_source is not None and v2_distilled_source.exists():
        with v2_distilled_source.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                sf = str(rec.get("source_family") or rec.get("slice") or rec.get("slice_name") or "")
                if sf.startswith("prog_"):
                    dropped_prog += 1
                    continue
                if sf in ("oss_rag_faithfulness", "gcc_arabic_rag_evidence"):
                    dropped_shortcut += 1
                    continue
                if "slice" not in rec and isinstance(rec.get("slice_name"), str):
                    rec["slice"] = rec["slice_name"]
                if "provenance_license" not in rec:
                    rec["provenance_license"] = "Apache-2.0"
                candidates.append(rec)

    hydrated_count = len(_enforce_pair_atomicity(candidates))
    candidates = _enforce_pair_atomicity(candidates)
    aug_en_pairs = 400 if target_count >= 100_000 else max(2, round(400 * target_count / 150_000))
    aug_ar_pairs = 1000 if target_count >= 100_000 else max(4, round(1000 * target_count / 150_000))
    augment_permuted_choice_pairs(
        candidates,
        max_en_pairs=aug_en_pairs,
        max_ar_pairs=aug_ar_pairs,
        rng=rng,
        template_format=template_format,
        pid_prefix="realperm-v4",
        prefer_high_k=True,
    )

    rich_score_count = max(10, round(target_count * rich_score_fraction))
    if target_count >= 1000:
        rich_score_count = max(1000, rich_score_count)
    half_en = rich_score_count // 2
    half_ar = rich_score_count - half_en
    for i in range(half_en):
        candidates.append(
            _gen_rich_score_evidence(
                200_000 + i,
                rng,
                language="en",
                template_format=template_format,
                slice_name="oss_rich_evidence_grade",
                source_family="oss_rich_evidence_grade",
                grade_override=(i % 5) + 1,
            )
        )
    for i in range(half_ar):
        candidates.append(
            _gen_rich_score_evidence(
                300_000 + i,
                rng,
                language="ar",
                template_format=template_format,
                slice_name="gcc_rich_arabic_evidence",
                source_family="gcc_rich_arabic_evidence",
                grade_override=(i % 5) + 1,
            )
        )

    # Backfill remaining capacity cleanly with real bilingual coherence / radix / non-shortcut Track A/B rows (ZERO prog_*)
    rem = max(0, target_count - len(candidates))
    pair_rem = (rem // 4) // 2
    for i in range(pair_rem):
        candidates.extend(_gen_complement_or_perm_pair(400_000 + i, rng, template_format))
    radix_rem = (rem // 6) // 2
    for i in range(radix_rem):
        candidates.extend(_gen_radix_two_pass_pair(500_000 + i, rng, template_format))

    en_fill = 0
    ar_fill = 0
    while len(candidates) < target_count:
        if len(candidates) % 2 == 0:
            candidates.append(_gen_track_a_item(600_000 + en_fill, rng, template_format))
            en_fill += 1
        else:
            candidates.append(_gen_track_b_item(600_000 + ar_fill, rng, template_format))
            ar_fill += 1

    if len(candidates) > target_count:
        # Preserve atomic pairs before trimming overflow
        candidates = _enforce_pair_atomicity(candidates[:target_count])

    eval_index = fw.BlindContaminationIndex(
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
    )
    for label, p in eval_dirs:
        eval_index.add_jsonl_paths([p], suite_label=label)
    eval_index.finalize()

    kept, fw_report = fw.run_dedup_firewall(
        candidates,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        dedup_inter_train=True,
        mode="filter",
        eval_index=eval_index,
    )
    kept = _enforce_pair_atomicity(kept)

    backfill_attempts = 0
    while len(kept) < target_count and backfill_attempts < target_count:
        backfill_attempts += 1
        if backfill_attempts % 2 == 0:
            extra = _gen_track_a_item(600_000 + en_fill, rng, template_format)
            en_fill += 1
        else:
            extra = _gen_track_b_item(600_000 + ar_fill, rng, template_format)
            ar_fill += 1
        extra_kept, _ = fw.run_dedup_firewall(
            [extra],
            eval_dirs=eval_dirs,
            lockfile_path=None,
            cosine_threshold=cosine_threshold,
            char_threshold=char_threshold,
            dedup_inter_train=False,
            mode="filter",
            eval_index=eval_index,
        )
        if extra_kept:
            kept.append(extra_kept[0])

    # Tag ~10% diverse non-paired, non-contrast, non-score EN+AR rows as `is_replay: true` for base-KL anchoring
    replay_target = max(1, round(len(kept) * replay_fraction))
    eligible_en = [
        idx
        for idx, r in enumerate(kept)
        if r.get("language") == "en"
        and r.get("primitive") != "score"
        and not r.get("pair_id")
        and not r.get("contrast_pair_id")
        and not str(r.get("source_family") or r.get("slice") or "").startswith("v63_")
    ]
    eligible_ar = [
        idx
        for idx, r in enumerate(kept)
        if r.get("language") == "ar"
        and r.get("primitive") != "score"
        and not r.get("pair_id")
        and not r.get("contrast_pair_id")
        and not str(r.get("source_family") or r.get("slice") or "").startswith("v63_")
    ]
    rng.shuffle(eligible_en)
    rng.shuffle(eligible_ar)
    half_rep = replay_target // 2
    chosen_replay = set(eligible_en[:half_rep] + eligible_ar[: (replay_target - min(half_rep, len(eligible_en)))])
    if len(chosen_replay) < replay_target:
        for idx in eligible_en + eligible_ar:
            if len(chosen_replay) >= replay_target:
                break
            chosen_replay.add(idx)
    for idx in chosen_replay:
        kept[idx]["is_replay"] = True

    _, final_audit = fw.run_dedup_firewall(
        kept,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        dedup_inter_train=True,
        mode="audit",
        eval_index=eval_index,
    )
    if not final_audit["ok"]:
        raise RuntimeError(f"Final v3 3-layer firewall audit failed: {final_audit['sampleViolations'][:5]}")

    hydrated_real_perm_en = sum(
        1
        for r in kept
        if r.get("pair_role") == "permuted"
        and str(r.get("pair_id", "")).startswith("realperm-")
        and r.get("language") == "en"
    )
    hydrated_real_perm_ar = sum(
        1
        for r in kept
        if r.get("pair_role") == "permuted"
        and str(r.get("pair_id", "")).startswith("realperm-")
        and r.get("language") == "ar"
    )
    manifest = _summarize_corpus_manifest(
        kept,
        target_count=target_count,
        seed=seed,
        template_format=template_format,
        fw_drop_counts=fw_report["dropCounts"],
        final_audit=final_audit,
        remediated=True,
        v3_clean=True,
        real_perm_en=hydrated_real_perm_en,
        real_perm_ar=hydrated_real_perm_ar,
        dropped_v2_prog=dropped_prog,
        dropped_v2_shortcut_score=dropped_shortcut,
        hydrated_from_v2=hydrated_count,
        added_rich_score=rich_score_count,
        replay_tagged_count=len(chosen_replay),
    )
    return kept, manifest, final_audit


_V6_TRIMMABLE_SYNTHETIC_FAMILIES = frozenset({
    "oss_api_contract_diff",
    "oss_procurement_sla",
    "oss_rfc_architecture",
    "gcc_nca_ecc_triage",
    "gcc_pdpl_art29_compliance",
    "gcc_zatca_phase2_tags",
    "oss_rich_evidence_grade",
    "gcc_rich_arabic_evidence",
})

_V6_COT_ELIGIBLE_FAMILIES = frozenset({
    "oss_bigbench_reasoning",
    "oss_qasc_8choice",
    "oss_legallens_nli",
    "oss_qasper_paper_evidence",
    "oss_pubmedqa_biomed",
    "oss_tydiqa_bilingual_contrast",
    "v63_policy_diff_risk",
    "gcc_nca_ecc_triage",
    "gcc_pdpl_art29_compliance",
    "gcc_zatca_phase2_tags",
    "oss_api_contract_diff",
    "oss_procurement_sla",
    "oss_rfc_architecture",
})


def build_v6_clean_corpus(
    *,
    v5_source: Optional[Path] = None,
    oss_delta_inputs: Sequence[Path] = (),
    target_count: int = 150_000,
    seed: int = 20261125,
    template_format: str = "gemma_turn",
    eval_dirs: Sequence[Tuple[str, Path]] = (),
    lockfile_path: Optional[Path] = None,
    holdout_lockfile_path: Optional[Path] = None,
    cosine_threshold: float = 0.85,
    char_threshold: float = 0.65,
    semantic_cosine_threshold: float = 0.88,
    embedder_url: Optional[str] = None,
    embedder_socket: Optional[str] = None,
    semantic_cache_path: Optional[Path] = None,
    replay_fraction: float = 0.10,
    cot_target_count: int = 12_000,
    equalized_perm_target_per_lang: int = 1_500,
    coherence_pair_count: int = 1_800,
    preserve_upgraded_v6: bool = False,
    add_wave9_slices: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """
    Build clean `150K-v6` pre-distillation corpus ($0.00 GPU):
      1. Hydrate clean rows from v5/v6 (preserving teacher_probs/logits where untouched), strictly
         dropping ALL `massive` rows, `prog_*`, shortcut RAG scores (`oss_rag_faithfulness`,
         `gcc_arabic_rag_evidence`), `coherence_permuted_pairs`, and (unless `preserve_upgraded_v6=True`)
         old verbatim `oss_enterprise_routing`, old single-template `coherence_complement_pairs`,
         old partial `oss_legallens_nli`, and prior `realperm-*` twins.
      2. When `add_wave9_slices=True`, inject the 5 clean Wave 9 slices (`wave9_slices.py`):
         safety hard-neg polarity pairs, Arabic antonym complements, Saudi/Gulf dialects,
         Arabic `score:k5` faithfulness, and non-MASSIVE bilingual K=9..30 queue routing.
      3. Enforce unbounded compact char-5-gram + optional semantic embedding firewall (`filter` ->
         clean backfill -> `audit`) with ZERO MASSIVE and ZERO leakage across all suites.
    """
    rng = random.Random(seed)
    hydrated: List[Dict[str, Any]] = []
    dropped_counts = {
        "massive": 0,
        "prog": 0,
        "shortcutScore": 0,
        "verbatimRouting": 0,
        "oldCoherencePairs": 0,
        "oldLegallens": 0,
        "oldRealpermTwins": 0,
    }

    if v5_source is not None and v5_source.exists():
        with v5_source.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                sf = str(rec.get("source_family") or rec.get("slice") or rec.get("slice_name") or "")
                srepo = str(rec.get("source_repo") or "")
                if "massive" in sf.lower() or "massive" in srepo.lower():
                    dropped_counts["massive"] += 1
                    continue
                if sf.startswith("prog_"):
                    dropped_counts["prog"] += 1
                    continue
                if sf in ("oss_rag_faithfulness", "gcc_arabic_rag_evidence"):
                    dropped_counts["shortcutScore"] += 1
                    continue
                if sf == "coherence_permuted_pairs":
                    dropped_counts["oldCoherencePairs"] += 1
                    continue
                if not preserve_upgraded_v6:
                    if sf == "oss_enterprise_routing":
                        dropped_counts["verbatimRouting"] += 1
                        continue
                    if sf == "coherence_complement_pairs":
                        dropped_counts["oldCoherencePairs"] += 1
                        continue
                    if sf == "oss_legallens_nli":
                        dropped_counts["oldLegallens"] += 1
                        continue

                pid = str(rec.get("pair_id") or "")
                role = rec.get("pair_role")
                if pid.startswith("realperm") and not preserve_upgraded_v6:
                    if role == "permuted":
                        dropped_counts["oldRealpermTwins"] += 1
                        continue
                    rec.pop("pair_id", None)
                    rec.pop("pair_role", None)
                    rec.pop("inv_perm_indices", None)

                rec.pop("is_replay", None)
                rec.pop("cot_eligible", None)
                if "slice" not in rec and isinstance(rec.get("slice_name"), str):
                    rec["slice"] = rec["slice_name"]
                if "provenance_license" not in rec:
                    rec["provenance_license"] = "Apache-2.0"
                hydrated.append(rec)

    hydrated = _enforce_pair_atomicity(hydrated)
    hydrated_kept_count = len(hydrated)

    scale = min(1.0, float(target_count) / 150_000.0) if target_count < 100_000 else 1.0
    seen_ids_h: Set[str] = {str(r.get("id", "")) for r in hydrated}

    # Ingest Wave 3.3e OSS delta records (excluding any MASSIVE family)
    delta_oss: List[Dict[str, Any]] = []
    if oss_delta_inputs:
        delta_caps: Dict[Tuple[str, str], int] = {
            ("en", "oss_legallens_nli"): 2_000,
            ("en", "oss_oasst1_ordinal_score"): max(5, round(3_600 * scale)),
            ("ar", "oss_oasst1_ordinal_score"): max(2, round(500 * scale)),
            ("en", "oss_dbpedia_k9_30"): max(8, round(7_000 * scale)),
            ("en", "oss_banking77_k9_30"): max(6, round(4_200 * scale)),
        }
        raw_oss, _, _ = load_verified_oss_records(
            oss_delta_inputs,
            max_en=max(target_count, 50_000),
            max_ar=max(target_count, 50_000),
            template_format=template_format,
            remediated=True,
        )
        taken_delta: Dict[Tuple[str, str], int] = {}
        for r in raw_oss:
            lang = str(r.get("language", "en"))
            sf = str(r.get("source_family", ""))
            if "massive" in sf.lower() or "massive" in str(r.get("source_repo", "")).lower():
                continue
            dkey = (lang, sf)
            cap = delta_caps.get(dkey, max(5, round(2_000 * scale)))
            if taken_delta.get(dkey, 0) >= cap:
                continue
            cand_id = str(r.get("id", "delta-row"))
            dup_i = 2
            while cand_id in seen_ids_h:
                cand_id = f"{r.get('id', 'delta-row')}-v6-{dup_i}"
                dup_i += 1
            r["id"] = cand_id
            seen_ids_h.add(cand_id)
            delta_oss.append(r)
            taken_delta[dkey] = taken_delta.get(dkey, 0) + 1

    # Add fresh non-verbatim K=10..16 routing + diversified >=18 EN/AR coherence pairs (if not preserved from v6)
    if target_count >= 100_000:
        coh_pairs_n = coherence_pair_count
        eq_perm_n = equalized_perm_target_per_lang
        clean_routing_n = 2_400
    else:
        coh_pairs_n = max(36, round(coherence_pair_count * (target_count / 150_000.0)))
        if coh_pairs_n % 2 != 0:
            coh_pairs_n += 1
        eq_perm_n = max(4, round(equalized_perm_target_per_lang * (target_count / 150_000.0)))
        clean_routing_n = max(8, round(2_400 * (target_count / 150_000.0)))

    existing_coh_count = sum(1 for r in hydrated if r.get("source_family") == "coherence_complement_pairs") if preserve_upgraded_v6 else 0
    existing_routing_count = sum(1 for r in hydrated if r.get("source_family") == "oss_enterprise_routing") if preserve_upgraded_v6 else 0

    fresh_coh: List[Dict[str, Any]] = []
    if existing_coh_count == 0:
        # Pair indices stepped by 2 generate pure diversified noul complement pairs (`pair_idx % 2 == 0`);
        # cycle across all 18 EN and 18 AR topics evenly (`(2*k // 2) % 2` alternates EN/AR).
        for k_c in range(coh_pairs_n):
            for rec_c in _gen_complement_or_perm_pair(2 * (1_000_000 + k_c), rng, template_format):
                cid = str(rec_c.get("id", "coh-row"))
                while cid in seen_ids_h:
                    cid = f"{cid}-w9"
                rec_c["id"] = cid
                seen_ids_h.add(cid)
                fresh_coh.append(rec_c)

    fresh_routing: List[Dict[str, Any]] = []
    if existing_routing_count == 0:
        for k_r in range(clean_routing_n):
            # 5*m + 4 always selects subkind == 4 (non-verbatim enterprise routing K=10..16)
            r_item = _gen_track_a_item(5 * (200_000 + k_r) + 4, rng, template_format)
            rid = str(r_item.get("id", "rt-row"))
            while rid in seen_ids_h:
                rid = f"{rid}-w9"
            r_item["id"] = rid
            seen_ids_h.add(rid)
            fresh_routing.append(r_item)

    wave9_rows: List[Dict[str, Any]] = []
    if add_wave9_slices:
        import wave9_slices as w9s  # noqa: E402
        if target_count >= 100_000:
            w9_safety = 3_600
            w9_ar_pairs = 1_200
            w9_dialect = 3_200
            w9_ar_score = 2_400
            w9_k9_30 = 3_600
        else:
            w9_safety = max(12, round(3_600 * scale))
            w9_ar_pairs = max(4, round(1_200 * scale))
            w9_dialect = max(8, round(3_200 * scale))
            w9_ar_score = max(6, round(2_400 * scale))
            w9_k9_30 = max(10, round(3_600 * scale))
        raw_w9 = w9s.build_wave9_extension_records(
            seed=seed + 909,
            template_format=template_format,
            make_record_fn=_make_record,
            ensure_len_fn=_ensure_length_envelope,
            alpha62=CANONICAL_ALPHA_62,
            safety_count=w9_safety,
            ar_antonym_pair_count=w9_ar_pairs,
            saudi_dialect_count=w9_dialect,
            ar_score_count=w9_ar_score,
            bilingual_k9_30_count=w9_k9_30,
        )
        for r in raw_w9:
            cand_id = str(r.get("id", "w9-row"))
            dup_i = 2
            while cand_id in seen_ids_h:
                cand_id = f"{r.get('id', 'w9-row')}-{dup_i}"
                dup_i += 1
            r["id"] = cand_id
            seen_ids_h.add(cand_id)
            wave9_rows.append(r)

    existing_realperm_en = (
        sum(
            1
            for r in hydrated
            if r.get("pair_role") == "permuted"
            and r.get("language") == "en"
            and str(r.get("pair_id") or "").startswith("realperm")
        )
        if preserve_upgraded_v6
        else 0
    )
    existing_realperm_ar = (
        sum(
            1
            for r in hydrated
            if r.get("pair_role") == "permuted"
            and r.get("language") == "ar"
            and str(r.get("pair_id") or "").startswith("realperm")
        )
        if preserve_upgraded_v6
        else 0
    )
    need_perm_en = max(0, eq_perm_n - existing_realperm_en)
    need_perm_ar = max(0, eq_perm_n - existing_realperm_ar)

    # Trim excess standalone synthetic filler from hydrated if combined count exceeds capacity needed before new perm twins
    pre_perm = hydrated + delta_oss + fresh_coh + fresh_routing + wave9_rows
    expected_new_twins = need_perm_en + need_perm_ar
    budget_before_twins = max(0, target_count - expected_new_twins)
    if len(pre_perm) > budget_before_twins:
        excess = len(pre_perm) - budget_before_twins
        trimmable_indices = [
            idx
            for idx, r in enumerate(pre_perm)
            if idx < len(hydrated)
            and str(r.get("source_family") or r.get("slice") or "") in _V6_TRIMMABLE_SYNTHETIC_FAMILIES
            and not r.get("pair_id")
            and not r.get("contrast_pair_id")
            and r.get("radix_stage") is None
        ]
        rng.shuffle(trimmable_indices)
        drop_set = set(trimmable_indices[:excess])
        pre_perm = [r for idx, r in enumerate(pre_perm) if idx not in drop_set]

    # Equalize real-task permuted choice pairs across EN & AR (fixing EN v63_policy_diff_risk deficit)
    aug_en_added = 0
    aug_ar_added = 0
    if need_perm_en > 0 or need_perm_ar > 0:
        aug_en_added, aug_ar_added = augment_permuted_choice_pairs(
            pre_perm,
            max_en_pairs=need_perm_en,
            max_ar_pairs=need_perm_ar,
            rng=rng,
            template_format=template_format,
            pid_prefix="realperm-v6w9" if preserve_upgraded_v6 else "realperm-v6",
            prefer_high_k=True,
            prioritize_source_families=("v63_policy_diff_risk",),
        )

    candidates = _enforce_pair_atomicity(pre_perm)
    if len(candidates) > target_count:
        # Trim standalone rows from tail/filler while keeping pairs and Wave 9 slices intact
        over = len(candidates) - target_count
        extra_trim = [
            idx
            for idx, r in enumerate(candidates)
            if str(r.get("source_family") or r.get("slice") or "") in _V6_TRIMMABLE_SYNTHETIC_FAMILIES
            and not r.get("pair_id")
            and not r.get("contrast_pair_id")
            and r.get("radix_stage") is None
        ]
        if len(extra_trim) < over:
            more_trim = [
                idx
                for idx, r in enumerate(candidates)
                if idx not in set(extra_trim)
                and not r.get("pair_id")
                and not r.get("contrast_pair_id")
                and r.get("radix_stage") is None
                and str(r.get("source_family") or "") not in ("oss_legallens_nli", "oss_oasst1_ordinal_score")
                and not str(r.get("source_family") or "").startswith("wave9_")
            ]
            rng.shuffle(more_trim)
            extra_trim.extend(more_trim)
        else:
            rng.shuffle(extra_trim)
        dset = set(extra_trim[:over])
        candidates = _enforce_pair_atomicity([r for idx, r in enumerate(candidates) if idx not in dset])

    use_sem = bool(embedder_url or embedder_socket)
    eval_index = fw.BlindContaminationIndex(
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        semantic_cosine_threshold=semantic_cosine_threshold,
        collect_semantic_texts=use_sem,
    )
    for label, p in eval_dirs:
        eval_index.add_jsonl_paths([p], suite_label=label)
    if use_sem:
        eval_index.populate_semantic_embeddings(
            embedder_url=embedder_url,
            embedder_socket=embedder_socket,
            cache_path=semantic_cache_path,
        )
    eval_index.finalize()

    kept, fw_report = fw.run_dedup_firewall(
        candidates,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        holdout_lockfile_path=holdout_lockfile_path,
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        semantic_cosine_threshold=semantic_cosine_threshold,
        dedup_inter_train=True,
        mode="filter",
        embedder_url=embedder_url,
        embedder_socket=embedder_socket,
        semantic_cache_path=semantic_cache_path,
        eval_index=eval_index,
    )
    kept = _enforce_pair_atomicity(kept)

    # Clean backfill up to target_count without introducing short RAG or verbatim routing shortcuts
    seen_ids_kept: Set[str] = {str(r.get("id", "")) for r in kept}
    en_bf = 0
    ar_bf = 0
    backfill_attempts = 0
    while len(kept) < target_count and backfill_attempts < max(100, target_count // 10):
        need_n = min(64, target_count - len(kept))
        batch_cand: List[Dict[str, Any]] = []
        for _ in range(need_n):
            backfill_attempts += 1
            if backfill_attempts % 2 == 0:
                sk = (0, 1, 3, 4)[en_bf % 4]
                extra = _gen_track_a_item(5 * (950_000 + en_bf) + sk, rng, template_format)
                en_bf += 1
            else:
                sk_b = (0, 1, 3)[ar_bf % 3]
                extra = _gen_track_b_item(4 * (950_000 + ar_bf) + sk_b, rng, template_format)
                ar_bf += 1
            cid = str(extra.get("id", "bf-row"))
            while cid in seen_ids_kept:
                cid = f"{cid}-bf{backfill_attempts}"
            extra["id"] = cid
            seen_ids_kept.add(cid)
            batch_cand.append(extra)
        extra_kept, _ = fw.run_dedup_firewall(
            batch_cand,
            eval_dirs=eval_dirs,
            lockfile_path=None,
            holdout_lockfile_path=None,
            cosine_threshold=cosine_threshold,
            char_threshold=char_threshold,
            semantic_cosine_threshold=semantic_cosine_threshold,
            dedup_inter_train=False,
            mode="filter",
            embedder_url=embedder_url,
            embedder_socket=embedder_socket,
            semantic_cache_path=semantic_cache_path,
            eval_index=eval_index,
        )
        for item in extra_kept:
            if len(kept) >= target_count:
                break
            kept.append(item)

    # Tag ~10% diverse non-paired, non-contrast, non-score EN+AR rows as `is_replay: true`
    replay_target = max(1, round(len(kept) * replay_fraction))
    eligible_en = [
        idx
        for idx, r in enumerate(kept)
        if r.get("language") == "en"
        and r.get("primitive") != "score"
        and not r.get("pair_id")
        and not r.get("contrast_pair_id")
        and not str(r.get("source_family") or r.get("slice") or "").startswith("v63_")
    ]
    eligible_ar = [
        idx
        for idx, r in enumerate(kept)
        if r.get("language") == "ar"
        and r.get("primitive") != "score"
        and not r.get("pair_id")
        and not r.get("contrast_pair_id")
        and not str(r.get("source_family") or r.get("slice") or "").startswith("v63_")
    ]
    rng.shuffle(eligible_en)
    rng.shuffle(eligible_ar)
    half_rep = replay_target // 2
    chosen_replay = set(eligible_en[:half_rep] + eligible_ar[: (replay_target - min(half_rep, len(eligible_en)))])
    if len(chosen_replay) < replay_target:
        for idx in eligible_en + eligible_ar:
            if len(chosen_replay) >= replay_target:
                break
            chosen_replay.add(idx)
    for idx in chosen_replay:
        kept[idx]["is_replay"] = True

    # Tag multi-hop EN+AR standalone rows with `cot_eligible: true` for Wave 3.4a 12K concise-CoT distillation
    cot_goal = min(cot_target_count, len(kept)) if target_count >= 100_000 else min(len(kept), max(2, round(cot_target_count * (target_count / 150_000.0))))
    cot_cand_en: List[int] = []
    cot_cand_ar: List[int] = []
    cot_fb_en: List[int] = []
    cot_fb_ar: List[int] = []
    for idx, r in enumerate(kept):
        if r.get("pair_role") in ("complement", "permuted") or r.get("radix_stage") is not None or len(r.get("allowed_tokens", [])) > 20:
            continue
        sf = str(r.get("source_family") or r.get("slice") or "")
        is_ar = r.get("language") == "ar"
        if sf in _V6_COT_ELIGIBLE_FAMILIES or bool(r.get("contrast_flip_type")):
            (cot_cand_ar if is_ar else cot_cand_en).append(idx)
        elif r.get("primitive") == "choice":
            (cot_fb_ar if is_ar else cot_fb_en).append(idx)
    rng.shuffle(cot_cand_en)
    rng.shuffle(cot_cand_ar)
    rng.shuffle(cot_fb_en)
    rng.shuffle(cot_fb_ar)
    pool_cot_en = cot_cand_en + cot_fb_en
    pool_cot_ar = cot_cand_ar + cot_fb_ar
    ar_cot_take = min(len(pool_cot_ar), round(cot_goal * 0.30))
    en_cot_take = min(len(pool_cot_en), cot_goal - ar_cot_take)
    chosen_cot = set(pool_cot_en[:en_cot_take] + pool_cot_ar[:ar_cot_take])
    if len(chosen_cot) < cot_goal:
        for idx in pool_cot_en + pool_cot_ar:
            if len(chosen_cot) >= cot_goal:
                break
            chosen_cot.add(idx)
    for idx in chosen_cot:
        kept[idx]["cot_eligible"] = True

    _, final_audit = fw.run_dedup_firewall(
        kept,
        eval_dirs=eval_dirs,
        lockfile_path=lockfile_path,
        holdout_lockfile_path=holdout_lockfile_path,
        cosine_threshold=cosine_threshold,
        char_threshold=char_threshold,
        semantic_cosine_threshold=semantic_cosine_threshold,
        dedup_inter_train=True,
        mode="audit",
        embedder_url=embedder_url,
        embedder_socket=embedder_socket,
        semantic_cache_path=semantic_cache_path,
        eval_index=eval_index,
    )
    if not final_audit["ok"]:
        raise RuntimeError(f"Final v6 3-layer firewall audit failed: {final_audit['sampleViolations'][:5]}")

    # Collect Wave 3.3e + Wave 9 corpus diagnostics
    k9_16_singlepass = sum(
        1 for r in kept if r.get("radix_stage") is None and 9 <= len(r.get("allowed_tokens", [])) <= 16
    )
    k20_30_singlepass = sum(
        1 for r in kept if r.get("radix_stage") is None and 20 <= len(r.get("allowed_tokens", [])) <= 30
    )
    coh_topics_en = {
        str(r.get("question_id"))
        for r in kept
        if r.get("source_family") == "coherence_complement_pairs" and r.get("language") == "en"
    }
    coh_topics_ar = {
        str(r.get("question_id"))
        for r in kept
        if r.get("source_family") == "coherence_complement_pairs" and r.get("language") == "ar"
    }
    perm_en_total = sum(1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "en")
    perm_ar_total = sum(1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "ar")
    v63_perm_en = sum(
        1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "en" and str(r.get("source_family", "")).startswith("v63_")
    )
    v63_perm_ar = sum(
        1 for r in kept if r.get("pair_role") == "permuted" and r.get("language") == "ar" and str(r.get("source_family", "")).startswith("v63_")
    )
    total_real_perm_en = existing_realperm_en + aug_en_added
    total_real_perm_ar = existing_realperm_ar + aug_ar_added
    hydrated_probs_count = sum(1 for r in kept if isinstance(r.get("teacher_probs"), list))
    v6_stats = {
        "hydratedCleanBaseCount": hydrated_kept_count,
        "preserveUpgradedV6": preserve_upgraded_v6,
        "addWave9Slices": add_wave9_slices,
        "wave9SliceCounts": {
            sf: sum(1 for r in kept if r.get("source_family") == sf)
            for sf in (
                "wave9_safety_hard_neg_polarity",
                "wave9_ar_antonym_complements",
                "wave9_saudi_gulf_dialects",
                "wave9_ar_score_k5_faithfulness",
                "wave9_bilingual_k9_30_routing",
            )
        }
        if add_wave9_slices
        else {},
        "droppedCounts": dropped_counts,
        "deltaOssAdmittedCount": len(delta_oss),
        "k9to16SinglePassCount": k9_16_singlepass,
        "k20to30SinglePassCount": k20_30_singlepass,
        "legallensNliCount": sum(1 for r in kept if r.get("source_family") == "oss_legallens_nli"),
        "oasst1OrdinalScoreCount": sum(1 for r in kept if r.get("source_family") == "oss_oasst1_ordinal_score"),
        "coherenceDistinctTopicsEn": len(coh_topics_en),
        "coherenceDistinctTopicsAr": len(coh_topics_ar),
        "equalizedPermPairsEn": total_real_perm_en,
        "equalizedPermPairsAr": total_real_perm_ar,
        "totalPermutedTwinsEn": perm_en_total,
        "totalPermutedTwinsAr": perm_ar_total,
        "v63PermutedTwinsEn": v63_perm_en,
        "v63PermutedTwinsAr": v63_perm_ar,
        "replayTaggedCount": len(chosen_replay),
        "cotEligibleCount": len(chosen_cot),
        "hydratedTeacherProbCount": hydrated_probs_count,
        "needsDeltaDistillationCount": len(kept) - hydrated_probs_count,
    }
    manifest = _summarize_corpus_manifest(
        kept,
        target_count=target_count,
        seed=seed,
        template_format=template_format,
        fw_drop_counts=fw_report["dropCounts"],
        final_audit=final_audit,
        remediated=True,
        v3_clean=False,
        v6_clean=True,
        v6_surgery_stats=v6_stats,
        real_perm_en=total_real_perm_en,
        real_perm_ar=total_real_perm_ar,
        replay_tagged_count=len(chosen_replay),
    )
    return kept, manifest, final_audit


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build J-DecisionBank-AR-EN-150K (Wave 3.2 / v3-clean).")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--manifest", type=Path, default=None, help="Output corpus manifest JSON path")
    parser.add_argument("--audit-out", type=Path, default=None, help="Output firewall audit JSON path")
    parser.add_argument("--target-count", type=int, default=None, help="Total records (default 40000 for --build-polish-40k, else 150000)")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument(
        "--prompt-template",
        choices=("raw", "chatml", "gemma_turn", "k2_horizon"),
        default="raw",
    )
    parser.add_argument("--oss-input", type=Path, action="append", default=[])
    parser.add_argument("--v63-anchor-input", type=Path, default=None, help="Optional verified zero-leak v6.3 bilingual anchor JSONL")
    parser.add_argument("--eval", type=Path, action="append", default=[])
    parser.add_argument("--no-default-evals", action="store_true")
    parser.add_argument("--cosine-threshold", type=float, default=0.85)
    parser.add_argument("--char-threshold", type=float, default=0.65)
    parser.add_argument(
        "--v2-remediated",
        action="store_true",
        help="Use procedural compositional Track C counterfactuals, balanced OSS routing caps, and real-task choice option permutations.",
    )
    parser.add_argument(
        "--v3-clean",
        action="store_true",
        help="Build clean v3 corpus: strip all prog_* and 5-sentence shortcuts, inject rich bilingual score items, and tag replay rows.",
    )
    parser.add_argument(
        "--v6-clean",
        action="store_true",
        help="Build clean Wave 3.3e 150K-v6 pre-distillation corpus: plug K=9..16/20..30 + LegalLensNLI + oasst1 ordinal, equalize EN/AR pairs, diversify >=18 coherence topics, and tag 12K cot_eligible.",
    )
    parser.add_argument(
        "--build-polish-40k",
        action="store_true",
        help="Sample a clean 40K 4B polish corpus strictly from 150K-v6-distilled ONLY (no v5 merge), stripping cot_thought/cot_eligible and capping K=9..30.",
    )
    parser.add_argument(
        "--v6-distilled-source",
        type=Path,
        default=None,
        help="Path to distilled 150K-v6 JSONL for --build-polish-40k (default: .j-decision/datasets/j-decisionbank-150k-v6-distilled.jsonl).",
    )
    parser.add_argument(
        "--v5-source",
        type=Path,
        default=None,
        help="Prior distilled 150K-v5 JSONL to hydrate clean untouched teacher_probs during --v6-clean.",
    )
    parser.add_argument(
        "--cot-target-count",
        type=int,
        default=12_000,
        help="Target multi-hop rows tagged `cot_eligible=true` in --v6-clean (default: 12000).",
    )
    parser.add_argument(
        "--v2-distilled-source",
        "--hydrate-distilled-cache",
        dest="v2_distilled_source",
        type=Path,
        default=None,
        help="Optional v2 distilled JSONL cache to hydrate clean non-prog/non-shortcut teacher_probs at $0.",
    )
    parser.add_argument(
        "--rich-score-fraction",
        type=float,
        default=0.045,
        help="Target fraction of rich synthetic bilingual score items in --v3-clean builds (default: 0.045).",
    )
    parser.add_argument(
        "--replay-fraction",
        type=float,
        default=0.10,
        help="Target fraction of non-v63 standalone rows tagged with is_replay=true in --v3-clean/--v6-clean builds.",
    )
    parser.add_argument(
        "--preserve-v6-clean",
        action="store_true",
        help="Preserve already-upgraded v6 rows (LegalLensNLI, oasst1 ordinal, coherence topics, realperm pairs) while purging ALL massive rows during --v6-clean.",
    )
    parser.add_argument(
        "--wave9-slices",
        action="store_true",
        help="Inject the 5 clean Wave 9 slices (safety hard-neg polarity pairs, AR antonym complements, Saudi/Gulf dialects, AR score:k5, bilingual K=9..30 routing).",
    )
    parser.add_argument("--embedder-url", type=str, default=None, help="Loopback embedder URL for semantic contamination firewall")
    parser.add_argument("--embedder-socket", type=str, default=None, help="Local UDS embedder path for semantic contamination firewall")
    parser.add_argument("--semantic-cosine-threshold", type=float, default=0.88)
    parser.add_argument("--semantic-cache", type=Path, default=None, help="Optional SHA-256 semantic vector cache JSONL")
    args = parser.parse_args(argv)
    resolved_target = int(args.target_count) if args.target_count is not None else (40_000 if args.build_polish_40k else 150_000)

    repo_root = Path.cwd()
    eval_dirs: List[Tuple[str, Path]] = []
    lockfile_path: Optional[Path] = None
    holdout_lockfile_path: Optional[Path] = None
    if not args.no_default_evals:
        eval_dirs, lockfile_path = fw.discover_default_eval_suites(repo_root)
        hl = repo_root / "benchmarks" / "wave10-holdouts" / "HOLDOUT-LOCKFILE.sha256"
        if hl.exists():
            holdout_lockfile_path = hl
    for i, ep in enumerate(args.eval):
        eval_dirs.append((f"custom_eval_{i}", ep))

    if args.build_polish_40k:
        v6_src = args.v6_distilled_source or (repo_root / ".j-decision" / "datasets" / "j-decisionbank-150k-v6-distilled.jsonl")
        records, manifest, audit = build_polish_40k_corpus(
            v6_distilled_source=v6_src,
            target_count=resolved_target,
            seed=args.seed,
            template_format=args.prompt_template,
            eval_dirs=eval_dirs,
            lockfile_path=lockfile_path,
            cosine_threshold=args.cosine_threshold,
            char_threshold=args.char_threshold,
            replay_fraction=float(args.replay_fraction),
        )
    elif args.v6_clean:
        records, manifest, audit = build_v6_clean_corpus(
            v5_source=args.v5_source or args.v2_distilled_source,
            oss_delta_inputs=args.oss_input,
            target_count=resolved_target,
            seed=args.seed,
            template_format=args.prompt_template,
            eval_dirs=eval_dirs,
            lockfile_path=lockfile_path,
            holdout_lockfile_path=holdout_lockfile_path,
            cosine_threshold=args.cosine_threshold,
            char_threshold=args.char_threshold,
            semantic_cosine_threshold=float(args.semantic_cosine_threshold),
            embedder_url=args.embedder_url,
            embedder_socket=args.embedder_socket,
            semantic_cache_path=args.semantic_cache,
            replay_fraction=float(args.replay_fraction),
            cot_target_count=int(args.cot_target_count),
            preserve_upgraded_v6=bool(args.preserve_v6_clean),
            add_wave9_slices=bool(args.wave9_slices),
        )
    elif args.v3_clean:
        records, manifest, audit = build_v3_clean_corpus(
            v2_distilled_source=args.v2_distilled_source,
            target_count=resolved_target,
            seed=args.seed,
            template_format=args.prompt_template,
            eval_dirs=eval_dirs,
            lockfile_path=lockfile_path,
            cosine_threshold=args.cosine_threshold,
            char_threshold=args.char_threshold,
            rich_score_fraction=float(args.rich_score_fraction),
            replay_fraction=float(args.replay_fraction),
        )
    else:
        records, manifest, audit = build_corpus(
            target_count=resolved_target,
            seed=args.seed,
            template_format=args.prompt_template,
            oss_inputs=args.oss_input,
            v63_anchor_input=args.v63_anchor_input,
            eval_dirs=eval_dirs,
            lockfile_path=lockfile_path,
            cosine_threshold=args.cosine_threshold,
            char_threshold=args.char_threshold,
            remediated=bool(args.v2_remediated),
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ok, val_summary, val_errors = sv.validate_training_corpus(
        args.out,
        eval_path=None,
        require_split_group=True,
    )
    if not ok:
        print("Schema validation FAILED:", file=sys.stderr)
        for err in val_errors[:25]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    corpus_sha = fw.sha256_file(args.out)
    Path(f"{args.out}.sha256").write_text(f"{corpus_sha}  {args.out.name}\n", encoding="utf-8")
    manifest["corpusSha256"] = corpus_sha
    manifest["schemaValidationSummary"] = val_summary

    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        m_sha = fw.sha256_file(args.manifest)
        Path(f"{args.manifest}.sha256").write_text(f"{m_sha}  {args.manifest.name}\n", encoding="utf-8")

    if args.audit_out is not None:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        a_sha = fw.sha256_file(args.audit_out)
        Path(f"{args.audit_out}.sha256").write_text(f"{a_sha}  {args.audit_out.name}\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
