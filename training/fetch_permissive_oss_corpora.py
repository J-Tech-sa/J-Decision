#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Wave 3.2 Permissive OSS Corpus Ingestion & Normalizer.

Fetches and normalizes strictly permissive (Apache-2.0 / MIT / BSD-3-Clause / CC-BY-4.0 / CC0-1.0),
non-PRC, JEVal-EN & DecisionPivot-disjoint datasets into canonical J-DecisionBank JSONL records:
  - allenai/openbookqa (Apache-2.0, 4-way science/reasoning choice)
  - qiaojin/PubMedQA   (MIT, long-context biomedical evidence yes/no/maybe)
  - PolyAI/banking77   (CC-BY-4.0, 77-class routing -> natural K=77 two-pass radixBase)
  - allenai/qasper     (CC-BY-4.0, long-context scientific paper evidence/answerability)
  - allenai/social_i_qa (CC-BY-4.0, 3-way social commonsense choice)
  - [DEPRECATED/BLOCKED for future corpora — P0-B1] AmazonScience/massive & mteb/amazon_massive_intent
    disallowed by decisionbank_firewall.py because MASSIVE intent keys overlap JEVal nlu-eval-68.

Fail-closed live license verification inspects HF metadata via decisionbank_firewall.py before
downloading rows, and enforces the 3-layer blind contamination firewall against all eval suites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_decisionbank_150k as bank_builder  # noqa: E402
import decisionbank_firewall as fw  # noqa: E402
import schema_validator as sv  # noqa: E402

CANONICAL_ALPHA_62 = bank_builder.CANONICAL_ALPHA_62
SCORE_TOKENS = bank_builder.SCORE_TOKENS


@dataclass(frozen=True)
class OssDatasetCatalogEntry:
    repo_id: str
    declared_license: str
    source_family: str
    languages: Tuple[str, ...]
    configs: Tuple[str, ...]
    split: str
    default_radix_base: int
    description: str
    verified_upstream_license_fallback: bool = False


VERIFIED_PERMISSIVE_OSS_CATALOG: Dict[str, OssDatasetCatalogEntry] = {
    "openbookqa": OssDatasetCatalogEntry(
        repo_id="allenai/openbookqa",
        declared_license="Apache-2.0",
        source_family="oss_openbookqa_science",
        languages=("en",),
        configs=("main",),
        split="train",
        default_radix_base=62,
        description="4-way science/fact grounding choice tasks (Apache-2.0).",
        verified_upstream_license_fallback=True,
    ),
    "pubmedqa": OssDatasetCatalogEntry(
        repo_id="qiaojin/PubMedQA",
        declared_license="MIT",
        source_family="oss_pubmedqa_biomed",
        languages=("en",),
        configs=("pqa_labeled", "pqa_artificial"),
        split="train",
        default_radix_base=62,
        description="Long-context biomedical abstract evidence decision yes/no/maybe (MIT).",
    ),
    "banking77": OssDatasetCatalogEntry(
        repo_id="PolyAI/banking77",
        declared_license="CC-BY-4.0",
        source_family="oss_banking77_routing",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=16,
        description="77-class banking support intent routing -> natural K=77 two-pass radixBase (CC-BY-4.0).",
    ),
    "massive": OssDatasetCatalogEntry(
        repo_id="AmazonScience/massive",
        declared_license="CC-BY-4.0",
        source_family="oss_massive_bilingual_intent",
        languages=("en", "ar"),
        configs=("en-US", "ar-SA"),
        split="train",
        default_radix_base=16,
        description="[DEPRECATED/BLOCKED P0-B1: overlaps JEVal nlu-eval-68] Bilingual EN + Saudi Arabic 60-class intent.",
    ),
    "qasper": OssDatasetCatalogEntry(
        repo_id="allenai/qasper",
        declared_license="CC-BY-4.0",
        source_family="oss_qasper_paper_evidence",
        languages=("en",),
        configs=("qasper",),
        split="train",
        default_radix_base=62,
        description="Long-context scientific paper answerability & evidence grounding (CC-BY-4.0).",
    ),
    "social_i_qa": OssDatasetCatalogEntry(
        repo_id="allenai/social_i_qa",
        declared_license="CC-BY-4.0",
        source_family="oss_social_i_qa_choice",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="3-way social situational reasoning choice tasks (CC-BY-4.0).",
        verified_upstream_license_fallback=True,
    ),
    "quartz": OssDatasetCatalogEntry(
        repo_id="allenai/quartz",
        declared_license="CC-BY-4.0",
        source_family="oss_quartz_qualitative",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="Qualitative relationship reasoning choice tasks over science paragraphs (CC-BY-4.0).",
    ),
    "bigbench": OssDatasetCatalogEntry(
        repo_id="tasksource/bigbench",
        declared_license="Apache-2.0",
        source_family="oss_bigbench_reasoning",
        languages=("en",),
        configs=(
            "vitaminc_fact_verification",
            "formal_fallacies_syllogisms_negation",
            "fact_checker",
            "tracking_shuffled_objects",
            "winowhy",
            "logical_fallacy_detection",
            "epistemic_reasoning",
            "logical_deduction",
            "logic_grid_puzzle",
            "temporal_sequences",
            "navigate",
            "sports_understanding",
            "presuppositions_as_nli",
            "implicatures",
            "date_understanding",
            "analogical_similarity",
            "disambiguation_qa",
            "fantasy_reasoning",
            "causal_judgment",
            "snarks",
            "penguins_in_a_table",
            "entailed_polarity",
            "evaluating_information_essentiality",
            "analytic_entailment",
            "code_line_description",
        ),
        split="train",
        default_radix_base=62,
        description="25 verified formal logic, fallacy, causal, temporal, and table reasoning configs (Apache-2.0).",
    ),
    "qasc": OssDatasetCatalogEntry(
        repo_id="allenai/qasc",
        declared_license="CC-BY-4.0",
        source_family="oss_qasc_8choice",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="8-way science fact composition & multi-hop choice tasks (CC-BY-4.0).",
    ),
    "financial_news_topic": OssDatasetCatalogEntry(
        repo_id="zeroshot/twitter-financial-news-topic",
        declared_license="MIT",
        source_family="oss_financial_topic_20",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="Direct 20-class financial news topic classification (MIT, K=20 single-pass).",
    ),
    "legallens_nli": OssDatasetCatalogEntry(
        repo_id="darrow-ai/LegalLensNLI",
        declared_license="Apache-2.0",
        source_family="oss_legallens_nli",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="3-class legal entailment/contradiction/neutral reasoning tasks (Apache-2.0).",
    ),
    "tydiqa_contrast": OssDatasetCatalogEntry(
        repo_id="google-research-datasets/tydiqa",
        declared_license="Apache-2.0",
        source_family="oss_tydiqa_bilingual_contrast",
        languages=("en", "ar"),
        configs=("secondary_task",),
        split="train",
        default_radix_base=62,
        description="Bilingual EN+AR evidence-removal minimal counterfactual answerability pairs (Apache-2.0).",
    ),
    "oasst1_pref": OssDatasetCatalogEntry(
        repo_id="OpenAssistant/oasst1",
        declared_license="Apache-2.0",
        source_family="oss_oasst1_human_pref",
        languages=("en", "ar"),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="Bilingual EN+AR multi-response human-ranked preference choice tasks (Apache-2.0).",
    ),
    "dbpedia_classes_k9_30": OssDatasetCatalogEntry(
        repo_id="DeveloperOats/DBPedia_Classes",
        declared_license="CC0-1.0",
        source_family="oss_dbpedia_k9_30",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="Single-pass K=9..30 encyclopedia ontology classification from l1 (K=9) and l2 (K=10..30, CC0-1.0).",
    ),
    "banking77_singlepass": OssDatasetCatalogEntry(
        repo_id="mteb/banking77",
        declared_license="MIT",
        source_family="oss_banking77_k9_30",
        languages=("en",),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="Single-pass non-radix K=9..28 hard-negative banking support intent choice tasks (MIT).",
    ),
    "massive_singlepass": OssDatasetCatalogEntry(
        repo_id="mteb/amazon_massive_intent",
        declared_license="Apache-2.0",
        source_family="oss_massive_bilingual_k9_30",
        languages=("en", "ar"),
        configs=("en", "ar"),
        split="train",
        default_radix_base=62,
        description="[DEPRECATED/BLOCKED P0-B1: overlaps JEVal nlu-eval-68] Single-pass EN+AR K=9..28 intent tasks.",
    ),
    "oasst1_score": OssDatasetCatalogEntry(
        repo_id="OpenAssistant/oasst1",
        declared_license="Apache-2.0",
        source_family="oss_oasst1_ordinal_score",
        languages=("en", "ar"),
        configs=("default",),
        split="train",
        default_radix_base=62,
        description="Balanced non-RAG 1..5 human quality-rated response scoring across EN+AR (Apache-2.0).",
    ),
}

SINGLEPASS_K_SCHEDULE: Tuple[int, ...] = (9, 10, 11, 12, 13, 14, 15, 16, 10, 11, 13, 14, 15, 22, 25, 28)

# Canonical index order matching zeroshot/twitter-financial-news-topic README:
# 0: Analyst Update, 1: Fed | Central Banks, 2: Company | Product News, 3: Treasuries | Corporate Debt,
# 4: Dividend, 5: Earnings, 6: Energy | Oil, 7: Financials, 8: Currencies, 9: General News | Opinion,
# 10: Gold | Metals | Materials, 11: IPO, 12: Legal | Regulation, 13: M&A | Investments, 14: Macro,
# 15: Markets, 16: Politics, 17: Personnel Change, 18: Stock Commentary, 19: Stock Movement.
FINANCIAL_TOPIC_LABELS: Tuple[Tuple[str, str], ...] = (
    ("analyst_update", "Analyst Update — ratings, price targets, and broker notes"),
    ("fed_central_banks", "Fed | Central Banks — central bank monetary policy and rates"),
    ("company_product_news", "Company | Product News — corporate updates and product launches"),
    ("treasuries_debt", "Treasuries | Corporate Debt — bond yields and credit markets"),
    ("dividend", "Dividend — dividend declarations, payouts, and yields"),
    ("earnings", "Earnings — quarterly revenue, EPS results, and financial guidance"),
    ("energy_oil", "Energy | Oil — crude oil, natural gas, utilities, and energy sector"),
    ("financials", "Financials — banks, insurers, asset managers, and fintech"),
    ("currencies", "Currencies — foreign exchange rates and currency markets"),
    ("general_opinion", "General News | Opinion — broad news coverage and editorial views"),
    ("gold_metals_materials", "Gold | Metals | Materials — commodities, mining, and raw materials"),
    ("ipo", "IPO — initial public offerings and public market debuts"),
    ("legal_regulation", "Legal | Regulation — lawsuits, antitrust, and regulatory enforcement"),
    ("ma_investments", "M&A | Investments — mergers, acquisitions, and strategic investments"),
    ("macro", "Macro — GDP, inflation, employment, and macroeconomic trends"),
    ("markets", "Markets — equity index performance and broad market trading"),
    ("politics", "Politics — elections, policy bills, and geopolitical developments"),
    ("personnel_change", "Personnel Change — CEO/executive appointments and departures"),
    ("stock_commentary", "Stock Commentary — ticker-specific equity analysis and theses"),
    ("stock_movement", "Stock Movement — notable single-stock price surges or declines"),
)

BIGBENCH_CONFIG_CAPS: Dict[str, int] = {
    "vitaminc_fact_verification": 8000,
    "formal_fallacies_syllogisms_negation": 4000,
    "hyperbaton": 1500,
}


def verify_oss_source_entry(
    *,
    repo_id: str,
    license_expr: Optional[str],
    source_family: str,
) -> List[str]:
    """Fail-closed Gate J + Non-PRC + JEVal/DecisionPivot disjointness check for OSS datasets."""
    return fw.audit_source_provenance(
        {
            "source_repo": repo_id,
            "source_license": license_expr,
            "source_family": source_family,
        }
    )


def verify_hf_dataset_license(
    entry: OssDatasetCatalogEntry,
    *,
    hf_metadata_fetcher: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Verify both static catalog entry and live Hugging Face Hub dataset metadata fail-closed.
    """
    static_errs = verify_oss_source_entry(
        repo_id=entry.repo_id,
        license_expr=entry.declared_license,
        source_family=entry.source_family,
    )
    if static_errs:
        raise ValueError(f"Static catalog check failed for {entry.repo_id}: {static_errs}")

    if hf_metadata_fetcher is None:
        api_url = f"https://huggingface.co/api/datasets/{entry.repo_id}"
        req = urllib.request.Request(api_url, headers={"Accept": "application/json", "User-Agent": "J-Decision-OSS-Fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HF metadata lookup failed for {entry.repo_id}: HTTP {resp.status}")
            meta = json.loads(resp.read().decode("utf-8"))
    else:
        meta = hf_metadata_fetcher(entry.repo_id)

    card_data = meta.get("cardData") if isinstance(meta.get("cardData"), dict) else {}
    tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
    live_lic: Optional[str] = None
    raw_lic = card_data.get("license")
    if isinstance(raw_lic, str) and raw_lic.strip():
        live_lic = raw_lic.strip()
    elif isinstance(raw_lic, list) and raw_lic:
        live_lic = " OR ".join(str(x).strip() for x in raw_lic if str(x).strip())
    else:
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("license:"):
                live_lic = tag.split(":", 1)[1].strip()
                break

    license_source = "hf_card_metadata"
    if live_lic is None or live_lic.strip().lower() in ("unknown", "other"):
        if entry.verified_upstream_license_fallback:
            live_lic = entry.declared_license
            license_source = "verified_upstream_fallback"
        elif live_lic is None:
            live_lic = entry.declared_license

    # Normalize common HF lowercase SPDX tags
    spdx_norm = {
        "apache-2.0": "Apache-2.0",
        "mit": "MIT",
        "bsd-3-clause": "BSD-3-Clause",
        "bsd-2-clause": "BSD-2-Clause",
        "cc-by-4.0": "CC-BY-4.0",
        "cc0-1.0": "CC0-1.0",
        "isc": "ISC",
        "unlicense": "Unlicense",
    }
    resolved_lic = spdx_norm.get(live_lic.lower(), live_lic)

    live_errs = verify_oss_source_entry(
        repo_id=str(meta.get("id", entry.repo_id)),
        license_expr=resolved_lic,
        source_family=entry.source_family,
    )
    if live_errs:
        raise ValueError(f"Live HF license/provenance check failed for {entry.repo_id}: {live_errs}")

    return {
        "repoId": entry.repo_id,
        "resolvedLicense": resolved_lic,
        "licenseSource": license_source,
        "sourceFamily": entry.source_family,
        "verified": True,
    }


def _pack_context_envelope(text: str, *, language: str, rng: random.Random) -> str:
    return bank_builder._ensure_length_envelope(text.strip(), rng, language=language)


def normalize_oss_row(
    dataset_key: str,
    raw: Dict[str, Any],
    *,
    idx: int,
    label_names: Optional[Sequence[str]] = None,
    template_format: str = "raw",
    seed: int = 20261125,
) -> List[Dict[str, Any]]:
    """
    Convert a raw dataset item from an approved OSS source into 1+ canonical J-DecisionBank
    records (emitting matched Pass-1/Pass-2 records when K > radix_base).
    """
    if dataset_key not in VERIFIED_PERMISSIVE_OSS_CATALOG:
        raise ValueError(f"ERR_UNAPPROVED_OSS_DATASET: '{dataset_key}' is not in VERIFIED_PERMISSIVE_OSS_CATALOG")

    entry = VERIFIED_PERMISSIVE_OSS_CATALOG[dataset_key]
    rng = random.Random(seed + idx)
    rec_base: Dict[str, Any] = {
        "source_repo": entry.repo_id,
        "source_license": entry.declared_license,
        "provenance_license": "Apache-2.0",
        "model_family": "google/gemma-4-E4B-it",
    }

    if dataset_key == "openbookqa":
        fact = str(raw.get("fact1", "")).strip()
        stem = str(raw.get("question_stem", "")).strip()
        choices = raw.get("choices") or {}
        labels = list(choices.get("label") or [])
        texts = list(choices.get("text") or [])
        ans_key = str(raw.get("answerKey", "")).strip()
        if len(texts) < 2 or ans_key not in labels:
            return []
        target_idx = labels.index(ans_key)
        ctx = _pack_context_envelope(
            f"Science Fact Reference: {fact}\nQuestion Context: {stem}" if fact else f"Science Question Context: {stem}",
            language="en",
            rng=rng,
        )
        opts = [(CANONICAL_ALPHA_62[i], f"choice_{str(lbl).lower()}", str(txt).strip()) for i, (lbl, txt) in enumerate(zip(labels, texts))]
        rec = bank_builder._make_record(
            rec_id=f"oss-obqa-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="science_grounding",
            context_text=ctx,
            instructions="Select the single science answer supported by the reference fact.",
            question_id="science_choice",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_obqa_{raw.get('id', idx)}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "pubmedqa":
        question = str(raw.get("question", "")).strip()
        context_obj = raw.get("context") or {}
        contexts = context_obj.get("contexts") if isinstance(context_obj, dict) else raw.get("contexts")
        long_ans = str(raw.get("long_answer", "")).strip()
        final_dec = str(raw.get("final_decision", "")).strip().lower()
        if final_dec not in ("yes", "no", "maybe") or not contexts:
            return []
        joined_abs = "\n".join(str(c).strip() for c in contexts if str(c).strip())
        ctx = _pack_context_envelope(
            f"Biomedical Research Question: {question}\nAbstract Evidence:\n{joined_abs}\nSummary Note: {long_ans}",
            language="en",
            rng=rng,
        )
        opts = [
            ("A", "yes", "Yes — evidence supports the research hypothesis."),
            ("B", "no", "No — evidence refutes the research hypothesis."),
            ("C", "maybe", "Maybe — evidence is mixed or inconclusive."),
        ]
        target_idx = ("yes", "no", "maybe").index(final_dec)
        rec = bank_builder._make_record(
            rec_id=f"oss-pqa-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="biomedical_evidence",
            context_text=ctx,
            instructions=f"Does the biomedical abstract support answering '{question}' with yes, no, or maybe?",
            question_id="pubmed_verdict",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_pqa_{raw.get('pubid', idx)}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key in ("banking77", "massive"):
        is_massive = dataset_key == "massive"
        text_val = str(raw.get("utt" if is_massive else "text", "")).strip()
        locale = str(raw.get("locale", "en-US"))
        lang = "ar" if (is_massive and locale.startswith("ar")) else "en"
        if not text_val or not label_names or len(label_names) < 16:
            return []

        raw_label = raw.get("intent" if is_massive else "label")
        if isinstance(raw_label, int):
            gold_full = raw_label
        elif isinstance(raw_label, str) and raw_label in label_names:
            gold_full = list(label_names).index(raw_label)
        else:
            return []
        if not (0 <= gold_full < len(label_names)):
            return []

        raw_entries = [(str(name), str(name).replace("_", " ")) for name in label_names]
        radix_base = entry.default_radix_base
        full_opts, buckets = bank_builder.build_radix_options_and_buckets(raw_entries, radix_base=radix_base)

        if lang == "ar":
            ctx = _pack_context_envelope(
                f"طلب العميل الوارد ({locale}): «{text_val}»\nالمسار المطلوب: تصنيف النية التشغيلية بدقة ضمن دليل الخدمات السيادي المكون من {len(raw_entries)} فئة معتمدة عبر J-Decision.",
                language="ar",
                rng=rng,
            )
            inst = f"اختر التصنيف الدقيق لنية الطلب من بين {len(raw_entries)} فئة متاحة."
            track = "track_b_gcc_ar"
            teacher = bank_builder.TEACHER_AR
        else:
            ctx = _pack_context_envelope(
                f"Customer Support Utterance ({dataset_key}): \"{text_val}\"\nOperational Context: Route this incoming request to the single exact canonical intent category from {len(raw_entries)} registered service labels.",
                language="en",
                rng=rng,
            )
            inst = f"Select the exact intent category out of {len(raw_entries)} options."
            track = "track_a_oss_en"
            teacher = bank_builder.TEACHER_EN

        sg = f"oss_{dataset_key}_{lang}_{idx // 4}"
        if not buckets:
            rec = bank_builder._make_record(
                rec_id=f"oss-{dataset_key}-{lang}-{idx:06d}",
                track=track,
                slice_name=entry.source_family,
                source_family=entry.source_family,
                language=lang,
                primitive="choice",
                domain=f"{dataset_key}_intent",
                context_text=ctx,
                instructions=inst,
                question_id="intent_route",
                options=full_opts,
                target_index=gold_full,
                split_group=sg,
                template_format=template_format,
            )
            rec.update(rec_base)
            return [rec]

        bucket_idx = gold_full // radix_base
        leaf_idx = gold_full % radix_base
        b_key, b_leaves = buckets[bucket_idx]
        p1_prompt = bank_builder.compile_prompt_text(
            language=lang,
            question_id="intent_route",
            domain=f"{dataset_key}_intent",
            context_text=ctx,
            instructions=inst,
            options=full_opts,
            template_format=template_format,
        )
        p2_prompt = bank_builder.compile_prompt_text(
            language=lang,
            question_id="intent_route",
            domain=f"{dataset_key}_intent",
            context_text=ctx,
            instructions=inst,
            options=full_opts,
            template_format=template_format,
            pass2_bucket_key=b_key,
        )
        common = {
            **rec_base,
            "track": track,
            "slice": entry.source_family,
            "source_family": entry.source_family,
            "teacher_route": teacher,
            "primitive": "choice",
            "language": lang,
            "domain": f"{dataset_key}_intent",
            "split_group": sg,
            "question_id": "intent_route",
            "context_text": ctx,
            "char_length": len(ctx),
            "instructions": inst,
            "options": [{"token": t, "key": k, "description": d} for t, k, d in full_opts],
            "radix_base": radix_base,
            "radix_bucket_count": len(buckets),
            "full_option_count": len(raw_entries),
            "full_target_index": gold_full,
        }
        r_p1 = {
            **common,
            "id": f"oss-{dataset_key}-{lang}-{idx:06d}-p1",
            "prompt": p1_prompt,
            "allowed_tokens": [bk for bk, _ in buckets],
            "target_index": bucket_idx,
            "radix_stage": "pass1_bucket",
        }
        r_p2 = {
            **common,
            "id": f"oss-{dataset_key}-{lang}-{idx:06d}-p2",
            "prompt": p2_prompt,
            "allowed_tokens": [tok for tok, _, _ in b_leaves],
            "target_index": leaf_idx,
            "radix_stage": "pass2_leaf",
            "radix_bucket_key": b_key,
        }
        return [r_p1, r_p2]

    if dataset_key == "social_i_qa":
        context = str(raw.get("context", "")).strip()
        question = str(raw.get("question", "")).strip()
        cands = [str(raw.get(k, "")).strip() for k in ("answerA", "answerB", "answerC")]
        lbl = str(raw.get("label", "")).strip()
        if lbl not in ("1", "2", "3") or any(not c for c in cands) or not context:
            return []
        target_idx = int(lbl) - 1
        ctx = _pack_context_envelope(f"Situation: {context}\nQuestion: {question}", language="en", rng=rng)
        opts = [(CANONICAL_ALPHA_62[i], f"opt_{i + 1}", c) for i, c in enumerate(cands)]
        rec = bank_builder._make_record(
            rec_id=f"oss-siqa-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="social_situational",
            context_text=ctx,
            instructions="Choose the most plausible outcome or reaction given the situation.",
            question_id="social_choice",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_siqa_{idx // 3}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "quartz":
        para = str(raw.get("para", "")).strip()
        question = str(raw.get("question", "")).strip()
        choices = raw.get("choices") or {}
        labels = list(choices.get("label") or [])
        texts = list(choices.get("text") or [])
        ans_key = str(raw.get("answerKey", "")).strip()
        if len(texts) < 2 or ans_key not in labels or not para:
            return []
        target_idx = labels.index(ans_key)
        ctx = _pack_context_envelope(
            f"Qualitative Science Context: {para}\nQuestion: {question}",
            language="en",
            rng=rng,
        )
        opts = [(CANONICAL_ALPHA_62[i], f"choice_{str(lbl).lower()}", str(txt).strip()) for i, (lbl, txt) in enumerate(zip(labels, texts))]
        rec = bank_builder._make_record(
            rec_id=f"oss-quartz-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="qualitative_reasoning",
            context_text=ctx,
            instructions="Select the qualitative relationship answer directly implied by the science paragraph.",
            question_id="quartz_choice",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_quartz_{raw.get('id', idx)}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "qasper":
        import re as _re

        title = str(raw.get("title", "")).strip()
        abstract = str(raw.get("abstract", "")).strip()
        full_text = raw.get("full_text") or {}
        sec_names = list(full_text.get("section_name") or []) if isinstance(full_text, dict) else []
        paragraphs_nested = list(full_text.get("paragraphs") or []) if isinstance(full_text, dict) else []
        flat_paras: List[str] = []
        for s_idx, plist in enumerate(paragraphs_nested):
            sec_hdr = str(sec_names[s_idx]).strip() if s_idx < len(sec_names) and sec_names[s_idx] else ""
            if isinstance(plist, list):
                for ptxt in plist:
                    ps = str(ptxt).strip()
                    if ps:
                        flat_paras.append(f"[{sec_hdr}] {ps}" if sec_hdr else ps)

        qas = raw.get("qas") or {}
        questions = list(qas.get("question") or [])
        answers_list = list(qas.get("answers") or [])
        out: List[Dict[str, Any]] = []
        opts = [("Y", "yes", "Yes — explicit supporting evidence is present in the paper excerpt."), ("N", "no", "No — supporting evidence is absent or question is unanswerable from the excerpt.")]

        for q_i, (q_txt, ans_group) in enumerate(zip(questions[:2], answers_list[:2])):
            ans_entries = (ans_group.get("answer") if isinstance(ans_group, dict) else []) or []
            if not ans_entries:
                continue
            first_ans = ans_entries[0]
            unanswerable = bool(first_ans.get("unanswerable", False))
            ev_list = [str(e).strip() for e in (first_ans.get("evidence") or []) if str(e).strip() and "FLOAT" not in str(e) and "TAB" not in str(e)]

            if not unanswerable and ev_list:
                # Build grounded paper excerpt prioritizing paragraphs that contain actual evidence spans
                ev_lower = [e.lower()[:48] for e in ev_list]
                matched_paras: List[str] = []
                bg_paras: List[str] = []
                for p in flat_paras:
                    pl = p.lower()
                    if any(ek in pl for ek in ev_lower):
                        matched_paras.append(p)
                    elif len(bg_paras) < 6:
                        bg_paras.append(p)
                excerpt_parts = [f"Abstract:\n{abstract}"]
                for p in (matched_paras[:4] + bg_paras[:3]):
                    if sum(len(x) for x in excerpt_parts) + len(p) <= 4200:
                        excerpt_parts.append(p)
                base_excerpt = "\n\n".join(excerpt_parts)
                # Ensure all evidence snippets are verbatim present in base_excerpt
                missing_evs = [e for e in ev_list[:2] if e[:40].lower() not in base_excerpt.lower()]
                if missing_evs:
                    base_excerpt = f"{base_excerpt}\n\n[Section Excerpt]\n" + " ".join(missing_evs)

                # Create counterfactual excerpt with evidence sentences stripped out
                stripped_excerpt = base_excerpt
                for e in ev_list:
                    if len(e) >= 12:
                        stripped_excerpt = stripped_excerpt.replace(e, "[Excerpt redacted]")
                        stripped_excerpt = _re.sub(_re.escape(e[:48]) + r"[^.\n]*\.?", "[Excerpt redacted]", stripped_excerpt, flags=_re.IGNORECASE)

                base_valid_ev = any(len(e) >= 12 and e[:32].lower() in base_excerpt.lower() for e in ev_list)
                strip_clean = all(len(e) >= 12 and e[:32].lower() not in stripped_excerpt.lower() for e in ev_list)

                ctx_yes = _pack_context_envelope(
                    f"Paper Title: {title}\n{base_excerpt}\nInquiry: {q_txt}",
                    language="en",
                    rng=rng,
                )
                cid = f"oss-qasper-cf-{idx:06d}-{q_i}"
                sg = f"oss_qasper_{raw.get('id', idx)}_{q_i}"
                if base_valid_ev and strip_clean and stripped_excerpt != base_excerpt:
                    ctx_no = _pack_context_envelope(
                        f"Paper Title: {title}\n{stripped_excerpt}\nInquiry: {q_txt}",
                        language="en",
                        rng=rng,
                    )
                    r_yes = bank_builder._make_record(
                        rec_id=f"oss-qasper-{idx:06d}-{q_i}-a",
                        track="track_a_oss_en",
                        slice_name=entry.source_family,
                        source_family=entry.source_family,
                        language="en",
                        primitive="noul",
                        domain="scientific_answerability",
                        context_text=ctx_yes,
                        instructions=f"Is the question '{q_txt}' answerable strictly from the provided paper excerpt?",
                        question_id="paper_answerable",
                        options=opts,
                        target_index=0,
                        split_group=sg,
                        template_format=template_format,
                        pair_role="contrast",
                        contrast_pair_id=cid,
                        contrast_variant="base",
                        contrast_flip_type="qasper_evidence_removal",
                    )
                    r_no = bank_builder._make_record(
                        rec_id=f"oss-qasper-{idx:06d}-{q_i}-b",
                        track="track_a_oss_en",
                        slice_name=entry.source_family,
                        source_family=entry.source_family,
                        language="en",
                        primitive="noul",
                        domain="scientific_answerability",
                        context_text=ctx_no,
                        instructions=f"Is the question '{q_txt}' answerable strictly from the provided paper excerpt?",
                        question_id="paper_answerable",
                        options=opts,
                        target_index=1,
                        split_group=sg,
                        template_format=template_format,
                        pair_role="contrast",
                        contrast_pair_id=cid,
                        contrast_variant="flipped",
                        contrast_flip_type="qasper_evidence_removal",
                    )
                    r_yes.update(rec_base)
                    r_no.update(rec_base)
                    out.extend((r_yes, r_no))
                else:
                    rec = bank_builder._make_record(
                        rec_id=f"oss-qasper-{idx:06d}-{q_i}",
                        track="track_a_oss_en",
                        slice_name=entry.source_family,
                        source_family=entry.source_family,
                        language="en",
                        primitive="noul",
                        domain="scientific_answerability",
                        context_text=ctx_yes,
                        instructions=f"Is the question '{q_txt}' answerable strictly from the provided paper excerpt?",
                        question_id="paper_answerable",
                        options=opts,
                        target_index=0,
                        split_group=sg,
                        template_format=template_format,
                    )
                    rec.update(rec_base)
                    out.append(rec)
            elif unanswerable:
                snippet = "\n\n".join([f"Abstract:\n{abstract}"] + flat_paras[:2])[:4200]
                ctx = _pack_context_envelope(
                    f"Paper Title: {title}\n{snippet}\nInquiry: {q_txt}",
                    language="en",
                    rng=rng,
                )
                rec = bank_builder._make_record(
                    rec_id=f"oss-qasper-{idx:06d}-{q_i}",
                    track="track_a_oss_en",
                    slice_name=entry.source_family,
                    source_family=entry.source_family,
                    language="en",
                    primitive="noul",
                    domain="scientific_answerability",
                    context_text=ctx,
                    instructions=f"Is the question '{q_txt}' answerable strictly from the provided paper excerpt?",
                    question_id="paper_answerable",
                    options=opts,
                    target_index=1,
                    split_group=f"oss_qasper_{raw.get('id', idx)}_{q_i}",
                    template_format=template_format,
                )
                rec.update(rec_base)
                out.append(rec)
        return out

    if dataset_key == "bigbench":
        inp = str(raw.get("inputs", "")).strip()
        mc_targets = [str(x).strip() for x in (raw.get("multiple_choice_targets") or []) if str(x).strip()]
        mc_scores = list(raw.get("multiple_choice_scores") or [])
        if (
            not inp
            or len(mc_targets) < 2
            or len(mc_targets) > 62
            or len(mc_targets) != len(mc_scores)
            or sum(1 for s in mc_scores if s == 1) != 1
        ):
            return []
        target_idx = mc_scores.index(1)
        cfg_tag = str(raw.get("_bigbench_config", raw.get("config", "reasoning"))).strip()
        ctx = _pack_context_envelope(f"Reasoning Task ({cfg_tag}):\n{inp}", language="en", rng=rng)
        opts = [(CANONICAL_ALPHA_62[i], f"choice_{i}", t) for i, t in enumerate(mc_targets)]
        rec = bank_builder._make_record(
            rec_id=f"oss-bb-{cfg_tag}-{idx:06d}",
            track="track_a_oss_en",
            slice_name=f"oss_bigbench_{cfg_tag}",
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain=f"bigbench_{cfg_tag}",
            context_text=ctx,
            instructions="Select the single logically valid option based strictly on the problem statement.",
            question_id="reasoning_choice",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_bb_{cfg_tag}_{idx // 3}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "qasc":
        f1 = str(raw.get("fact1", "")).strip()
        f2 = str(raw.get("fact2", "")).strip()
        question = str(raw.get("question", "")).strip()
        choices = raw.get("choices") or {}
        labels = list(choices.get("label") or [])
        texts = list(choices.get("text") or [])
        ans_key = str(raw.get("answerKey", "")).strip()
        if len(texts) < 2 or ans_key not in labels or not (f1 and f2 and question):
            return []
        target_idx = labels.index(ans_key)
        ctx = _pack_context_envelope(
            f"Reference Fact 1: {f1}\nReference Fact 2: {f2}\nScience Query: {question}",
            language="en",
            rng=rng,
        )
        opts = [(CANONICAL_ALPHA_62[i], f"opt_{str(lbl).lower()}", str(txt).strip()) for i, (lbl, txt) in enumerate(zip(labels, texts))]
        rec = bank_builder._make_record(
            rec_id=f"oss-qasc-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="multi_fact_science",
            context_text=ctx,
            instructions="Combine Reference Fact 1 and Reference Fact 2 to select the single supported answer.",
            question_id="qasc_choice",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_qasc_{raw.get('id', idx)}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "financial_news_topic":
        txt = str(raw.get("text", "")).strip()
        lbl = raw.get("label")
        if not txt or not isinstance(lbl, int) or not (0 <= lbl < len(FINANCIAL_TOPIC_LABELS)):
            return []
        ctx = _pack_context_envelope(
            f"Financial Dispatch Excerpt: {txt}\nClassification Rule: Assign the single exact primary financial news topic out of the {len(FINANCIAL_TOPIC_LABELS)} registered categories.",
            language="en",
            rng=rng,
        )
        opts = [(CANONICAL_ALPHA_62[i], k, d) for i, (k, d) in enumerate(FINANCIAL_TOPIC_LABELS)]
        rec = bank_builder._make_record(
            rec_id=f"oss-fintopic-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="financial_topic_20",
            context_text=ctx,
            instructions=f"Select the single matching topic out of the {len(FINANCIAL_TOPIC_LABELS)} financial news categories.",
            question_id="financial_topic",
            options=opts,
            target_index=lbl,
            split_group=f"oss_fintopic_{idx // 5}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "legallens_nli":
        premise = str(raw.get("premise", "")).strip()
        hyp = str(raw.get("hypothesis", "")).strip()
        act = str(raw.get("legal_act", "general")).strip()
        lbl_str = str(raw.get("label", "")).strip().lower()
        lbl_map = {
            "entailed": 0,
            "entailment": 0,
            "contradict": 1,
            "contradicted": 1,
            "contradiction": 1,
            "neutral": 2,
        }
        if not premise or not hyp or lbl_str not in lbl_map:
            return []
        ctx = _pack_context_envelope(
            f"Legal Act Domain: {act}\nPremise Document: {premise}\nCandidate Hypothesis: {hyp}",
            language="en",
            rng=rng,
        )
        opts = [
            ("A", "entailed", "Entailed — premise directly supports the hypothesis."),
            ("B", "contradicted", "Contradicted — premise conflicts with the hypothesis."),
            ("C", "neutral", "Neutral — premise neither confirms nor refutes the hypothesis."),
        ]
        rec = bank_builder._make_record(
            rec_id=f"oss-legallens-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="legal_nli",
            context_text=ctx,
            instructions="Classify whether the Legal Hypothesis is Entailed, Contradicted, or Neutral given the Premise.",
            question_id="legal_nli_verdict",
            options=opts,
            target_index=lbl_map[lbl_str],
            split_group=f"oss_legallens_{idx}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "tydiqa_contrast":
        import re as _re

        rid = str(raw.get("id", "")).strip()
        if rid.startswith("english-"):
            lang = "en"
            track = "track_a_oss_en"
            slice_name = "oss_tydiqa_contrast_en"
        elif rid.startswith("arabic-"):
            lang = "ar"
            track = "track_b_gcc_ar"
            slice_name = "oss_tydiqa_contrast_ar"
        else:
            return []

        title = str(raw.get("title", "")).strip()
        context = str(raw.get("context", "")).strip()
        question = str(raw.get("question", "")).strip()
        ans_obj = raw.get("answers") or {}
        ans_texts = list(ans_obj.get("text") or []) if isinstance(ans_obj, dict) else []
        if not context or not question or not ans_texts:
            return []
        ans_span = str(ans_texts[0]).strip()
        if len(ans_span) < 3 or ans_span not in context:
            return []

        # Split context into sentences preserving exact delimiters, locate sentence(s) holding ans_span
        sentences = [s for s in _re.split(r"(?<=[.!?؟])\s+", context) if s]
        kept_sents = [s for s in sentences if ans_span not in s]
        if len(kept_sents) == len(sentences) or len(kept_sents) < 1:
            return []
        stripped_context = " ".join(kept_sents).strip()
        if len(stripped_context) < 40 or ans_span in stripped_context:
            return []

        if lang == "ar":
            ctx_yes = _pack_context_envelope(f"الموضوع: {title}\nالنص المرجعي:\n{context}\nالسؤال: {question}", language="ar", rng=rng)
            ctx_no = _pack_context_envelope(f"الموضوع: {title}\nالنص المرجعي:\n{stripped_context}\nالسؤال: {question}", language="ar", rng=rng)
            opts = [("Y", "yes", "نعم — الإجابة متوفرة صراحةً في النص."), ("N", "no", "لا — النص يفتقر إلى المعلومة المطلوبة.")]
            inst = f"هل يمكن استخراج إجابة واضحة للسؤال ({question}) من النص المرجعي أعلاه؟"
        else:
            ctx_yes = _pack_context_envelope(f"Article: {title}\nReference Text:\n{context}\nQuestion: {question}", language="en", rng=rng)
            ctx_no = _pack_context_envelope(f"Article: {title}\nReference Text:\n{stripped_context}\nQuestion: {question}", language="en", rng=rng)
            opts = [("Y", "yes", "Yes — explicit answer span is supported by the text."), ("N", "no", "No — supporting sentence was removed or missing.")]
            inst = f"Does the Reference Text contain the information needed to answer '{question}'?"

        cid = f"oss-tydiqa-cf-{idx:06d}"
        sg = f"oss_tydiqa_{lang}_{idx}"
        r_yes = bank_builder._make_record(
            rec_id=f"oss-tydiqa-{lang}-{idx:06d}-a",
            track=track,
            slice_name=slice_name,
            source_family=entry.source_family,
            language=lang,
            primitive="noul",
            domain=f"tydiqa_contrast_{lang}",
            context_text=ctx_yes,
            instructions=inst,
            question_id="span_answerable",
            options=opts,
            target_index=0,
            split_group=sg,
            template_format=template_format,
            pair_role="contrast",
            contrast_pair_id=cid,
            contrast_variant="base",
            contrast_flip_type="tydiqa_sentence_removal",
        )
        r_no = bank_builder._make_record(
            rec_id=f"oss-tydiqa-{lang}-{idx:06d}-b",
            track=track,
            slice_name=slice_name,
            source_family=entry.source_family,
            language=lang,
            primitive="noul",
            domain=f"tydiqa_contrast_{lang}",
            context_text=ctx_no,
            instructions=inst,
            question_id="span_answerable",
            options=opts,
            target_index=1,
            split_group=sg,
            template_format=template_format,
            pair_role="contrast",
            contrast_pair_id=cid,
            contrast_variant="flipped",
            contrast_flip_type="tydiqa_sentence_removal",
        )
        r_yes.update(rec_base)
        r_no.update(rec_base)
        return [r_yes, r_no]

    if dataset_key == "oasst1_pref":
        parent_txt = str(raw.get("parent_text", "")).strip()
        lang = str(raw.get("lang", "en")).strip()
        lang = "ar" if lang == "ar" else "en"
        cands = list(raw.get("candidates") or [])
        if not parent_txt or not (2 <= len(cands) <= 4):
            return []
        # Identify rank==0 candidate before shuffling option order deterministically
        zero_idxs = [i for i, c in enumerate(cands) if c.get("rank") == 0]
        if len(zero_idxs) != 1:
            return []
        order = list(range(len(cands)))
        rng.shuffle(order)
        gold_idx = order.index(zero_idxs[0])

        cand_lines: List[str] = []
        opts: List[Tuple[str, str, str]] = []
        for pos, orig_i in enumerate(order):
            ctext = str(cands[orig_i].get("text", "")).strip()
            if not ctext:
                return []
            tok = CANONICAL_ALPHA_62[pos]
            snippet = ctext[:550].replace("\n", " ")
            cand_lines.append(f"[{tok}] {snippet}")
            opts.append((tok, f"candidate_{pos + 1}", snippet[:120]))

        if lang == "ar":
            ctx = _pack_context_envelope(
                f"طلب المستخدم:\n{parent_txt[:1500]}\n\nالاستجابات المرشحة:\n" + "\n".join(cand_lines),
                language="ar",
                rng=rng,
            )
            inst = f"اختر رقم الاستجابة الأعلى جودة ودقة حسب تفضيل المراجعين من بين {len(opts)} خيارات."
            track = "track_b_gcc_ar"
        else:
            ctx = _pack_context_envelope(
                f"User Prompt:\n{parent_txt[:1500]}\n\nCandidate Responses:\n" + "\n".join(cand_lines),
                language="en",
                rng=rng,
            )
            inst = f"Select the highest-ranked human-preferred response out of {len(opts)} candidates."
            track = "track_a_oss_en"

        rec = bank_builder._make_record(
            rec_id=f"oss-oasst1-{lang}-{idx:06d}",
            track=track,
            slice_name=f"oss_oasst1_pref_{lang}",
            source_family=entry.source_family,
            language=lang,
            primitive="choice",
            domain=f"human_pref_{lang}",
            context_text=ctx,
            instructions=inst,
            question_id="preferred_response",
            options=opts,
            target_index=gold_idx,
            split_group=f"oss_oasst1_{raw.get('parent_id', idx)}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "dbpedia_classes_k9_30":
        txt = str(raw.get("text", "")).strip()
        l1 = str(raw.get("l1", "")).strip()
        l2 = str(raw.get("l2", "")).strip()
        l1_pool = [str(x).strip() for x in (raw.get("_l1_labels") or []) if str(x).strip()]
        l2_groups = raw.get("_l2_groups") if isinstance(raw.get("_l2_groups"), dict) else {}
        l2_all = [str(x).strip() for x in (raw.get("_l2_all") or []) if str(x).strip()]
        if not txt or not l1 or not l2:
            return []

        use_l1 = (idx % 4 == 0) and len(l1_pool) == 9 and l1 in l1_pool
        if use_l1:
            chosen_labels = list(l1_pool)
            gold_label = l1
            level_tag = "l1_9"
        else:
            same_group = [str(x).strip() for x in l2_groups.get(l1, []) if str(x).strip()]
            if l1 == "Place" and len(same_group) == 16 and l2 in same_group and (idx % 3 != 0):
                chosen_labels = list(same_group)
                level_tag = "l2_place_16"
            elif l1 == "Agent" and len(same_group) == 30 and l2 in same_group and (idx % 5 == 0):
                chosen_labels = list(same_group)
                level_tag = "l2_agent_30"
            else:
                k_opts = (10, 11, 12, 13, 14, 15, 16, 12, 14, 22, 24, 28)
                target_k = k_opts[idx % len(k_opts)]
                siblings = [x for x in same_group if x != l2]
                rng.shuffle(siblings)
                others = [x for x in l2_all if x != l2 and x not in same_group]
                rng.shuffle(others)
                distractors = (siblings + others)[: max(8, target_k - 1)]
                chosen_labels = [l2] + distractors
                level_tag = f"l2_k{len(chosen_labels)}"
            gold_label = l2

        if len(chosen_labels) < 9 or gold_label not in chosen_labels:
            return []
        rng.shuffle(chosen_labels)
        target_idx = chosen_labels.index(gold_label)
        opts = [
            (
                CANONICAL_ALPHA_62[i],
                lbl.lower().replace(" ", "_"),
                lbl.replace("_", " "),
            )
            for i, lbl in enumerate(chosen_labels)
        ]
        ctx = _pack_context_envelope(
            f"Encyclopedia Entity Excerpt ({level_tag}):\n{txt[:3600]}\nTask Rule: Identify the single most accurate semantic entity class from the {len(opts)} candidates listed below.",
            language="en",
            rng=rng,
        )
        rec = bank_builder._make_record(
            rec_id=f"oss-dbpedia-sp-{idx:06d}",
            track="track_a_oss_en",
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language="en",
            primitive="choice",
            domain="ontology_classification",
            context_text=ctx,
            instructions=f"Select the single matching entity class out of {len(opts)} ontology options.",
            question_id="entity_class",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_dbpedia_{idx // 5}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key in ("banking77_singlepass", "massive_singlepass"):
        is_massive = dataset_key == "massive_singlepass"
        txt = str(raw.get("text") or raw.get("utt") or "").strip()
        raw_lang = str(raw.get("lang") or raw.get("locale") or "en").lower()
        lang = "ar" if (is_massive and raw_lang.startswith("ar")) else "en"
        pool = [str(x).strip() for x in (raw.get("_candidate_pool") or label_names or []) if str(x).strip()]
        gold_name = str(raw.get("label_text") or "").strip()
        if not gold_name:
            raw_lbl = raw.get("label") if "label" in raw else raw.get("intent")
            if isinstance(raw_lbl, int) and label_names and 0 <= raw_lbl < len(label_names):
                gold_name = str(label_names[raw_lbl]).strip()
            elif isinstance(raw_lbl, str):
                if raw_lbl.isdigit() and label_names and 0 <= int(raw_lbl) < len(label_names):
                    gold_name = str(label_names[int(raw_lbl)]).strip()
                elif raw_lbl in pool:
                    gold_name = raw_lbl
        if not txt or not gold_name or gold_name not in pool or len(pool) < 9:
            return []

        target_k = SINGLEPASS_K_SCHEDULE[idx % len(SINGLEPASS_K_SCHEDULE)]
        target_k = min(target_k, len(pool))
        prefix = gold_name.split("_", 1)[0]
        hard_negs = [c for c in pool if c != gold_name and c.split("_", 1)[0] == prefix]
        other_negs = [c for c in pool if c != gold_name and c not in hard_negs]
        rng.shuffle(hard_negs)
        rng.shuffle(other_negs)
        chosen_labels = [gold_name] + (hard_negs + other_negs)[: target_k - 1]
        rng.shuffle(chosen_labels)
        target_idx = chosen_labels.index(gold_name)
        opts = [(CANONICAL_ALPHA_62[i], name, name.replace("_", " ")) for i, name in enumerate(chosen_labels)]

        if lang == "ar":
            ctx = _pack_context_envelope(
                f"طلب المستخدم الوارد ({dataset_key}): «{txt}»\nالمطلوب: تحديد فئة النية التشغيلية الدقيقة لهذا الطلب من بين {len(opts)} مسارات معتمدة.",
                language="ar",
                rng=rng,
            )
            inst = f"اختر فئة النية الوحيدة المطابقة للطلب من بين {len(opts)} خيارات."
            track = "track_b_gcc_ar"
        else:
            ctx = _pack_context_envelope(
                f"User Request Utterance ({dataset_key}, single-pass K={len(opts)}): \"{txt}\"\nRouting Rule: Map this request strictly to its exact primary intent from the {len(opts)} listed options.",
                language="en",
                rng=rng,
            )
            inst = f"Select the exact intent category out of {len(opts)} single-pass options."
            track = "track_a_oss_en"

        rec = bank_builder._make_record(
            rec_id=f"oss-{dataset_key}-{lang}-{idx:06d}",
            track=track,
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language=lang,
            primitive="choice",
            domain=f"{dataset_key}_singlepass",
            context_text=ctx,
            instructions=inst,
            question_id="intent_singlepass",
            options=opts,
            target_index=target_idx,
            split_group=f"oss_{dataset_key}_{lang}_{idx // 4}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    if dataset_key == "oasst1_score":
        parent_txt = str(raw.get("parent_text", "")).strip()
        reply_txt = str(raw.get("reply_text") or raw.get("text") or "").strip()
        lang = "ar" if str(raw.get("lang", "en")).strip() == "ar" else "en"
        quality_val = raw.get("quality")
        if quality_val is None:
            quality_val = extract_oasst1_quality_value(raw.get("labels"))
        if not parent_txt or not reply_txt or quality_val is None:
            return []
        grade = map_oasst1_quality_to_ordinal(float(quality_val))
        if lang == "ar":
            ctx = _pack_context_envelope(
                f"[سؤال المستخدم]\n{parent_txt[:1400]}\n\n[استجابة المساعد قيد التقييم]\n{reply_txt[:2200]}",
                language="ar",
                rng=rng,
            )
            inst = "قيّم جودة ودقة وفائدة استجابة المساعد أعلاه وفق مقياس مراجعة الاستجابات من 1 إلى 5."
            opts = [
                ("1", "1", "المستوى 1 — ضعيفة جداً أو خارج الموضوع أو تحتوي أخطاء جوهرية"),
                ("2", "2", "المستوى 2 — ناقصة أو غامضة وتغفل تفاصيل أساسية"),
                ("3", "3", "المستوى 3 — مقبولة وتجيب جزئياً مع حاجة لتحسين الوضوح"),
                ("4", "4", "المستوى 4 — جيدة جداً وواضحة ومفيدة للطلب"),
                ("5", "5", "المستوى 5 — ممتازة وشاملة ودقيقة ومنظمة بأعلى جودة"),
            ]
            track = "track_b_gcc_ar"
        else:
            ctx = _pack_context_envelope(
                f"[User Request]\n{parent_txt[:1400]}\n\n[Assistant Response Under Review]\n{reply_txt[:2200]}",
                language="en",
                rng=rng,
            )
            inst = "Rate the overall helpfulness, accuracy, clarity, and completeness of this assistant response from 1 to 5."
            opts = [
                ("1", "1", "Level 1 — Unhelpful, off-task, or contains major errors"),
                ("2", "2", "Level 2 — Weak or incomplete answer missing core points"),
                ("3", "3", "Level 3 — Acceptable answer covering basics with noticeable gaps"),
                ("4", "4", "Level 4 — Strong, clear, well-structured helpful response"),
                ("5", "5", "Level 5 — Exceptional, thorough, accurate, exemplary response"),
            ]
            track = "track_a_oss_en"
        rec = bank_builder._make_record(
            rec_id=f"oss-oasst1-score-{lang}-{idx:06d}",
            track=track,
            slice_name=entry.source_family,
            source_family=entry.source_family,
            language=lang,
            primitive="score",
            domain="human_response_quality",
            context_text=ctx,
            instructions=inst,
            question_id="response_quality",
            options=opts,
            target_index=grade - 1,
            split_group=f"oss_oasst1_score_{raw.get('parent_id', idx)}",
            template_format=template_format,
        )
        rec.update(rec_base)
        return [rec]

    return []


def extract_oasst1_quality_value(labels_obj: Any) -> Optional[float]:
    """Extract normalized human `quality` rating in [0, 1] from OpenAssistant/oasst1 labels dict."""
    if not isinstance(labels_obj, dict):
        return None
    names = labels_obj.get("name")
    values = labels_obj.get("value")
    if not isinstance(names, list) or not isinstance(values, list) or len(names) != len(values):
        return None
    label_map: Dict[str, float] = {}
    for n, v in zip(names, values):
        if isinstance(n, str) and isinstance(v, (int, float)):
            label_map[n] = float(v)
    if label_map.get("spam", 0.0) > 0.35 or label_map.get("fails_task", 0.0) > 0.50:
        if "quality" not in label_map:
            return None
    q = label_map.get("quality")
    if q is None or not (0.0 <= q <= 1.0):
        return None
    return q


def map_oasst1_quality_to_ordinal(quality: float) -> int:
    """Monotonically bin continuous oasst1 human quality score in [0, 1] into ordinal 1..5."""
    if quality < 0.25:
        return 1
    if quality < 0.45:
        return 2
    if quality < 0.65:
        return 3
    if quality < 0.85:
        return 4
    return 5


def fetch_and_normalize_oss_datasets(
    *,
    dataset_keys: Sequence[str],
    out_path: Path,
    manifest_out: Optional[Path] = None,
    max_per_dataset: int = 12000,
    template_format: str = "raw",
    seed: int = 20261125,
    skip_live_license_check: bool = False,
) -> Dict[str, Any]:
    """Fetch selected permissive OSS datasets via HF `datasets`, verify licenses, and run the 3-layer firewall."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Hugging Face `datasets` library is required to download remote OSS datasets.") from exc

    candidates: List[Dict[str, Any]] = []
    verified_sources: List[Dict[str, Any]] = []

    for key in dataset_keys:
        if key not in VERIFIED_PERMISSIVE_OSS_CATALOG:
            raise ValueError(f"Unknown dataset key '{key}' (available: {sorted(VERIFIED_PERMISSIVE_OSS_CATALOG)})")
        entry = VERIFIED_PERMISSIVE_OSS_CATALOG[key]
        if not skip_live_license_check:
            verified_sources.append(verify_hf_dataset_license(entry))
        else:
            errs = verify_oss_source_entry(
                repo_id=entry.repo_id,
                license_expr=entry.declared_license,
                source_family=entry.source_family,
            )
            if errs:
                raise ValueError(str(errs))

        dataset_idx = 0
        for cfg in entry.configs:
            ld_kwargs: Dict[str, Any] = {"split": entry.split}
            try:
                ds = load_dataset(entry.repo_id, cfg, **ld_kwargs)
            except ValueError:
                if cfg in ("default", "qasper"):
                    ds = load_dataset(entry.repo_id, **ld_kwargs)
                else:
                    raise

            def _admit_clean(normalized: List[Dict[str, Any]]) -> bool:
                if not normalized:
                    return False
                clean_norm = [
                    r
                    for r in normalized
                    if not sv.MACHINE_PATH_RE.search(str(r.get("prompt", "")))
                    and not sv.MACHINE_PATH_RE.search(str(r.get("context_text", "")))
                ]
                if not clean_norm or (isinstance(clean_norm[0].get("contrast_pair_id"), str) and len(clean_norm) != len(normalized)):
                    return False
                candidates.extend(clean_norm)
                return True

            if key == "oasst1_pref":
                # Build parent_id -> text and grouped ranked assistant replies
                msg_text: Dict[str, str] = {}
                msg_lang: Dict[str, str] = {}
                grouped_replies: Dict[str, List[Dict[str, Any]]] = {}
                for row in ds:
                    mid = str(row.get("message_id", ""))
                    txt = str(row.get("text", ""))
                    if mid and txt:
                        msg_text[mid] = txt
                        msg_lang[mid] = str(row.get("lang", "en"))
                    if (
                        row.get("role") == "assistant"
                        and not row.get("deleted", False)
                        and row.get("review_result") is True
                        and not row.get("synthetic", False)
                        and row.get("rank") is not None
                        and str(row.get("lang", "")) in ("en", "ar")
                    ):
                        pid = str(row.get("parent_id", ""))
                        if pid:
                            grouped_replies.setdefault(pid, []).append(
                                {"text": txt, "rank": int(row["rank"]), "lang": str(row.get("lang"))}
                            )
                taken_en = 0
                taken_ar = 0
                for pid, replies in grouped_replies.items():
                    if pid not in msg_text or len(replies) < 2:
                        continue
                    ranks = {r["rank"] for r in replies}
                    if 0 not in ranks:
                        continue
                    # Ensure unique rank 0 winner + distinct non-zero runners-up
                    best = next(r for r in replies if r["rank"] == 0)
                    others = [r for r in replies if r["rank"] != 0][:3]
                    if not others:
                        continue
                    lang = best["lang"]
                    if lang == "en" and taken_en >= max_per_dataset:
                        continue
                    if lang == "ar" and taken_ar >= max_per_dataset:
                        continue
                    cur_idx = dataset_idx
                    dataset_idx += 1
                    normalized = normalize_oss_row(
                        key,
                        {"parent_id": pid, "parent_text": msg_text[pid], "lang": lang, "candidates": [best] + others},
                        idx=cur_idx,
                        template_format=template_format,
                        seed=seed,
                    )
                    if normalized:
                        clean_norm = [
                            r
                            for r in normalized
                            if not sv.MACHINE_PATH_RE.search(str(r.get("prompt", "")))
                            and not sv.MACHINE_PATH_RE.search(str(r.get("context_text", "")))
                        ]
                        if not clean_norm or (isinstance(clean_norm[0].get("contrast_pair_id"), str) and len(clean_norm) != len(normalized)):
                            continue
                        candidates.extend(clean_norm)
                        if lang == "ar":
                            taken_ar += len(clean_norm)
                        else:
                            taken_en += len(clean_norm)
                continue

            if key == "oasst1_score":
                msg_text_s: Dict[str, str] = {}
                binned_en: Dict[int, List[Dict[str, Any]]] = {g: [] for g in range(1, 6)}
                all_ar_s: List[Dict[str, Any]] = []
                for row in ds:
                    mid = str(row.get("message_id", ""))
                    txt = str(row.get("text", ""))
                    if mid and txt:
                        msg_text_s[mid] = txt
                    if (
                        row.get("role") == "assistant"
                        and not row.get("deleted", False)
                        and row.get("review_result") is True
                        and not row.get("synthetic", False)
                        and str(row.get("lang", "")) in ("en", "ar")
                    ):
                        q_val = extract_oasst1_quality_value(row.get("labels"))
                        pid = str(row.get("parent_id", ""))
                        if q_val is not None and pid:
                            item_s = {
                                "parent_id": pid,
                                "reply_text": txt,
                                "lang": str(row.get("lang")),
                                "quality": q_val,
                            }
                            if item_s["lang"] == "ar":
                                all_ar_s.append(item_s)
                            else:
                                binned_en[map_oasst1_quality_to_ordinal(q_val)].append(item_s)

                s_rng = random.Random(seed + 91)
                per_grade_cap = min(min(len(binned_en[g]) for g in range(1, 6)), max(1, min(3500, max_per_dataset) // 5))
                selected_s: List[Dict[str, Any]] = []
                for g in range(1, 6):
                    pool_g = [dict(x, parent_text=msg_text_s.get(x["parent_id"], "")) for x in binned_en[g] if x["parent_id"] in msg_text_s]
                    s_rng.shuffle(pool_g)
                    selected_s.extend(pool_g[:per_grade_cap])
                for x in all_ar_s:
                    if x["parent_id"] in msg_text_s:
                        selected_s.append(dict(x, parent_text=msg_text_s[x["parent_id"]]))
                for x in selected_s:
                    cur_idx = dataset_idx
                    dataset_idx += 1
                    normalized = normalize_oss_row(key, x, idx=cur_idx, template_format=template_format, seed=seed)
                    _admit_clean(normalized)
                continue

            if key == "dbpedia_classes_k9_30":
                l1_set = sorted({str(r.get("l1", "")).strip() for r in ds if str(r.get("l1", "")).strip()})
                l2_groups_map: Dict[str, List[str]] = {}
                for r in ds:
                    l1_v = str(r.get("l1", "")).strip()
                    l2_v = str(r.get("l2", "")).strip()
                    if l1_v and l2_v:
                        l2_groups_map.setdefault(l1_v, []).append(l2_v)
                l2_groups_sorted = {k: sorted(set(v)) for k, v in l2_groups_map.items()}
                l2_all_sorted = sorted({x for vals in l2_groups_sorted.values() for x in vals})
                d_rng = random.Random(seed + 131)
                idxs = list(range(len(ds)))
                d_rng.shuffle(idxs)
                taken_db = 0
                db_cap = min(max_per_dataset, len(idxs))
                for raw_i in idxs:
                    if taken_db >= db_cap:
                        break
                    rdict = dict(ds[raw_i])
                    rdict["_l1_labels"] = l1_set
                    rdict["_l2_groups"] = l2_groups_sorted
                    rdict["_l2_all"] = l2_all_sorted
                    cur_idx = dataset_idx
                    dataset_idx += 1
                    normalized = normalize_oss_row(key, rdict, idx=cur_idx, template_format=template_format, seed=seed)
                    if _admit_clean(normalized):
                        taken_db += 1
                continue

            if key in ("banking77_singlepass", "massive_singlepass"):
                pool_field = "label_text"
                pool_vals = sorted({str(r.get(pool_field, "")).strip() for r in ds if str(r.get(pool_field, "")).strip()})
                m_rng = random.Random(seed + (211 if key == "banking77_singlepass" else 223) + len(cfg))
                idxs = list(range(len(ds)))
                m_rng.shuffle(idxs)
                sp_cap = min(max_per_dataset, len(idxs))
                taken_sp = 0
                for raw_i in idxs:
                    if taken_sp >= sp_cap:
                        break
                    rdict = dict(ds[raw_i])
                    rdict["_candidate_pool"] = pool_vals
                    cur_idx = dataset_idx
                    dataset_idx += 1
                    normalized = normalize_oss_row(key, rdict, idx=cur_idx, label_names=pool_vals, template_format=template_format, seed=seed)
                    if _admit_clean(normalized):
                        taken_sp += 1
                continue

            label_names: Optional[Sequence[str]] = None
            if hasattr(ds, "features"):
                for fname in ("intent", "label"):
                    feat = ds.features.get(fname)
                    if feat is not None and hasattr(feat, "names"):
                        label_names = list(feat.names)
                        break

            taken = 0
            cfg_cap = BIGBENCH_CONFIG_CAPS.get(cfg, 3000) if key == "bigbench" else max_per_dataset
            tydi_en = 0
            tydi_ar = 0
            for row in ds:
                if taken >= cfg_cap:
                    break
                row_dict = dict(row)
                if key == "bigbench":
                    row_dict["_bigbench_config"] = cfg
                elif key == "tydiqa_contrast":
                    rid = str(row_dict.get("id", ""))
                    if rid.startswith("english-"):
                        if tydi_en >= 3500:
                            continue
                    elif rid.startswith("arabic-"):
                        if tydi_ar >= 3500:
                            if tydi_en >= 3500:
                                break
                            continue
                    else:
                        continue
                cur_idx = dataset_idx
                dataset_idx += 1
                normalized = normalize_oss_row(
                    key,
                    row_dict,
                    idx=cur_idx,
                    label_names=label_names,
                    template_format=template_format,
                    seed=seed,
                )
                if normalized:
                    clean_norm = [
                        r
                        for r in normalized
                        if not sv.MACHINE_PATH_RE.search(str(r.get("prompt", "")))
                        and not sv.MACHINE_PATH_RE.search(str(r.get("context_text", "")))
                    ]
                    if not clean_norm or (isinstance(clean_norm[0].get("contrast_pair_id"), str) and len(clean_norm) != len(normalized)):
                        continue
                    candidates.extend(clean_norm)
                    taken += 1
                    if key == "tydiqa_contrast":
                        if str(row_dict.get("id", "")).startswith("arabic-"):
                            tydi_ar += 1
                        else:
                            tydi_en += 1

    eval_suites, lockfile_path = fw.discover_default_eval_suites(Path.cwd())
    kept, audit = fw.run_dedup_firewall(
        candidates,
        eval_dirs=eval_suites,
        lockfile_path=lockfile_path,
        mode="filter",
    )
    # Remove orphaned counterfactual half-pairs if firewall dropped one sibling
    cid_counts: Dict[str, int] = {}
    for rec in kept:
        cid = rec.get("contrast_pair_id")
        if isinstance(cid, str) and cid:
            cid_counts[cid] = cid_counts.get(cid, 0) + 1
    kept = [
        rec
        for rec in kept
        if not isinstance(rec.get("contrast_pair_id"), str) or cid_counts.get(rec["contrast_pair_id"], 0) == 2
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in kept:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    corpus_sha = fw.sha256_file(out_path)
    Path(f"{out_path}.sha256").write_text(f"{corpus_sha}  {out_path.name}\n", encoding="utf-8")
    manifest = {
        "schemaVersion": 1,
        "datasetKeys": list(dataset_keys),
        "verifiedSources": verified_sources,
        "totalKept": len(kept),
        "corpusSha256": corpus_sha,
        "firewallAudit": audit,
    }
    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        m_sha = fw.sha256_file(manifest_out)
        Path(f"{manifest_out}.sha256").write_text(f"{m_sha}  {manifest_out.name}\n", encoding="utf-8")
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch & normalize permissive non-PRC OSS datasets for Wave 3.2.")
    parser.add_argument("--list-catalog", action="store_true", help="Print verified permissive OSS catalog and exit")
    parser.add_argument("--datasets", nargs="+", default=["openbookqa", "pubmedqa", "banking77", "social_i_qa"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--max-per-dataset", type=int, default=12000)
    parser.add_argument("--prompt-template", choices=("raw", "chatml", "gemma_turn", "k2_horizon"), default="raw")
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args(argv)

    if args.list_catalog:
        catalog = {
            k: {
                "repoId": v.repo_id,
                "declaredLicense": v.declared_license,
                "sourceFamily": v.source_family,
                "languages": list(v.languages),
                "defaultRadixBase": v.default_radix_base,
                "description": v.description,
            }
            for k, v in VERIFIED_PERMISSIVE_OSS_CATALOG.items()
        }
        print(json.dumps({"catalog": catalog}, indent=2))
        return 0

    if args.out is None:
        print("--out is required unless --list-catalog is specified.", file=sys.stderr)
        return 2

    manifest = fetch_and_normalize_oss_datasets(
        dataset_keys=args.datasets,
        out_path=args.out,
        manifest_out=args.manifest,
        max_per_dataset=args.max_per_dataset,
        template_format=args.prompt_template,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
