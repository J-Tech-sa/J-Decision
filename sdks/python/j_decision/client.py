"""Zero-dependency HTTP/UDS client for J-Decision POST /v1/systemone."""

from __future__ import annotations

import asyncio
import datetime
import email.utils
import http.client
import ipaddress
import json
import math
import queue
import re
import socket
import ssl
import threading
import time
import urllib.parse
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence, TypedDict

_MDNS_LOCAL_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*\.local$",
    re.IGNORECASE,
)

_COMPOSE_SERVICE_HOST_RE = re.compile(
    r"^(?!\d+$)(?!0x[0-9a-f]+$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$",
    re.IGNORECASE,
)

_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
_PERMITTED_SINGLE_LABEL_LAN_SUFFIXES = frozenset(
    {"svc", "local", "internal", "lan", "corp", "intranet", "private", "home", "cluster"}
)
_PUBLIC_SECOND_LEVEL_CCTLD_PREFIXES = frozenset(
    {"com", "co", "org", "net", "gov", "edu", "ac", "mil", "sch"}
)

DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024

_RFC7230_TOKEN_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
# Reject all C0 control characters except HTAB (\x09) and reject DEL (\x7f) in header values
_FORBIDDEN_HEADER_VALUE_RE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
# Reject all C0 control characters (including HTAB \x09) and DEL (\x7f) in API keys and paths
_FORBIDDEN_API_KEY_RE = re.compile(r"[\x00-\x1f\x7f]")
_FORBIDDEN_REQUEST_PATH_RE = re.compile(r"[\x00-\x1f\x7f\s]")
_FORBIDDEN_HEADER_NAMES = frozenset(
    {
        "host",
        "content-length",
        "connection",
        "content-type",
        "transfer-encoding",
        "te",
        "upgrade",
    }
)


def _is_forbidden_custom_header(lower_name: str) -> bool:
    return lower_name in _FORBIDDEN_HEADER_NAMES or lower_name.startswith("proxy-")


_RFC1918_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)

_IPV6_EC2_IMDS_NETWORK = ipaddress.IPv6Network("fd00:ec2::/32")
_IPV6_ULA_NETWORK = ipaddress.IPv6Network("fc00::/7")


class WanEgressForbiddenError(ValueError):
    """Raised when a configured endpoint attempts non-local WAN egress or link-local SSRF."""

    code = "ERR_WAN_EGRESS_FORBIDDEN"

    def __init__(self, host: str, message: str | None = None) -> None:
        self.host = host
        super().__init__(
            message
            or (
                "Outbound WAN egress is forbidden by default (PDPL Article 29 residency guard); "
                f'rejected host "{host}". Use a local UDS socket or loopback address (127.0.0.1, localhost, ::1).'
            )
        )


class JDecisionError(RuntimeError):
    """Base error class for J-Decision SDK runtime and HTTP failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ERR_J_DECISION",
        status_code: int | None = None,
        retryable: bool = False,
        message_ar: str | None = None,
        path: str | None = None,
        body: str = "",
        retry_after_s: float | None = None,
    ) -> None:
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.message_ar = message_ar
        self.path = path
        self.body = body
        self.retry_after_s = retry_after_s
        super().__init__(message)


class ResponseTooLargeError(JDecisionError):
    """Raised when an upstream response exceeds max_response_bytes."""

    code = "ERR_RESPONSE_TOO_LARGE"

    def __init__(self, path: str, observed_bytes: int, limit_bytes: int) -> None:
        self.observed_bytes = observed_bytes
        self.limit_bytes = limit_bytes
        super().__init__(
            f"Response on {path} exceeded max_response_bytes ({observed_bytes} > {limit_bytes}).",
            code="ERR_RESPONSE_TOO_LARGE",
            retryable=False,
            path=path,
        )


class JDecisionHttpError(JDecisionError):
    """Raised when the local /v1/systemone server returns a non-2xx HTTP status."""

    def __init__(
        self,
        status_code: int,
        path: str,
        body: str,
        code: str | None = None,
        *,
        message_ar: str | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        preview = body[:240] + ("..." if len(body) > 240 else "")
        retryable = status_code in (429, 503, 504)
        super().__init__(
            f"J-Decision HTTP {status_code} on {path}: {preview or '(empty body)'}",
            code=code or "ERR_SYSTEMONE_HTTP",
            status_code=status_code,
            retryable=retryable,
            message_ar=message_ar,
            path=path,
            body=body,
            retry_after_s=retry_after_s,
        )


class NoulQuestionSpec(TypedDict, total=False):
    """TypedDict schema for binary (`noul` / `boolean`) questions."""

    type: Literal["noul", "boolean"]
    instructions: str
    positiveLabel: str
    negativeLabel: str
    complementInstructions: str
    yesLabel: str
    noLabel: str


class ChoiceQuestionSpec(TypedDict, total=False):
    """TypedDict schema for multi-class (`choice`) questions."""

    type: Literal["choice"]
    instructions: str
    options: Mapping[str, str]


class ScoreQuestionSpec(TypedDict, total=False):
    """TypedDict schema for ordinal (`score`) questions."""

    type: Literal["score"]
    instructions: str
    levels: Sequence[int | float]
    levelDescriptions: Mapping[str, str]


class DecisionContextPayload(TypedDict, total=False):
    """TypedDict schema for structured decision context payloads."""

    text: str
    domain: str
    language: Literal["en", "ar"]
    embedding: Sequence[float]
    featureSource: str
    metadata: Mapping[str, str | int | float | bool]


class BatchEvaluateItem(TypedDict, total=False):
    """TypedDict schema for an individual item passed to `evaluate_batch()`."""

    context: str | DecisionContextPayload | Mapping[str, Any]
    questions: Mapping[str, Mapping[str, Any]]
    domain: str
    language: Literal["en", "ar"]
    embedding: Sequence[float]
    feature_source: str
    metadata: Mapping[str, str | int | float | bool]
    high_assurance: bool | Mapping[str, Any]
    cot_policy: CotPolicy | Mapping[str, Any]
    conformal_alpha: float
    radix_base: int
    evaluate_complement: bool
    permutation_seed: int


def noul_question(
    instructions: str,
    *,
    positive_label: str | None = None,
    negative_label: str | None = None,
    complement_instructions: str | None = None,
    yes_label: str | None = None,
    no_label: str | None = None,
) -> NoulQuestionSpec:
    """Builds a typed binary (`noul`) question dictionary."""
    if yes_label is not None:
        if positive_label is not None and yes_label != positive_label:
            raise ValueError("Cannot specify conflicting 'yes_label' and 'positive_label'.")
        warnings.warn(
            "noul_question(yes_label=...) is deprecated; use positive_label=... instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        positive_label = yes_label
    if no_label is not None:
        if negative_label is not None and no_label != negative_label:
            raise ValueError("Cannot specify conflicting 'no_label' and 'negative_label'.")
        warnings.warn(
            "noul_question(no_label=...) is deprecated; use negative_label=... instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        negative_label = no_label
    spec: NoulQuestionSpec = {"type": "noul", "instructions": instructions}
    if positive_label is not None:
        spec["positiveLabel"] = positive_label
    if negative_label is not None:
        spec["negativeLabel"] = negative_label
    if complement_instructions is not None:
        spec["complementInstructions"] = complement_instructions
    return spec


def choice_question(instructions: str, options: Mapping[str, str]) -> ChoiceQuestionSpec:
    """Builds a typed multi-class (`choice`) question dictionary."""
    return {"type": "choice", "instructions": instructions, "options": dict(options)}


def score_question(
    instructions: str,
    *,
    levels: Sequence[int | float] | None = None,
    level_descriptions: Mapping[str, str] | None = None,
) -> ScoreQuestionSpec:
    """Builds a typed ordinal (`score`) question dictionary."""
    spec: ScoreQuestionSpec = {"type": "score", "instructions": instructions}
    if levels is not None:
        spec["levels"] = list(levels)
    if level_descriptions is not None:
        spec["levelDescriptions"] = {str(k): str(v) for k, v in level_descriptions.items()}
    return spec


@dataclass(frozen=True)
class BatchItemResult:
    index: int
    ok: bool
    verdict: DecisionVerdict | None = None
    status_code: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_message_ar: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchEvaluationResult:
    id: str
    model: str
    results: list[BatchItemResult]
    raw: dict[str, Any]


@dataclass(frozen=True)
class CotPolicy:
    """Opt-in System-2 Chain-of-Thought escalation policy."""

    mode: Literal["off", "selective", "always"] = "off"
    max_thought_tokens: int | None = None
    latency_budget_ms: float | None = None
    require_conformal_ambiguity: bool | None = None
    cot_trigger: Literal["conformal", "confidence_threshold"] | None = None
    cot_confidence_threshold: float | None = None
    brevity_profile: Literal["concise", "standard"] | None = None

    def to_payload(self) -> dict[str, Any]:
        if self.mode not in ("off", "selective", "always"):
            raise ValueError(f'cot_policy.mode must be "off", "selective", or "always", got "{self.mode}".')
        out: dict[str, Any] = {"mode": self.mode}
        if self.max_thought_tokens is not None:
            if isinstance(self.max_thought_tokens, bool) or not isinstance(self.max_thought_tokens, int):
                raise ValueError("cot_policy.max_thought_tokens must be an integer.")
            if self.max_thought_tokens < 16 or self.max_thought_tokens > 2048:
                raise ValueError(
                    f"cot_policy.max_thought_tokens must be in [16, 2048], got {self.max_thought_tokens}."
                )
            out["maxThoughtTokens"] = int(self.max_thought_tokens)
        if self.latency_budget_ms is not None:
            if (
                isinstance(self.latency_budget_ms, bool)
                or not isinstance(self.latency_budget_ms, (int, float))
                or not math.isfinite(self.latency_budget_ms)
                or self.latency_budget_ms <= 0
            ):
                raise ValueError("cot_policy.latency_budget_ms must be finite and > 0.")
            out["latencyBudgetMs"] = float(self.latency_budget_ms)
        if self.require_conformal_ambiguity is not None:
            out["requireConformalAmbiguity"] = bool(self.require_conformal_ambiguity)
        if self.cot_trigger is not None:
            if self.cot_trigger not in ("conformal", "confidence_threshold"):
                raise ValueError(
                    f'cot_policy.cot_trigger must be "conformal" or "confidence_threshold", got "{self.cot_trigger}".'
                )
            out["cotTrigger"] = self.cot_trigger
        if self.cot_confidence_threshold is not None:
            if (
                isinstance(self.cot_confidence_threshold, bool)
                or not isinstance(self.cot_confidence_threshold, (int, float))
                or not math.isfinite(self.cot_confidence_threshold)
                or self.cot_confidence_threshold <= 0.0
                or self.cot_confidence_threshold > 1.0
            ):
                raise ValueError("cot_policy.cot_confidence_threshold must be in (0, 1].")
            out["cotConfidenceThreshold"] = float(self.cot_confidence_threshold)
        if self.brevity_profile is not None:
            if self.brevity_profile not in ("concise", "standard"):
                raise ValueError(
                    f'cot_policy.brevity_profile must be "concise" or "standard", got "{self.brevity_profile}".'
                )
            out["brevityProfile"] = self.brevity_profile
        return out


@dataclass(frozen=True)
class RiskGateDecision:
    action: Literal["allow", "stepUp", "deny"] | str
    reason_code: str
    recommended_escalation: str
    reason: str
    flagged_questions: list[str]
    raw: dict[str, Any]


@dataclass(frozen=True)
class QuestionAnswer:
    question_id: str
    question_type: str
    status: str
    top_option: str
    confidence: float
    probabilities: dict[str, float]
    raw_probabilities: dict[str, float]
    conformal_set: list[str]
    is_singleton: bool
    abstained: bool
    resolution_path: str | None
    abstention_reason: str | None
    schema_hash: str
    raw: dict[str, Any]
    debiased_logits: dict[str, float] = field(default_factory=dict)
    temperature_used: float | None = None
    nonconformity_cut: float | None = None
    cot_applied: bool | None = None
    thought_tokens: int | None = None
    cot_hit_cap: bool | None = None
    deterministic_rule_id: str | None = None
    deterministic_rule_mode: str | None = None
    stage0_confidence: float | None = None
    stage0_embedder_mode: str | None = None
    expected_score: float | None = None
    ordinal_interval: tuple[float, float] | None = None
    top_numeric_level: float | None = None
    singleton_confidence_threshold: float | None = None
    deterministic_reason: str | None = None
    stage0_latency_ms: float | None = None
    coherence: dict[str, Any] | None = None
    high_assurance: dict[str, Any] | None = None
    conformal_applied: bool | None = None


@dataclass(frozen=True)
class OodSummary:
    checked: bool
    abstained: bool
    distance: float
    threshold_tau: float
    gamma: float
    feature_source: str | None
    trap_sphere_triggered: bool
    trap_sphere_id: str | None
    raw: dict[str, Any]
    nearest_prototype_index: int | None = None
    language_used: str | None = None
    trap_sphere_distance: float | None = None
    trap_sphere_radius: float | None = None


@dataclass(frozen=True)
class TurnReceipt:
    receipt_version: int
    model_id: str
    language: str
    output_tokens: int
    wan_egress_bytes: int
    prompt_tokens: int
    latency_ms: float
    execution_path: str | None
    receipt_sha256: str
    raw: dict[str, Any]
    thought_tokens: int | None = None
    cot_hit_cap: bool | None = None
    cot_budget_exceeded: bool | None = None
    calibrator_sha256: str | None = None
    cot_calibrator_sha256: str | None = None
    conformal_sha256: str | None = None
    cot_conformal_sha256: str | None = None
    singleton_confidence_threshold: float | None = None
    ood_index_sha256: str | None = None
    model_latency_ms: float | None = None
    prior_cache_hits: int | None = None
    prior_cache_misses: int | None = None
    high_assurance_applied: bool | None = None
    high_assurance_branches: int | None = None
    question_hashes: dict[str, str] = field(default_factory=dict)
    layer0_matched_questions: dict[str, str] = field(default_factory=dict)
    stage0_matched_questions: dict[str, dict[str, Any]] = field(default_factory=dict)
    provenance_attestation: str | None = None
    resolved_license: str | None = None
    warnings: list[str] = field(default_factory=list)
    cot_scope_status: str | None = None
    request_context_sha256: str | None = None
    timestamp_iso: str | None = None
    actor_id: str | None = None
    conformal_applied: bool | None = None


@dataclass(frozen=True)
class DecisionVerdict:
    status: str
    abstained: bool
    escalation_reason: str | None
    language: str
    answers: dict[str, QuestionAnswer]
    ood: OodSummary
    receipt: TurnReceipt
    gate: RiskGateDecision | None
    raw: dict[str, Any]


def _is_allowed_resolved_ip(ip_text: str, allow_lan: bool) -> bool:
    bare = ip_text.split("%", 1)[0].strip()
    if bare.startswith("[") and bare.endswith("]"):
        bare = bare[1:-1]
    try:
        ip = ipaddress.ip_address(bare)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_unspecified or ip.is_link_local:
        return False
    if ip.is_loopback:
        return True
    if allow_lan and isinstance(ip, ipaddress.IPv4Address):
        return any(ip in net for net in _RFC1918_NETWORKS)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _IPV6_EC2_IMDS_NETWORK:
            return False
        if allow_lan:
            return ip in _IPV6_ULA_NETWORK
    return False


def validate_allowed_lan_domains(
    allowed_lan_domains: Sequence[str] | None,
) -> tuple[str, ...]:
    """Validates and normalizes suffix-only private LAN DNS allowlists (e.g. `.svc`, `.svc.cluster.local`, `.bank.internal`).

    Rejects wildcards (`*`), missing leading dots, invalid DNS labels, bare public TLDs (`.com`, `.sa`, `.io`),
    and public 2-level ccTLD suffixes (`.com.sa`, `.co.uk`).
    """
    if allowed_lan_domains is None:
        return ()
    if isinstance(allowed_lan_domains, (str, bytes)):
        raise TypeError("allowed_lan_domains must be a sequence of suffix strings (e.g. ['.svc.cluster.local']), not str.")
    out: list[str] = []
    seen: set[str] = set()
    for raw in allowed_lan_domains:
        if not isinstance(raw, str):
            raise WanEgressForbiddenError(
                str(raw),
                'allowed_lan_domains entries must be suffix strings starting with ".".',
            )
        trimmed = raw.strip().lower()
        without_trailing = trimmed[:-1] if trimmed.endswith(".") and len(trimmed) > 1 else trimmed
        if (
            len(without_trailing) < 2
            or not without_trailing.startswith(".")
            or "*" in without_trailing
            or ".." in without_trailing
            or len(without_trailing) > 253
        ):
            raise WanEgressForbiddenError(
                raw,
                f'Invalid allowed LAN domain suffix "{raw}": must start with "." '
                '(e.g. ".svc.cluster.local", ".bank.internal"); wildcards ("*") are forbidden.',
            )
        labels = without_trailing[1:].split(".")
        if not labels or any(not _DNS_LABEL_RE.match(lbl) for lbl in labels):
            raise WanEgressForbiddenError(
                raw,
                f'Invalid allowed LAN domain suffix "{raw}": contains illegal DNS label characters.',
            )
        tld = labels[-1]
        if tld.isdigit():
            raise WanEgressForbiddenError(
                raw,
                f'Invalid allowed LAN domain suffix "{raw}": numeric TLD is forbidden.',
            )
        if len(labels) == 1:
            if tld not in _PERMITTED_SINGLE_LABEL_LAN_SUFFIXES:
                raise WanEgressForbiddenError(
                    raw,
                    f'Bare public TLD suffix "{raw}" is forbidden in allowed_lan_domains '
                    '(PDPL Article 29 residency guard); specify a private internal suffix such as ".svc", ".svc.cluster.local", or ".bank.internal".',
                )
        elif (
            len(labels) == 2
            and len(tld) == 2
            and labels[0] in _PUBLIC_SECOND_LEVEL_CCTLD_PREFIXES
        ):
            raise WanEgressForbiddenError(
                raw,
                f'Public second-level suffix "{raw}" is forbidden in allowed_lan_domains '
                "(PDPL Article 29 residency guard); specify a private enterprise subdomain suffix.",
            )
        if without_trailing not in seen:
            seen.add(without_trailing)
            out.append(without_trailing)
    return tuple(out)


def _is_valid_fqdn_hostname(trimmed_host: str) -> bool:
    if not trimmed_host or len(trimmed_host) > 253 or ".." in trimmed_host:
        return False
    labels = trimmed_host.split(".")
    if len(labels) < 2 or labels[-1].isdigit():
        return False
    return all(_DNS_LABEL_RE.match(lbl) is not None for lbl in labels)


def _matches_allowed_lan_domain(bare_host: str, normalized_suffixes: tuple[str, ...]) -> bool:
    if not normalized_suffixes:
        return False
    trimmed = bare_host[:-1] if bare_host.endswith(".") else bare_host
    if not _is_valid_fqdn_hostname(trimmed):
        return False
    return any(len(trimmed) > len(suffix) and trimmed.endswith(suffix) for suffix in normalized_suffixes)


def validate_local_host(
    hostname: str,
    allow_lan: bool = False,
    allowed_lan_domains: Sequence[str] | None = None,
) -> str:
    """Validates loopback or strict RFC1918/IPv6-ULA/.local/Compose/suffix-allowed LAN hostnames; rejects link-local and WAN hosts."""
    normalized_suffixes = validate_allowed_lan_domains(allowed_lan_domains)
    bare = hostname.strip().lower()
    if bare.startswith("[") and bare.endswith("]"):
        bare = bare[1:-1]
    if not bare:
        raise WanEgressForbiddenError(hostname, "Empty host is not permitted.")
    if "%" in bare:
        raise WanEgressForbiddenError(hostname, f'IPv6 zone identifiers ("%") are not permitted in host "{hostname}".')
    if bare in ("localhost", "::1", "0:0:0:0:0:0:0:1"):
        return bare

    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip = ipaddress.ip_address(bare)
    except ValueError:
        ip = None

    if ip is not None:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_unspecified or ip.is_link_local:
            raise WanEgressForbiddenError(bare)
        if ip.is_loopback:
            return bare
        if allow_lan and isinstance(ip, ipaddress.IPv4Address) and any(ip in net for net in _RFC1918_NETWORKS):
            return bare
        if isinstance(ip, ipaddress.IPv6Address):
            if ip in _IPV6_EC2_IMDS_NETWORK:
                raise WanEgressForbiddenError(
                    bare,
                    f'Cloud metadata IPv6 address "{bare}" (fd00:ec2::/32) is strictly forbidden even with allow_lan=True.',
                )
            if allow_lan and ip in _IPV6_ULA_NETWORK:
                return bare
        raise WanEgressForbiddenError(bare)

    if _matches_allowed_lan_domain(bare, normalized_suffixes):
        return bare

    trimmed = bare[:-1] if bare.endswith(".") else bare
    if allow_lan and trimmed and (
        _MDNS_LOCAL_RE.match(trimmed)
        or trimmed == "host.docker.internal"
        or _COMPOSE_SERVICE_HOST_RE.match(trimmed)
    ):
        return bare
    raise WanEgressForbiddenError(bare)


def _resolve_and_validate_hosts(
    hostname: str,
    port: int,
    allow_lan: bool = False,
    allowed_lan_domains: Sequence[str] | None = None,
) -> list[str]:
    """Resolves `hostname` via `getaddrinfo`, validating EVERY resolved A/AAAA IP against PDPL Art. 29."""
    normalized_suffixes = validate_allowed_lan_domains(allowed_lan_domains)
    bare = validate_local_host(hostname, allow_lan=allow_lan, allowed_lan_domains=normalized_suffixes)
    try:
        ipaddress.ip_address(bare)
        return [bare]
    except ValueError:
        pass

    effective_allow_lan_ip = allow_lan or _matches_allowed_lan_domain(bare, normalized_suffixes)
    infos = socket.getaddrinfo(bare, port, type=socket.SOCK_STREAM)
    if not infos:
        raise WanEgressForbiddenError(hostname, f'DNS resolution returned no addresses for "{hostname}".')

    validated: list[str] = []
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        addr_raw = str(sockaddr[0])
        addr_bare = addr_raw.split("%", 1)[0]
        if not _is_allowed_resolved_ip(addr_raw, effective_allow_lan_ip):
            raise WanEgressForbiddenError(
                hostname,
                f'DNS resolution for "{hostname}" returned non-local IP "{addr_raw}" '
                "(PDPL Article 29 residency guard).",
            )
        if addr_bare not in validated:
            validated.append(addr_bare)
    return validated


def _resolve_and_validate_host(
    hostname: str,
    port: int,
    allow_lan: bool = False,
    allowed_lan_domains: Sequence[str] | None = None,
) -> str:
    """Resolves `hostname`, validates every IP via strict loopback/RFC1918 rules, and returns the pinned IP."""
    return _resolve_and_validate_hosts(
        hostname,
        port,
        allow_lan=allow_lan,
        allowed_lan_domains=allowed_lan_domains,
    )[0]


_DEFAULT_RESOLVE_AND_VALIDATE_HOST = _resolve_and_validate_host


async def _async_resolve_and_validate_hosts(
    loop: asyncio.AbstractEventLoop,
    hostname: str,
    port: int,
    allow_lan: bool = False,
    allowed_lan_domains: Sequence[str] | None = None,
) -> list[str]:
    """Asynchronously resolves `hostname` via the event loop, validating EVERY A/AAAA IP against PDPL Art. 29."""
    normalized_suffixes = validate_allowed_lan_domains(allowed_lan_domains)
    if _resolve_and_validate_host is not _DEFAULT_RESOLVE_AND_VALIDATE_HOST:
        if normalized_suffixes:
            return [_resolve_and_validate_host(hostname, port, allow_lan, normalized_suffixes)]
        return [_resolve_and_validate_host(hostname, port, allow_lan)]

    bare = validate_local_host(hostname, allow_lan=allow_lan, allowed_lan_domains=normalized_suffixes)
    try:
        ipaddress.ip_address(bare)
        return [bare]
    except ValueError:
        pass

    effective_allow_lan_ip = allow_lan or _matches_allowed_lan_domain(bare, normalized_suffixes)
    infos = await loop.getaddrinfo(bare, port, type=socket.SOCK_STREAM)
    if not infos:
        raise WanEgressForbiddenError(hostname, f'DNS resolution returned no addresses for "{hostname}".')

    validated: list[str] = []
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        addr_raw = str(sockaddr[0])
        addr_bare = addr_raw.split("%", 1)[0]
        if not _is_allowed_resolved_ip(addr_raw, effective_allow_lan_ip):
            raise WanEgressForbiddenError(
                hostname,
                f'DNS resolution for "{hostname}" returned non-local IP "{addr_raw}" '
                "(PDPL Article 29 residency guard).",
            )
        if addr_bare not in validated:
            validated.append(addr_bare)
    return validated


def _connect_pinned_tcp(
    hostname: str,
    port: int,
    allow_lan: bool,
    timeout: float | None,
    source_address: tuple[str, int] | None,
    allowed_lan_domains: Sequence[str] | None = None,
) -> socket.socket:
    normalized_suffixes = validate_allowed_lan_domains(allowed_lan_domains)
    if _resolve_and_validate_host is not _DEFAULT_RESOLVE_AND_VALIDATE_HOST:
        if normalized_suffixes:
            candidates = [_resolve_and_validate_host(hostname, port, allow_lan, normalized_suffixes)]
        else:
            candidates = [_resolve_and_validate_host(hostname, port, allow_lan)]
    else:
        candidates = _resolve_and_validate_hosts(hostname, port, allow_lan, normalized_suffixes)

    last_err: OSError | None = None
    for ip_str in candidates:
        try:
            return socket.create_connection((ip_str, port), timeout, source_address)
        except OSError as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 connection over a POSIX Unix Domain Socket."""

    def __init__(self, socket_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 connection pinned to a post-DNS-validated IP to prevent DNS rebinding."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        allow_lan: bool = False,
        allowed_lan_domains: tuple[str, ...] = (),
        timeout: float = 30.0,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._allow_lan = allow_lan
        self._allowed_lan_domains = allowed_lan_domains

    def connect(self) -> None:
        self.sock = _connect_pinned_tcp(
            self.host,
            self.port,
            self._allow_lan,
            self.timeout,
            self.source_address,
            self._allowed_lan_domains,
        )
        if self._tunnel_host:
            self._tunnel()


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS/1.1 connection pinned to a post-DNS-validated IP while preserving TLS SNI & SAN verification."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        allow_lan: bool = False,
        allowed_lan_domains: tuple[str, ...] = (),
        timeout: float = 30.0,
        context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._allow_lan = allow_lan
        self._allowed_lan_domains = allowed_lan_domains

    def connect(self) -> None:
        raw_sock = _connect_pinned_tcp(
            self.host,
            self.port,
            self._allow_lan,
            self.timeout,
            self.source_address,
            self._allowed_lan_domains,
        )
        try:
            if self._tunnel_host:
                self.sock = raw_sock
                self._tunnel()
                server_hostname = self._tunnel_host
            else:
                server_hostname = self.host
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=server_hostname)
        except Exception:
            raw_sock.close()
            raise


def _validate_custom_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    if headers is None:
        return {}
    if not isinstance(headers, Mapping):
        raise TypeError("headers must be a mapping of str to str.")
    validated: dict[str, str] = {}
    lower_to_key: dict[str, str] = {}
    for raw_name, raw_val in headers.items():
        if not isinstance(raw_name, str) or not isinstance(raw_val, str):
            raise ValueError("HTTP header names and values must be strings.")
        name = raw_name.strip()
        if not _RFC7230_TOKEN_RE.match(name):
            raise ValueError(f'Invalid RFC 7230 HTTP header name "{raw_name}".')
        lower = name.lower()
        if _is_forbidden_custom_header(lower):
            raise ValueError(
                f'Forbidden HTTP header "{name}": hop-by-hop and framing headers cannot be overridden.'
            )
        if _FORBIDDEN_HEADER_VALUE_RE.search(raw_val):
            raise ValueError(f'HTTP header "{name}" value contains forbidden C0/DEL control characters.')
        prev_key = lower_to_key.get(lower)
        if prev_key is not None and prev_key != name:
            del validated[prev_key]
        lower_to_key[lower] = name
        validated[name] = raw_val.strip()
    return validated


def _opt_float(val: Any) -> float | None:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def _parse_number_or_infinity(
    val: Any,
    *,
    field_name: str,
    allow_none_as_inf: bool = True,
) -> float:
    if val is None:
        if allow_none_as_inf:
            return float("inf")
        raise JDecisionError(
            f"Expected finite number or 'Infinity' for {field_name}, got null.",
            code="ERR_INVALID_RESPONSE",
        )
    if isinstance(val, bool):
        raise JDecisionError(
            f"Expected number or 'Infinity' for {field_name}, got boolean.",
            code="ERR_INVALID_RESPONSE",
        )
    if isinstance(val, str):
        if val == "Infinity":
            return float("inf")
        raise JDecisionError(
            f"Invalid string {val!r} for numeric field {field_name}; only exact 'Infinity' is permitted.",
            code="ERR_INVALID_RESPONSE",
        )
    if isinstance(val, (int, float)):
        fval = float(val)
        if math.isnan(fval) or fval == float("-inf"):
            raise JDecisionError(
                f"Invalid non-finite float {val!r} for {field_name}.",
                code="ERR_INVALID_RESPONSE",
            )
        return fval
    raise JDecisionError(
        f"Expected number or 'Infinity' for {field_name}, got {type(val).__name__}.",
        code="ERR_INVALID_RESPONSE",
    )


def _opt_conformal_threshold(mapping: Mapping[str, Any], key: str) -> float | None:
    if key not in mapping:
        return None
    return _parse_number_or_infinity(mapping[key], field_name=key, allow_none_as_inf=True)


def _opt_int(val: Any) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def _opt_bool(val: Any) -> bool | None:
    return bool(val) if isinstance(val, bool) else None


def _opt_dict(val: Any) -> dict[str, Any] | None:
    return dict(val) if isinstance(val, dict) else None


def _parse_verdict(payload: dict[str, Any]) -> DecisionVerdict:
    try:
        verdict_raw = payload.get("verdict", payload)
        if not isinstance(verdict_raw, Mapping):
            raise JDecisionError("Expected verdict payload object.", code="ERR_INVALID_RESPONSE")
        gate_raw = payload.get("gate")

        answers_raw = verdict_raw.get("answers") or {}
        if not isinstance(answers_raw, Mapping):
            raise JDecisionError("Expected verdict.answers object.", code="ERR_INVALID_RESPONSE")
        answers: dict[str, QuestionAnswer] = {}
        for q_id, raw_ans in answers_raw.items():
            if not isinstance(raw_ans, Mapping):
                raise JDecisionError(f"Expected verdict.answers[{q_id!r}] object.", code="ERR_INVALID_RESPONSE")
            ord_raw = raw_ans.get("ordinalInterval")
            ordinal_interval = (
                (float(ord_raw[0]), float(ord_raw[1]))
                if isinstance(ord_raw, list) and len(ord_raw) == 2
                else None
            )
            answers[q_id] = QuestionAnswer(
                question_id=str(raw_ans.get("questionId", q_id)),
                question_type=str(raw_ans.get("questionType", "")),
                status=str(raw_ans.get("status", "")),
                top_option=str(raw_ans.get("topOption", "")),
                confidence=float(raw_ans.get("confidence", 0.0)),
                probabilities={str(k): float(v) for k, v in (raw_ans.get("probabilities") or {}).items()},
                raw_probabilities={str(k): float(v) for k, v in (raw_ans.get("rawProbabilities") or {}).items()},
                conformal_set=[str(x) for x in (raw_ans.get("conformalSet") or [])],
                is_singleton=bool(raw_ans.get("isSingleton", False)),
                abstained=bool(raw_ans.get("abstained", False)),
                resolution_path=raw_ans.get("resolutionPath"),
                abstention_reason=raw_ans.get("abstentionReason"),
                schema_hash=str(raw_ans.get("schemaHash", "")),
                raw=dict(raw_ans),
                debiased_logits={str(k): float(v) for k, v in (raw_ans.get("debiasedLogits") or {}).items()},
                temperature_used=_opt_float(raw_ans.get("temperatureUsed")),
                nonconformity_cut=_opt_conformal_threshold(raw_ans, "nonconformityCut"),
                cot_applied=_opt_bool(raw_ans.get("cotApplied")),
                thought_tokens=_opt_int(raw_ans.get("thoughtTokens")),
                cot_hit_cap=_opt_bool(raw_ans.get("cotHitCap")),
                deterministic_rule_id=raw_ans.get("deterministicRuleId"),
                deterministic_rule_mode=raw_ans.get("deterministicRuleMode"),
                stage0_confidence=_opt_float(raw_ans.get("stage0Confidence")),
                stage0_embedder_mode=raw_ans.get("stage0EmbedderMode"),
                expected_score=_opt_float(raw_ans.get("expectedScore")),
                ordinal_interval=ordinal_interval,
                top_numeric_level=_opt_float(raw_ans.get("topNumericLevel")),
                singleton_confidence_threshold=_opt_conformal_threshold(raw_ans, "singletonConfidenceThreshold"),
                deterministic_reason=raw_ans.get("deterministicReason"),
                stage0_latency_ms=_opt_float(raw_ans.get("stage0LatencyMs")),
                coherence=_opt_dict(raw_ans.get("coherence")),
                high_assurance=_opt_dict(raw_ans.get("highAssurance")),
                conformal_applied=_opt_bool(raw_ans.get("conformalApplied")),
            )

        ood_raw = verdict_raw.get("ood") or {}
        if not isinstance(ood_raw, Mapping):
            raise JDecisionError("Expected verdict.ood object.", code="ERR_INVALID_RESPONSE")
        ood_distance = (
            _parse_number_or_infinity(ood_raw.get("distance"), field_name="ood.distance")
            if "distance" in ood_raw
            else 0.0
        )
        threshold_tau = (
            _parse_number_or_infinity(ood_raw.get("thresholdTau"), field_name="ood.thresholdTau")
            if "thresholdTau" in ood_raw
            else float("inf")
        )
        ood = OodSummary(
            checked=bool(ood_raw.get("checked", False)),
            abstained=bool(ood_raw.get("abstained", False)),
            distance=ood_distance,
            threshold_tau=threshold_tau,
            gamma=float(ood_raw.get("gamma", 0.0)),
            feature_source=ood_raw.get("featureSource"),
            trap_sphere_triggered=bool(ood_raw.get("trapSphereTriggered", False)),
            trap_sphere_id=ood_raw.get("trapSphereId"),
            raw=dict(ood_raw),
            nearest_prototype_index=_opt_int(ood_raw.get("nearestPrototypeIndex")),
            language_used=ood_raw.get("languageUsed"),
            trap_sphere_distance=_opt_float(ood_raw.get("trapSphereDistance")),
            trap_sphere_radius=_opt_float(ood_raw.get("trapSphereRadius")),
        )

        rec_raw = verdict_raw.get("receipt") or {}
        if not isinstance(rec_raw, Mapping):
            raise JDecisionError("Expected verdict.receipt object.", code="ERR_INVALID_RESPONSE")
        stage0_matched_raw = rec_raw.get("stage0MatchedQuestions") or {}
        stage0_matched: dict[str, dict[str, Any]] = {}
        if isinstance(stage0_matched_raw, dict):
            for k, v in stage0_matched_raw.items():
                if isinstance(v, dict):
                    stage0_matched[str(k)] = dict(v)

        receipt = TurnReceipt(
            receipt_version=int(rec_raw.get("receiptVersion", 1)),
            model_id=str(rec_raw.get("modelId", "")),
            language=str(rec_raw.get("language", "en")),
            output_tokens=int(rec_raw.get("outputTokens", 0)),
            wan_egress_bytes=int(rec_raw.get("wanEgressBytes", 0)),
            prompt_tokens=int(rec_raw.get("promptTokens", 0)),
            latency_ms=float(rec_raw.get("latencyMs", 0.0)),
            execution_path=rec_raw.get("executionPath"),
            receipt_sha256=str(rec_raw.get("receiptSha256", "")),
            raw=dict(rec_raw),
            thought_tokens=_opt_int(rec_raw.get("thoughtTokens")),
            cot_hit_cap=_opt_bool(rec_raw.get("cotHitCap")),
            cot_budget_exceeded=_opt_bool(rec_raw.get("cotBudgetExceeded")),
            calibrator_sha256=rec_raw.get("calibratorSha256"),
            cot_calibrator_sha256=rec_raw.get("cotCalibratorSha256"),
            conformal_sha256=rec_raw.get("conformalSha256"),
            cot_conformal_sha256=rec_raw.get("cotConformalSha256"),
            singleton_confidence_threshold=_opt_conformal_threshold(rec_raw, "singletonConfidenceThreshold"),
            ood_index_sha256=rec_raw.get("oodIndexSha256"),
            model_latency_ms=_opt_float(rec_raw.get("modelLatencyMs")),
            prior_cache_hits=_opt_int(rec_raw.get("priorCacheHits")),
            prior_cache_misses=_opt_int(rec_raw.get("priorCacheMisses")),
            high_assurance_applied=_opt_bool(rec_raw.get("highAssuranceApplied")),
            high_assurance_branches=_opt_int(rec_raw.get("highAssuranceBranches")),
            question_hashes={
                str(k): str(v) for k, v in (rec_raw.get("questionHashes") or {}).items()
            },
            layer0_matched_questions={
                str(k): str(v) for k, v in (rec_raw.get("layer0MatchedQuestions") or {}).items()
            },
            stage0_matched_questions=stage0_matched,
            provenance_attestation=rec_raw.get("provenanceAttestation"),
            resolved_license=rec_raw.get("resolvedLicense"),
            warnings=[str(w) for w in (rec_raw.get("warnings") or [])],
            cot_scope_status=rec_raw.get("cotScopeStatus"),
            request_context_sha256=rec_raw.get("requestContextSha256"),
            timestamp_iso=rec_raw.get("timestampIso"),
            actor_id=rec_raw.get("actorId"),
            conformal_applied=_opt_bool(rec_raw.get("conformalApplied")),
        )

        parsed_gate: RiskGateDecision | None = None
        if isinstance(gate_raw, dict):
            parsed_gate = RiskGateDecision(
                action=str(gate_raw.get("action", "")),
                reason_code=str(gate_raw.get("reasonCode", "")),
                recommended_escalation=str(gate_raw.get("recommendedEscalation", "")),
                reason=str(gate_raw.get("reason", "")),
                flagged_questions=[str(x) for x in (gate_raw.get("flaggedQuestions") or [])],
                raw=dict(gate_raw),
            )

        return DecisionVerdict(
            status=str(verdict_raw.get("status", "")),
            abstained=bool(verdict_raw.get("abstained", False)),
            escalation_reason=verdict_raw.get("escalationReason"),
            language=str(verdict_raw.get("language", "en")),
            answers=answers,
            ood=ood,
            receipt=receipt,
            gate=parsed_gate,
            raw=dict(payload),
        )
    except JDecisionError:
        raise
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise JDecisionError(
            f"Malformed J-Decision verdict payload: {exc}",
            code="ERR_INVALID_RESPONSE",
        ) from exc


@dataclass(frozen=True)
class _ClientConfig:
    pool_size: int
    timeout_s: float
    max_503_retries: int
    retry_backoff_s: float
    allow_lan: bool
    allowed_lan_domains: tuple[str, ...]
    max_response_bytes: int
    custom_headers: dict[str, str]
    ssl_context: ssl.SSLContext | None
    socket_path: str | None
    host: str | None
    port: int | None
    base_path: str
    is_https: bool


def _validate_client_config(
    *,
    base_url: str | None = None,
    socket_path: str | None = None,
    allow_lan: bool = False,
    allowed_lan_domains: Sequence[str] | None = None,
    timeout_s: float = 30.0,
    pool_size: int = 8,
    max_503_retries: int = 2,
    retry_backoff_s: float = 0.05,
    api_key: str | None = None,
    accept_language: Literal["en", "ar"] | None = None,
    headers: Mapping[str, str] | None = None,
    ssl_context: ssl.SSLContext | None = None,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> _ClientConfig:
    normalized_lan_domains = validate_allowed_lan_domains(allowed_lan_domains)
    has_url = isinstance(base_url, str) and len(base_url.strip()) > 0
    has_sock = isinstance(socket_path, str) and len(socket_path.strip()) > 0
    if has_url == has_sock:
        raise ValueError("Provide exactly one of base_url or socket_path.")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be a finite number > 0.")
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size < 1:
        raise ValueError("pool_size must be an integer >= 1.")
    if isinstance(max_503_retries, bool) or not isinstance(max_503_retries, int) or max_503_retries < 0:
        raise ValueError("max_503_retries must be an integer >= 0.")
    if (
        isinstance(retry_backoff_s, bool)
        or not isinstance(retry_backoff_s, (int, float))
        or not math.isfinite(retry_backoff_s)
        or retry_backoff_s < 0
    ):
        raise ValueError("retry_backoff_s must be a finite number >= 0.")
    if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or max_response_bytes < 1:
        raise ValueError("max_response_bytes must be an integer >= 1.")
    if ssl_context is not None and not isinstance(ssl_context, ssl.SSLContext):
        raise TypeError("ssl_context must be an ssl.SSLContext instance or None.")

    validated_headers = _validate_custom_headers(headers)
    if accept_language is not None:
        if accept_language not in ("en", "ar"):
            raise ValueError('accept_language must be "en", "ar", or None.')
        if not any(k.lower() == "accept-language" for k in validated_headers):
            validated_headers["Accept-Language"] = accept_language
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None.")
        if _FORBIDDEN_API_KEY_RE.search(api_key):
            raise ValueError("api_key contains forbidden C0/DEL control characters.")
        stripped_key = api_key.strip()
        if not stripped_key:
            raise ValueError("api_key must be a non-empty string when provided.")
        if any(k.lower() == "authorization" for k in validated_headers):
            raise ValueError(
                "Conflicting auth options: specify either api_key or an explicit Authorization header, not both."
            )
        validated_headers["Authorization"] = f"Bearer {stripped_key}"

    resolved_socket_path: str | None = None
    resolved_host: str | None = None
    resolved_port: int | None = None
    resolved_base_path = ""
    resolved_is_https = False

    if has_sock:
        assert socket_path is not None
        sock = socket_path.strip()
        if "\x00" in sock:
            raise ValueError("socket_path must not contain NUL bytes.")
        resolved_socket_path = sock
    else:
        assert base_url is not None
        parsed = urllib.parse.urlparse(base_url.strip())
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise WanEgressForbiddenError(parsed.hostname or base_url, "Embedded URL credentials forbidden.")
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f'Unsupported URL scheme "{parsed.scheme}"; expected http or https.')
        if parsed.netloc and not parsed.netloc.startswith("[") and parsed.netloc.count(":") > 1:
            raise WanEgressForbiddenError(
                parsed.netloc,
                f'Malformed unbracketed IPv6 host in "{parsed.netloc}"; bracket IPv6 literals as "[addr]:port".',
            )
        bare_host = validate_local_host(
            parsed.hostname or "",
            allow_lan=bool(allow_lan),
            allowed_lan_domains=normalized_lan_domains,
        )
        resolved_is_https = parsed.scheme == "https"
        resolved_host = bare_host
        if parsed.port is not None:
            if parsed.port == 0:
                raise ValueError("Explicit URL port 0 is not allowed.")
            resolved_port = parsed.port
        else:
            resolved_port = 443 if resolved_is_https else 80
        resolved_base_path = "" if parsed.path == "/" else parsed.path.rstrip("/")

    return _ClientConfig(
        pool_size=int(pool_size),
        timeout_s=float(timeout_s),
        max_503_retries=int(max_503_retries),
        retry_backoff_s=float(retry_backoff_s),
        allow_lan=bool(allow_lan),
        allowed_lan_domains=normalized_lan_domains,
        max_response_bytes=int(max_response_bytes),
        custom_headers=validated_headers,
        ssl_context=ssl_context,
        socket_path=resolved_socket_path,
        host=resolved_host,
        port=resolved_port,
        base_path=resolved_base_path,
        is_https=resolved_is_https,
    )


def _build_request_headers(
    custom_headers: Mapping[str, str],
    host: str | None,
    port: int | None,
    is_https: bool,
    payload_bytes: bytes | None,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    lower_seen: set[str] = set()
    for key, val in custom_headers.items():
        kl = key.lower()
        if _is_forbidden_custom_header(kl):
            continue
        lower_seen.add(kl)
        headers[key] = val
    if "accept" not in lower_seen:
        headers["Accept"] = "application/json"
    headers["Connection"] = "keep-alive"
    if host is not None and port is not None:
        host_fmt = f"[{host}]" if ":" in host else host
        default_port = 443 if is_https else 80
        headers["Host"] = host_fmt if port == default_port else f"{host_fmt}:{port}"
    else:
        headers["Host"] = "localhost"

    if payload_bytes is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
        headers["Content-Length"] = str(len(payload_bytes))
    return headers


def _validate_timeout_s(timeout_s: float, label: str = "timeout_s") -> float:
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError(f"{label} must be a finite number > 0.")
    return float(timeout_s)


def _parse_retry_after_header(retry_after: str | None) -> float | None:
    if retry_after is None:
        return None
    trimmed = retry_after.strip()
    if not trimmed:
        return None
    try:
        parsed_ra = float(trimmed)
        if math.isfinite(parsed_ra) and parsed_ra >= 0:
            return parsed_ra
        return None
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(trimmed)
    except (TypeError, ValueError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    delta_s = dt.timestamp() - time.time()
    return max(0.0, delta_s)


def _parse_json_response(
    method: str,
    full_path: str,
    status: int,
    raw_text: str,
    retry_after: str | None = None,
) -> dict[str, Any]:
    if status < 200 or status >= 300:
        err_code: str | None = None
        err_message_ar: str | None = None
        retry_after_s = _parse_retry_after_header(retry_after)
        try:
            parsed_err = json.loads(raw_text)
            if isinstance(parsed_err, dict) and isinstance(parsed_err.get("error"), dict):
                err_code = parsed_err["error"].get("code")
                raw_ar = parsed_err["error"].get("messageAr")
                if isinstance(raw_ar, str) and raw_ar.strip():
                    err_message_ar = raw_ar
        except json.JSONDecodeError:
            pass
        raise JDecisionHttpError(
            status,
            full_path,
            raw_text,
            code=err_code,
            message_ar=err_message_ar,
            retry_after_s=retry_after_s,
        )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise JDecisionError(
            f"Invalid JSON response from {method} {full_path}: {exc}",
            code="ERR_INVALID_RESPONSE",
            status_code=status,
            path=full_path,
            body=raw_text,
        ) from exc
    if not isinstance(parsed, dict):
        raise JDecisionError(
            f"Expected JSON object from {method} {full_path}.",
            code="ERR_INVALID_RESPONSE",
            status_code=status,
            path=full_path,
            body=raw_text,
        )
    return parsed


def _encode_json_body(body: Mapping[str, Any] | None) -> bytes | None:
    if body is None:
        return None
    try:
        return json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise JDecisionError(
            f"Invalid non-finite or unserializable JSON request payload: {exc}",
            code="ERR_INVALID_REQUEST_PAYLOAD",
        ) from exc


def _parse_batch_response(payload: dict[str, Any]) -> BatchEvaluationResult:
    try:
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise JDecisionError(
                "Expected list 'results' in POST /v1/systemone/batch response.",
                code="ERR_INVALID_RESPONSE",
            )
        items: list[BatchItemResult] = []
        for idx, entry in enumerate(raw_results):
            if not isinstance(entry, dict):
                raise JDecisionError(
                    f"Expected object in batch results[{idx}].",
                    code="ERR_INVALID_RESPONSE",
                )
            item_index = int(entry.get("index", idx))
            if entry.get("ok") is True:
                items.append(
                    BatchItemResult(
                        index=item_index,
                        ok=True,
                        verdict=_parse_verdict(entry),
                        raw=dict(entry),
                    )
                )
            else:
                err_obj = entry.get("error") if isinstance(entry.get("error"), dict) else {}
                items.append(
                    BatchItemResult(
                        index=item_index,
                        ok=False,
                        status_code=_opt_int(entry.get("statusCode")),
                        error_code=str(err_obj.get("code")) if err_obj.get("code") is not None else None,
                        error_message=(
                            str(err_obj.get("message")) if err_obj.get("message") is not None else None
                        ),
                        error_message_ar=(
                            str(err_obj.get("messageAr")) if err_obj.get("messageAr") is not None else None
                        ),
                        raw=dict(entry),
                    )
                )
        return BatchEvaluationResult(
            id=str(payload.get("id", "")),
            model=str(payload.get("model", "")),
            results=items,
            raw=dict(payload),
        )
    except JDecisionError:
        raise
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise JDecisionError(
            f"Malformed POST /v1/systemone/batch response: {exc}",
            code="ERR_INVALID_RESPONSE",
        ) from exc


def _serialize_batch_item(item: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise TypeError("Each batch item must be a mapping.")
    if "context" not in item or "questions" not in item:
        raise ValueError("Each batch item requires 'context' and 'questions'.")
    return _build_evaluate_body(
        item["context"],
        item["questions"],
        domain=item.get("domain"),
        language=item.get("language"),
        embedding=item.get("embedding"),
        feature_source=item.get("feature_source") or item.get("featureSource"),
        metadata=item.get("metadata"),
        high_assurance=item.get("high_assurance") if "high_assurance" in item else item.get("highAssurance"),
        cot_policy=item.get("cot_policy") if "cot_policy" in item else item.get("cotPolicy"),
        conformal_alpha=item.get("conformal_alpha") if "conformal_alpha" in item else item.get("conformalAlpha"),
        radix_base=item.get("radix_base") if "radix_base" in item else item.get("radixBase"),
        evaluate_complement=(
            item.get("evaluate_complement")
            if "evaluate_complement" in item
            else item.get("evaluateComplement")
        ),
        permutation_seed=item.get("permutation_seed") if "permutation_seed" in item else item.get("permutationSeed"),
    )


def _build_evaluate_body(
    context: str | Mapping[str, Any],
    questions: Mapping[str, Mapping[str, Any]],
    *,
    domain: str | None = None,
    language: str | None = None,
    embedding: Sequence[float] | None = None,
    feature_source: str | None = None,
    metadata: Mapping[str, str | int | float | bool] | None = None,
    high_assurance: bool | Mapping[str, Any] | None = None,
    cot_policy: CotPolicy | Mapping[str, Any] | None = None,
    conformal_alpha: float | None = None,
    radix_base: int | None = None,
    evaluate_complement: bool | None = None,
    permutation_seed: int | None = None,
) -> dict[str, Any]:
    if isinstance(context, str):
        ctx_obj: dict[str, Any] = {"text": context}
    else:
        ctx_obj = dict(context)
    if domain is not None and ctx_obj.get("domain") is None:
        ctx_obj["domain"] = domain
    if language is not None and ctx_obj.get("language") is None:
        ctx_obj["language"] = language
    if embedding is not None and ctx_obj.get("embedding") is None:
        ctx_obj["embedding"] = [float(x) for x in embedding]
    if feature_source is not None and ctx_obj.get("featureSource") is None:
        ctx_obj["featureSource"] = str(feature_source)
    if metadata is not None and ctx_obj.get("metadata") is None:
        ctx_obj["metadata"] = dict(metadata)

    body: dict[str, Any] = {
        "context": ctx_obj,
        "questions": dict(questions),
    }
    if high_assurance is not None:
        body["highAssurance"] = high_assurance
    if cot_policy is not None:
        body["cotPolicy"] = cot_policy.to_payload() if isinstance(cot_policy, CotPolicy) else dict(cot_policy)
    if conformal_alpha is not None:
        body["conformalAlpha"] = conformal_alpha
    if radix_base is not None:
        body["radixBase"] = radix_base
    if evaluate_complement is not None:
        body["evaluateComplement"] = evaluate_complement
    if permutation_seed is not None:
        body["permutationSeed"] = permutation_seed
    return body


def _validate_request_path(req_path: str) -> None:
    if (
        not req_path.startswith("/")
        or req_path.startswith("//")
        or _FORBIDDEN_REQUEST_PATH_RE.search(req_path)
    ):
        raise ValueError(f'Invalid request path "{req_path}".')


def _parse_content_length(values: Sequence[str], full_path: str, max_response_bytes: int) -> int:
    vals = [v.strip() for v in values]
    if not vals or any(not v or not v.isascii() or not v.isdigit() for v in vals) or len(set(vals)) != 1:
        raise http.client.HTTPException("Invalid or conflicting Content-Length header.")
    norm = vals[0].lstrip("0") or "0"
    if len(norm) > max(20, len(str(max_response_bytes))):
        raise ResponseTooLargeError(full_path, max_response_bytes + 1, max_response_bytes)
    declared_len = int(norm)
    if declared_len > max_response_bytes:
        raise ResponseTooLargeError(full_path, declared_len, max_response_bytes)
    return declared_len


def _parse_retry_after_delay(base_backoff_s: float, attempt: int, retry_after: str | None) -> float:
    delay_s = base_backoff_s * (2**attempt)
    parsed_ra = _parse_retry_after_header(retry_after)
    if parsed_ra is not None and parsed_ra > 0:
        delay_s = min(parsed_ra, 5.0)
    return delay_s


class JDecisionClient:
    """Thread-safe zero-dependency HTTP/1.1 keep-alive / UDS pooled client for local J-Decision /v1/systemone servers."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        socket_path: str | None = None,
        allow_lan: bool = False,
        allowed_lan_domains: Sequence[str] | None = None,
        timeout_s: float = 30.0,
        pool_size: int = 8,
        max_503_retries: int = 2,
        retry_backoff_s: float = 0.05,
        api_key: str | None = None,
        accept_language: Literal["en", "ar"] | None = None,
        headers: Mapping[str, str] | None = None,
        ssl_context: ssl.SSLContext | None = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        cfg = _validate_client_config(
            base_url=base_url,
            socket_path=socket_path,
            allow_lan=allow_lan,
            allowed_lan_domains=allowed_lan_domains,
            timeout_s=timeout_s,
            pool_size=pool_size,
            max_503_retries=max_503_retries,
            retry_backoff_s=retry_backoff_s,
            api_key=api_key,
            accept_language=accept_language,
            headers=headers,
            ssl_context=ssl_context,
            max_response_bytes=max_response_bytes,
        )
        self._pool_size = cfg.pool_size
        self._pool_lock = threading.Lock()
        self._pool_sem = threading.BoundedSemaphore(self._pool_size)
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=self._pool_size)
        self._closed = False
        self._timeout_s = cfg.timeout_s
        self._max_503_retries = cfg.max_503_retries
        self._retry_backoff_s = cfg.retry_backoff_s
        self._allow_lan = cfg.allow_lan
        self._allowed_lan_domains = cfg.allowed_lan_domains
        self._max_response_bytes = cfg.max_response_bytes
        self._custom_headers = cfg.custom_headers
        self._ssl_context = cfg.ssl_context
        self._socket_path = cfg.socket_path
        self._host = cfg.host
        self._port = cfg.port
        self._base_path = cfg.base_path
        self._is_https = cfg.is_https

    def __enter__(self) -> JDecisionClient:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _open_connection(self, timeout_s: float | None = None) -> http.client.HTTPConnection:
        eff_timeout = self._timeout_s if timeout_s is None else timeout_s
        if self._socket_path is not None:
            return _UnixHTTPConnection(self._socket_path, timeout=eff_timeout)
        assert self._host is not None and self._port is not None
        if self._is_https:
            return _PinnedHTTPSConnection(
                self._host,
                self._port,
                allow_lan=self._allow_lan,
                allowed_lan_domains=self._allowed_lan_domains,
                timeout=eff_timeout,
                context=self._ssl_context,
            )
        return _PinnedHTTPConnection(
            self._host,
            self._port,
            allow_lan=self._allow_lan,
            allowed_lan_domains=self._allowed_lan_domains,
            timeout=eff_timeout,
        )

    @staticmethod
    def _close_connection(conn: http.client.HTTPConnection | None) -> None:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def _checkout_connection(self, timeout_s: float) -> tuple[http.client.HTTPConnection, bool]:
        with self._pool_lock:
            if self._closed:
                raise RuntimeError("JDecisionClient is closed.")
            while True:
                try:
                    pooled = self._pool.get_nowait()
                except queue.Empty:
                    return self._open_connection(timeout_s), False
                if pooled.sock is not None:
                    pooled.timeout = timeout_s
                    try:
                        pooled.sock.settimeout(timeout_s)
                    except OSError:
                        self._close_connection(pooled)
                        continue
                    return pooled, True
                self._close_connection(pooled)

    def _checkin_connection(self, conn: http.client.HTTPConnection | None) -> None:
        if conn is None:
            return
        with self._pool_lock:
            if self._closed or conn.sock is None:
                self._close_connection(conn)
                return
            try:
                conn.timeout = self._timeout_s
                conn.sock.settimeout(self._timeout_s)
                self._pool.put_nowait(conn)
                return
            except (queue.Full, OSError):
                pass
        self._close_connection(conn)

    def close(self) -> None:
        """Closes any open pooled persistent HTTP/UDS keep-alive sockets cleanly."""
        with self._pool_lock:
            self._closed = True
            while True:
                try:
                    pooled = self._pool.get_nowait()
                except queue.Empty:
                    break
                self._close_connection(pooled)

    def _request_once(
        self,
        method: str,
        full_path: str,
        payload_bytes: bytes | None,
        headers: dict[str, str],
        *,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str | None]:
        _validate_request_path(full_path)
        eff_timeout = self._timeout_s if timeout_s is None else _validate_timeout_s(timeout_s)
        deadline = time.monotonic() + eff_timeout

        def _remaining() -> float:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Request to {full_path} exceeded total timeout ({eff_timeout}s).")
            return rem

        def _apply_deadline(active_conn: http.client.HTTPConnection) -> float:
            rem = _remaining()
            active_conn.timeout = rem
            if active_conn.sock is not None:
                active_conn.sock.settimeout(rem)
            return rem

        with self._pool_sem:
            conn, reused = self._checkout_connection(_remaining())
            try:
                for attempt_io in range(2 if reused else 1):
                    try:
                        _apply_deadline(conn)
                        conn.request(method, full_path, body=payload_bytes, headers=headers)
                        _apply_deadline(conn)
                        resp = conn.getresponse()
                        try:
                            status = resp.status
                            conn_header = resp.getheader("Connection")
                            retry_after = resp.getheader("Retry-After")
                            will_close = bool(getattr(resp, "will_close", False))
                            cl_headers = resp.headers.get_all("Content-Length")
                            if cl_headers:
                                _parse_content_length(cl_headers, full_path, self._max_response_bytes)
                            chunks: list[bytes] = []
                            total_bytes = 0
                            chunk_size = min(65536, self._max_response_bytes)
                            while True:
                                _apply_deadline(conn)
                                part = resp.read1(chunk_size)
                                if not part:
                                    break
                                _remaining()
                                total_bytes += len(part)
                                if total_bytes > self._max_response_bytes:
                                    self._close_connection(conn)
                                    conn = None  # type: ignore[assignment]
                                    raise ResponseTooLargeError(full_path, total_bytes, self._max_response_bytes)
                                chunks.append(part)
                            raw_text = b"".join(chunks).decode("utf-8")
                        finally:
                            resp.close()
                        if will_close or (conn_header or "").strip().lower() == "close":
                            self._close_connection(conn)
                            conn = None  # type: ignore[assignment]
                        return status, raw_text, retry_after
                    except (TimeoutError, ResponseTooLargeError):
                        self._close_connection(conn)
                        conn = None  # type: ignore[assignment]
                        raise
                    except (
                        http.client.RemoteDisconnected,
                        ConnectionResetError,
                        BrokenPipeError,
                        OSError,
                    ):
                        self._close_connection(conn)
                        conn = None  # type: ignore[assignment]
                        if attempt_io == 0 and reused:
                            with self._pool_lock:
                                if self._closed:
                                    raise RuntimeError("JDecisionClient is closed.")
                            reused = False
                            conn = self._open_connection(_remaining())
                            continue
                        raise
                    except http.client.HTTPException:
                        self._close_connection(conn)
                        conn = None  # type: ignore[assignment]
                        raise
            finally:
                self._checkin_connection(conn)
        raise RuntimeError("Unreachable keep-alive loop")

    def _request_json(
        self,
        method: str,
        req_path: str,
        body: Mapping[str, Any] | None = None,
        *,
        retry_on_503: bool = True,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        _validate_request_path(req_path)
        eff_timeout = self._timeout_s if timeout_s is None else _validate_timeout_s(timeout_s)
        full_path = f"{self._base_path}{req_path}"
        payload_bytes: bytes | None = _encode_json_body(body)
        headers = _build_request_headers(
            self._custom_headers,
            self._host,
            self._port,
            self._is_https,
            payload_bytes,
        )

        deadline = time.monotonic() + eff_timeout
        status = 0
        raw_text = ""
        retry_after: str | None = None
        max_attempts = (self._max_503_retries + 1) if retry_on_503 else 1
        for attempt in range(max_attempts):
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                if attempt > 0 and status == 503:
                    break
                raise TimeoutError(f"Request to {full_path} exceeded total timeout ({eff_timeout}s).")
            status, raw_text, retry_after = self._request_once(
                method,
                full_path,
                payload_bytes,
                headers,
                timeout_s=remaining_s,
            )
            if status == 503 and retry_on_503 and attempt < max_attempts - 1:
                delay_s = _parse_retry_after_delay(self._retry_backoff_s, attempt, retry_after)
                remaining_after = deadline - time.monotonic()
                if remaining_after <= 0.005 or delay_s >= remaining_after:
                    break
                if delay_s > 0:
                    time.sleep(delay_s)
                continue
            break

        return _parse_json_response(method, full_path, status, raw_text, retry_after)

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Queries `GET /health`."""
        return self._request_json("GET", "/health", timeout_s=timeout_s)

    def ready(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Queries `GET /ready` (returns JSON when ready or raises `JDecisionHttpError` 503)."""
        return self._request_json("GET", "/ready", retry_on_503=False, timeout_s=timeout_s)

    def models(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Queries `GET /v1/models`."""
        return self._request_json("GET", "/v1/models", timeout_s=timeout_s)

    def evaluate(
        self,
        context: str | Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
        *,
        domain: str | None = None,
        language: str | None = None,
        embedding: Sequence[float] | None = None,
        feature_source: str | None = None,
        metadata: Mapping[str, str | int | float | bool] | None = None,
        high_assurance: bool | Mapping[str, Any] | None = None,
        cot_policy: CotPolicy | Mapping[str, Any] | None = None,
        conformal_alpha: float | None = None,
        radix_base: int | None = None,
        evaluate_complement: bool | None = None,
        permutation_seed: int | None = None,
        timeout_s: float | None = None,
    ) -> DecisionVerdict:
        """Scores typed `boolean` / `choice` / `score` questions (wire alias: `noul`) via `POST /v1/systemone`."""
        body = _build_evaluate_body(
            context,
            questions,
            domain=domain,
            language=language,
            embedding=embedding,
            feature_source=feature_source,
            metadata=metadata,
            high_assurance=high_assurance,
            cot_policy=cot_policy,
            conformal_alpha=conformal_alpha,
            radix_base=radix_base,
            evaluate_complement=evaluate_complement,
            permutation_seed=permutation_seed,
        )
        resp = self._request_json("POST", "/v1/systemone", body, timeout_s=timeout_s)
        return _parse_verdict(resp)

    def evaluate_batch(
        self,
        items: Sequence[BatchEvaluateItem | Mapping[str, Any]],
        *,
        timeout_s: float | None = None,
    ) -> BatchEvaluationResult:
        """Scores a batch of requests in one round-trip via `POST /v1/systemone/batch`."""
        if not items:
            raise ValueError("evaluate_batch requires a non-empty sequence of items.")
        payload = {"items": [_serialize_batch_item(item) for item in items]}
        resp = self._request_json("POST", "/v1/systemone/batch", payload, timeout_s=timeout_s)
        return _parse_batch_response(resp)


_STATUS_LINE_RE = re.compile(r"^HTTP/(1\.[01])\s+(\d{3})(?:\s+(.*))?$")
_HEX_CHUNK_RE = re.compile(rb"^[0-9A-Fa-f]+$")
_MAX_HTTP_HEADER_BYTES = 65536
_MAX_HTTP_HEADER_COUNT = 256


async def _await_with_timeout(coro: Any, timeout_s: float) -> Any:
    if timeout_s <= 0:
        if hasattr(coro, "close"):
            coro.close()
        raise TimeoutError("Request timed out.")
    try:
        return await asyncio.wait_for(coro, timeout=timeout_s)
    except asyncio.TimeoutError as exc:
        raise TimeoutError("Request timed out.") from exc


async def _read_line_bounded(
    reader: asyncio.StreamReader,
    max_bytes: int,
    deadline: float,
    loop: asyncio.AbstractEventLoop,
) -> bytes:
    rem = deadline - loop.time()
    try:
        line = await _await_with_timeout(reader.readline(), rem)
    except (ValueError, asyncio.LimitOverrunError) as exc:
        raise http.client.HTTPException("HTTP header or chunk line exceeded buffer limit.") from exc
    if len(line) > max_bytes:
        raise http.client.HTTPException("HTTP header or chunk line exceeded maximum length.")
    return line


async def _read_exact_slices(
    reader: asyncio.StreamReader,
    total_len: int,
    deadline: float,
    loop: asyncio.AbstractEventLoop,
    chunks: list[bytes],
) -> None:
    remaining = total_len
    while remaining > 0:
        step = min(65536, remaining)
        rem = deadline - loop.time()
        try:
            part = await _await_with_timeout(reader.readexactly(step), rem)
        except asyncio.IncompleteReadError as exc:
            raise ConnectionResetError("Upstream closed connection mid-response.") from exc
        chunks.append(part)
        remaining -= len(part)


class AsyncJDecisionClient:
    """Async zero-dependency HTTP/1.1 keep-alive / UDS pooled client for local J-Decision /v1/systemone servers."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        socket_path: str | None = None,
        allow_lan: bool = False,
        allowed_lan_domains: Sequence[str] | None = None,
        timeout_s: float = 30.0,
        pool_size: int = 8,
        max_503_retries: int = 2,
        retry_backoff_s: float = 0.05,
        api_key: str | None = None,
        accept_language: Literal["en", "ar"] | None = None,
        headers: Mapping[str, str] | None = None,
        ssl_context: ssl.SSLContext | None = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        cfg = _validate_client_config(
            base_url=base_url,
            socket_path=socket_path,
            allow_lan=allow_lan,
            allowed_lan_domains=allowed_lan_domains,
            timeout_s=timeout_s,
            pool_size=pool_size,
            max_503_retries=max_503_retries,
            retry_backoff_s=retry_backoff_s,
            api_key=api_key,
            accept_language=accept_language,
            headers=headers,
            ssl_context=ssl_context,
            max_response_bytes=max_response_bytes,
        )
        self._pool_size = cfg.pool_size
        self._pool_sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None
        self._pool: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []
        self._closed = False
        self._timeout_s = cfg.timeout_s
        self._max_503_retries = cfg.max_503_retries
        self._retry_backoff_s = cfg.retry_backoff_s
        self._allow_lan = cfg.allow_lan
        self._allowed_lan_domains = cfg.allowed_lan_domains
        self._max_response_bytes = cfg.max_response_bytes
        self._custom_headers = cfg.custom_headers
        self._ssl_context = cfg.ssl_context
        self._socket_path = cfg.socket_path
        self._host = cfg.host
        self._port = cfg.port
        self._base_path = cfg.base_path
        self._is_https = cfg.is_https

    async def __aenter__(self) -> AsyncJDecisionClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    @staticmethod
    def _abort_writer(writer: asyncio.StreamWriter | None) -> None:
        if writer is not None:
            try:
                transport = getattr(writer, "transport", None)
                if transport is not None and hasattr(transport, "abort"):
                    transport.abort()
                elif not writer.is_closing():
                    writer.close()
            except Exception:
                pass

    @staticmethod
    async def _close_stream(writer: asyncio.StreamWriter | None) -> None:
        if writer is not None:
            try:
                if not writer.is_closing():
                    writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=0.5)
            except (OSError, asyncio.TimeoutError, TimeoutError, RuntimeError):
                AsyncJDecisionClient._abort_writer(writer)

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._pool_sem is None or self._sem_loop is not loop:
            if self._pool:
                for _reader, writer in self._pool:
                    self._abort_writer(writer)
                self._pool.clear()
            self._pool_sem = asyncio.Semaphore(self._pool_size)
            self._sem_loop = loop
        return self._pool_sem

    async def aclose(self) -> None:
        """Closes any open pooled persistent HTTP/UDS keep-alive streams cleanly."""
        self._closed = True
        streams = list(self._pool)
        self._pool.clear()
        for _reader, writer in streams:
            await self._close_stream(writer)

    async def _open_stream(
        self,
        loop: asyncio.AbstractEventLoop,
        deadline: float,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        rem = deadline - loop.time()
        if self._socket_path is not None:
            return await _await_with_timeout(
                asyncio.open_unix_connection(self._socket_path),
                rem,
            )

        assert self._host is not None and self._port is not None
        candidates = await _await_with_timeout(
            _async_resolve_and_validate_hosts(
                loop,
                self._host,
                self._port,
                self._allow_lan,
                self._allowed_lan_domains,
            ),
            rem,
        )
        ssl_arg = (
            (self._ssl_context if self._ssl_context is not None else ssl.create_default_context())
            if self._is_https
            else None
        )
        last_err: OSError | None = None
        for ip_str in candidates:
            rem_conn = deadline - loop.time()
            try:
                if ssl_arg is not None:
                    return await _await_with_timeout(
                        asyncio.open_connection(
                            host=ip_str,
                            port=self._port,
                            ssl=ssl_arg,
                            server_hostname=self._host,
                        ),
                        rem_conn,
                    )
                return await _await_with_timeout(
                    asyncio.open_connection(host=ip_str, port=self._port),
                    rem_conn,
                )
            except OSError as exc:
                last_err = exc
        assert last_err is not None
        raise last_err

    def _checkout_stream_nowait(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
        while self._pool:
            reader, writer = self._pool.pop()
            transport = getattr(writer, "transport", None)
            if not writer.is_closing() and (transport is None or not transport.is_closing()) and not reader.at_eof():
                return reader, writer
            self._abort_writer(writer)
        return None

    async def _read_http_response(
        self,
        reader: asyncio.StreamReader,
        method: str,
        full_path: str,
        deadline: float,
        loop: asyncio.AbstractEventLoop,
    ) -> tuple[int, str, str | None, bool]:
        while True:
            status_line = await _read_line_bounded(reader, 8192, deadline, loop)
            if not status_line:
                raise ConnectionResetError("Upstream closed connection before HTTP status line.")
            status_text = status_line.rstrip(b"\r\n").decode("latin-1")
            m = _STATUS_LINE_RE.match(status_text)
            if not m:
                raise http.client.BadStatusLine(status_text)
            http_version = m.group(1)
            status = int(m.group(2))

            header_map: dict[str, list[str]] = {}
            header_bytes = 0
            header_count = 0
            while True:
                hline = await _read_line_bounded(reader, 16384, deadline, loop)
                if not hline:
                    raise ConnectionResetError("Upstream closed connection while reading HTTP headers.")
                if hline in (b"\r\n", b"\n"):
                    break
                header_bytes += len(hline)
                header_count += 1
                if header_bytes > _MAX_HTTP_HEADER_BYTES or header_count > _MAX_HTTP_HEADER_COUNT:
                    raise http.client.HTTPException("HTTP response headers exceeded safety limit.")
                h_str = hline.rstrip(b"\r\n").decode("latin-1")
                name, sep, val = h_str.partition(":")
                if not sep or not name or name != name.strip() or not _RFC7230_TOKEN_RE.match(name):
                    raise http.client.HTTPException(f"Malformed HTTP response header: {h_str!r}")
                header_map.setdefault(name.lower(), []).append(val.strip())

            if 100 <= status < 200:
                continue
            break

        conn_tokens = {
            tok.strip().lower()
            for v in header_map.get("connection", [])
            for tok in v.split(",")
            if tok.strip()
        }
        should_close = ("close" in conn_tokens) or (
            http_version == "1.0" and "keep-alive" not in conn_tokens
        )
        retry_after_vals = header_map.get("retry-after", [])
        retry_after = retry_after_vals[0] if retry_after_vals else None

        chunks: list[bytes] = []
        total_bytes = 0
        te_vals = header_map.get("transfer-encoding", [])
        is_chunked = any("chunked" in v.lower() for v in te_vals)

        if method == "HEAD" or status in (204, 304):
            pass
        elif te_vals and "content-length" in header_map:
            should_close = True
            raise http.client.HTTPException("Conflicting Transfer-Encoding and Content-Length headers.")
        elif is_chunked:
            while True:
                size_line = await _read_line_bounded(reader, 8192, deadline, loop)
                if not size_line:
                    raise ConnectionResetError("Upstream closed connection inside chunked body.")
                size_part = size_line.rstrip(b"\r\n").split(b";", 1)[0].strip()
                if not _HEX_CHUNK_RE.match(size_part):
                    raise http.client.HTTPException(f"Invalid chunk size line: {size_line!r}")
                chunk_size = int(size_part, 16)
                if chunk_size == 0:
                    trailer_bytes = 0
                    trailer_count = 0
                    while True:
                        trailer = await _read_line_bounded(reader, 16384, deadline, loop)
                        if not trailer:
                            should_close = True
                            break
                        if trailer in (b"\r\n", b"\n"):
                            break
                        trailer_bytes += len(trailer)
                        trailer_count += 1
                        if trailer_bytes > _MAX_HTTP_HEADER_BYTES or trailer_count > _MAX_HTTP_HEADER_COUNT:
                            should_close = True
                            raise http.client.HTTPException("HTTP chunked trailers exceeded safety limit.")
                    break
                if total_bytes + chunk_size > self._max_response_bytes:
                    raise ResponseTooLargeError(
                        full_path,
                        total_bytes + chunk_size,
                        self._max_response_bytes,
                    )
                await _read_exact_slices(reader, chunk_size, deadline, loop, chunks)
                total_bytes += chunk_size
                crlf = await _read_line_bounded(reader, 4, deadline, loop)
                if crlf not in (b"\r\n", b"\n"):
                    raise http.client.HTTPException("Malformed chunk terminator.")
        elif "content-length" in header_map:
            declared_len = _parse_content_length(header_map["content-length"], full_path, self._max_response_bytes)
            await _read_exact_slices(reader, declared_len, deadline, loop, chunks)
        else:
            should_close = True
            read_slice = min(65536, self._max_response_bytes + 1)
            while True:
                rem = deadline - loop.time()
                part = await _await_with_timeout(reader.read(read_slice), rem)
                if not part:
                    break
                total_bytes += len(part)
                if total_bytes > self._max_response_bytes:
                    raise ResponseTooLargeError(full_path, total_bytes, self._max_response_bytes)
                chunks.append(part)

        raw_text = b"".join(chunks).decode("utf-8")
        return status, raw_text, retry_after, should_close

    async def _request_once(
        self,
        method: str,
        full_path: str,
        payload_bytes: bytes | None,
        headers: dict[str, str],
        *,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str | None]:
        _validate_request_path(full_path)
        eff_timeout = self._timeout_s if timeout_s is None else _validate_timeout_s(timeout_s)

        sem = self._get_semaphore()
        async with sem:
            if self._closed:
                raise RuntimeError("AsyncJDecisionClient is closed.")
            loop = asyncio.get_running_loop()
            deadline = loop.time() + eff_timeout

            pooled = self._checkout_stream_nowait()
            reused = pooled is not None
            if pooled is not None:
                reader, writer = pooled
            else:
                reader, writer = await self._open_stream(loop, deadline)

            header_lines = [f"{method} {full_path} HTTP/1.1"]
            header_lines.extend(f"{k}: {v}" for k, v in headers.items())
            header_lines.extend(("", ""))
            wire_head = "\r\n".join(header_lines).encode("latin-1")

            return_to_pool = False
            try:
                for attempt_io in range(2 if reused else 1):
                    try:
                        if payload_bytes is not None and len(payload_bytes) <= 65536:
                            writer.write(wire_head + payload_bytes)
                        else:
                            writer.write(wire_head)
                            if payload_bytes is not None:
                                writer.write(payload_bytes)
                        await _await_with_timeout(writer.drain(), deadline - loop.time())
                        status, raw_text, retry_after, should_close = await self._read_http_response(
                            reader,
                            method,
                            full_path,
                            deadline,
                            loop,
                        )
                        return_to_pool = not should_close
                        return status, raw_text, retry_after
                    except (TimeoutError, ResponseTooLargeError, WanEgressForbiddenError, http.client.HTTPException):
                        self._abort_writer(writer)
                        writer = None  # type: ignore[assignment]
                        raise
                    except (
                        ConnectionResetError,
                        BrokenPipeError,
                        EOFError,
                        asyncio.IncompleteReadError,
                        OSError,
                    ):
                        self._abort_writer(writer)
                        writer = None  # type: ignore[assignment]
                        if attempt_io == 0 and reused:
                            if self._closed:
                                raise RuntimeError("AsyncJDecisionClient is closed.")
                            reused = False
                            reader, writer = await self._open_stream(loop, deadline)
                            continue
                        raise
            finally:
                if writer is not None:
                    if (
                        return_to_pool
                        and not self._closed
                        and not writer.is_closing()
                        and len(self._pool) < self._pool_size
                    ):
                        self._pool.append((reader, writer))
                    else:
                        self._abort_writer(writer)
        raise RuntimeError("Unreachable keep-alive loop")

    async def _request_json(
        self,
        method: str,
        req_path: str,
        body: Mapping[str, Any] | None = None,
        *,
        retry_on_503: bool = True,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        _validate_request_path(req_path)
        eff_timeout = self._timeout_s if timeout_s is None else _validate_timeout_s(timeout_s)
        full_path = f"{self._base_path}{req_path}"
        payload_bytes: bytes | None = _encode_json_body(body)
        headers = _build_request_headers(
            self._custom_headers,
            self._host,
            self._port,
            self._is_https,
            payload_bytes,
        )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + eff_timeout
        status = 0
        raw_text = ""
        retry_after: str | None = None
        max_attempts = (self._max_503_retries + 1) if retry_on_503 else 1
        for attempt in range(max_attempts):
            remaining_s = deadline - loop.time()
            if remaining_s <= 0:
                if attempt > 0 and status == 503:
                    break
                raise TimeoutError(f"Request to {full_path} exceeded total timeout ({eff_timeout}s).")
            status, raw_text, retry_after = await self._request_once(
                method,
                full_path,
                payload_bytes,
                headers,
                timeout_s=remaining_s,
            )
            if status == 503 and retry_on_503 and attempt < max_attempts - 1:
                delay_s = _parse_retry_after_delay(self._retry_backoff_s, attempt, retry_after)
                remaining_after = deadline - loop.time()
                if remaining_after <= 0.005 or delay_s >= remaining_after:
                    break
                if delay_s > 0:
                    await asyncio.sleep(delay_s)
                continue
            break

        return _parse_json_response(method, full_path, status, raw_text, retry_after)

    async def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Queries `GET /health`."""
        return await self._request_json("GET", "/health", timeout_s=timeout_s)

    async def ready(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Queries `GET /ready` (returns JSON when ready or raises `JDecisionHttpError` 503)."""
        return await self._request_json("GET", "/ready", retry_on_503=False, timeout_s=timeout_s)

    async def models(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Queries `GET /v1/models`."""
        return await self._request_json("GET", "/v1/models", timeout_s=timeout_s)

    async def evaluate(
        self,
        context: str | Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
        *,
        domain: str | None = None,
        language: str | None = None,
        embedding: Sequence[float] | None = None,
        feature_source: str | None = None,
        metadata: Mapping[str, str | int | float | bool] | None = None,
        high_assurance: bool | Mapping[str, Any] | None = None,
        cot_policy: CotPolicy | Mapping[str, Any] | None = None,
        conformal_alpha: float | None = None,
        radix_base: int | None = None,
        evaluate_complement: bool | None = None,
        permutation_seed: int | None = None,
        timeout_s: float | None = None,
    ) -> DecisionVerdict:
        """Scores typed `boolean` / `choice` / `score` questions (wire alias: `noul`) via `POST /v1/systemone`."""
        body = _build_evaluate_body(
            context,
            questions,
            domain=domain,
            language=language,
            embedding=embedding,
            feature_source=feature_source,
            metadata=metadata,
            high_assurance=high_assurance,
            cot_policy=cot_policy,
            conformal_alpha=conformal_alpha,
            radix_base=radix_base,
            evaluate_complement=evaluate_complement,
            permutation_seed=permutation_seed,
        )
        resp = await self._request_json("POST", "/v1/systemone", body, timeout_s=timeout_s)
        return _parse_verdict(resp)

    async def evaluate_batch(
        self,
        items: Sequence[BatchEvaluateItem | Mapping[str, Any]],
        *,
        timeout_s: float | None = None,
    ) -> BatchEvaluationResult:
        """Scores a batch of requests in one round-trip via `POST /v1/systemone/batch`."""
        if not items:
            raise ValueError("evaluate_batch requires a non-empty sequence of items.")
        payload = {"items": [_serialize_batch_item(item) for item in items]}
        resp = await self._request_json("POST", "/v1/systemone/batch", payload, timeout_s=timeout_s)
        return _parse_batch_response(resp)
