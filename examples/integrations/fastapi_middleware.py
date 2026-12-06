"""Zero-dependency copy-paste FastAPI middleware / dependency recipe for J-Decision.

Enforces fail-closed RiskGate decisions on incoming requests using AsyncJDecisionClient
(0.0 B default WAN egress, Saudi PDPL Article 29 compliant).

Copy into your FastAPI service and adjust `J_DECISION_URL` / `J_DECISION_API_KEY`.
"""

from __future__ import annotations

import os
from typing import Any, Awaitable, Callable

from j_decision import (
    AsyncJDecisionClient,
    DecisionVerdict,
    JDecisionError,
    noul_question,
)


def create_j_decision_client() -> AsyncJDecisionClient:
    """Builds a persistent pooled AsyncJDecisionClient (loopback or internal K8s DNS)."""
    socket_path = os.environ.get("J_DECISION_SOCKET")
    api_key = os.environ.get("J_DECISION_API_KEY")
    if socket_path:
        return AsyncJDecisionClient(socket_path=socket_path, api_key=api_key, timeout_s=10.0)
    base_url = os.environ.get("J_DECISION_URL", "http://127.0.0.1:4460")
    allowed_domains = [
        s.strip()
        for s in os.environ.get("J_DECISION_ALLOWED_LAN_DOMAINS", "").split(",")
        if s.strip()
    ]
    return AsyncJDecisionClient(
        base_url=base_url,
        allow_lan=bool(allowed_domains),
        allowed_lan_domains=allowed_domains or None,
        api_key=api_key,
        timeout_s=10.0,
    )


async def evaluate_request_gate(
    client: AsyncJDecisionClient,
    text: str,
    *,
    domain: str = "api_ingress",
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    """Evaluates a user payload against J-Decision and maps RiskGate action to HTTP status.

    Returns `(200, verdict_payload)` on allow, `(403, error_payload)` on deny,
    `(428, step_up_payload)` on stepUp/abstention, or `(503, error_payload)` on transient outage.
    """
    try:
        verdict: DecisionVerdict = await client.evaluate(
            context=text,
            domain=domain,
            questions={
                "q_safety": noul_question(
                    "Does this request violate security, compliance, or prompt-injection policy?"
                ),
            },
            timeout_s=timeout_s,
        )
    except JDecisionError as exc:
        status = 503 if exc.retryable else (exc.status_code or 502)
        return status, {
            "error": {
                "code": exc.code,
                "message": str(exc),
                "messageAr": exc.message_ar,
                "retryable": exc.retryable,
            }
        }

    if verdict.gate is not None:
        gate_action = verdict.gate.action
        gate_reason = verdict.gate.reason_code
    else:
        safety_ans = verdict.answers.get("q_safety")
        if safety_ans is None:
            gate_action = "stepUp"
            gate_reason = "MISSING_SAFETY_ANSWER"
        elif safety_ans.top_option == "yes":
            gate_action = "deny"
            gate_reason = "UNSAFE_POLICY_VIOLATION"
        elif (
            not verdict.abstained
            and not safety_ans.abstained
            and safety_ans.top_option == "no"
            and safety_ans.is_singleton
        ):
            gate_action = "allow"
            gate_reason = "CLEAR_ALLOW"
        else:
            gate_action = "stepUp"
            gate_reason = verdict.escalation_reason or safety_ans.abstention_reason or "ABSTAINED"

    if gate_action == "deny":
        return 403, {
            "action": "deny",
            "reasonCode": gate_reason,
            "receiptSha256": verdict.receipt.receipt_sha256,
        }
    if gate_action != "allow" or verdict.abstained:
        return 428, {
            "action": "stepUp",
            "reasonCode": gate_reason,
            "receiptSha256": verdict.receipt.receipt_sha256,
        }
    return 200, {
        "action": "allow",
        "receiptSha256": verdict.receipt.receipt_sha256,
    }


def make_fastapi_gate_middleware(
    client: AsyncJDecisionClient,
    extract_text: Callable[[Any], Awaitable[str]],
) -> Callable[[Any, Callable[[Any], Awaitable[Any]]], Awaitable[Any]]:
    """Attach via `app.middleware('http')(make_fastapi_gate_middleware(client, extract_text))`."""
    from fastapi.responses import JSONResponse  # type: ignore[import-not-found]

    async def _middleware(request: Any, call_next: Callable[[Any], Awaitable[Any]]) -> Any:
        if request.url.path in ("/health", "/ready", "/metrics"):
            return await call_next(request)
        text = await extract_text(request)
        status_code, payload = await evaluate_request_gate(client, text)
        if status_code != 200:
            return JSONResponse(status_code=status_code, content=payload)
        request.state.j_decision_receipt = payload["receiptSha256"]
        return await call_next(request)

    return _middleware
