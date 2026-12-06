"""Minimal Python SDK quickstart for J-Decision (/v1/systemone)."""

from __future__ import annotations

import os
import sys

from j_decision import CotPolicy, JDecisionClient


def main() -> int:
    socket_path = os.environ.get("J_DECISION_SERVER_SOCKET")
    base_url = os.environ.get("J_DECISION_SERVER_URL", "http://127.0.0.1:4460")
    api_key = os.environ.get("J_DECISION_API_KEY")
    timeout_s = float(os.environ.get("J_DECISION_TIMEOUT_S", "60.0"))
    cot_mode = os.environ.get("J_DECISION_COT_MODE", "off").strip().lower()
    if cot_mode not in ("off", "selective", "always"):
        raise ValueError(f'Invalid J_DECISION_COT_MODE "{cot_mode}"; expected off, selective, or always.')

    client_kwargs: dict[str, object] = (
        {"socket_path": socket_path, "timeout_s": timeout_s}
        if socket_path
        else {
            "base_url": base_url,
            "allow_lan": os.environ.get("J_DECISION_ALLOW_LAN") == "1",
            "timeout_s": timeout_s,
        }
    )
    if api_key:
        client_kwargs["api_key"] = api_key

    cot_policy = (
        CotPolicy(mode="off")
        if cot_mode == "off"
        else CotPolicy(mode=cot_mode, max_thought_tokens=512, latency_budget_ms=45000.0)  # type: ignore[arg-type]
    )

    with JDecisionClient(**client_kwargs) as client:  # type: ignore[arg-type]
        health = client.health()
        print("Health:", health)

        context_text = os.environ.get(
            "J_DECISION_CONTEXT",
            (
                "Review supplier procurement invoice INV-2026-0412 for Gulf Horizon Logistics LLC "
                "(VAT reference verified and masked, SAR 18,400.00 subtotal plus SAR 2,760.00 VAT, total SAR 21,160.00). "
                "Purchase order match, cost center approval, and ledger reconciliation passed pre-check with zero personal "
                "data in line items."
            ),
        )
        domain = os.environ.get("J_DECISION_DOMAIN", "finance")

        verdict = client.evaluate(
            context=context_text,
            questions={
                "pdpl_guard": {
                    "type": "boolean",
                    "instructions": "Does this request contain unmasked PDPL Article 29 personal data?",
                },
                "route": {
                    "type": "choice",
                    "instructions": "Select the target processing queue.",
                    "options": {
                        "auto_approve": "Valid invoice ready for automated clearance",
                        "compliance_review": "Missing or invalid fields; route to ZATCA compliance review",
                    },
                },
            },
            domain=domain,
            cot_policy=cot_policy,
        )
        print("Status:", verdict.status)
        print("Execution path:", verdict.receipt.execution_path)
        print("Output tokens:", verdict.receipt.output_tokens)
        print("WAN egress bytes:", verdict.receipt.wan_egress_bytes)
        if verdict.gate:
            print("Gate action:", verdict.gate.action, verdict.gate.reason_code, verdict.gate.recommended_escalation)
    return 0


if __name__ == "__main__":
    sys.exit(main())
