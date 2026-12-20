# `j-decision` (Python SDK)

Stdlib-only Python client for **`J-Decision`**, communicating with `j-decision serve` over Mode `0660` POSIX Unix Domain Sockets or loopback HTTP (`0` third-party runtime dependencies, `0.0 B` external WAN egress).

- **Python:** `>= 3.10`
- **Registry:** [PyPI `j-decision 1.1.0`](https://pypi.org/project/j-decision/1.1.0/) (published via OIDC Trusted Publishing)
- **Standalone & Zero Runtime Dependencies:** `0` third-party packages (`asyncio`, `urllib.parse`, `http.client`, `socket`, `ssl`, `json` stdlib only) and `0` mandatory dependency on `J-Sigma`, `J-Airlock`, `J-TaaC`, `J-Agent`, or `J-Cyber`
- **License:** `Apache-2.0`

---

## Install

```bash
# Live PyPI install (recommended):
pip install j-decision

# Air-gapped / offline wheel install (build locally via `uv build --offline --wheel sdks/python`):
pip install --no-deps --no-index ./j_decision-1.1.0-py3-none-any.whl

# Or editable workspace install (requires build backend in dev environment):
pip install --no-deps -e ./sdks/python
```

---

## Quickstart (`CotPolicy(mode="off")` Default)

Start `j-decision serve` on `http://127.0.0.1:4460` (or Mode `0660` UDS socket), then call `JDecisionClient`:

```python
from j_decision import CotPolicy, JDecisionClient

with JDecisionClient(base_url="http://127.0.0.1:4460") as client:
    health = client.health()
    print("Health:", health["status"])

    verdict = client.evaluate(
        context=(
            "Review supplier procurement invoice INV-2026-0412 for Gulf Horizon Logistics LLC "
            "(VAT reference verified and masked, SAR 18,400.00 subtotal plus SAR 2,760.00 VAT, total SAR 21,160.00). "
            "Purchase order match, cost center approval, and ledger reconciliation passed pre-check with zero personal data in line items."
        ),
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
        domain="finance",
        cot_policy=CotPolicy(mode="off"),
    )
    print(verdict.status, verdict.gate.action if verdict.gate else None, {k: v.top_option for k, v in verdict.answers.items()})
```

---

## Async Quickstart (`AsyncJDecisionClient` / FastAPI-Ready)

`AsyncJDecisionClient` shares identical SSRF, Bearer token, retry, and conformal `null -> float("inf")` semantics with `JDecisionClient` using stdlib `asyncio` streams:

```python
import asyncio
from j_decision import AsyncJDecisionClient, CotPolicy


async def main() -> None:
    async with AsyncJDecisionClient(base_url="http://127.0.0.1:4460") as client:
        health = await client.health()
        print("Async health:", health["status"])

        verdict = await client.evaluate(
            context=(
                "Review supplier procurement invoice INV-2026-0412 for Gulf Horizon Logistics LLC "
                "(VAT reference verified and masked, SAR 18,400.00 subtotal plus SAR 2,760.00 VAT, total SAR 21,160.00)."
            ),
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
            domain="finance",
            cot_policy=CotPolicy(mode="off"),
        )
        print(verdict.status, {k: v.top_option for k, v in verdict.answers.items()})


asyncio.run(main())
```

---

## Unix Domain Socket & Bearer Authentication

```python
from j_decision import JDecisionClient

with JDecisionClient(
    socket_path="/run/j-decision/decision.sock",
    api_key="your-local-bearer-secret",
    timeout_s=30.0,
) as client:
    print(client.ready())
```

---

## Run Tests

```bash
python3 -m unittest discover -s sdks/python/tests -v
```
