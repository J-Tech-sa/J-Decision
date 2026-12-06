# J-Decision Zero-Dependency Integration Recipes

Copy-paste recipes for wiring a local `J-Decision` `/v1/systemone` server into web gateways and agent frameworks **without adding any third-party runtime dependencies** to `J-Decision` (`0.0 B` default WAN egress, Saudi PDPL Article 29 compliant):

- [`fastapi_middleware.py`](fastapi_middleware.py) — Async FastAPI HTTP middleware / request gate using `AsyncJDecisionClient`, typed `noul_question()`, and `JDecisionError.retryable` handling.
- [`express_hono_middleware.ts`](express_hono_middleware.ts) — Express and Hono ingress middleware using `createSystemOneClient`, typed `SystemOneHttpError`, and optional `Accept-Language: ar` bilingual error details.
- [`openai_vercel_langgraph_gate.ts`](openai_vercel_langgraph_gate.ts) — Pre-tool execution wrappers and LangGraph conditional router node enforcing fail-closed `RiskGate` (`allow` / `stepUp` / `deny`) decisions before side effects execute.
