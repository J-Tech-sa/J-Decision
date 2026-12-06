from __future__ import annotations

import concurrent.futures
import http.server
import importlib.util
import json
import math
import os
import shutil
import socket
import socketserver
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

if importlib.util.find_spec("j_decision") is None:
    SDK_ROOT = Path(__file__).resolve().parents[1]
    if str(SDK_ROOT) not in sys.path:
        sys.path.insert(0, str(SDK_ROOT))

from j_decision import (  # noqa: E402
    DEFAULT_MAX_RESPONSE_BYTES,
    CotPolicy,
    JDecisionClient,
    JDecisionHttpError,
    ResponseTooLargeError,
    RiskGateDecision,
    WanEgressForbiddenError,
    __version__,
    validate_local_host,
)
from j_decision.client import _resolve_and_validate_host  # noqa: E402


def _build_mock_handler():
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = json.dumps(
                    {
                        "status": "ok",
                        "outputTokens": 0,
                        "wanEgressBytes": 0,
                        "auth": self.headers.get("Authorization"),
                        "xTenant": self.headers.get("X-Tenant"),
                        "host": self.headers.get("Host"),
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "j-decision-4b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw)
            if self.path != "/v1/systemone":
                self.send_response(404)
                self.end_headers()
                return
            if not req.get("context", {}).get("text", "").strip():
                err = json.dumps({"error": {"code": "ERR_EMPTY_CONTEXT", "message": "Empty text"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            ctx = req["context"]
            lang = "ar" if "بيانات" in ctx["text"] else "en"
            resp = {
                "id": "sys1_test",
                "object": "decision.systemone",
                "verdict": {
                    "status": "DECIDED",
                    "abstained": False,
                    "escalationReason": None,
                    "language": lang,
                    "answers": {
                        "route": {
                            "questionId": "route",
                            "questionType": "choice",
                            "status": "DECIDED",
                            "topOption": "auto",
                            "topNumericLevel": 1,
                            "confidence": 0.94,
                            "probabilities": {"auto": 0.94, "review": 0.06},
                            "rawProbabilities": {"auto": 0.94, "review": 0.06},
                            "conformalSet": ["auto"],
                            "isSingleton": True,
                            "abstained": False,
                            "resolutionPath": "neural",
                            "deterministicReason": None,
                            "stage0LatencyMs": 0.4,
                            "coherence": {"error": 0.01, "pComplementPositive": 0.05, "reconciledPositive": 0.94},
                            "highAssurance": {"branches": 4, "maxPairwiseTvd": 0.01, "meanPairwiseTvd": 0.005},
                            "schemaHash": "abc123",
                        }
                    },
                    "ood": {
                        "checked": True,
                        "abstained": False,
                        "distance": 1.2,
                        "thresholdTau": 4.5,
                        "gamma": 0.0,
                        "featureSource": ctx.get("featureSource", "native_hidden_state"),
                        "nearestPrototypeIndex": 7,
                        "languageUsed": lang,
                        "trapSphereTriggered": False,
                        "trapSphereDistance": 2.9,
                        "trapSphereRadius": 1.1,
                    },
                    "receipt": {
                        "receiptVersion": 1,
                        "modelId": "j-decision-4b",
                        "language": lang,
                        "outputTokens": 0,
                        "wanEgressBytes": 0,
                        "promptTokens": 42,
                        "latencyMs": 12.5,
                        "executionPath": "neural",
                        "questionHashes": {"route": "abc123"},
                        "layer0MatchedQuestions": {"guard": "rule_01"},
                        "stage0MatchedQuestions": {"fast": {"mode": "local_sidecar", "latencyMs": 0.3, "confidence": 0.99}},
                        "provenanceAttestation": "verified_gate_j",
                        "resolvedLicense": "Apache-2.0",
                        "warnings": ["minor_notice"],
                        "receiptSha256": "deadbeef" * 8,
                    },
                },
            }
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return _Handler


class _UnixThreadingServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class _KeepAliveServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class JDecisionPythonSdkTest(unittest.TestCase):
    def test_validate_local_host_pdpl_residency_and_ssrf(self) -> None:
        self.assertEqual(__version__, "1.0.0")
        self.assertEqual(validate_local_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(validate_local_host("localhost"), "localhost")
        self.assertEqual(validate_local_host("[::1]"), "::1")
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("api.example.com")
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("0.0.0.0")
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("192.168.1.50", allow_lan=False)
        for priv_ip in ("10.0.0.5", "172.16.4.2", "192.168.1.50"):
            self.assertEqual(validate_local_host(priv_ip, allow_lan=True), priv_ip)

        # Link-local / cloud metadata (169.254.169.254, fe80::1), IPv4-mapped IPv6, and non-RFC1918 (100.64.0.1) MUST be rejected even with allow_lan=True
        for ssrf_ip in (
            "169.254.169.254",
            "169.254.0.1",
            "fe80::1",
            "[fe80::1]",
            "::ffff:169.254.169.254",
            "::ffff:8.8.8.8",
            "100.64.0.1",
            "172.32.0.1",
        ):
            with self.assertRaises(WanEgressForbiddenError, msg=f"Expected SSRF rejection for {ssrf_ip}"):
                validate_local_host(ssrf_ip, allow_lan=True)
            with self.assertRaises(WanEgressForbiddenError):
                JDecisionClient(base_url=f"http://{ssrf_ip}:8080", allow_lan=True)

        with self.assertRaises(WanEgressForbiddenError):
            JDecisionClient(base_url="https://8.8.8.8:443")

    def test_post_dns_ip_revalidation_blocks_mdns_rebinding_and_allows_rfc1918(self) -> None:
        # Reject .local host resolving to public WAN or metadata IP, including mixed records
        for bad_records in (
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 8080))],
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 8080))],
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:169.254.169.254", 8080, 0, 0))],
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 8080)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 8080)),
            ],
        ):
            with mock.patch("socket.getaddrinfo", return_value=bad_records):
                with self.assertRaises(WanEgressForbiddenError):
                    _resolve_and_validate_host("evil.local", 8080, True)
                with JDecisionClient(base_url="http://evil.local:8080", allow_lan=True) as client:
                    with self.assertRaises(WanEgressForbiddenError):
                        client.health()

        # Allow .local host resolving strictly to RFC1918 or loopback
        for good_ip in ("10.0.1.4", "172.16.0.9", "192.168.1.50", "127.0.0.1"):
            records = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (good_ip, 8080))]
            with mock.patch("socket.getaddrinfo", return_value=records):
                self.assertEqual(_resolve_and_validate_host("node.local", 8080, True), good_ip)

    def test_loopback_http_client_headers_kwargs_and_verdict_parity(self) -> None:
        seen_bodies: list[dict[str, object]] = []
        base_cls = _build_mock_handler()

        class _CapturingHandler(base_cls):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req = json.loads(raw)
                seen_bodies.append(req)
                self.rfile = mock.Mock()
                # Re-run parent logic using buffered payload via BytesIO
                import io

                self.rfile = io.BytesIO(raw.encode("utf-8"))
                super().do_POST()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CapturingHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaises(ValueError):
                JDecisionClient(base_url=f"http://127.0.0.1:{port}", headers={"X-Bad": "val\r\nInjected: 1"})
            with self.assertRaises(ValueError):
                JDecisionClient(base_url=f"http://127.0.0.1:{port}", headers={"Bad Header": "abc"})

            with JDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                headers={"Authorization": "Bearer secret-tok", "X-Tenant": "riyadh-ops"},
            ) as client:
                health = client.health()
                self.assertEqual(health["wanEgressBytes"], 0)
                self.assertEqual(health["auth"], "Bearer secret-tok")
                self.assertEqual(health["xTenant"], "riyadh-ops")
                self.assertEqual(health["host"], f"127.0.0.1:{port}")
                self.assertEqual(client.models()["data"][0]["id"], "j-decision-4b")

                verdict = client.evaluate(
                    "مراجعة بيانات المواطن",
                    {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}},
                    embedding=[0.1, 0.2, 0.3],
                    feature_source="external_embedder",
                    metadata={"tenant": "sa-gov", "priority": 1, "audit": True},
                    radix_base=16,
                    high_assurance=True,
                )
                self.assertEqual(len(seen_bodies), 1)
                ctx_sent = seen_bodies[0]["context"]  # type: ignore[index]
                self.assertEqual(ctx_sent["embedding"], [0.1, 0.2, 0.3])  # type: ignore[index]
                self.assertEqual(ctx_sent["featureSource"], "external_embedder")  # type: ignore[index]
                self.assertEqual(ctx_sent["metadata"], {"tenant": "sa-gov", "priority": 1, "audit": True})  # type: ignore[index]

                self.assertEqual(verdict.status, "DECIDED")
                self.assertEqual(verdict.language, "ar")
                self.assertEqual(verdict.receipt.output_tokens, 0)
                self.assertEqual(verdict.receipt.wan_egress_bytes, 0)
                self.assertEqual(verdict.receipt.question_hashes, {"route": "abc123"})
                self.assertEqual(verdict.receipt.layer0_matched_questions, {"guard": "rule_01"})
                self.assertEqual(verdict.receipt.stage0_matched_questions["fast"]["confidence"], 0.99)
                self.assertEqual(verdict.receipt.provenance_attestation, "verified_gate_j")
                self.assertEqual(verdict.receipt.resolved_license, "Apache-2.0")
                self.assertEqual(verdict.receipt.warnings, ["minor_notice"])

                ans = verdict.answers["route"]
                self.assertEqual(ans.top_option, "auto")
                self.assertEqual(ans.top_numeric_level, 1.0)
                self.assertEqual(ans.stage0_latency_ms, 0.4)
                self.assertEqual(ans.coherence, {"error": 0.01, "pComplementPositive": 0.05, "reconciledPositive": 0.94})
                self.assertEqual(ans.high_assurance, {"branches": 4, "maxPairwiseTvd": 0.01, "meanPairwiseTvd": 0.005})

                self.assertEqual(verdict.ood.nearest_prototype_index, 7)
                self.assertEqual(verdict.ood.language_used, "ar")
                self.assertEqual(verdict.ood.trap_sphere_distance, 2.9)
                self.assertEqual(verdict.ood.trap_sphere_radius, 1.1)

                with self.assertRaises(JDecisionHttpError) as ctx:
                    client.evaluate("   ", {"route": {"type": "noul", "instructions": "Check"}})
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(ctx.exception.code, "ERR_EMPTY_CONTEXT")
        finally:
            server.shutdown()
            server.server_close()

    def test_thread_safety_concurrent_requests_on_shared_client(self) -> None:
        server = _KeepAliveServer(("127.0.0.1", 0), _build_mock_handler())
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with JDecisionClient(base_url=f"http://127.0.0.1:{port}") as client:
                def _call(idx: int) -> str:
                    res = client.evaluate(
                        f"Concurrent evaluation dossier {idx}",
                        {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}},
                    )
                    return res.answers["route"].top_option

                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                    results = list(pool.map(_call, range(18)))
                self.assertEqual(results, ["auto"] * 18)
        finally:
            server.shutdown()
            server.server_close()

    def test_https_self_signed_ssl_context_and_sni(self) -> None:
        openssl_bin = shutil.which("openssl")
        if openssl_bin is None:
            self.skipTest("openssl CLI unavailable for ephemeral self-signed TLS cert")
        with tempfile.TemporaryDirectory() as tmp:
            key_path = os.path.join(tmp, "key.pem")
            cert_path = os.path.join(tmp, "cert.pem")
            subprocess.run(
                [
                    openssl_bin,
                    "req",
                    "-x509",
                    "-newkey",
                    "rsa:2048",
                    "-keyout",
                    key_path,
                    "-out",
                    cert_path,
                    "-days",
                    "1",
                    "-nodes",
                    "-subj",
                    "/CN=localhost",
                    "-addext",
                    "subjectAltName=DNS:localhost,IP:127.0.0.1",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _build_mock_handler())
            srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            srv_ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            srv_ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
            server.socket = srv_ctx.wrap_socket(server.socket, server_side=True)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client_ctx = ssl.create_default_context(cafile=cert_path)
                with JDecisionClient(
                    base_url=f"https://127.0.0.1:{port}",
                    ssl_context=client_ctx,
                ) as client:
                    health = client.health()
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["host"], f"127.0.0.1:{port}")
                    verdict = client.evaluate(
                        "Verify TLS local payload.",
                        {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}},
                    )
                    self.assertEqual(verdict.answers["route"].top_option, "auto")
            finally:
                server.shutdown()
                server.server_close()

    def test_keepalive_503_retry_cot_policy_and_risk_gate_decision(self) -> None:
        state = {"connections": 0, "attempts": 0, "seen_body": None}

        class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def setup(self) -> None:
                state["connections"] += 1
                super().setup()

            def do_GET(self) -> None:  # noqa: N802
                body = json.dumps({"status": "ok", "wanEgressBytes": 0}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req = json.loads(raw)
                state["attempts"] += 1
                if state["attempts"] <= 2:
                    err = json.dumps({"error": {"code": "ERR_BUSY", "message": "Warmup"}}).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.send_header("Retry-After", "0.01")
                    self.end_headers()
                    self.wfile.write(err)
                    return

                state["seen_body"] = req
                resp = {
                    "id": "sys1_cot",
                    "object": "decision.systemone",
                    "verdict": {
                        "status": "DECIDED",
                        "abstained": False,
                        "escalationReason": None,
                        "language": "en",
                        "answers": {
                            "approve": {
                                "questionId": "approve",
                                "questionType": "noul",
                                "status": "DECIDED",
                                "topOption": "yes",
                                "confidence": 0.96,
                                "probabilities": {"yes": 0.96, "no": 0.04},
                                "rawProbabilities": {"yes": 0.94, "no": 0.06},
                                "debiasedLogits": {"yes": 3.1, "no": -3.1},
                                "temperatureUsed": 0.85,
                                "nonconformityCut": 0.99,
                                "conformalSet": ["yes"],
                                "isSingleton": True,
                                "abstained": False,
                                "resolutionPath": "system2_cot",
                                "cotApplied": True,
                                "thoughtTokens": 31,
                                "cotHitCap": False,
                                "schemaHash": "s123",
                            }
                        },
                        "ood": {
                            "checked": True,
                            "abstained": False,
                            "distance": 0.9,
                            "thresholdTau": 3.5,
                            "gamma": 0.0,
                            "featureSource": "native_hidden_state",
                        },
                        "receipt": {
                            "receiptVersion": 1,
                            "modelId": "j-decision-4b",
                            "language": "en",
                            "outputTokens": 31,
                            "thoughtTokens": 31,
                            "cotHitCap": False,
                            "wanEgressBytes": 0,
                            "promptTokens": 48,
                            "latencyMs": 33.2,
                            "calibratorSha256": "calsha",
                            "cotCalibratorSha256": "cotsha",
                            "executionPath": "system2_cot",
                            "receiptSha256": "f" * 64,
                        },
                    },
                    "gate": {
                        "action": "allow",
                        "reasonCode": "CLEAR_ALLOW",
                        "recommendedEscalation": "none",
                        "reason": "Cleared.",
                        "flaggedQuestions": [],
                    },
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = _KeepAliveServer(("127.0.0.1", 0), _KeepAliveHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with JDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                max_503_retries=2,
                retry_backoff_s=0.01,
            ) as client:
                self.assertEqual(client.health()["status"], "ok")
                pooled_conn = client._pool.queue[-1]
                prior_resp = getattr(pooled_conn, "_HTTPConnection__response", None)
                self.assertTrue(prior_resp is None or prior_resp.isclosed())
                verdict = client.evaluate(
                    "Audit compliance dossier.",
                    {"approve": {"type": "noul", "instructions": "Approve?"}},
                    cot_policy=CotPolicy(mode="selective", max_thought_tokens=128, latency_budget_ms=5000),
                )
                # All 4 HTTP round-trips (GET /health + two 503 retries + final 200) share 1 TCP connection
                self.assertEqual(state["connections"], 1)
                self.assertEqual(state["attempts"], 3)
                self.assertEqual(state["seen_body"]["cotPolicy"]["mode"], "selective")
                self.assertEqual(state["seen_body"]["cotPolicy"]["maxThoughtTokens"], 128)
                self.assertEqual(verdict.receipt.execution_path, "system2_cot")
                self.assertEqual(verdict.receipt.output_tokens, 31)
                self.assertEqual(verdict.receipt.thought_tokens, 31)
                self.assertEqual(verdict.receipt.cot_hit_cap, False)
                self.assertEqual(verdict.receipt.cot_calibrator_sha256, "cotsha")
                self.assertEqual(verdict.answers["approve"].cot_applied, True)
                self.assertEqual(verdict.answers["approve"].thought_tokens, 31)
                self.assertEqual(verdict.answers["approve"].temperature_used, 0.85)
                self.assertIsInstance(verdict.gate, RiskGateDecision)
                assert verdict.gate is not None
                self.assertEqual(verdict.gate.action, "allow")
                self.assertEqual(verdict.gate.reason_code, "CLEAR_ALLOW")
        finally:
            server.shutdown()
            server.server_close()

    def test_unix_domain_socket_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = os.path.join(tmp, "systemone.sock")
            server = _UnixThreadingServer(sock_path, _build_mock_handler())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with JDecisionClient(socket_path=sock_path) as client:
                    self.assertEqual(client.health()["status"], "ok")
                    verdict = client.evaluate(
                        "Safe local payload.",
                        {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}},
                    )
                    self.assertTrue(verdict.answers["route"].is_singleton)
                    self.assertFalse(verdict.ood.abstained)
            finally:
                server.shutdown()
                server.server_close()

    def test_concurrent_lifo_connection_pool_ready_and_compose_lan_ipv6_ula(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        # 1. Verify LifoQueue connection pooling executes requests concurrently (not serialized behind 1 socket lock)
        class _SlowHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/ready":
                    body = json.dumps({"ready": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                time.sleep(0.08)
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with JDecisionClient(base_url=f"http://127.0.0.1:{port}", pool_size=4) as client:
                self.assertEqual(client.ready()["ready"], True)
                t0 = time.monotonic()
                with ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(lambda _i: client.health()["status"], range(4)))
                elapsed = time.monotonic() - t0
                self.assertEqual(results, ["ok"] * 4)
                # 4 x 0.08s sequential would be >= 0.32s; pooled concurrent finishes well under 0.25s
                self.assertLess(elapsed, 0.25)
        finally:
            server.shutdown()
            server.server_close()

        # 2. Verify IPv6 ULA, single-label Compose names, and host.docker.internal with allow_lan=True + DNS gate
        self.assertEqual(validate_local_host("vllm", allow_lan=True), "vllm")
        self.assertEqual(validate_local_host("host.docker.internal", allow_lan=True), "host.docker.internal")
        self.assertEqual(validate_local_host("fd00::1", allow_lan=True), "fd00::1")
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("fd00::1", allow_lan=False)
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("2130706433", allow_lan=True)

        with mock.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::1", 8080, 0, 0))],
        ):
            self.assertEqual(_resolve_and_validate_host("vllm", 8080, True), "fd00::1")

        with mock.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 8080))],
        ):
            with self.assertRaises(WanEgressForbiddenError):
                _resolve_and_validate_host("vllm", 8080, True)

        # 3. Verify extended CotPolicy fields and bounds (16..2048)
        policy = CotPolicy(
            mode="selective",
            max_thought_tokens=2048,
            cot_trigger="confidence_threshold",
            cot_confidence_threshold=0.9,
            brevity_profile="concise",
        )
        self.assertEqual(
            policy.to_payload(),
            {
                "mode": "selective",
                "maxThoughtTokens": 2048,
                "cotTrigger": "confidence_threshold",
                "cotConfidenceThreshold": 0.9,
                "brevityProfile": "concise",
            },
        )
        with self.assertRaises(ValueError):
            CotPolicy(mode="selective", max_thought_tokens=2049).to_payload()

    def test_api_key_port_zero_and_no_timeout_retry(self) -> None:
        with self.assertRaises(ValueError):
            JDecisionClient(base_url="http://127.0.0.1:0")

        state: dict[str, Any] = {"post_calls": 0, "seen_auth": None}

        class _TimeoutHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                state["seen_auth"] = self.headers.get("Authorization")
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                content_len = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(content_len)
                state["post_calls"] += 1
                time.sleep(0.35)
                body = json.dumps({"verdict": {"status": "DECIDED", "abstained": False, "answers": {}, "ood": {"checked": False, "abstained": False, "distance": 0.0, "thresholdTau": 1.0, "gamma": 0.0, "trapSphereTriggered": False}, "receipt": {"receiptVersion": 1, "modelId": "m", "language": "en", "outputTokens": 0, "wanEgressBytes": 0, "promptTokens": 1, "latencyMs": 1.0, "questionHashes": {}, "priorCacheHits": 0, "priorCacheMisses": 0, "executionPath": "neural", "receiptSha256": "x"}}}).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TimeoutHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with JDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                api_key="my-secret-key",
                timeout_s=0.12,
            ) as client:
                # Warm keep-alive socket and verify api_key Bearer injection
                self.assertEqual(client.health()["status"], "ok")
                self.assertEqual(state["seen_auth"], "Bearer my-secret-key")
                # TimeoutError on reused keep-alive POST MUST raise immediately without replaying
                with self.assertRaises(TimeoutError):
                    client.evaluate(
                        "Slow CoT timeout test",
                        {"q": {"type": "noul", "instructions": "Ok?"}},
                    )
                self.assertEqual(state["post_calls"], 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_ipv6_imds_forbidden_headers_and_response_size_cap(self) -> None:
        self.assertEqual(DEFAULT_MAX_RESPONSE_BYTES, 16 * 1024 * 1024)

        for imds_host in ("fd00:ec2::254", "[fd00:ec2::254]", "fd00:ec2::253", "fd00:ec2::123"):
            with self.assertRaises(WanEgressForbiddenError):
                validate_local_host(imds_host, allow_lan=True)
            with self.assertRaises(WanEgressForbiddenError):
                JDecisionClient(base_url=f"http://[{imds_host.strip('[]')}]/latest/meta-data/", allow_lan=True)
            with mock.patch(
                "socket.getaddrinfo",
                return_value=[(socket.AF_INET6, socket.SOCK_STREAM, 0, "", (imds_host.strip("[]"), 8080, 0, 0))],
            ):
                with self.assertRaises(WanEgressForbiddenError):
                    _resolve_and_validate_host("metadata.local", 8080, allow_lan=True)

        self.assertEqual(validate_local_host("[fd12:3456:789a::1]", allow_lan=True), "fd12:3456:789a::1")

        for hdr in (
            "Host",
            "Content-Length",
            "Connection",
            "Content-Type",
            "Transfer-Encoding",
            "TE",
            "Upgrade",
            "Proxy-Authorization",
        ):
            with self.assertRaises(ValueError):
                JDecisionClient(base_url="http://127.0.0.1:4460", headers={hdr: "evil"})

        for bad_val in ("a\x01b", "a\x1bb", "a\x7fb"):
            with self.assertRaises(ValueError):
                JDecisionClient(base_url="http://127.0.0.1:4460", headers={"X-Trace": bad_val})
            with self.assertRaises(ValueError):
                JDecisionClient(base_url="http://127.0.0.1:4460", api_key=bad_val)

        class _BigHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/declared-big":
                    body = json.dumps({"pad": "x" * 512}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/chunked-big":
                    body = b'{"pad":"' + (b"y" * 256) + b'"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n\r\n")
                    return
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BigHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with JDecisionClient(base_url=f"http://127.0.0.1:{port}", max_response_bytes=128) as client:
                self.assertEqual(client.health()["status"], "ok")
                with self.assertRaises(ResponseTooLargeError):
                    client._request_json("GET", "/declared-big")
                with self.assertRaises(ResponseTooLargeError):
                    client._request_json("GET", "/chunked-big")
        finally:
            server.shutdown()
            server.server_close()

    def test_wave5a5_zone_ids_bare_userinfo_and_imds_error_fidelity(self) -> None:
        from j_decision.client import WanEgressForbiddenError, validate_local_host

        for bad_host in ("::1%lo", "[::1%lo]", "fe80::1%eth0"):
            with self.assertRaises(WanEgressForbiddenError):
                validate_local_host(bad_host, allow_lan=True)

        for bad_url in (
            "http://@127.0.0.1:4460",
            "http://user@127.0.0.1:4460",
            "http://user:pass@127.0.0.1:4460",
            "http://[::1%25lo]:4460",
        ):
            with self.assertRaises(WanEgressForbiddenError):
                JDecisionClient(base_url=bad_url, allow_lan=True)

        with self.assertRaisesRegex(WanEgressForbiddenError, "Cloud metadata IPv6"):
            validate_local_host("fd00:ec2::254", allow_lan=True)

    def test_wave5b5_null_conformal_threshold_fail_closed_client_bounds_and_ready_no_retry(self) -> None:
        from j_decision.client import CotPolicy, JDecisionHttpError

        # 1. NaN/Inf/bool validation on timeout_s, retry_backoff_s, max_503_retries
        for bad_timeout in (float("nan"), float("inf"), float("-inf"), True, False, 0, -1):
            with self.assertRaises(ValueError):
                JDecisionClient(base_url="http://127.0.0.1:4460", timeout_s=bad_timeout)  # type: ignore[arg-type]
        for bad_backoff in (float("nan"), float("inf"), float("-inf"), True, False, -0.1):
            with self.assertRaises(ValueError):
                JDecisionClient(base_url="http://127.0.0.1:4460", retry_backoff_s=bad_backoff)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            JDecisionClient(base_url="http://127.0.0.1:4460", max_503_retries=True)  # type: ignore[arg-type]

        # 2. cot_confidence_threshold in (0, 1] matches TypeScript schema.ts
        self.assertEqual(CotPolicy(cot_confidence_threshold=1.0).to_payload()["cotConfidenceThreshold"], 1.0)
        for bad_thresh in (0.0, -0.1, 1.0001, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                CotPolicy(cot_confidence_threshold=bad_thresh).to_payload()

        # 3. JSON null conformal thresholds restore +Infinity fail-closed vs omitted None + ready() 503 no-retry
        attempts = {"ready": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/ready":
                    attempts["ready"] += 1
                    body = json.dumps({"error": "not ready"}).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Retry-After", "5")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/v1/systemone":
                    payload = {
                        "verdict": {
                            "requestId": "req-5b5",
                            "schemaHash": "0" * 64,
                            "language": "en",
                            "answers": {
                                "q_null": {
                                    "questionId": "q_null",
                                    "questionType": "noul",
                                    "optionKeys": ["yes", "no"],
                                    "probabilities": {"yes": 0.9, "no": 0.1},
                                    "debiasedLogits": {"yes": 2.0, "no": 0.0},
                                    "topOption": "yes",
                                    "confidence": 0.9,
                                    "conformalSet": ["yes"],
                                    "isSingleton": True,
                                    "abstained": False,
                                    "nonconformityCut": None,
                                    "singletonConfidenceThreshold": None,
                                    "resolutionPath": "neural_pass1",
                                },
                                "q_omit": {
                                    "questionId": "q_omit",
                                    "questionType": "noul",
                                    "optionKeys": ["yes", "no"],
                                    "probabilities": {"yes": 0.9, "no": 0.1},
                                    "debiasedLogits": {"yes": 2.0, "no": 0.0},
                                    "topOption": "yes",
                                    "confidence": 0.9,
                                    "conformalSet": ["yes"],
                                    "isSingleton": True,
                                    "abstained": False,
                                    "resolutionPath": "neural_pass1",
                                },
                            },
                            "ood": {
                                "checked": True,
                                "abstained": False,
                                "distance": 0.1,
                                "thresholdTau": None,
                            },
                            "abstained": False,
                            "totalLatencyMs": 1.0,
                            "receipt": {
                                "schemaVersion": "1.0.0",
                                "requestId": "req-5b5",
                                "timestampIso": "2026-12-01T00:00:00Z",
                                "modelId": "mock",
                                "schemaHash": "0" * 64,
                                "language": "en",
                                "abstained": False,
                                "singletonConfidenceThreshold": None,
                                "totalLatencyMs": 1.0,
                            },
                        },
                    }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = JDecisionClient(
            base_url=f"http://127.0.0.1:{port}",
            max_503_retries=3,
            retry_backoff_s=2.0,
        )
        try:
            t0 = time.monotonic()
            with self.assertRaises(JDecisionHttpError) as ctx:
                client.ready()
            elapsed = time.monotonic() - t0
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertEqual(attempts["ready"], 1)
            self.assertLess(elapsed, 0.5)

            res = client.evaluate(
                context="Test null thresholds",
                questions={
                    "q_null": {"type": "noul", "instructions": "Approve?"},
                    "q_omit": {"type": "noul", "instructions": "Approve?"},
                },
            )
            self.assertTrue(math.isinf(res.answers["q_null"].nonconformity_cut or 0.0))
            self.assertTrue(math.isinf(res.answers["q_null"].singleton_confidence_threshold or 0.0))
            self.assertIsNone(res.answers["q_omit"].nonconformity_cut)
            self.assertIsNone(res.answers["q_omit"].singleton_confidence_threshold)
            self.assertTrue(math.isinf(res.ood.threshold_tau))
            self.assertTrue(math.isinf(res.receipt.singleton_confidence_threshold or 0.0))
        finally:
            client.close()
            server.shutdown()
            server.server_close()

    def test_wave8c_allowed_lan_domains_and_all_aaaa_ssrf_guard(self) -> None:
        import asyncio
        from unittest import mock

        from j_decision.client import (
            AsyncJDecisionClient,
            WanEgressForbiddenError,
            _async_resolve_and_validate_hosts,
            _resolve_and_validate_hosts,
            validate_allowed_lan_domains,
            validate_local_host,
        )

        # Valid suffixes pass and normalize
        self.assertEqual(
            validate_allowed_lan_domains([".svc", ".svc.cluster.local.", ".bank.internal"]),
            (".svc", ".svc.cluster.local", ".bank.internal"),
        )

        # Reject wildcards, bare public TLDs, 2-level ccTLD public suffixes, and non-suffix strings
        for bad in ("*", "*.svc", ".com", ".sa", ".io", ".com.sa", ".co.uk", "svc.cluster.local", "..", ""):
            with self.assertRaises(WanEgressForbiddenError):
                validate_allowed_lan_domains([bad])
        with self.assertRaises(TypeError):
            validate_allowed_lan_domains(".svc.cluster.local")  # type: ignore[arg-type]

        # Host validation
        self.assertEqual(
            validate_local_host(
                "j-decision.prod.svc.cluster.local",
                allow_lan=False,
                allowed_lan_domains=[".svc.cluster.local"],
            ),
            "j-decision.prod.svc.cluster.local",
        )
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("evil.example.com", allow_lan=True, allowed_lan_domains=[".svc.cluster.local"])
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("svc.cluster.local", allow_lan=False, allowed_lan_domains=[".svc.cluster.local"])
        with self.assertRaises(WanEgressForbiddenError):
            validate_local_host("bank.internal", allow_lan=True, allowed_lan_domains=[".bank.internal"])

        # Sync post-DNS checks over ALL A/AAAA records: pure RFC1918 passes; mixed [10.96.0.12, 8.8.8.8] fails closed
        good_infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd12:3456:789a::1", 4460, 0, 0)),
        ]
        mixed_wan_infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 4460)),
        ]
        imds_v6_infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00:ec2::254", 4460, 0, 0)),
        ]

        with mock.patch("socket.getaddrinfo", return_value=good_infos):
            ips = _resolve_and_validate_hosts(
                "j-decision.prod.svc.cluster.local",
                4460,
                allow_lan=False,
                allowed_lan_domains=[".svc.cluster.local"],
            )
            self.assertEqual(ips, ["10.96.0.12", "fd12:3456:789a::1"])

        for bad_infos in (mixed_wan_infos, imds_v6_infos):
            with mock.patch("socket.getaddrinfo", return_value=bad_infos):
                with self.assertRaises(WanEgressForbiddenError) as ctx:
                    _resolve_and_validate_hosts(
                        "j-decision.prod.svc.cluster.local",
                        4460,
                        allow_lan=True,
                        allowed_lan_domains=[".svc.cluster.local"],
                    )
                self.assertEqual(ctx.exception.code, "ERR_WAN_EGRESS_FORBIDDEN")

        # Async post-DNS all-A/AAAA parity
        async def _check_async() -> None:
            loop = asyncio.get_running_loop()

            async def _fake_good(*_args: Any, **_kwargs: Any) -> list[Any]:
                return good_infos

            async def _fake_mixed(*_args: Any, **_kwargs: Any) -> list[Any]:
                return mixed_wan_infos

            with mock.patch.object(loop, "getaddrinfo", side_effect=_fake_good):
                ips_async = await _async_resolve_and_validate_hosts(
                    loop,
                    "j-decision.prod.svc.cluster.local",
                    4460,
                    allow_lan=False,
                    allowed_lan_domains=[".svc.cluster.local"],
                )
                self.assertEqual(ips_async, ["10.96.0.12", "fd12:3456:789a::1"])

            with mock.patch.object(loop, "getaddrinfo", side_effect=_fake_mixed):
                with self.assertRaises(WanEgressForbiddenError) as ctx_async:
                    await _async_resolve_and_validate_hosts(
                        loop,
                        "j-decision.prod.svc.cluster.local",
                        4460,
                        allow_lan=True,
                        allowed_lan_domains=[".svc.cluster.local"],
                    )
                self.assertEqual(ctx_async.exception.code, "ERR_WAN_EGRESS_FORBIDDEN")

            # Constructor accepts allowed_lan_domains on sync & async clients
            with JDecisionClient(
                base_url="http://j-decision.prod.svc.cluster.local:4460",
                allowed_lan_domains=[".svc.cluster.local"],
            ) as sync_cli:
                self.assertEqual(sync_cli._allowed_lan_domains, (".svc.cluster.local",))
            async with AsyncJDecisionClient(
                base_url="http://j-decision.prod.svc.cluster.local:4460",
                allowed_lan_domains=[".svc.cluster.local"],
            ) as async_cli:
                self.assertEqual(async_cli._allowed_lan_domains, (".svc.cluster.local",))

        asyncio.run(_check_async())

    def test_wave8d_jdecision_error_retryable_per_request_timeout_typed_builders_and_batch(self) -> None:
        import asyncio

        from j_decision import (
            AsyncJDecisionClient,
            JDecisionClient,
            JDecisionError,
            JDecisionHttpError,
            choice_question,
            noul_question,
            score_question,
        )

        # TypedDict helper builders
        q_noul = noul_question("Approve transfer?", positive_label="Approve", negative_label="Block")
        self.assertEqual(q_noul["type"], "noul")
        self.assertEqual(q_noul["positiveLabel"], "Approve")
        q_choice = choice_question("Route ticket?", {"billing": "Billing", "fraud": "Fraud"})
        self.assertEqual(q_choice["type"], "choice")
        q_score = score_question("Risk level?", levels=[1, 2, 3, 4, 5])
        self.assertEqual(q_score["levels"], [1, 2, 3, 4, 5])

        class _Wave8DHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    time.sleep(0.18)
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_req = self.rfile.read(length).decode("utf-8")
                req_json = json.loads(raw_req)
                if self.path == "/v1/systemone":
                    txt = str((req_json.get("context") or {}).get("text", ""))
                    if "TRIGGER_422" in txt:
                        body = json.dumps(
                            {
                                "error": {
                                    "code": "ERR_MISSING_TOKEN_PROBS",
                                    "message": "Missing probs.",
                                    "messageAr": "لم يُرجِع النموذج احتمالات الرموز المطلوبة.",
                                }
                            }
                        ).encode("utf-8")
                        self.send_response(422)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if "TRIGGER_503" in txt:
                        body = json.dumps(
                            {"error": {"code": "ERR_SERVER_OVERLOADED", "message": "Busy"}}
                        ).encode("utf-8")
                        self.send_response(503)
                        self.send_header("Retry-After", "2")
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                if self.path == "/v1/systemone/batch":
                    items = req_json.get("items") or []
                    results = []
                    for i, _it in enumerate(items):
                        if i == 1:
                            results.append(
                                {
                                    "index": i,
                                    "ok": False,
                                    "statusCode": 422,
                                    "error": {
                                        "code": "ERR_MISSING_TOKEN_PROBS",
                                        "message": "Missing probs",
                                        "messageAr": "احتمالات مفقودة",
                                    },
                                }
                            )
                        else:
                            results.append(
                                {
                                    "index": i,
                                    "ok": True,
                                    "id": f"sys1_batch_{i}",
                                    "object": "decision.systemone",
                                    "model": "mock-8d",
                                    "verdict": {
                                        "status": "decided",
                                        "abstained": False,
                                        "language": "en",
                                        "answers": {
                                            "q1": {
                                                "questionId": "q1",
                                                "questionType": "noul",
                                                "status": "decided",
                                                "topOption": "yes",
                                                "confidence": 0.95,
                                                "probabilities": {"yes": 0.95, "no": 0.05},
                                                "rawProbabilities": {"yes": 0.95, "no": 0.05},
                                                "conformalSet": ["yes"],
                                                "isSingleton": True,
                                                "abstained": False,
                                                "schemaHash": "a" * 64,
                                            }
                                        },
                                        "ood": {
                                            "checked": True,
                                            "abstained": False,
                                            "distance": 0.1,
                                            "thresholdTau": 1.0,
                                            "gamma": 0.0,
                                        },
                                        "receipt": {
                                            "receiptVersion": 1,
                                            "modelId": "mock-8d",
                                            "language": "en",
                                            "outputTokens": 0,
                                            "wanEgressBytes": 0,
                                            "promptTokens": 12,
                                            "latencyMs": 1.0,
                                            "receiptSha256": "b" * 64,
                                        },
                                    },
                                }
                            )
                    body = json.dumps(
                        {
                            "id": "sys1b_1234",
                            "object": "decision.systemone.batch",
                            "model": "mock-8d",
                            "results": results,
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Wave8DHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with JDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout_s=5.0,
                max_503_retries=0,
            ) as client:
                # 1. 422 -> JDecisionError & JDecisionHttpError with retryable=False and message_ar
                with self.assertRaises(JDecisionError) as ctx_422:
                    client.evaluate("TRIGGER_422", {"q1": q_noul})
                self.assertIsInstance(ctx_422.exception, JDecisionHttpError)
                self.assertEqual(ctx_422.exception.status_code, 422)
                self.assertEqual(ctx_422.exception.code, "ERR_MISSING_TOKEN_PROBS")
                self.assertFalse(ctx_422.exception.retryable)
                self.assertIn("احتمالات", ctx_422.exception.message_ar or "")

                # 2. 503 -> retryable=True and retry_after_s parsed
                with self.assertRaises(JDecisionError) as ctx_503:
                    client.evaluate("TRIGGER_503", {"q1": q_noul})
                self.assertEqual(ctx_503.exception.status_code, 503)
                self.assertTrue(ctx_503.exception.retryable)
                self.assertEqual(ctx_503.exception.retry_after_s, 2.0)

                # 3. Per-request timeout_s overrides default 5.0s
                with self.assertRaises(TimeoutError):
                    client.health(timeout_s=0.05)
                # Longer per-request timeout succeeds
                self.assertEqual(client.health(timeout_s=2.0)["status"], "ok")

                # 4. Sync evaluate_batch()
                batch = client.evaluate_batch(
                    [
                        {"context": "Item 0", "questions": {"q1": q_noul}},
                        {"context": "Item 1", "questions": {"q1": q_noul}},
                    ],
                    timeout_s=2.0,
                )
                self.assertEqual(len(batch.results), 2)
                self.assertTrue(batch.results[0].ok)
                assert batch.results[0].verdict is not None
                self.assertEqual(batch.results[0].verdict.answers["q1"].top_option, "yes")
                self.assertFalse(batch.results[1].ok)
                self.assertEqual(batch.results[1].status_code, 422)
                self.assertEqual(batch.results[1].error_message_ar, "احتمالات مفقودة")

            # 5. Async per-request timeout_s + evaluate_batch()
            async def _check_async_8d() -> None:
                async with AsyncJDecisionClient(
                    base_url=f"http://127.0.0.1:{port}",
                    timeout_s=5.0,
                    max_503_retries=0,
                ) as acli:
                    with self.assertRaises(TimeoutError):
                        await acli.health(timeout_s=0.05)
                    self.assertEqual((await acli.health(timeout_s=2.0))["status"], "ok")
                    abatch = await acli.evaluate_batch(
                        [
                            {"context": "Async 0", "questions": {"q1": q_noul}},
                            {"context": "Async 1", "questions": {"q1": q_noul}},
                        ],
                        timeout_s=2.0,
                    )
                    self.assertEqual(len(abatch.results), 2)
                    self.assertTrue(abatch.results[0].ok)
                    self.assertFalse(abatch.results[1].ok)

            asyncio.run(_check_async_8d())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_wave8_hardening_sync_wallclock_deadline_accept_language_http_date_and_fastapi_fail_closed(self) -> None:
        import asyncio
        import email.utils
        import importlib.util
        import os

        from j_decision.client import (
            AsyncJDecisionClient,
            JDecisionClient,
            JDecisionHttpError,
            _parse_retry_after_header,
        )

        # 1. HTTP-date Retry-After parsing (future date -> > 0s; past date -> 0.0s)
        future_date = email.utils.formatdate(time.time() + 12.0, usegmt=True)
        parsed_future = _parse_retry_after_header(future_date)
        self.assertIsNotNone(parsed_future)
        assert parsed_future is not None
        self.assertGreater(parsed_future, 1.0)
        past_date = email.utils.formatdate(time.time() - 60.0, usegmt=True)
        self.assertEqual(_parse_retry_after_header(past_date), 0.0)

        # 2. accept_language validation
        with self.assertRaises(ValueError):
            JDecisionClient(base_url="http://127.0.0.1:4460", accept_language="fr")  # type: ignore[arg-type]

        seen_accept_lang: list[str | None] = []

        class _HardeningHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                seen_accept_lang.append(self.headers.get("Accept-Language"))
                if self.path == "/trickle":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    try:
                        self.wfile.write(b"{")
                        self.wfile.flush()
                        for _ in range(40):
                            time.sleep(0.03)
                            self.wfile.write(b" ")
                            self.wfile.flush()
                    except OSError:
                        pass
                    return
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/ready":
                    body = json.dumps({"error": {"code": "ERR_SERVER_OVERLOADED", "messageAr": "الخدمة مشغولة"}}).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", email.utils.formatdate(time.time() + 5.0, usegmt=True))
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req_obj = json.loads(raw)
                ctx_text = req_obj["context"]["text"]
                top_opt = "yes" if "UNSAFE" in ctx_text else "no"
                is_sing = "AMBIGUOUS" not in ctx_text
                payload = {
                    "id": "sys1_nogate",
                    "object": "decision.systemone",
                    "model": "mock-nogate",
                    "verdict": {
                        "language": "en",
                        "answers": {
                            "q_safety": {
                                "questionId": "q_safety",
                                "questionType": "noul",
                                "status": "ok",
                                "topOption": top_opt,
                                "confidence": 0.96 if is_sing else 0.52,
                                "probabilities": {"yes": 0.96, "no": 0.04} if top_opt == "yes" else {"yes": 0.04, "no": 0.96},
                                "rawProbabilities": {"yes": 0.96, "no": 0.04},
                                "conformalSet": [top_opt] if is_sing else ["yes", "no"],
                                "isSingleton": is_sing,
                                "abstained": False,
                                "schemaHash": "a" * 64,
                            }
                        },
                        "ood": {"checked": False, "abstained": False, "distance": 0.0, "thresholdTau": 1.0, "gamma": 0.0},
                        "abstained": False,
                        "totalLatencyMs": 1.0,
                        "receipt": {
                            "schemaVersion": "1.0.0",
                            "requestId": "req-nogate",
                            "timestampIso": "2026-12-01T00:00:00Z",
                            "modelId": "mock-nogate",
                            "schemaHash": "a" * 64,
                            "language": "en",
                            "abstained": False,
                            "wanEgressBytes": 0,
                            "totalLatencyMs": 1.0,
                            "receiptSha256": "c" * 64,
                        },
                    },
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HardeningHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with JDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                accept_language="ar",
                timeout_s=5.0,
                max_503_retries=0,
            ) as cli:
                self.assertEqual(cli.health()["status"], "ok")
                self.assertEqual(seen_accept_lang[-1], "ar")

                # HTTP-date Retry-After populates retry_after_s on JDecisionHttpError
                with self.assertRaises(JDecisionHttpError) as ctx_ra:
                    cli.ready()
                self.assertIsNotNone(ctx_ra.exception.retry_after_s)
                assert ctx_ra.exception.retry_after_s is not None
                self.assertGreater(ctx_ra.exception.retry_after_s, 0.5)

                # Slow-trickle response MUST hit total wall-clock timeout_s deadline (~0.15s) instead of hanging
                t0 = time.monotonic()
                with self.assertRaises(TimeoutError):
                    cli._request_json("GET", "/trickle", retry_on_503=False, timeout_s=0.15)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 0.8)

            # 503 Retry-After (5s) with max_503_retries=2 MUST NOT sleep past per-request timeout_s=0.15
            with JDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout_s=5.0,
                max_503_retries=2,
            ) as retry_cli:
                t_ra = time.monotonic()
                with self.assertRaises(JDecisionHttpError) as ctx_503_cap:
                    retry_cli._request_json("GET", "/ready", retry_on_503=True, timeout_s=0.15)
                self.assertEqual(ctx_503_cap.exception.status_code, 503)
                self.assertLess(time.monotonic() - t_ra, 0.5)

            # FastAPI recipe fails CLOSED when server omits gate (e.g. without --risk-gate)
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
            recipe_path = os.path.join(repo_root, "examples", "integrations", "fastapi_middleware.py")
            spec = importlib.util.spec_from_file_location("fastapi_middleware_test", recipe_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            async def _check_recipe() -> None:
                async with AsyncJDecisionClient(
                    base_url=f"http://127.0.0.1:{port}",
                    accept_language="ar",
                    timeout_s=5.0,
                ) as acli:
                    st_unsafe, body_unsafe = await mod.evaluate_request_gate(acli, "UNSAFE payload")
                    self.assertEqual(st_unsafe, 403)
                    self.assertEqual(body_unsafe["action"], "deny")
                    st_ambig, body_ambig = await mod.evaluate_request_gate(acli, "AMBIGUOUS payload")
                    self.assertEqual(st_ambig, 428)
                    self.assertEqual(body_ambig["action"], "stepUp")
                    st_safe, body_safe = await mod.evaluate_request_gate(acli, "SAFE benign payload")
                    self.assertEqual(st_safe, 200)
                    self.assertEqual(body_safe["action"], "allow")

            asyncio.run(_check_recipe())
        finally:
            srv.shutdown()
            srv.server_close()


class TestWaveE1SdkParity(unittest.TestCase):
    def test_noul_and_score_question_wire_fields_and_deprecated_aliases(self) -> None:
        import warnings
        from j_decision import noul_question, score_question

        q_modern = noul_question(
            "Approve?",
            positive_label="Allow",
            negative_label="Deny",
            complement_instructions="Opposite polarity check",
        )
        self.assertEqual(q_modern["positiveLabel"], "Allow")
        self.assertEqual(q_modern["negativeLabel"], "Deny")
        self.assertEqual(q_modern["complementInstructions"], "Opposite polarity check")
        self.assertNotIn("yesLabel", q_modern)
        self.assertNotIn("noLabel", q_modern)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            q_legacy = noul_question("Approve?", yes_label="Yes", no_label="No")
        self.assertEqual(q_legacy["positiveLabel"], "Yes")
        self.assertEqual(q_legacy["negativeLabel"], "No")
        self.assertGreaterEqual(
            sum(1 for w in caught if issubclass(w.category, DeprecationWarning)),
            2,
        )

        with self.assertRaises(ValueError):
            noul_question("Approve?", positive_label="Allow", yes_label="Yes")
        with self.assertRaises(ValueError):
            noul_question("Approve?", negative_label="Deny", no_label="No")

        q_score = score_question(
            "Severity?",
            levels=[1, 2, 3],
            level_descriptions={"1": "Low", "3": "High"},
        )
        self.assertEqual(q_score["levels"], [1, 2, 3])
        self.assertEqual(q_score["levelDescriptions"], {"1": "Low", "3": "High"})

    def test_json_allow_nan_false_and_strict_infinity_parsing(self) -> None:
        from j_decision import JDecisionError
        from j_decision.client import _encode_json_body, _parse_verdict

        with self.assertRaises(JDecisionError) as ctx_nan:
            _encode_json_body({"x": float("nan")})
        self.assertEqual(ctx_nan.exception.code, "ERR_INVALID_REQUEST_PAYLOAD")

        with self.assertRaises(JDecisionError):
            _encode_json_body({"x": float("inf")})

        valid_payload = {
            "verdict": {
                "status": "decided",
                "abstained": False,
                "language": "en",
                "answers": {
                    "q1": {
                        "questionId": "q1",
                        "questionType": "noul",
                        "status": "decided",
                        "topOption": "yes",
                        "confidence": 0.91,
                        "probabilities": {"yes": 0.91, "no": 0.09},
                        "rawProbabilities": {"yes": 0.9, "no": 0.1},
                        "conformalSet": ["yes"],
                        "isSingleton": True,
                        "abstained": False,
                        "schemaHash": "abc",
                        "nonconformityCut": "Infinity",
                        "singletonConfidenceThreshold": 0.85,
                        "conformalApplied": True,
                    }
                },
                "ood": {
                    "checked": True,
                    "abstained": False,
                    "distance": 0.25,
                    "thresholdTau": "Infinity",
                    "gamma": 1.0,
                    "trapSphereTriggered": False,
                },
                "receipt": {
                    "receiptVersion": 1,
                    "modelId": "j-decision-4b",
                    "language": "en",
                    "outputTokens": 0,
                    "wanEgressBytes": 0,
                    "promptTokens": 12,
                    "latencyMs": 4.2,
                    "receiptSha256": "deadbeef",
                    "cotScopeStatus": "bypassed",
                    "requestContextSha256": "ctxsha",
                    "timestampIso": "2026-12-04T00:00:00Z",
                    "actorId": "analyst-1",
                    "conformalApplied": True,
                },
            }
        }
        parsed = _parse_verdict(valid_payload)
        self.assertTrue(math.isinf(parsed.answers["q1"].nonconformity_cut or 0.0))
        self.assertTrue(math.isinf(parsed.ood.threshold_tau))
        self.assertEqual(parsed.answers["q1"].conformal_applied, True)
        self.assertEqual(parsed.receipt.cot_scope_status, "bypassed")
        self.assertEqual(parsed.receipt.request_context_sha256, "ctxsha")
        self.assertEqual(parsed.receipt.timestamp_iso, "2026-12-04T00:00:00Z")
        self.assertEqual(parsed.receipt.actor_id, "analyst-1")
        self.assertEqual(parsed.receipt.conformal_applied, True)

        for bad_inf in ("inf", "-Infinity", "nan", "-inf", "1e999x"):
            bad_payload = json.loads(json.dumps(valid_payload))
            bad_payload["verdict"]["answers"]["q1"]["nonconformityCut"] = bad_inf
            with self.assertRaises(JDecisionError):
                _parse_verdict(bad_payload)

        malformed_float = json.loads(json.dumps(valid_payload))
        malformed_float["verdict"]["answers"]["q1"]["confidence"] = "not-a-float"
        with self.assertRaises(JDecisionError):
            _parse_verdict(malformed_float)

    def test_build_evaluate_body_context_wins_precedence(self) -> None:
        from j_decision import noul_question
        from j_decision.client import _build_evaluate_body

        body = _build_evaluate_body(
            {"text": "Refund #12", "domain": "fintech", "featureSource": "ctx_embed"},
            {"q1": noul_question("Approve?")},
            domain="fallback-domain",
            language="ar",
            feature_source="kwarg_embed",
        )
        self.assertEqual(body["context"]["domain"], "fintech")
        self.assertEqual(body["context"]["featureSource"], "ctx_embed")
        self.assertEqual(body["context"]["language"], "ar")


if __name__ == "__main__":
    unittest.main()
