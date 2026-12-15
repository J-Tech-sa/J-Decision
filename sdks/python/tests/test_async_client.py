from __future__ import annotations

import asyncio
import email.utils
import http.client
import http.server
import importlib.util
import io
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
from typing import Any
from unittest import mock

if importlib.util.find_spec("j_decision") is None:
    SDK_ROOT = Path(__file__).resolve().parents[1]
    if str(SDK_ROOT) not in sys.path:
        sys.path.insert(0, str(SDK_ROOT))

from j_decision import (  # noqa: E402
    DEFAULT_MAX_RESPONSE_BYTES,
    AsyncJDecisionClient,
    BatchEvaluationResult,
    CotPolicy,
    JDecisionClient,
    JDecisionError,
    JDecisionHttpError,
    ResponseTooLargeError,
    RiskGateDecision,
    WanEgressForbiddenError,
    choice_question,
    noul_question,
    score_question,
)
from j_decision.client import _async_resolve_and_validate_hosts  # noqa: E402


def _build_mock_handler():
    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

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
            if self.path == "/ready":
                body = json.dumps({"status": "ready", "ready": True, "wanEgressBytes": 0}).encode("utf-8")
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
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw)
            if self.path != "/v1/systemone":
                self.send_response(404)
                self.send_header("Content-Length", "0")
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
                "id": "sys1_async_test",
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

    def handle_error(self, request: Any, client_address: Any) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError, OSError)):
            return
        super().handle_error(request, client_address)


class AsyncJDecisionClientTest(unittest.IsolatedAsyncioTestCase):
    async def test_validation_ssrf_imds_and_header_parity(self) -> None:
        self.assertEqual(DEFAULT_MAX_RESPONSE_BYTES, 16 * 1024 * 1024)

        with self.assertRaises(ValueError):
            AsyncJDecisionClient()
        with self.assertRaises(ValueError):
            AsyncJDecisionClient(base_url="http://127.0.0.1:4460", socket_path="/tmp/x.sock")
        with self.assertRaises(ValueError):
            AsyncJDecisionClient(socket_path="bad\x00path.sock")
        with self.assertRaises(ValueError):
            AsyncJDecisionClient(base_url="ftp://127.0.0.1:4460")
        with self.assertRaises(ValueError):
            AsyncJDecisionClient(base_url="http://127.0.0.1:0")
        with self.assertRaises(TypeError):
            AsyncJDecisionClient(base_url="https://127.0.0.1:4460", ssl_context="not-ssl")  # type: ignore[arg-type]

        for bad_timeout in (float("nan"), float("inf"), float("-inf"), True, False, 0, -1):
            with self.assertRaises(ValueError):
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", timeout_s=bad_timeout)  # type: ignore[arg-type]
        for bad_backoff in (float("nan"), float("inf"), float("-inf"), True, False, -0.1):
            with self.assertRaises(ValueError):
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", retry_backoff_s=bad_backoff)  # type: ignore[arg-type]
        for bad_int in (True, False, 0, -1):
            with self.assertRaises(ValueError):
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", pool_size=bad_int)
            with self.assertRaises(ValueError):
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", max_response_bytes=bad_int)
        with self.assertRaises(ValueError):
            AsyncJDecisionClient(base_url="http://127.0.0.1:4460", max_503_retries=True)  # type: ignore[arg-type]

        for wan_or_ssrf in (
            "https://8.8.8.8:443",
            "https://api.example.com",
            "http://0.0.0.0:4460",
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.0.1:8080",
            "http://[fe80::1]:8080",
            "http://[::ffff:169.254.169.254]:8080",
            "http://[::ffff:8.8.8.8]:8080",
            "http://100.64.0.1:8080",
            "http://172.32.0.1:8080",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://[fd00:ec2::253]:8080",
            "http://[fd00:ec2::123]:8080",
            "http://@127.0.0.1:4460",
            "http://user@127.0.0.1:4460",
            "http://user:pass@127.0.0.1:4460",
            "http://[::1%25lo]:4460",
            "http://::1:4460",
        ):
            with self.assertRaises(WanEgressForbiddenError, msg=f"Expected rejection for {wan_or_ssrf}"):
                AsyncJDecisionClient(base_url=wan_or_ssrf, allow_lan=True)

        with self.assertRaises(WanEgressForbiddenError):
            AsyncJDecisionClient(base_url="http://192.168.1.50:4460", allow_lan=False)
        client_lan = AsyncJDecisionClient(base_url="http://[fd12:3456:789a::1]:4460", allow_lan=True)
        await client_lan.aclose()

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
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", headers={hdr: "evil"})
        with self.assertRaises(ValueError):
            AsyncJDecisionClient(base_url="http://127.0.0.1:4460", headers={"Bad Header": "abc"})
        for bad_val in ("val\r\nInjected: 1", "a\x01b", "a\x1bb", "a\x7fb"):
            with self.assertRaises(ValueError):
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", headers={"X-Trace": bad_val})
            with self.assertRaises(ValueError):
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", api_key=bad_val)

        async with AsyncJDecisionClient(base_url="http://127.0.0.1:4460") as client:
            for bad_thresh in (0.0, -0.1, 1.0001, True, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    await client.evaluate(
                        "Test bad threshold",
                        {"q": {"type": "noul", "instructions": "Ok?"}},
                        cot_policy=CotPolicy(mode="selective", cot_confidence_threshold=bad_thresh),
                    )

    async def test_async_post_dns_ip_revalidation_blocks_rebinding_and_allows_rfc1918(self) -> None:
        loop = asyncio.get_running_loop()
        for bad_records in (
            [],
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 8080))],
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 8080))],
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:169.254.169.254", 8080, 0, 0))],
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00:ec2::254", 8080, 0, 0))],
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 8080)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 8080)),
            ],
        ):
            with mock.patch("socket.getaddrinfo", return_value=bad_records):
                with self.assertRaises(WanEgressForbiddenError):
                    await _async_resolve_and_validate_hosts(loop, "evil.local", 8080, True)
                async with AsyncJDecisionClient(base_url="http://evil.local:8080", allow_lan=True) as client:
                    with self.assertRaises(WanEgressForbiddenError):
                        await client.health()

        for good_ip in ("10.0.1.4", "172.16.0.9", "192.168.1.50", "127.0.0.1"):
            records = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (good_ip, 8080))]
            with mock.patch("socket.getaddrinfo", return_value=records):
                resolved = await _async_resolve_and_validate_hosts(loop, "node.local", 8080, True)
                self.assertEqual(resolved, [good_ip])

        with mock.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::1", 8080, 0, 0))],
        ):
            self.assertEqual(
                await _async_resolve_and_validate_hosts(loop, "vllm", 8080, True),
                ["fd00::1"],
            )

    async def test_async_loopback_http_api_key_trim_and_verdict_parity(self) -> None:
        seen_bodies: list[dict[str, object]] = []
        base_cls = _build_mock_handler()

        class _CapturingHandler(base_cls):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                seen_bodies.append(json.loads(raw))
                self.rfile = io.BytesIO(raw.encode("utf-8"))
                super().do_POST()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CapturingHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            async with AsyncJDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                api_key="  trimmed-secret-key  ",
                headers={"X-Tenant": "riyadh-ops"},
            ) as client:
                health = await client.health()
                self.assertEqual(health["wanEgressBytes"], 0)
                self.assertEqual(health["auth"], "Bearer trimmed-secret-key")
                self.assertEqual(health["xTenant"], "riyadh-ops")
                self.assertEqual(health["host"], f"127.0.0.1:{port}")
                self.assertTrue((await client.ready())["ready"])
                self.assertEqual((await client.models())["data"][0]["id"], "j-decision-4b")

                verdict = await client.evaluate(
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
                    await client.evaluate("   ", {"route": {"type": "noul", "instructions": "Check"}})
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(ctx.exception.code, "ERR_EMPTY_CONTEXT")
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()

    async def test_async_unix_domain_socket_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = os.path.join(tmp, "systemone.sock")
            server = _UnixThreadingServer(sock_path, _build_mock_handler())
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                async with AsyncJDecisionClient(socket_path=sock_path) as client:
                    self.assertEqual((await client.health())["status"], "ok")
                    verdict = await client.evaluate(
                        "Safe local payload.",
                        {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}},
                    )
                    self.assertTrue(verdict.answers["route"].is_singleton)
                    self.assertFalse(verdict.ood.abstained)
            finally:
                await asyncio.to_thread(server.shutdown)
                server.server_close()

    async def test_async_https_self_signed_ssl_context_and_sni(self) -> None:
        openssl_bin = shutil.which("openssl")
        if openssl_bin is None:
            self.skipTest("openssl CLI unavailable for ephemeral self-signed TLS cert")
        with tempfile.TemporaryDirectory() as tmp:
            key_path = os.path.join(tmp, "key.pem")
            cert_path = os.path.join(tmp, "cert.pem")
            await asyncio.to_thread(
                subprocess.run,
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
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                client_ctx = ssl.create_default_context(cafile=cert_path)
                async with AsyncJDecisionClient(
                    base_url=f"https://127.0.0.1:{port}",
                    ssl_context=client_ctx,
                ) as client:
                    health = await client.health()
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["host"], f"127.0.0.1:{port}")
                    verdict = await client.evaluate(
                        "Verify TLS local payload.",
                        {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}},
                    )
                    self.assertEqual(verdict.answers["route"].top_option, "auto")
            finally:
                await asyncio.to_thread(server.shutdown)
                server.server_close()

    async def test_async_keepalive_503_retry_cot_policy_and_ready_zero_retry(self) -> None:
        state: dict[str, Any] = {"connections": 0, "attempts": 0, "ready_attempts": 0, "seen_body": None}

        class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def setup(self) -> None:
                state["connections"] += 1
                super().setup()

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/ready":
                    state["ready_attempts"] += 1
                    err = json.dumps({"error": {"code": "ERR_NOT_READY"}}).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.send_header("Retry-After", "5")
                    self.end_headers()
                    self.wfile.write(err)
                    return
                body = json.dumps({"status": "ok", "wanEgressBytes": 0}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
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
                                "nonconformityCut": None,
                                "singletonConfidenceThreshold": None,
                                "conformalSet": ["yes"],
                                "isSingleton": True,
                                "abstained": False,
                                "resolutionPath": "system2_cot",
                                "cotApplied": True,
                                "thoughtTokens": 31,
                                "cotHitCap": False,
                                "schemaHash": "s123",
                            },
                            "q_omit": {
                                "questionId": "q_omit",
                                "questionType": "noul",
                                "status": "DECIDED",
                                "topOption": "yes",
                                "confidence": 0.95,
                                "probabilities": {"yes": 0.95, "no": 0.05},
                                "conformalSet": ["yes"],
                                "isSingleton": True,
                                "abstained": False,
                                "schemaHash": "s456",
                            },
                        },
                        "ood": {
                            "checked": True,
                            "abstained": False,
                            "distance": 0.9,
                            "thresholdTau": None,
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
                            "singletonConfidenceThreshold": None,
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
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            async with AsyncJDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                max_503_retries=2,
                retry_backoff_s=1.0,
            ) as client:
                t0 = time.monotonic()
                with self.assertRaises(JDecisionHttpError) as ready_ctx:
                    await client.ready()
                self.assertEqual(ready_ctx.exception.status_code, 503)
                self.assertEqual(state["ready_attempts"], 1)
                self.assertLess(time.monotonic() - t0, 0.4)

                self.assertEqual((await client.health())["status"], "ok")
                verdict = await client.evaluate(
                    "Audit compliance dossier.",
                    {
                        "approve": {"type": "noul", "instructions": "Approve?"},
                        "q_omit": {"type": "noul", "instructions": "Approve?"},
                    },
                    cot_policy=CotPolicy(
                        mode="selective",
                        max_thought_tokens=128,
                        latency_budget_ms=5000,
                        cot_trigger="confidence_threshold",
                        cot_confidence_threshold=0.9,
                        brevity_profile="concise",
                    ),
                )
                self.assertEqual(state["connections"], 1)
                self.assertEqual(state["attempts"], 3)
                self.assertEqual(state["seen_body"]["cotPolicy"]["cotConfidenceThreshold"], 0.9)
                self.assertTrue(math.isinf(verdict.answers["approve"].nonconformity_cut or 0.0))
                self.assertTrue(math.isinf(verdict.answers["approve"].singleton_confidence_threshold or 0.0))
                self.assertIsNone(verdict.answers["q_omit"].nonconformity_cut)
                self.assertIsNone(verdict.answers["q_omit"].singleton_confidence_threshold)
                self.assertTrue(math.isinf(verdict.ood.threshold_tau))
                self.assertTrue(math.isinf(verdict.receipt.singleton_confidence_threshold or 0.0))
                self.assertIsInstance(verdict.gate, RiskGateDecision)
                assert verdict.gate is not None
                self.assertEqual(verdict.gate.action, "allow")
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()

    async def test_async_chunked_eof_response_caps_stale_retry_and_no_timeout_replay(self) -> None:
        state: dict[str, Any] = {"stale_hits": 0, "post_calls": 0}

        class _FramingHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/chunked-ok":
                    part1 = b'{"status":"ok",'
                    part2 = b'"mode":"chunked"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(f"{len(part1):x};ext=1\r\n".encode("ascii") + part1 + b"\r\n")
                    self.wfile.write(f"{len(part2):x}\r\n".encode("ascii") + part2 + b"\r\n")
                    self.wfile.write(b"0\r\nX-Trailer: done\r\n\r\n")
                    return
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
                if self.path == "/eof-ok":
                    body = b'{"status":"eof-ok"}'
                    self.wfile.write(b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n" + body)
                    self.close_connection = True
                    return
                if self.path == "/stale-once":
                    state["stale_hits"] += 1
                    body = json.dumps({"hit": state["stale_hits"]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    if state["stale_hits"] == 1:
                        # Simulate server silently dropping socket right after first response
                        self.wfile.flush()
                        self.close_connection = True
                    return
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                state["post_calls"] += 1
                time.sleep(0.35)
                body = json.dumps({"status": "late"}).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

        server = _KeepAliveServer(("127.0.0.1", 0), _FramingHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{port}", max_response_bytes=128) as client:
                self.assertEqual(await client._request_json("GET", "/chunked-ok"), {"status": "ok", "mode": "chunked"})
                self.assertEqual(await client._request_json("GET", "/eof-ok"), {"status": "eof-ok"})
                with self.assertRaises(ResponseTooLargeError):
                    await client._request_json("GET", "/declared-big")
                with self.assertRaises(ResponseTooLargeError):
                    await client._request_json("GET", "/chunked-big")

            async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{port}", timeout_s=0.12) as client:
                first = await client._request_json("GET", "/stale-once")
                self.assertEqual(first["hit"], 1)
                # Give server a tick to drop the socket without Connection: close header
                await asyncio.sleep(0.03)
                second = await client._request_json("GET", "/stale-once")
                self.assertEqual(second["hit"], 2)

                with self.assertRaises(TimeoutError):
                    await client.evaluate("Slow request", {"q": {"type": "noul", "instructions": "Ok?"}})
                self.assertEqual(state["post_calls"], 1)
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()

    async def test_async_concurrency_pool_and_aclose(self) -> None:
        class _SlowHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                time.sleep(0.08)
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                time.sleep(0.03)
                body = json.dumps(
                    {
                        "id": "sys1_conc",
                        "object": "decision.systemone",
                        "verdict": {
                            "status": "DECIDED",
                            "abstained": False,
                            "language": "en",
                            "answers": {
                                "route": {
                                    "questionId": "route",
                                    "questionType": "choice",
                                    "status": "DECIDED",
                                    "topOption": "auto",
                                    "confidence": 0.95,
                                    "probabilities": {"auto": 0.95, "review": 0.05},
                                    "rawProbabilities": {"auto": 0.95, "review": 0.05},
                                    "conformalSet": ["auto"],
                                    "isSingleton": True,
                                    "abstained": False,
                                    "schemaHash": "abc",
                                }
                            },
                            "ood": {
                                "checked": True,
                                "abstained": False,
                                "distance": 0.5,
                                "thresholdTau": 4.0,
                                "gamma": 0.0,
                                "trapSphereTriggered": False,
                            },
                            "receipt": {
                                "receiptVersion": 1,
                                "modelId": "j-decision-4b",
                                "language": "en",
                                "outputTokens": 0,
                                "wanEgressBytes": 0,
                                "promptTokens": 12,
                                "latencyMs": 1.0,
                                "receiptSha256": "a" * 64,
                            },
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = _KeepAliveServer(("127.0.0.1", 0), _SlowHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{port}", pool_size=4) as client:
                t0 = time.monotonic()
                results = await asyncio.gather(*(client.health() for _ in range(4)))
                elapsed = time.monotonic() - t0
                self.assertEqual([r["status"] for r in results], ["ok"] * 4)
                # 4 x 0.08s sequential would be >= 0.32s; pooled concurrent finishes well under 0.25s
                self.assertLess(elapsed, 0.25)

                verdicts = await asyncio.gather(
                    *(
                        client.evaluate(
                            f"Concurrent async dossier {idx}",
                            {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}},
                        )
                        for idx in range(16)
                    )
                )
                self.assertEqual([v.answers["route"].top_option for v in verdicts], ["auto"] * 16)

            with self.assertRaises(RuntimeError):
                await client.health()
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()

    async def test_wave67_fd_leak_backpressure_http_parser_path_api_key_and_ood_distance_parity(self) -> None:
        # 1. api_key parity across sync & async (empty, whitespace, HTAB, Authorization conflict)
        for bad_key in ("", "   ", "sec\tret", "sec\r\nret", "sec\x00ret", "sec\x7fret"):
            with self.assertRaises(ValueError, msg=f"Expected AsyncJDecisionClient rejection for {bad_key!r}"):
                AsyncJDecisionClient(base_url="http://127.0.0.1:4460", api_key=bad_key)
            with self.assertRaises(ValueError, msg=f"Expected JDecisionClient rejection for {bad_key!r}"):
                JDecisionClient(base_url="http://127.0.0.1:4460", api_key=bad_key)

        with self.assertRaises(ValueError):
            AsyncJDecisionClient(
                base_url="http://127.0.0.1:4460",
                api_key="key-1",
                headers={"authorization": "Bearer key-2"},
            )
        with self.assertRaises(ValueError):
            JDecisionClient(
                base_url="http://127.0.0.1:4460",
                api_key="key-1",
                headers={"Authorization": "Bearer key-2"},
            )

        # 2. Request path C0/DEL/whitespace/double-slash parity across sync & async
        async with AsyncJDecisionClient(base_url="http://127.0.0.1:4460") as aclient:
            with JDecisionClient(base_url="http://127.0.0.1:4460") as sclient:
                for bad_path in ("//evil", "/a\x01b", "/a\x1fb", "/a\x7fb", "/a b", "/a\tb", "health"):
                    with self.assertRaises(ValueError, msg=f"async path={bad_path!r}"):
                        await aclient._request_json("GET", bad_path)
                    with self.assertRaises(ValueError, msg=f"sync path={bad_path!r}"):
                        sclient._request_json("GET", bad_path)

        # 3. Raw HTTP/1.1 parser & ood.distance=None checks
        def _serve_raw_once(raw_response: bytes) -> tuple[int, threading.Event]:
            ready = threading.Event()
            done = threading.Event()
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(4)
            port_num = srv.getsockname()[1]

            def _worker() -> None:
                ready.set()
                try:
                    conn, _ = srv.accept()
                    with conn:
                        conn.settimeout(2.0)
                        try:
                            buf = bytearray()
                            while b"\r\n\r\n" not in buf:
                                chunk = conn.recv(4096)
                                if not chunk:
                                    break
                                buf.extend(chunk)
                            hdr_end = buf.find(b"\r\n\r\n")
                            if hdr_end >= 0:
                                hdr_text = buf[:hdr_end].decode("latin-1")
                                cl_val = 0
                                for hline in hdr_text.split("\r\n")[1:]:
                                    if ":" in hline:
                                        hk, hv = hline.split(":", 1)
                                        if hk.strip().lower() == "content-length":
                                            cl_val = int(hv.strip())
                                            break
                                body_have = len(buf) - (hdr_end + 4)
                                while body_have < cl_val:
                                    chunk = conn.recv(4096)
                                    if not chunk:
                                        break
                                    body_have += len(chunk)
                        except OSError:
                            pass
                        conn.sendall(raw_response)
                finally:
                    srv.close()
                    done.set()

            threading.Thread(target=_worker, daemon=True).start()
            ready.wait(timeout=2.0)
            return port_num, done

        # 3a. Simultaneous Transfer-Encoding: chunked + Content-Length -> HTTPException, never pooled
        te_cl_port, te_cl_done = _serve_raw_once(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n2\r\n{}\r\n0\r\n\r\n"
        )
        async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{te_cl_port}") as client:
            with self.assertRaises(http.client.HTTPException):
                await client.health()
            self.assertEqual(len(client._pool), 0)
        te_cl_done.wait(timeout=2.0)

        # 3b. Whitespace before ':' in header name (RFC 9112 §5.1)
        ws_hdr_port, ws_hdr_done = _serve_raw_once(
            b"HTTP/1.1 200 OK\r\nX-Bad : 1\r\nContent-Length: 2\r\n\r\n{}"
        )
        async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{ws_hdr_port}") as client:
            with self.assertRaises(http.client.HTTPException):
                await client.health()
        ws_hdr_done.wait(timeout=2.0)

        # 3c. Chunked trailer count > 256 and bytes > 65536
        many_trailers = b"".join(f"X-Tr-{i}: 1\r\n".encode("ascii") for i in range(257))
        tr_cnt_port, tr_cnt_done = _serve_raw_once(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n" + many_trailers + b"\r\n"
        )
        async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{tr_cnt_port}") as client:
            with self.assertRaises(http.client.HTTPException):
                await client.health()
        tr_cnt_done.wait(timeout=2.0)

        big_trailers = b"".join(f"X-Big-{i}: {'a' * 8000}\r\n".encode("ascii") for i in range(9))
        tr_bytes_port, tr_bytes_done = _serve_raw_once(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n" + big_trailers + b"\r\n"
        )
        async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{tr_bytes_port}") as client:
            with self.assertRaises(http.client.HTTPException):
                await client.health()
        tr_bytes_done.wait(timeout=2.0)

        # 3d. Latin-1 Content-Length (0xb2 '²') & 5,000-digit Content-Length on both async and sync
        for cl_bytes, expected_exc in (
            (b"\xb2", http.client.HTTPException),
            (b"9" * 5000, ResponseTooLargeError),
        ):
            raw_cl_resp = b"HTTP/1.1 200 OK\r\nContent-Length: " + cl_bytes + b"\r\n\r\n{}"
            p_async, d_async = _serve_raw_once(raw_cl_resp)
            async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{p_async}") as aclient:
                with self.assertRaises(expected_exc):
                    await aclient.health()
            d_async.wait(timeout=2.0)

            p_sync, d_sync = _serve_raw_once(raw_cl_resp)
            with JDecisionClient(base_url=f"http://127.0.0.1:{p_sync}") as sclient:
                with self.assertRaises(expected_exc):
                    sclient.health()
            d_sync.wait(timeout=2.0)

        # 3e. ood.distance = None -> float('inf')
        verdict_body = json.dumps(
            {
                "id": "sys1_inf",
                "object": "decision.systemone",
                "verdict": {
                    "status": "DECIDED",
                    "abstained": False,
                    "language": "en",
                    "answers": {},
                    "ood": {
                        "checked": True,
                        "abstained": True,
                        "distance": None,
                        "thresholdTau": None,
                        "gamma": 0.0,
                        "trapSphereTriggered": False,
                    },
                    "receipt": {
                        "receiptVersion": 1,
                        "modelId": "m",
                        "language": "en",
                        "outputTokens": 0,
                        "wanEgressBytes": 0,
                        "promptTokens": 5,
                        "latencyMs": 1.0,
                        "receiptSha256": "a" * 64,
                    },
                },
            }
        ).encode("utf-8")
        p_inf, d_inf = _serve_raw_once(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(verdict_body)).encode("ascii")
            + b"\r\n\r\n"
            + verdict_body
        )
        async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{p_inf}") as client:
            v = await client.evaluate("Check", {"q": {"type": "noul", "instructions": "Ok?"}})
            self.assertTrue(math.isinf(v.ood.distance))
            self.assertTrue(math.isinf(v.ood.threshold_tau))
        d_inf.wait(timeout=2.0)

        # 4. Stalled-write UDS (>=256 KiB) & TCP (>=4 MiB) FD leak regression via /proc/self/fd
        if Path("/proc/self/fd").is_dir():
            def _count_fds() -> int:
                return len(os.listdir("/proc/self/fd"))

            # 4a. UDS stalled backpressure (>= 256 KiB body)
            with tempfile.TemporaryDirectory() as tmp_dir:
                sock_file = Path(tmp_dir) / "stalled.sock"
                uds_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                uds_srv.bind(str(sock_file))
                uds_srv.listen(8)
                uds_conns: list[socket.socket] = []
                stop_accept = threading.Event()

                def _accept_stall(listener: socket.socket) -> None:
                    listener.settimeout(0.1)
                    while not stop_accept.is_set():
                        try:
                            c, _ = listener.accept()
                            uds_conns.append(c)
                        except TimeoutError:
                            continue
                        except OSError:
                            break

                t_uds = threading.Thread(target=_accept_stall, args=(uds_srv,), daemon=True)
                t_uds.start()
                try:
                    fd_before = _count_fds()
                    large_ctx = "A" * (300 * 1024)
                    async with AsyncJDecisionClient(socket_path=str(sock_file), timeout_s=0.08) as client:
                        for _ in range(3):
                            with self.assertRaises(TimeoutError):
                                await client.evaluate(large_ctx, {"q": {"type": "noul", "instructions": "Ok?"}})
                    await asyncio.sleep(0.05)
                    fd_after = _count_fds()
                    self.assertLessEqual(
                        fd_after,
                        fd_before + len(uds_conns),
                        f"UDS FD leak: before={fd_before}, after={fd_after}, srv_conns={len(uds_conns)}",
                    )
                finally:
                    stop_accept.set()
                    t_uds.join(timeout=1.0)
                    for c in uds_conns:
                        c.close()
                    uds_srv.close()
                await asyncio.sleep(0.05)
                fd_after_uds_cleanup = _count_fds()
                self.assertLessEqual(
                    fd_after_uds_cleanup,
                    fd_before,
                    f"UDS post-cleanup FD leak: before={fd_before}, after={fd_after_uds_cleanup}",
                )

            # 4b. TCP stalled backpressure (>= 4 MiB body)
            tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tcp_srv.bind(("127.0.0.1", 0))
            tcp_srv.listen(8)
            tcp_port = tcp_srv.getsockname()[1]
            tcp_conns: list[socket.socket] = []
            stop_tcp = threading.Event()

            def _accept_tcp() -> None:
                tcp_srv.settimeout(0.1)
                while not stop_tcp.is_set():
                    try:
                        c, _ = tcp_srv.accept()
                        tcp_conns.append(c)
                    except TimeoutError:
                        continue
                    except OSError:
                        break

            t_tcp = threading.Thread(target=_accept_tcp, daemon=True)
            t_tcp.start()
            try:
                fd_before_tcp = _count_fds()
                huge_ctx = "B" * (4 * 1024 * 1024 + 64 * 1024)
                async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{tcp_port}", timeout_s=0.08) as client:
                    for _ in range(2):
                        with self.assertRaises(TimeoutError):
                            await client.evaluate(huge_ctx, {"q": {"type": "noul", "instructions": "Ok?"}})
                await asyncio.sleep(0.05)
                fd_after_tcp = _count_fds()
                self.assertLessEqual(
                    fd_after_tcp,
                    fd_before_tcp + len(tcp_conns),
                    f"TCP FD leak: before={fd_before_tcp}, after={fd_after_tcp}, srv_conns={len(tcp_conns)}",
                )

                # 4c. _close_stream() must call _abort_writer() when wait_closed() times out under write backpressure
                fd_before_aclose = _count_fds()
                srv_conns_before = len(tcp_conns)
                async with AsyncJDecisionClient(base_url=f"http://127.0.0.1:{tcp_port}", timeout_s=2.0) as c_back:
                    loop = asyncio.get_running_loop()
                    r_back, w_back = await c_back._open_stream(loop, loop.time() + 2.0)
                    w_back.write(b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5000000\r\n\r\n" + (b"Z" * 4_500_000))
                    c_back._pool.append((r_back, w_back))
                await asyncio.sleep(0.05)
                fd_after_aclose = _count_fds()
                new_srv_conns = len(tcp_conns) - srv_conns_before
                self.assertLessEqual(
                    fd_after_aclose,
                    fd_before_aclose + new_srv_conns,
                    f"_close_stream FD leak: before={fd_before_aclose}, after={fd_after_aclose}, new_srv={new_srv_conns}",
                )
            finally:
                stop_tcp.set()
                t_tcp.join(timeout=1.0)
                for c in tcp_conns:
                    c.close()
                tcp_srv.close()
            await asyncio.sleep(0.05)
            fd_after_tcp_cleanup = _count_fds()
            self.assertLessEqual(
                fd_after_tcp_cleanup,
                fd_before_tcp,
                f"TCP post-cleanup FD leak: before={fd_before_tcp}, after={fd_after_tcp_cleanup}",
            )

    async def test_wave8c_async_allowed_lan_domains_and_all_aaaa_ssrf(self) -> None:
        loop = asyncio.get_running_loop()

        # 1. Suffix validation rejects wildcards, bare public TLDs, 2nd-level public ccTLDs, missing leading dot, and str
        for bad_suffix in ("*.svc", ".com", ".sa", ".com.sa", "svc.cluster.local", ".", "..svc"):
            with self.assertRaises(WanEgressForbiddenError):
                AsyncJDecisionClient(
                    base_url="http://j-decision.prod.svc.cluster.local:4460",
                    allowed_lan_domains=[bad_suffix],
                )
        with self.assertRaises(TypeError):
            AsyncJDecisionClient(
                base_url="http://j-decision.prod.svc.cluster.local:4460",
                allowed_lan_domains=".svc.cluster.local",  # type: ignore[arg-type]
            )

        # 2. Private K8s/bank FQDNs require allowed_lan_domains:
        #    - .svc.cluster.local is rejected when allow_lan=False (default) without allowed_lan_domains
        #    - .svc and .bank.internal are rejected even when allow_lan=True without allowed_lan_domains
        with self.assertRaises(WanEgressForbiddenError):
            AsyncJDecisionClient(base_url="http://j-decision.prod.svc.cluster.local:4460")
        for non_mdns_fqdn in ("http://j-decision.prod.bank.internal:4460", "http://j-decision.prod.svc:4460"):
            with self.assertRaises(WanEgressForbiddenError):
                AsyncJDecisionClient(base_url=non_mdns_fqdn, allow_lan=True)

        # 3. Pure RFC1918 + IPv6 ULA multi-record response is accepted
        good_records = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd12:3456::1", 4460, 0, 0)),
        ]
        with mock.patch("socket.getaddrinfo", return_value=good_records):
            resolved = await _async_resolve_and_validate_hosts(
                loop,
                "j-decision.prod.svc.cluster.local",
                4460,
                allow_lan=False,
                allowed_lan_domains=[".svc.cluster.local", ".bank.internal"],
            )
            self.assertEqual(resolved, ["10.96.0.12", "fd12:3456::1"])

        # 4. Mixed [10.x, 8.8.8.8] / IMDSv2 IPv4 / IMDSv2 IPv6 records MUST fail closed with zero TCP connect attempts
        mixed_poison_cases = [
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 4460)),
            ],
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2001:4860:4860::8888", 4460, 0, 0)),
            ],
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 4460)),
            ],
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.96.0.12", 4460)),
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00:ec2::254", 4460, 0, 0)),
            ],
        ]
        for poisoned in mixed_poison_cases:
            with (
                mock.patch("socket.getaddrinfo", return_value=poisoned),
                mock.patch("asyncio.open_connection", side_effect=AssertionError("must not open TCP socket on SSRF")),
            ):
                with self.assertRaises(WanEgressForbiddenError) as ctx_direct:
                    await _async_resolve_and_validate_hosts(
                        loop,
                        "j-decision.prod.svc.cluster.local",
                        4460,
                        allow_lan=False,
                        allowed_lan_domains=[".svc.cluster.local"],
                    )
                self.assertEqual(ctx_direct.exception.code, "ERR_WAN_EGRESS_FORBIDDEN")

                async with AsyncJDecisionClient(
                    base_url="http://j-decision.prod.svc.cluster.local:4460",
                    allowed_lan_domains=[".svc.cluster.local"],
                ) as client:
                    with self.assertRaises(WanEgressForbiddenError) as ctx_e2e:
                        await client.health()
                    self.assertEqual(ctx_e2e.exception.code, "ERR_WAN_EGRESS_FORBIDDEN")

        # 5. Live loopback round-trip over allowed_lan_domains preserves Host header while connecting to pinned IP
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _build_mock_handler())
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        orig_getaddrinfo = socket.getaddrinfo

        def _fake_k8s_dns(host: Any, p: Any, *args: Any, **kwargs: Any) -> Any:
            if host == "j-decision.prod.svc.cluster.local":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(p)))]
            return orig_getaddrinfo(host, p, *args, **kwargs)

        try:
            with mock.patch("socket.getaddrinfo", side_effect=_fake_k8s_dns):
                async with AsyncJDecisionClient(
                    base_url=f"http://j-decision.prod.svc.cluster.local:{port}",
                    allowed_lan_domains=[".svc.cluster.local"],
                ) as client:
                    h = await client.health()
                    self.assertEqual(h["status"], "ok")
                    self.assertEqual(h["host"], f"j-decision.prod.svc.cluster.local:{port}")
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()

    async def test_wave8d_async_accept_language_http_errors_timeout_and_batch(self) -> None:
        # 1. Invalid accept_language rejected at construction
        with self.assertRaises(ValueError):
            AsyncJDecisionClient(base_url="http://127.0.0.1:4460", accept_language="fr")  # type: ignore[arg-type]

        seen_accept_lang: list[str | None] = []
        q_noul = noul_question("Approve internal transfer?")
        q_choice = choice_question("Select route", {"auto": "Auto approve", "manual": "Manual review"})
        q_score = score_question("Risk level", levels=[1, 2, 3, 4, 5])

        class _Wave8DAsyncHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                seen_accept_lang.append(self.headers.get("Accept-Language"))
                if self.path == "/health":
                    time.sleep(0.18)
                    body = json.dumps({"status": "ok", "wanEgressBytes": 0}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/ready":
                    body = json.dumps(
                        {
                            "error": {
                                "code": "ERR_SERVER_OVERLOADED",
                                "message": "Overloaded",
                                "messageAr": "الخدمة مشغولة حالياً",
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", email.utils.formatdate(time.time() + 6.0, usegmt=True))
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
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
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                seen_accept_lang.append(self.headers.get("Accept-Language"))
                length = int(self.headers.get("Content-Length", "0"))
                req_obj = json.loads(self.rfile.read(length).decode("utf-8"))

                if self.path == "/v1/systemone":
                    txt = req_obj["context"]["text"]
                    if txt == "TRIGGER_422":
                        body = json.dumps(
                            {
                                "error": {
                                    "code": "ERR_MISSING_TOKEN_PROBS",
                                    "message": "Missing logprobs",
                                    "messageAr": "احتمالات الرموز المطلوبة مفقودة من النموذج",
                                }
                            }
                        ).encode("utf-8")
                        self.send_response(422)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if txt == "TRIGGER_502":
                        body = json.dumps(
                            {
                                "error": {
                                    "code": "ERR_UPSTREAM_BAD_GATEWAY",
                                    "message": "Upstream rejected prompt",
                                    "messageAr": "رفض الخادم الخلفي الطلب",
                                }
                            }
                        ).encode("utf-8")
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if txt == "TRIGGER_503":
                        body = json.dumps(
                            {
                                "error": {
                                    "code": "ERR_SERVER_OVERLOADED",
                                    "message": "Busy",
                                    "messageAr": "الخادم مشغول",
                                }
                            }
                        ).encode("utf-8")
                        self.send_response(503)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Retry-After", "2")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if txt == "TRIGGER_429":
                        body = json.dumps(
                            {
                                "error": {
                                    "code": "ERR_RATE_LIMITED",
                                    "message": "Too many requests",
                                    "messageAr": "تم تجاوز حد الطلبات",
                                }
                            }
                        ).encode("utf-8")
                        self.send_response(429)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Retry-After", "3")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return

                if self.path == "/v1/systemone/batch":
                    items = req_obj["items"]
                    if any("SLOW_BATCH" in it["context"]["text"] for it in items):
                        time.sleep(0.25)
                    results = []
                    for idx, item in enumerate(items):
                        if idx == 1:
                            results.append(
                                {
                                    "index": idx,
                                    "ok": False,
                                    "statusCode": 422,
                                    "error": {
                                        "code": "ERR_MISSING_TOKEN_PROBS",
                                        "message": "Missing logprobs",
                                        "messageAr": "احتمالات مفقودة",
                                    },
                                }
                            )
                        else:
                            results.append(
                                {
                                    "index": idx,
                                    "ok": True,
                                    "verdict": {
                                        "status": "DECIDED",
                                        "abstained": False,
                                        "language": "en",
                                        "answers": {
                                            "q_noul": {
                                                "questionId": "q_noul",
                                                "questionType": "noul",
                                                "status": "DECIDED",
                                                "topOption": "yes",
                                                "confidence": 0.97,
                                                "probabilities": {"yes": 0.97, "no": 0.03},
                                                "rawProbabilities": {"yes": 0.97, "no": 0.03},
                                                "conformalSet": ["yes"],
                                                "isSingleton": True,
                                                "abstained": False,
                                                "schemaHash": "a" * 64,
                                            }
                                        },
                                        "ood": {
                                            "checked": False,
                                            "abstained": False,
                                            "distance": 0.0,
                                            "thresholdTau": 1.0,
                                            "gamma": 0.0,
                                        },
                                        "receipt": {
                                            "receiptVersion": 1,
                                            "modelId": "mock-8d-async",
                                            "language": "en",
                                            "outputTokens": 0,
                                            "wanEgressBytes": 0,
                                            "promptTokens": 12,
                                            "latencyMs": 1.2,
                                            "receiptSha256": "d" * 64,
                                        },
                                    },
                                }
                            )
                    body = json.dumps(
                        {
                            "id": "sys1b_async_1",
                            "object": "decision.systemone.batch",
                            "model": "mock-8d-async",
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
                self.send_header("Content-Length", "0")
                self.end_headers()

        class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
            def handle_error(self, request: Any, client_address: Any) -> None:
                return

        srv = _QuietThreadingHTTPServer(("127.0.0.1", 0), _Wave8DAsyncHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()
        try:
            async with AsyncJDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                accept_language="ar",
                timeout_s=5.0,
                max_503_retries=0,
            ) as client:
                # 2. Non-retryable 422 -> JDecisionHttpError (subclass of JDecisionError) with message_ar & retryable=False
                with self.assertRaises(JDecisionError) as ctx_422:
                    await client.evaluate("TRIGGER_422", {"q_noul": q_noul})
                self.assertIsInstance(ctx_422.exception, JDecisionHttpError)
                self.assertEqual(ctx_422.exception.status_code, 422)
                self.assertEqual(ctx_422.exception.code, "ERR_MISSING_TOKEN_PROBS")
                self.assertFalse(ctx_422.exception.retryable)
                self.assertIn("احتمالات", ctx_422.exception.message_ar or "")
                self.assertIsNone(ctx_422.exception.retry_after_s)
                self.assertEqual(seen_accept_lang[-1], "ar")

                # 3. Non-retryable 502 -> retryable=False + message_ar
                with self.assertRaises(JDecisionHttpError) as ctx_502:
                    await client.evaluate("TRIGGER_502", {"q_noul": q_noul})
                self.assertEqual(ctx_502.exception.status_code, 502)
                self.assertFalse(ctx_502.exception.retryable)
                self.assertEqual(ctx_502.exception.message_ar, "رفض الخادم الخلفي الطلب")

                # 4. Retryable 503 (numeric Retry-After) + 503 (HTTP-date Retry-After) + 429
                with self.assertRaises(JDecisionHttpError) as ctx_503:
                    await client.evaluate("TRIGGER_503", {"q_noul": q_noul})
                self.assertEqual(ctx_503.exception.status_code, 503)
                self.assertTrue(ctx_503.exception.retryable)
                self.assertEqual(ctx_503.exception.retry_after_s, 2.0)
                self.assertEqual(ctx_503.exception.message_ar, "الخادم مشغول")

                with self.assertRaises(JDecisionHttpError) as ctx_ready:
                    await client.ready()
                self.assertEqual(ctx_ready.exception.status_code, 503)
                self.assertTrue(ctx_ready.exception.retryable)
                self.assertIsNotNone(ctx_ready.exception.retry_after_s)
                assert ctx_ready.exception.retry_after_s is not None
                self.assertGreater(ctx_ready.exception.retry_after_s, 0.5)
                self.assertEqual(ctx_ready.exception.message_ar, "الخدمة مشغولة حالياً")

                with self.assertRaises(JDecisionHttpError) as ctx_429:
                    await client.evaluate("TRIGGER_429", {"q_noul": q_noul})
                self.assertEqual(ctx_429.exception.status_code, 429)
                self.assertTrue(ctx_429.exception.retryable)
                self.assertEqual(ctx_429.exception.retry_after_s, 3.0)
                self.assertEqual(ctx_429.exception.message_ar, "تم تجاوز حد الطلبات")

                # 5. Per-request timeout_s enforcement (short timeout fails, slow-trickle bounded, longer timeout succeeds, invalid rejected)
                with self.assertRaises(ValueError):
                    await client.health(timeout_s=0)
                with self.assertRaises(TimeoutError):
                    await client.health(timeout_s=0.05)
                h_ok = await client.health(timeout_s=2.0)
                self.assertEqual(h_ok["status"], "ok")
                self.assertEqual(seen_accept_lang[-1], "ar")

                t0 = time.monotonic()
                with self.assertRaises(TimeoutError):
                    await client._request_json("GET", "/trickle", retry_on_503=False, timeout_s=0.15)
                self.assertLess(time.monotonic() - t0, 0.8)

            # 5b. 503 Retry-After (2s) with max_503_retries=2 MUST NOT sleep past per-request timeout_s=0.15
            async with AsyncJDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                accept_language="ar",
                timeout_s=5.0,
                max_503_retries=2,
            ) as retry_client:
                t_ra = time.monotonic()
                with self.assertRaises(JDecisionHttpError) as ctx_503_cap:
                    await retry_client.evaluate("TRIGGER_503", {"q_noul": q_noul}, timeout_s=0.15)
                self.assertEqual(ctx_503_cap.exception.status_code, 503)
                self.assertTrue(ctx_503_cap.exception.retryable)
                self.assertEqual(ctx_503_cap.exception.retry_after_s, 2.0)
                self.assertLess(time.monotonic() - t_ra, 0.5)

            async with AsyncJDecisionClient(
                base_url=f"http://127.0.0.1:{port}",
                accept_language="ar",
                timeout_s=5.0,
                max_503_retries=0,
            ) as client:

                # 6. await client.evaluate_batch(...) parity (empty validation, mixed ok/error items, typed builders, per-request timeout_s)
                with self.assertRaises(ValueError):
                    await client.evaluate_batch([])

                batch = await client.evaluate_batch(
                    [
                        {
                            "context": "Internal transfer check #1",
                            "domain": "treasury",
                            "questions": {"q_noul": q_noul, "q_choice": q_choice, "q_score": q_score},
                        },
                        {
                            "context": "Internal transfer check #2",
                            "questions": {"q_noul": q_noul},
                        },
                    ],
                    timeout_s=2.0,
                )
                self.assertIsInstance(batch, BatchEvaluationResult)
                self.assertEqual(batch.id, "sys1b_async_1")
                self.assertEqual(batch.model, "mock-8d-async")
                self.assertEqual(len(batch.results), 2)
                self.assertTrue(batch.results[0].ok)
                assert batch.results[0].verdict is not None
                self.assertEqual(batch.results[0].verdict.answers["q_noul"].top_option, "yes")
                self.assertEqual(batch.results[0].verdict.receipt.wan_egress_bytes, 0)
                self.assertEqual(batch.results[0].verdict.receipt.receipt_sha256, "d" * 64)
                self.assertFalse(batch.results[1].ok)
                self.assertEqual(batch.results[1].status_code, 422)
                self.assertEqual(batch.results[1].error_code, "ERR_MISSING_TOKEN_PROBS")
                self.assertEqual(batch.results[1].error_message_ar, "احتمالات مفقودة")
                self.assertEqual(seen_accept_lang[-1], "ar")

                with self.assertRaises(TimeoutError):
                    await client.evaluate_batch(
                        [{"context": "SLOW_BATCH item", "questions": {"q_noul": q_noul}}],
                        timeout_s=0.05,
                    )
        finally:
            await asyncio.to_thread(srv.shutdown)
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
