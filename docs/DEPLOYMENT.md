# J-Decision Production Deployment, Capacity, HA & Air-Gap Guide

Operational guide for deploying `J-Decision v1.1.0` in air-gapped, loopback, Kubernetes, and protected enterprise LAN environments with `0.0 B` default WAN egress under **Saudi PDPL Article 29** residency bounds and **Saudi NCA ECC-2:2024** transport controls. See also [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/CALIBRATION-AND-TROUBLESHOOTING.md`](CALIBRATION-AND-TROUBLESHOOTING.md), and [`docker-compose.byo.yml`](../docker-compose.byo.yml).

---

## Contents

- [1. Network Binding, Native TLS 1.3 mTLS & Kubelet Probe Split](#1-network-binding-native-tls-13-mtls--kubelet-probe-split)
- [2. GPU Physics, Co-Residency Matrix & Capacity Math](#2-gpu-physics-co-residency-matrix--capacity-math)
  - [2.1 Edge vs. Escalation Memory Truth Table](#21-edge-vs-escalation-memory-truth-table)
  - [2.2 System-1 vs. System-2 CoT (--parallel 1) Capacity Math](#22-system-1-vs-system-2-cot---parallel-1-capacity-math)
- [3. Kubernetes HA Deployment (Deployment, PDB, NetworkPolicy, Helm Values)](#3-kubernetes-ha-deployment-deployment-pdb-networkpolicy-helm-values)
  - [3.1 Production Deployment + PodDisruptionBudget + NetworkPolicy](#31-production-deployment--poddisruptionbudget--networkpolicy)
  - [3.2 Helm-Ready values.yaml Profile](#32-helm-ready-valuesyaml-profile)
- [4. Docker >= 26 internal: true vs. UDS Air-Gap Isolation](#4-docker--26-internal-true-vs-uds-air-gap-isolation)
- [5. Air-Gap Transfer Procedure (docker save/load, .tgz, .whl, GGUF)](#5-air-gap-transfer-procedure-docker-saveload-tgz-whl-gguf)
- [6. Bank Model Risk Management (MRM) Lifecycle & Offline Audit Verification](#6-bank-model-risk-management-mrm-lifecycle--offline-audit-verification)

---

## 1. Network Binding, Native TLS 1.3 mTLS & Kubelet Probe Split

- **Same-Host IPC (Preferred for Single-Node / Sidecar):** Bind `j-decision serve` to a POSIX Unix Domain Socket at Mode `0660` (`--listen-socket /run/j-decision/decision.sock`). No TCP port is opened. When running under Kubernetes `securityContext.fsGroup`, pass `--allow-fsgroup-dir` (enforces non-symlink, zero world bits `(mode & 0o007) === 0`, and `uid === getuid() || getgroups().includes(gid)` across socket directories and SIEM shadow logs).
- **Localhost HTTP:** Use `--listen-host 127.0.0.1 --listen-port 4460` when serving co-located Python/TypeScript callers on the same host.
- **Native Inbound TLS 1.3 & mTLS (Protected LAN / Kubernetes):**
  - Pass `--tls-cert`, `--tls-key`, and `--tls-client-ca` (strict `TLSv1.3` minimum; zero `--insecure` or `--skip-tls-verify` flags exist).
  - Client certificate verification (`req.socket.authorized === true`) and Bearer API key checks (when configured) are enforced **on `/v1/*` and main-listener `/metrics`**, keeping `/health` and `/ready` reachable for probes on the main listener while unauthenticated `/metrics` scrapes run exclusively on `--ops-listen-port`.
  - For plaintext loopback kubelet probes and container `HEALTHCHECK` scripts without client certs, expose a dedicated ops listener with `--ops-listen-host 127.0.0.1 --ops-listen-port 4461` (serves `/health`, `/ready`, and `/metrics` only; returns `404` on `/v1/*`).
  - Rotate mounted TLS certificates, Bearer API keys (`--listen-api-keys-file`), keyed SIEM audit keys (`--audit-signing-key-pem`), and versioned PII tokenization keys (`--shadow-hash-salt-file`, `pii_hash:v<N>:<16hex>`) live via `SIGHUP` (`server.setSecureContext` zero-drop rotation).
- **Outbound Enterprise LAN DNS & mTLS:**
  - By default, outbound calls permit loopback only (`127.0.0.1`, `localhost`, `::1`).
  - For Kubernetes Service DNS or internal bank domains, pass explicit suffix-only `--allowed-lan-domains .svc.cluster.local,.bank.internal` (rejects wildcards `*` and bare public TLDs such as `.com` or `.com.sa`). Post-DNS validation inspects **every returned A and AAAA record** before TCP connect so mixed responses (`[10.96.0.12, 8.8.8.8]`) fail closed with `ERR_WAN_EGRESS_FORBIDDEN`.
  - Authenticate outbound HTTPS upstreams with `--upstream-ca`, `--upstream-cert`, and `--upstream-key` (`TLSv1.3`, `rejectUnauthorized: true`).

---

## 2. GPU Physics, Co-Residency Matrix & Capacity Math

### 2.1 Edge vs. Escalation Memory Truth Table

| Tier / Profile | Target Checkpoint | Process / Device VRAM | Hardware Envelope & Co-Residency Verdict |
| :--- | :--- | :---: | :--- |
| **Customer Edge SLA (`<= 7,702 MiB`)** | `j-decision-4b-q4_0.gguf` (`--cot-mode off`) | **`3,123 MiB` `Vulkan1`** / **`3,446–3,466 MiB` CUDA** (`3,462–3,791 MiB` dev) | `8 GB` edge GPUs & workstations (`3,911+ MiB` headroom) |
| **Medium Precision Local** | `j-decision-4b-q8_0.gguf` (`--cot-mode off`) | `5,476 MiB` / `5,801 MiB` CUDA | `8 GB+` GPUs (see [`BENCHMARKS.md`](BENCHMARKS.md) for `Q8_0` metrics) |
| **Full Precision Local (`F16`)** | `j-decision-4b-f16.gguf` (or `google/gemma-4-E4B-it` + `j-decision-e4b-rlcd-f16.gguf`) | `9,602 MiB` / `9,929 MiB` CUDA (merged `F16`) | `12 GB+` GPUs |
| **Tier-1 + Tier-2A Single `24 GB` Host** | `J-Decision-4B Q4_0` + `google/gemma-4-12b-it` (`Q4_0`) | **`11,858 MiB` proc sum / `12,188 MiB` dev peak** (`3,446 + 8,412 MiB`) | **FEASIBLE on a single `24 GB` GPU** (with KV headroom for `4K–16K` ctx) |
| **Tier-1 + Tier-2B Single `24 GB` Host** | `J-Decision-4B Q4_0` + `IFM/Jais-3-32B` (`Q4_K_M`) | **`24,413 MiB` headless demand** (`3,466 + 20,934 + 13 MiB` dual-ctx > `23,983 MiB` allocatable) | **INFEASIBLE on a single `24 GB` GPU** (exceeds `23,983 MiB` allocatable GPU RAM -> OOM risk) |
| **Pooled Tier-2 Cluster (Production HA)** | Dedicated `J-Decision-4B` nodes + pooled `12B` / `32B` GPU nodes | `3.1–3.5 GiB`/replica + `20.9 GiB`/escalation node | **Recommended for banks/ministries:** scale Tier-1 independently; escalate uncertain/OOD traffic over internal LAN mTLS |

- **Hybrid Intel + NVIDIA Hosts:** On Vulkan builds of `llama-server-decisions`, `Vulkan0` often enumerates the integrated GPU. Explicitly pass `--device Vulkan1` so inference executes on the discrete GPU.
- **CUDA Stability:** On Ampere/Blackwell CUDA builds experiencing CUDA graph capture errors, launch the backend with `GGML_CUDA_DISABLE_GRAPHS=1`.
- **Gemma 4 Context Flags:** For `google/gemma-4-E4B-it`, pass `--swa-full` and `-ngl 99`.

### 2.2 System-1 vs. System-2 CoT (`--parallel 1`) Capacity Math

Do **not** mix zero-token System-1 decision traffic (`--cot-mode off`, `0` output tokens) with System-2 CoT generation traffic on the same `llama-server-decisions` instance:

1. **System-1 Pool (`--cot-mode off`, `-c 4096..32768`, `--parallel 4..8`):**
   - Single-pass logit scoring (`~200–340 ms` per request on `Q4_0`, `0` generated tokens).
   - At `250 ms` mean latency and `--parallel 4`, one `4B Q4_0` GPU slot sustains **~16 req/s** (`~1.38M` decisions/day per replica). Set `--max-concurrent-requests 32` and enforce `--circuit-breaker-threshold 5`.
2. **Dedicated CoT Pool (`--cot-mode selective` / `always`, MANDATORY `--parallel 1`):**
   - Batched `parallel >= 4` CoT slots exhibit multi-step logit drift (`<= 0.9963`); **`--parallel 1`** is mandatory for `<= 1e-3` max probability parity.
   - Capacity math at `--parallel 1`: if a thought budget averages `256` tokens at `65 tok/s` (`~3.94 s` + `0.25 s` prefill = `~4.2 s/request`), each `--parallel 1` CoT replica sustains **`~0.24 req/s` (`~14.3 req/min`)**.
   - Under `selective` escalation (e.g. `10%` of `20 req/s` System-1 traffic = `2.0 CoT req/s`), provision **`ceil(2.0 / 0.24) + 1 = 10` `--parallel 1` CoT replicas** (or dedicate a separate Tier-2 escalation pool).
3. **Pooled Tier-2 Cluster Sizing Formula:**
   - Given peak traffic $R_{\text{peak}}$ (req/s), Tier-1 abstention/escalation fraction $p_{\text{esc}}$ (typically `0.05–0.15`), and per-node Tier-2 throughput $T_{\text{tier2}}$ (req/s):
   - $N_{\text{tier1}} = \lceil (R_{\text{peak}} / T_{\text{tier1}}) \times 1.35 \rceil + 1$ (N+1 HA margin)
   - $N_{\text{tier2}} = \lceil (R_{\text{peak}} \cdot p_{\text{esc}} / T_{\text{tier2}}) \times 1.35 \rceil + 1$

---

## 3. Kubernetes HA Deployment (`Deployment`, `PDB`, `NetworkPolicy`, Helm Values)

### 3.1 Production `Deployment` + `PodDisruptionBudget` + `NetworkPolicy`

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: j-decision-control-plane
  namespace: decision-prod
spec:
  replicas: 3
  selector:
    matchLabels:
      app: j-decision
  template:
    metadata:
      labels:
        app: j-decision
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "4461"
        prometheus.io/path: "/metrics"
    spec:
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        runAsGroup: 10001
        fsGroup: 10001
        seccompProfile:
          type: RuntimeDefault
      terminationGracePeriodSeconds: 30
      containers:
        - name: j-decision
          image: registry.bank.internal/j-tech/j-decision:1.1.0
          env:
            - name: POD_NAME
              valueFrom:
                fieldRef:
                  fieldPath: metadata.name
          args:
            - serve
            - --backend
            - llama
            - --backend-url
            - https://llama-4b.decision-prod.svc.cluster.local:8080
            - --allowed-lan-domains
            - .svc.cluster.local
            - --upstream-ca
            - /etc/j-decision/upstream-tls/ca.crt
            - --upstream-cert
            - /etc/j-decision/upstream-tls/tls.crt
            - --upstream-key
            - /etc/j-decision/upstream-tls/tls.key
            - --listen-host
            - 0.0.0.0
            - --listen-port
            - "4460"
            - --allow-container-bind
            - --tls-cert
            - /etc/j-decision/server-tls/tls.crt
            - --tls-key
            - /etc/j-decision/server-tls/tls.key
            - --tls-client-ca
            - /etc/j-decision/server-tls/ca.crt
            - --ops-listen-host
            - 0.0.0.0
            - --ops-listen-port
            - "4461"
            - --listen-api-keys-file
            - /etc/j-decision/secrets/api-keys.txt
            - --artifact-manifest
            - /etc/j-decision/artifacts/manifest.json
            - --artifact-signing-pubkey
            - /etc/j-decision/keys/artifact-ed25519.pub
            - --risk-gate
            - --taac-rules
            - gcc_and_global
            - --min-allow-confidence
            - "0.94"
            - --shadow-log
            - /var/log/j-decision/audit-$(POD_NAME).jsonl
            - --shadow-hash-salt-file
            - /etc/j-decision/secrets/pii-keys.txt
            - --audit-signing-key-pem
            - /etc/j-decision/secrets/audit-ed25519.pem
            - --audit-signing-key-id
            - audit-2026-q4
            - --audit-all-verdicts
            - --audit-fail-closed
            - --allow-fsgroup-dir
            - --rate-limit-rps
            - "50"
            - --shutdown-prestop-ms
            - "5000"
            - --shutdown-drain-ms
            - "15000"
          ports:
            - name: https-api
              containerPort: 4460
            - name: http-ops
              containerPort: 4461
          readinessProbe:
            httpGet:
              path: /ready
              port: 4461
              scheme: HTTP
            initialDelaySeconds: 5
            periodSeconds: 5
            timeoutSeconds: 2
          livenessProbe:
            httpGet:
              path: /health
              port: 4461
              scheme: HTTP
            initialDelaySeconds: 10
            periodSeconds: 10
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: ["ALL"]
          volumeMounts:
            - name: tmp
              mountPath: /tmp
            - name: audit-pvc
              mountPath: /var/log/j-decision
            - name: artifacts
              mountPath: /etc/j-decision/artifacts
              readOnly: true
            - name: keys
              mountPath: /etc/j-decision/keys
              readOnly: true
            - name: secrets
              mountPath: /etc/j-decision/secrets
              readOnly: true
            - name: server-tls
              mountPath: /etc/j-decision/server-tls
              readOnly: true
            - name: upstream-tls
              mountPath: /etc/j-decision/upstream-tls
              readOnly: true
      volumes:
        - name: tmp
          emptyDir:
            sizeLimit: 64Mi
        - name: audit-pvc
          persistentVolumeClaim:
            claimName: j-decision-audit-rwx
        - name: artifacts
          configMap:
            name: j-decision-artifacts-v1
        - name: keys
          configMap:
            name: j-decision-artifact-pubkeys
        - name: secrets
          secret:
            secretName: j-decision-secrets
            defaultMode: 0640
        - name: server-tls
          secret:
            secretName: j-decision-server-tls
            defaultMode: 0640
        - name: upstream-tls
          secret:
            secretName: j-decision-upstream-tls
            defaultMode: 0640
---
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: j-decision-pdb
  namespace: decision-prod
spec:
  minAvailable: 2
  selector:
    matchLabels:
      app: j-decision
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: j-decision-zero-wan
  namespace: decision-prod
spec:
  podSelector:
    matchLabels:
      app: j-decision
  policyTypes:
    - Ingress
    - Egress
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              name: core-banking-apps
      ports:
        - protocol: TCP
          port: 4460
    - from:
        - namespaceSelector:
            matchLabels:
              name: monitoring
      ports:
        - protocol: TCP
          port: 4461
  egress:
    - to:
        - podSelector:
            matchLabels:
              app: llama-4b
      ports:
        - protocol: TCP
          port: 8080
    - to:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: kube-system
          podSelector:
            matchLabels:
              k8s-app: kube-dns
      ports:
        - protocol: UDP
          port: 53
        - protocol: TCP
          port: 53
```

> **Kubernetes Mount & Ops-Port Hardening Notes:**
> - **Pod-IP vs Loopback Ops Listener:** Kubelet `httpGet` probes and Prometheus scrapers connect to the Pod IP (not `127.0.0.1`), so the Kubernetes `Deployment` above binds `--ops-listen-host 0.0.0.0 --ops-listen-port 4461` (serving `/health`, `/ready`, `/metrics` only) while `NetworkPolicy` restricts port `4461` strictly to the `monitoring` namespace. Use `--ops-listen-host 127.0.0.1` for single-container `Dockerfile` `HEALTHCHECK` deployments.
> - **Regular-File Secret & Artifact Mounts (`O_NOFOLLOW`):** `--listen-api-keys-file`, `--shadow-hash-salt-file`, `--audit-signing-key-pem`, and `--artifact-manifest` enforce `O_NOFOLLOW` to block symlink traversal attacks. Default Kubernetes directory-projected `Secret`/`ConfigMap` volumes mount keys as symlinks into `..data/`; mount them as regular files via the Secrets Store CSI driver, `subPath` mounts, or an initContainer/sidecar performing atomic `rename` into a `0700` `emptyDir` volume.

### 3.2 Helm-Ready `values.yaml` Profile

```yaml
replicaCount: 3
image:
  repository: registry.bank.internal/j-tech/j-decision
  tag: "1.1.0"
  pullPolicy: IfNotPresent
network:
  listenPort: 4460
  opsListenPort: 4461
  allowedLanDomains:
    - ".svc.cluster.local"
tls:
  enabled: true
  requireClientCert: true
  minVersion: "TLSv1.3"
audit:
  enabled: true
  allVerdicts: true
  failClosed: true
  allowFsgroupDir: true
  redactSnippetsHashOnly: true
pdb:
  enabled: true
  minAvailable: 2
```

---

## 4. Docker >= 26 `internal: true` vs. UDS Air-Gap Isolation

| Isolation Mode | Network Stack | When to Use | Caveat |
| :--- | :--- | :--- | :--- |
| **UDS Mode (`--network=none` + shared `0770` socket volume)** | Zero IP sockets (`AF_UNIX` only) | Single-host air-gap, highest Saudi PDPL Article 29 assurance | Both `j-decision` and `llama-server-decisions` must share the same host/pod volume (`0660` socket). |
| **Docker Compose `internal: true` (`docker-compose.byo.yml`)** | Private bridge (`172.x`) with no default gateway | Multi-container local or air-gapped Docker host (`Docker >= 26`) | On Docker `< 26`, verify host `iptables`/`nftables` drops forwarded egress; combine with `--cap-drop=ALL`, `--read-only`, and `--security-opt=no-new-privileges:true`. |

---

## 5. Air-Gap Transfer Procedure (`docker save/load`, `.tgz`, `.whl`, GGUF)

Execute the following steps on an authorized staging host, verify SHA-256 checksums, transfer across the air-gap media, and install with `--network=none` / `--offline`:

1. **Container Images (`docker save` / `docker load`):**
   ```bash
   # Staging host: save images + checksums
   docker save j-tech/j-decision:1.1.0 j-tech/llama-decisions:1.1.0 | gzip -9 > j-decision-images-1.1.0.tar.gz
   sha256sum j-decision-images-1.1.0.tar.gz > j-decision-images-1.1.0.tar.gz.sha256

   # Air-gapped target host: verify and load
   sha256sum -c j-decision-images-1.1.0.tar.gz.sha256
   gzip -dc j-decision-images-1.1.0.tar.gz | docker load
   ```
2. **Node.js / TypeScript Offline Tarballs (`.tgz`):**
   ```bash
   # Staging host: pack zero-dependency tarballs
   pnpm pack:release
   sha256sum .tarballs/*.tgz > .tarballs/SHA256SUMS

   # Air-gapped target host (Node >= 22.18.0): verify & install offline
   sha256sum -c .tarballs/SHA256SUMS
   npm install --offline --ignore-scripts \
     ./.tarballs/j-tech-sa-decision.tgz \
     ./.tarballs/j-tech-sa-decision-llama.tgz \
     ./.tarballs/j-tech-sa-decision-taac.tgz \
     ./.tarballs/j-tech-sa-decision-cli.tgz
   ```
3. **Python Offline Wheel (`.whl`, Python >= 3.10, `0` runtime deps):**
   ```bash
   # Staging host
   uv build --offline --wheel sdks/python
   sha256sum sdks/python/dist/j_decision-1.1.0-py3-none-any.whl > sdks/python/dist/WHEEL-SHA256SUMS

   # Air-gapped target host
   sha256sum -c WHEEL-SHA256SUMS
   pip install --no-deps --no-index ./j_decision-1.1.0-py3-none-any.whl
   ```
4. **Model Weights (GGUF) & Ed25519-Signed Calibration Bundles:**
   ```bash
   # Verify GGUF weight SHA-256 + calibration bundle before promotion
   sha256sum -c models/SHA256SUMS
   j-decision verify --calibrator artifacts/calibrator.json --conformal artifacts/conformal.json --ood-index artifacts/ood-index.json
   ```

---

## 6. Bank Model Risk Management (MRM) Lifecycle & Offline Audit Verification

1. **Ed25519-Signed Atomic Artifact Hot-Reload (`ArtifactHotReloader`):**
   - Package `calibrator.json`, `conformal.json`, and `ood-index.json` together with an Ed25519-signed `manifest.json` (`--artifact-manifest` + `--artifact-signing-pubkey`).
   - `ArtifactHotReloader` reads every bundle file via `O_NOFOLLOW`, verifies the Ed25519 signature and per-file SHA-256 digests, and swaps all artifacts transactionally (`j_decision_hot_reload_revision` increments). Any tampered or partial update leaves the last known good revision active and increments `j_decision_hot_reload_errors_total`.
2. **Keyed SIEM Audit Trail & Offline Verification (`j-decision audit-verify`):**
   - Each pod writes keyed HMAC-SHA256, Ed25519, or hybrid `ed25519+ml-dsa-65` (NIST FIPS 204 post-quantum dual signature) `schemaVersion: 2` hash-chained JSONL envelopes tagged with a unique per-pod `chainId` (`<podName>-<bootUuid>`), safe on multi-pod Kubernetes RWX PVCs without `flock` corruption, flushed via `fsync`/`fdatasync`.
   - PII tokens use versioned `pii_hash:v<N>:<16hex>` keys (`--shadow-hash-salt-file` with `v2:<secret>,v1:<secret>`), and `--redact-snippets-hash-only` (default on `serve`) ensures zero free-text prose is written to logs.
   - Audit offline at any time (add `--mldsa65-pubkeys <json|dir>` for hybrid `ed25519+ml-dsa-65` logs; fails closed on downgrade or tamper):
     ```bash
     j-decision audit-verify \
       --log /var/log/j-decision/audit.part-0001.jsonl \
       --log /var/log/j-decision/audit.jsonl \
       --ed25519-pubkeys /etc/j-decision/keys/audit-pubkeys.json \
       --mldsa65-pubkeys /etc/j-decision/keys/mldsa65-pubkeys.json \
       --anchor-manifest /var/log/j-decision/anchor-checkpoint.json \
       --verify-pii-clean \
       --strict-monotonic-time \
       --json
     ```
3. **OOD Drift Monitoring & Closed-Loop Recalibration:**
   - Scrape Prometheus `GET /metrics` (`j_decision_ood_abstention_rate`, `j_decision_ood_p95_distance_ratio`, `j_decision_ood_drift_status`) wired directly from `createOodDriftMonitor()` (warns at abstention `>= 0.15` or p95 ratio `>= 1.05`; critical at `>= 0.30` or `>= 1.15`).
   - Pre-validate override/calibration datasets offline with `j-decision validate-cal`, re-fit with `j-decision calibrate --from-overrides`, verify via `j-decision verify`, sign `manifest.json`, and atomically promote.
