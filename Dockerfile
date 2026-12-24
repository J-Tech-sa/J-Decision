# J-Decision Air-Gap Production Dockerfile (`docker build --network=none` clean)
#
# Two zero-WAN build modes are supported (zero `corepack prepare`, zero online `pnpm install`):
#   1. Default zero-network build (`docker build --network=none -t j-decision:1.1.0 .`):
#      Compiles all 4 zero-dependency TypeScript workspaces via Node 22 built-in
#      `module.stripTypeScriptTypes` (`scripts/build-airgap.mjs`).
#   2. Optional vendored offline pnpm+tsc build (air-gapped CI with full `tsc` emit):
#      Place vendored pnpm tarball + offline pnpm store archive inside the build context and pass:
#      `docker build --network=none --build-arg PNPM_TGZ=offline/pnpm-11.9.0.tgz --build-arg PNPM_STORE_TAR=offline/pnpm-store.tar.gz -t j-decision:1.1.0 .`

FROM node:22.24.0-trixie-slim@sha256:45721e27b64d8e502e2f73c1662ecc4ec1e21da6c750402cbff7b508b4e42298 AS builder
WORKDIR /app

ARG PNPM_TGZ=""
ARG PNPM_STORE_TAR=""

COPY .npmrc package.json pnpm-workspace.yaml pnpm-lock.yaml tsconfig.base.json tsconfig.json LICENSE NOTICE ./
COPY scripts/build-airgap.mjs scripts/build-airgap.mjs
COPY packages/core/package.json packages/core/tsconfig.json packages/core/README.md packages/core/LICENSE packages/core/NOTICE packages/core/
COPY packages/llama-cpp/package.json packages/llama-cpp/tsconfig.json packages/llama-cpp/README.md packages/llama-cpp/LICENSE packages/llama-cpp/NOTICE packages/llama-cpp/
COPY packages/taac/package.json packages/taac/tsconfig.json packages/taac/README.md packages/taac/LICENSE packages/taac/NOTICE packages/taac/
COPY packages/cli/package.json packages/cli/tsconfig.json packages/cli/README.md packages/cli/LICENSE packages/cli/NOTICE packages/cli/
COPY packages/core/src packages/core/src
COPY packages/llama-cpp/src packages/llama-cpp/src
COPY packages/taac/src packages/taac/src
COPY packages/cli/src packages/cli/src
# Optional vendored pnpm + offline store tarballs (defaults to tracked LICENSE/NOTICE placeholders when empty)
COPY ${PNPM_TGZ:-LICENSE} ${PNPM_STORE_TAR:-NOTICE} /tmp/offline-vendor/

RUN set -eu; \
    if [ -n "${PNPM_TGZ}" ] && [ -n "${PNPM_STORE_TAR}" ]; then \
      mkdir -p /tmp/pnpm-bin /tmp/pnpm-store; \
      tar -xzf "/tmp/offline-vendor/$(basename "${PNPM_TGZ}")" -C /tmp/pnpm-bin --strip-components=1; \
      tar -xf "/tmp/offline-vendor/$(basename "${PNPM_STORE_TAR}")" -C /tmp/pnpm-store; \
      node /tmp/pnpm-bin/bin/pnpm.cjs --store-dir /tmp/pnpm-store install --offline --frozen-lockfile --ignore-scripts; \
      node /tmp/pnpm-bin/bin/pnpm.cjs build; \
    else \
      node --disable-warning=ExperimentalWarning scripts/build-airgap.mjs; \
    fi; \
    find packages -name '*.map' -delete; \
    rm -rf /tmp/offline-vendor /tmp/pnpm-bin /tmp/pnpm-store

FROM node:22.24.0-trixie-slim@sha256:45721e27b64d8e502e2f73c1662ecc4ec1e21da6c750402cbff7b508b4e42298 AS runtime
WORKDIR /app
ENV NODE_ENV=production NO_PROXY=* no_proxy=*

# Keep /app owned by root:root (read-only to jdecision); jdecision only owns runtime state dirs.
# Strip unused npm, corepack, and yarn packages so runtime carries strictly the Node.js binary + zero-dep dist.
RUN groupadd --gid 10001 jdecision \
 && useradd --uid 10001 --gid 10001 --no-log-init --home-dir /app --no-create-home --shell /usr/sbin/nologin jdecision \
 && mkdir -p /var/lib/j-decision/artifacts /var/lib/j-decision/shadow /run/j-decision /app/node_modules/@j-tech-sa \
 && chown -R root:root /app \
 && chmod 0755 /app /app/node_modules /app/node_modules/@j-tech-sa \
 && chown -R jdecision:jdecision /var/lib/j-decision /run/j-decision \
 && chmod 0750 /var/lib/j-decision /var/lib/j-decision/artifacts /var/lib/j-decision/shadow /run/j-decision \
 && rm -rf /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/corepack /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack /opt/yarn* /usr/local/bin/yarn /usr/local/bin/yarnpkg

COPY --chown=root:root --from=builder /app/LICENSE /app/NOTICE /app/package.json ./
COPY --chown=root:root --from=builder /app/packages/core/package.json /app/packages/core/LICENSE /app/packages/core/NOTICE /app/packages/core/README.md /app/packages/core/
COPY --chown=root:root --from=builder /app/packages/core/dist /app/packages/core/dist
COPY --chown=root:root --from=builder /app/packages/llama-cpp/package.json /app/packages/llama-cpp/LICENSE /app/packages/llama-cpp/NOTICE /app/packages/llama-cpp/README.md /app/packages/llama-cpp/
COPY --chown=root:root --from=builder /app/packages/llama-cpp/dist /app/packages/llama-cpp/dist
COPY --chown=root:root --from=builder /app/packages/taac/package.json /app/packages/taac/LICENSE /app/packages/taac/NOTICE /app/packages/taac/README.md /app/packages/taac/
COPY --chown=root:root --from=builder /app/packages/taac/dist /app/packages/taac/dist
COPY --chown=root:root --from=builder /app/packages/cli/package.json /app/packages/cli/LICENSE /app/packages/cli/NOTICE /app/packages/cli/README.md /app/packages/cli/
COPY --chown=root:root --from=builder /app/packages/cli/dist /app/packages/cli/dist

RUN ln -s /app/packages/core /app/node_modules/@j-tech-sa/decision \
 && ln -s /app/packages/llama-cpp /app/node_modules/@j-tech-sa/decision-llama \
 && ln -s /app/packages/taac /app/node_modules/@j-tech-sa/decision-taac \
 && ln -s /app/packages/cli /app/node_modules/@j-tech-sa/decision-cli

USER jdecision
EXPOSE 4460

# Supports both TCP (/ready) and UDS-only air-gap listeners (J_DECISION_HEALTHCHECK_SOCKET) with 4s timeout.
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD ["node", "-e", "const sock=process.env.J_DECISION_HEALTHCHECK_SOCKET;if(sock){import('node:http').then(({default:h})=>{const r=h.get({socketPath:sock,path:'/ready',timeout:4000},res=>process.exit(res.statusCode===200?0:1));r.on('error',()=>process.exit(1));r.on('timeout',()=>{r.destroy();process.exit(1);});});}else{fetch(process.env.J_DECISION_HEALTHCHECK_URL||'http://127.0.0.1:4460/ready',{signal:AbortSignal.timeout(4000)}).then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1));}"]

ENTRYPOINT ["node", "/app/packages/cli/dist/bin.js"]
CMD ["--help"]
