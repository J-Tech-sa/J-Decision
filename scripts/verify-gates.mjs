#!/usr/bin/env node
/**
 * J-Decision Automated Constitutional Gate Verifier
 * (Gate J + Supply Chain + Brand + Benchmark Honesty + Public Cutover Hygiene)
 *
 * Usage:
 *   node scripts/verify-gates.mjs [--public-cutover] [--pre-squash] [--strict-sealed-mode] [--allow-git-checkout-mode]
 */

import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  validateStratifiedCalibratorJson,
} from '../packages/core/src/calibration.ts';
import {
  DEFAULT_LTT_CONFIDENCE_GRID,
  parseSplitConformalArtifact,
} from '../packages/core/src/conformal.ts';
import {
  WhitenedMahalanobisBallTree,
} from '../packages/core/src/ood-ball-tree.ts';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const ALLOWED_THIRD_PARTY_LICENSES = new Set([
  'MIT',
  'Apache-2.0',
  'BSD-2-Clause',
  'BSD-3-Clause',
  'ISC',
  '0BSD',
  'BlueOak-1.0.0',
  'CC0-1.0',
  'Unlicense',
]);

const ALLOWED_SPDX_EXCEPTIONS = new Set([
  'llvm-exception',
  'autoconf-exception-2.0',
  'classpath-exception-2.0',
  'gcc-exception-3.1',
]);

const FORBIDDEN_COPYLEFT_PATTERNS = [
  /GPL/i, // Covers GPL, AGPL, LGPL
  /SSPL/i,
  /EUPL/i,
  /CC-BY-SA/i,
  /CC-BY-NC/i,
  /OSL/i,
  /CPAL/i,
  /MPL/i,
  /EPL/i,
  /CDDL/i,
  /MS-RL/i,
  /GFDL/i,
  /BUSL/i,
  /Commons[-\s]?Clause/i,
  /Server-Side/i,
];

function isCopyleftLicense(id) {
  const clean = id.trim();
  return FORBIDDEN_COPYLEFT_PATTERNS.some((pat) => pat.test(clean));
}

/**
 * Parses and evaluates compound SPDX license expressions.
 * - For OR: at least one alternative must be permissive and zero alternatives may be copyleft.
 * - For AND: all alternatives must be permissive and zero copyleft.
 * - Rejects unapproved or malformed expressions fail-closed.
 */
function evaluateLicenseExpression(expr) {
  if (typeof expr !== 'string' || !expr.trim()) {
    return { ok: false, error: 'Empty or non-string license expression' };
  }

  const tokens = [];
  const regex = /\s*(\(|\)|[^\s()]+)\s*/g;
  let match;
  while ((match = regex.exec(expr)) !== null) {
    tokens.push(match[1]);
  }
  if (tokens.length === 0) {
    return { ok: false, error: 'Empty license expression' };
  }

  let pos = 0;
  function peek() {
    return tokens[pos];
  }
  function consume() {
    return tokens[pos++];
  }

  function parseExpression() {
    return parseOr();
  }

  function parseOr() {
    let node = parseAnd();
    while (peek() === 'OR') {
      consume();
      const right = parseAnd();
      const hasCopyleft = node.hasCopyleft || right.hasCopyleft;
      const isPermissive = (node.isPermissive || right.isPermissive) && !hasCopyleft;
      node = {
        type: 'OR',
        hasCopyleft,
        isPermissive,
        ok: isPermissive && !hasCopyleft,
        left: node,
        right,
      };
    }
    return node;
  }

  function parseAnd() {
    let node = parsePrimary();
    while (peek() === 'AND') {
      consume();
      const right = parsePrimary();
      const hasCopyleft = node.hasCopyleft || right.hasCopyleft;
      const isPermissive = node.isPermissive && right.isPermissive && !hasCopyleft;
      node = {
        type: 'AND',
        hasCopyleft,
        isPermissive,
        ok: isPermissive && !hasCopyleft,
        left: node,
        right,
      };
    }
    return node;
  }

  function parsePrimary() {
    const token = peek();
    if (!token) {
      throw new Error('Unexpected end of license expression');
    }
    if (token === '(') {
      consume();
      const node = parseExpression();
      if (peek() !== ')') {
        throw new Error('Missing closing parenthesis in license expression');
      }
      consume();
      return node;
    }
    if (token === 'OR' || token === 'AND' || token === ')') {
      throw new Error(`Unexpected token "${token}" in license expression`);
    }
    consume();

    let fullId = token;
    if (peek()?.toUpperCase() === 'WITH') {
      consume();
      const exc = peek();
      if (!exc || exc === '(' || exc === ')' || exc === 'AND' || exc === 'OR') {
        throw new Error('Missing exception identifier after WITH');
      }
      fullId += ' WITH ' + consume();
    }
    const cleanId = fullId.trim();
    const copyleft = isCopyleftLicense(cleanId);
    let permissive = false;
    if (!copyleft) {
      if (ALLOWED_THIRD_PARTY_LICENSES.has(cleanId)) {
        permissive = true;
      } else if (cleanId.includes(' WITH ')) {
        const [baseLic, exc] = cleanId.split(' WITH ');
        const cleanExc = exc.trim();
        permissive =
          ALLOWED_THIRD_PARTY_LICENSES.has(baseLic.trim()) &&
          !isCopyleftLicense(cleanExc) &&
          ALLOWED_SPDX_EXCEPTIONS.has(cleanExc.toLowerCase());
      }
    }
    return {
      type: 'IDENTIFIER',
      id: cleanId,
      hasCopyleft: copyleft,
      isPermissive: permissive,
      ok: permissive && !copyleft,
    };
  }

  try {
    const ast = parseExpression();
    if (pos < tokens.length) {
      return { ok: false, error: `Trailing token "${tokens[pos]}" in license expression` };
    }
    if (ast.hasCopyleft) {
      return { ok: false, error: 'Forbidden viral copyleft license detected in expression' };
    }
    if (!ast.ok || !ast.isPermissive) {
      return { ok: false, error: 'Unapproved or non-permissive license in expression' };
    }
    return { ok: true };
  } catch (err) {
    return { ok: false, error: `SPDX syntax error: ${err.message}` };
  }
}

const FORBIDDEN_PRC_PACKAGE_PATTERNS = [
  /^@qwen/i,
  /^qwen/i,
  /^deepseek/i,
  /^@deepseek/i,
  /^baichuan/i,
  /^@baichuan/i,
  /^chatglm/i,
  /^zhipu/i,
  /^@zhipu/i,
  /^moonshot/i,
  /^@moonshot/i,
  /^kimi-/i,
  /^minimax/i,
  /^@minimax/i,
  /^ernie-/i,
  /^paddle/i,
  /^modelscope/i,
  /^dashscope/i,
  /^volcengine/i,
  /^@volcengine/i,
  /^aliyun/i,
  /^@aliyun/i,
  /^tencentcloud/i,
  /^@tencentcloud/i,
  /^@tencent\//i,
  /^huaweicloud/i,
  /^baidubce/i,
  /^@baidu\//i,
  /^bytedance/i,
  /^@bytedance\//i,
  /^doubao/i,
  /^hunyuan/i,
  /^bigmodel/i,
  /^siliconflow/i,
  /^sensetime/i,
  /^iflytek/i,
  /^stepfun/i,
  /^internlm/i,
  /^@internlm/i,
  /^01-ai/i,
  /^bge-/i,
];

const FORBIDDEN_PRC_REGISTRY_PATTERNS = [
  /npmmirror\.com/i,
  /taobao\.org/i,
  /cnpmjs\.org/i,
  /aliyuncs\.com/i,
  /alibabacloud\.com/i,
  /myhuaweicloud\.com/i,
  /huaweicloud\.com/i,
  /tencentcloudapi\.com/i,
  /cloud\.tencent\.com/i,
  /deepseek\.com/i,
  /modelscope\.cn/i,
  /volces\.com/i,
  /volcengine\.com/i,
  /baidubce\.com/i,
  /bigmodel\.cn/i,
  /zhipuai\.cn/i,
  /moonshot\.cn/i,
  /baichuan-ai\.com/i,
  /minimax\.chat/i,
  /minimaxi\.com/i,
  /siliconflow\.cn/i,
  /gitee\.com/i,
  /coding\.net/i,
  /bytedance\.com/i,
  /xfyun\.cn/i,
  /sensetime\.com/i,
  /lingyiwanwu\.com/i,
  /stepfun\.com/i,
  /01\.ai/i,
];

const FORBIDDEN_PRC_MODEL_PATTERNS = [
  /\bqwen[0-9._-]*/i,
  /\bdeepseek[-_.\w]*/i,
  /\bbaichuan/i,
  /\bchatglm/i,
  /\b(?:glm-?[2345]\w*|zhipu|thudm)\b/i,
  /\b(?:01-ai|yi-(?:1\.5|6b|9b|34b|large|coder|vl))\b/i,
  /\b(?:moonshot|kimi[-_](?:k[0-9]|vl|dev))\b/i,
  /\bminimax(?:[-_](?:text|m\d|abacus|01))?\b/i,
  /\bintern(?:lm|vl)[0-9._-]*/i,
  /\bernie[-_.]?\d/i,
  /\bhunyuan/i,
  /\bdoubao/i,
  /\b(?:bge-(?:m3|large|base|small|reranker)|baai\/)\b/i,
  /\bgte-qwen/i,
  /\baquila[-_.]?\d/i,
  /\btelechat/i,
  /\bskywork/i,
  /\bminicpm/i,
];

const FORBIDDEN_TELEMETRY_PATTERNS = [
  /@sentry\//,
  /\bposthog-node\b/,
  /\bmixpanel\b/,
  /@opentelemetry\/exporter-/,
  /(?:['"]@?amplitude(?:\/[^'"]*)?['"]|\bimport\s+amplitude\b|\bfrom\s+amplitude\b|\bamplitude-(?:js|node|analytics)\b)/,
];

const FORBIDDEN_ARABIC_BRAND_SPELLINGS = (() => {
  const prefixes = ['جاي', 'جي', 'جيه'];
  const separators = [' ', '-', ''];
  const stems = [
    'تك',
    'تيك',
    'ايجنت',
    'إيجنت',
    'أيجنت',
    'ستار',
    'تاك',
    'ديزاين',
    'ديسيجن',
    'ديسيشن',
    'ديسجن',
    'فويس',
  ];
  const variants = [];
  for (const prefix of prefixes) {
    for (const sep of separators) {
      for (const stem of stems) {
        variants.push(`${prefix}${sep}${stem}`);
      }
    }
  }
  return variants;
})();

const REQUIRED_ROOT_FILES = [
  'README.md',
  'pnpm-workspace.yaml',
  'package.json',
  'tsconfig.base.json',
  'tsconfig.json',
  'pnpm-lock.yaml',
  'LICENSE',
  'NOTICE',
];

const IGNORED_DIRS = new Set([
  '.git',
  'node_modules',
  'dist',
  'build',
  'coverage',
  '.pnpm-store',
  '.j-decision',
  '.agents',
  '.tarballs',
  '.venv',
  '__pycache__',
]);

const ALLOWED_BRAND_PNG_ASSETS = new Set([
  'brand/assets/logo-black.png',
  'brand/assets/logo-white.png',
  'brand/assets/logo-cyan.png',
  'brand/assets/logo-cyan-rev.png',
]);

const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const MAX_BRAND_PNG_BYTES = 128 * 1024;

function auditBrandPngAsset(fullPath, normRelPath) {
  const violations = [];
  if (!ALLOWED_BRAND_PNG_ASSETS.has(normRelPath)) {
    violations.push(`[BINARY-FILE] Unexpected PNG asset outside brand allowlist: "${normRelPath}"`);
    return { ok: false, violations };
  }
  let st;
  try {
    st = fs.lstatSync(fullPath);
  } catch (err) {
    violations.push(`[BINARY-FILE] Cannot inspect brand PNG "${normRelPath}": ${err.message}`);
    return { ok: false, violations };
  }
  if (!st.isFile()) {
    violations.push(`[BINARY-FILE] Allowlisted brand PNG must be a regular file: "${normRelPath}"`);
    return { ok: false, violations };
  }
  if (st.size <= 0 || st.size > MAX_BRAND_PNG_BYTES) {
    violations.push(
      `[BINARY-FILE] Allowlisted brand PNG "${normRelPath}" size ${st.size} bytes is outside allowed 1..${MAX_BRAND_PNG_BYTES} byte bound`,
    );
  }
  const header = Buffer.allocUnsafe(PNG_MAGIC.length);
  let headerBytes = 0;
  const fd = fs.openSync(fullPath, 'r');
  try {
    headerBytes = fs.readSync(fd, header, 0, header.length, 0);
  } finally {
    fs.closeSync(fd);
  }
  if (headerBytes < PNG_MAGIC.length || !header.subarray(0, PNG_MAGIC.length).equals(PNG_MAGIC)) {
    violations.push(`[BINARY-FILE] Allowlisted brand PNG "${normRelPath}" failed 8-byte PNG_MAGIC header check`);
  }
  return { ok: violations.length === 0, violations };
}

const CONTENT_SCAN_ALLOWLIST_EXACT = new Set([
  'scripts/verify-gates.mjs',
  'scripts/test/verify-gates.test.ts',
  'packages/core/src/provenance.ts',
  'packages/core/test/provenance-engine.test.ts',
  'training/decisionbank_firewall.py',
  'training/tests/test_wave32_pipeline.py',
  'training/tests/test_wave33_preflight_and_oss.py',
  'benchmarks/j-decision-bench-ar-en/test/wave32-decisionbank.test.ts',
  'benchmarks/j-decision-bench-ar-en/test/wave33-preflight.test.ts',
]);

const PRC_MODEL_ALLOWLIST_EXACT = new Set([
  'scripts/verify-gates.mjs',
  'packages/core/src/provenance.ts',
  'packages/core/test/provenance-engine.test.ts',
  'AGENTS.md',
  'benchmarks/j-decision-bench-ar-en/schema.ts',
  'training/gguf_models_torch.py',
  'scripts/test/verify-gates.test.ts',
  'training/decisionbank_firewall.py',
  'training/tests/test_wave32_pipeline.py',
  'training/tests/test_wave33_preflight_and_oss.py',
  'benchmarks/j-decision-bench-ar-en/test/wave32-decisionbank.test.ts',
  'benchmarks/j-decision-bench-ar-en/test/wave33-preflight.test.ts',
]);

const PRC_MODEL_ALLOWLIST_PREFIXES = ['SOT/'];

function isContentScanAllowlisted(relPath) {
  const norm = relPath.replace(/\\/g, '/');
  return CONTENT_SCAN_ALLOWLIST_EXACT.has(norm);
}

function isPrcModelAllowlisted(relPath) {
  const norm = relPath.replace(/\\/g, '/');
  return (
    PRC_MODEL_ALLOWLIST_EXACT.has(norm) ||
    PRC_MODEL_ALLOWLIST_PREFIXES.some((prefix) => norm.startsWith(prefix))
  );
}

function isInternalDocPath(relPath) {
  const norm = relPath.replace(/\\/g, '/');
  return norm === 'AGENTS.md' || norm === 'SOT' || norm.startsWith('SOT/');
}

// Written without literal home/workspace path substrings so verify-gates passes its own scan
const MACHINE_PATH_LEAK_REGEX = /\/(?:home|workspace)\//;
const INTERNAL_SOT_REF_REGEX = /\bSOT\//;
const INTERNAL_AGENTS_REF_REGEX = /\bAGENTS\.md\b/;

const EXOTIC_SPEC_PROTOCOL_REGEX =
  /^(git\+|git:\/\/|ssh:\/\/|https?:|github:|gitlab:|bitbucket:|tarball:|file:|npm:)/i;
const EXOTIC_LOCK_KEY_PROTOCOL_REGEX =
  /(^|@)(https?:|git\+|git:\/\/|ssh:\/\/|github:|gitlab:|bitbucket:|file:|tarball:|npm:)/i;

const SECRET_SCAN_PATTERNS = [
  {
    label: 'PEM private key block',
    regex: /-----BEGIN\s+(?:[A-Z0-9 ]+\s+)?PRIVATE KEY-----\r?\n[A-Za-z0-9+/=]{24,}/,
  },
  { label: 'GitHub token (ghp_/gho_/ghu_/ghs_/ghr_)', regex: /\bgh[pousr]_[A-Za-z0-9]{20,}\b/ },
  { label: 'GitHub fine-grained PAT', regex: /\bgithub_pat_[A-Za-z0-9_]{22,}\b/ },
  { label: 'Google Cloud API key (AIza)', regex: /\bAIza[0-9A-Za-z_-]{35}\b/ },
  { label: 'Slack token', regex: /\bxox[baprs]-[0-9A-Za-z-]{10,}\b/ },
  { label: 'npm access token', regex: /\bnpm_[A-Za-z0-9]{36}\b/ },
  { label: 'PyPI API token', regex: /\bpypi-[A-Za-z0-9_-]{30,}\b/ },
  { label: 'Hugging Face token', regex: /\bhf_[A-Za-z0-9]{30,}\b/ },
  { label: 'AWS access key ID', regex: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/ },
  {
    label: 'Cloud provider secret key prefix (sk-)',
    regex: /\bsk-(?:live|proj|ant-api|svcacct|admin)[A-Za-z0-9_-]{16,}\b|\bsk-[A-Za-z0-9]{20,}\b/,
  },
  {
    label: 'Credentialed database connection URI',
    regex: /\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps):\/\/[^\s'"`@/:]+:[^\s'"`@/]+@[^\s'"`]+/i,
  },
];

const ALLOWED_PYTHON_BUILD_PACKAGES = new Set([
  'setuptools',
  'wheel',
  'flit-core',
  'flit_core',
  'hatchling',
  'pdm-backend',
  'maturin',
  'packaging',
  'cython',
]);

function isSecretScanExcluded(normRelPath) {
  return (
    normRelPath === 'scripts/verify-gates.mjs' ||
    normRelPath === 'scripts/test/verify-gates.test.ts' ||
    normRelPath.startsWith('benchmarks/j-decision-bench-ar-en/dataset/')
  );
}

function auditSecrets(content, relPath) {
  const normRelPath = relPath.replace(/\\/g, '/');
  const outViolations = [];
  if (typeof content !== 'string' || isSecretScanExcluded(normRelPath)) {
    return { ok: true, violations: outViolations };
  }
  for (const { label, regex } of SECRET_SCAN_PATTERNS) {
    if (regex.test(content)) {
      outViolations.push(`[SECRET-LEAK] Potential credential (${label}) detected in ${normRelPath}`);
    }
  }
  return { ok: outViolations.length === 0, violations: outViolations };
}

function unquoteYamlToken(raw) {
  let s = raw.trim();
  if ((s.startsWith("'") && s.endsWith("'")) || (s.startsWith('"') && s.endsWith('"'))) {
    s = s.slice(1, -1);
  }
  return s;
}

function extractPackageNameFromLockKey(rawKey) {
  const clean = unquoteYamlToken(rawKey);
  if (clean.startsWith('@')) {
    const secondAt = clean.indexOf('@', 1);
    return secondAt > 0 ? clean.slice(0, secondAt) : clean;
  }
  const firstAt = clean.indexOf('@');
  return firstAt > 0 ? clean.slice(0, firstAt) : clean;
}

function checkForbiddenPackageName(pkgName, contextLabel, outViolations) {
  for (const pattern of FORBIDDEN_PRC_PACKAGE_PATTERNS) {
    if (pattern.test(pkgName)) {
      outViolations.push(`[ERR_PRC_ORIGIN_DENIED] Forbidden PRC package "${pkgName}" in ${contextLabel}`);
    }
  }
  if (/^(@sentry\/|posthog-node$|mixpanel$|@?amplitude(?:\/|$|-)|@opentelemetry\/exporter-)/.test(pkgName)) {
    outViolations.push(`[TELEMETRY-FORBIDDEN] Forbidden telemetry/analytics SDK package "${pkgName}" in ${contextLabel}`);
  }
}

function validateLockPackageBlock(pkgKey, blockLines, relPath, outViolations) {
  const cleanKey = unquoteYamlToken(pkgKey);
  const pkgName = extractPackageNameFromLockKey(cleanKey);

  if (EXOTIC_LOCK_KEY_PROTOCOL_REGEX.test(cleanKey)) {
    outViolations.push(
      `[SUPPLY-CHAIN] Exotic URL/git/file package key "${cleanKey}" forbidden in ${relPath}`
    );
  }
  checkForbiddenPackageName(pkgName, `${relPath} (${cleanKey})`, outViolations);

  let resolutionText = '';
  let inResolutionBlock = false;
  for (const line of blockLines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const indent = line.length - line.trimStart().length;
    if (indent === 4 && /^resolution\s*:/.test(trimmed)) {
      resolutionText += ' ' + trimmed;
      inResolutionBlock = !trimmed.includes('{');
      continue;
    }
    if (inResolutionBlock) {
      if (indent <= 4) {
        inResolutionBlock = false;
      } else {
        resolutionText += ' ' + trimmed;
      }
    }
  }

  if (!resolutionText.trim()) {
    outViolations.push(
      `[SUPPLY-CHAIN] Lockfile package "${cleanKey}" in ${relPath} is missing resolution metadata`
    );
    return;
  }

  if (
    /\btype\s*:\s*['"]?(git|directory)['"]?/i.test(resolutionText) ||
    /\brepo\s*:/i.test(resolutionText) ||
    /\bcommit\s*:/i.test(resolutionText)
  ) {
    outViolations.push(
      `[SUPPLY-CHAIN] Exotic git/directory resolution forbidden for "${cleanKey}" in ${relPath}`
    );
  }

  const tarballMatch = resolutionText.match(/\btarball\s*:\s*['"]?([^,'"\s}]+)['"]?/i);
  if (tarballMatch && !tarballMatch[1].startsWith('https://registry.npmjs.org/')) {
    outViolations.push(
      `[SUPPLY-CHAIN] Non-npmjs tarball URL "${tarballMatch[1]}" forbidden for "${cleanKey}" in ${relPath}`
    );
  }

  const urls = resolutionText.match(/https?:\/\/[^\s,}'"]+/gi) ?? [];
  for (const url of urls) {
    if (!url.startsWith('https://registry.npmjs.org/')) {
      outViolations.push(
        `[SUPPLY-CHAIN] Exotic registry/tarball URL "${url}" forbidden for "${cleanKey}" in ${relPath}`
      );
    }
  }

  if (/\bintegrity\s*:\s*['"]?sha1-/i.test(resolutionText)) {
    outViolations.push(
      `[SUPPLY-CHAIN] Weak sha1 integrity digest forbidden for "${cleanKey}" in ${relPath} (sha512- required)`
    );
  } else if (!/\bintegrity\s*:\s*['"]?sha512-[A-Za-z0-9+/=]{20,}['"]?/.test(resolutionText)) {
    outViolations.push(
      `[SUPPLY-CHAIN] Lockfile package "${cleanKey}" in ${relPath} is missing valid sha512- integrity digest`
    );
  }
}

function stripLockPeerSuffix(snapKey) {
  const pIdx = snapKey.indexOf('(');
  return pIdx >= 0 ? snapKey.slice(0, pIdx) : snapKey;
}

function auditPnpmLockfile(yamlContent, options = {}) {
  const rootDir = path.resolve(options.rootDir ?? ROOT);
  const relPath = options.relPath ?? 'pnpm-lock.yaml';
  const outViolations = [];

  if (typeof yamlContent !== 'string' || !yamlContent.trim()) {
    outViolations.push(`[SUPPLY-CHAIN] ${relPath} is empty or unreadable`);
    return { ok: false, violations: outViolations };
  }

  for (const pat of FORBIDDEN_PRC_REGISTRY_PATTERNS) {
    if (pat.test(yamlContent)) {
      outViolations.push(
        `[ERR_PRC_ORIGIN_DENIED] Forbidden PRC registry/mirror URL matching ${pat} detected in ${relPath}`
      );
    }
  }

  const lines = yamlContent.split(/\r?\n/);
  let topSection = '';
  let currentImporter = '.';
  let currentDepSection = '';
  let currentDepName = '';
  let currentPkgKey = '';
  let currentPkgLines = [];
  let currentSnapKey = '';
  let currentSnapSub = '';
  const packageKeys = new Set();
  const importerSeeds = [];
  const snapshotsMap = new Map();

  const flushPkgBlock = () => {
    if (currentPkgKey) {
      packageKeys.add(unquoteYamlToken(currentPkgKey));
      validateLockPackageBlock(currentPkgKey, currentPkgLines, relPath, outViolations);
      currentPkgKey = '';
      currentPkgLines = [];
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const indent = line.length - line.trimStart().length;

    if (indent === 0) {
      flushPkgBlock();
      const colonIdx = trimmed.indexOf(':');
      topSection = colonIdx >= 0 ? trimmed.slice(0, colonIdx).trim() : trimmed;
      currentImporter = '.';
      currentDepSection = '';
      currentDepName = '';
      currentSnapKey = '';
      currentSnapSub = '';
      continue;
    }

    if (topSection === 'overrides') {
      if (indent === 2) {
        const colonIdx = trimmed.indexOf(':');
        if (colonIdx > 0) {
          const ovKey = unquoteYamlToken(trimmed.slice(0, colonIdx));
          const ovVal = unquoteYamlToken(trimmed.slice(colonIdx + 1));
          checkForbiddenPackageName(ovKey, `${relPath} overrides`, outViolations);
          if (EXOTIC_SPEC_PROTOCOL_REGEX.test(ovVal) || ovVal.startsWith('link:')) {
            outViolations.push(
              `[SUPPLY-CHAIN] Exotic/local override "${ovKey}: ${ovVal}" forbidden in ${relPath}`
            );
          }
          for (const pat of FORBIDDEN_PRC_REGISTRY_PATTERNS) {
            if (pat.test(ovVal)) {
              outViolations.push(
                `[ERR_PRC_ORIGIN_DENIED] Forbidden PRC override URL matching ${pat} in ${relPath}`
              );
            }
          }
        }
      }
      continue;
    }

    if (topSection === 'importers') {
      if (indent === 2) {
        const keyPart = trimmed.replace(/:\s*(\{\}\s*)?$/, '');
        currentImporter = unquoteYamlToken(keyPart);
        currentDepSection = '';
        currentDepName = '';
      } else if (indent === 4) {
        const sec = trimmed.replace(/:\s*(\{\}\s*)?$/, '');
        currentDepSection =
          sec === 'dependencies' ||
          sec === 'devDependencies' ||
          sec === 'peerDependencies' ||
          sec === 'optionalDependencies'
            ? sec
            : '';
        currentDepName = '';
      } else if (indent === 6 && currentDepSection) {
        const depKey = trimmed.replace(/:\s*$/, '');
        currentDepName = unquoteYamlToken(depKey);
        checkForbiddenPackageName(currentDepName, `${relPath} (${currentImporter})`, outViolations);
      } else if (indent === 8 && currentDepSection && currentDepName) {
        const match = trimmed.match(/^(specifier|version)\s*:\s*(.+)$/);
        if (match) {
          const field = match[1];
          const val = unquoteYamlToken(match[2]);
          if (EXOTIC_SPEC_PROTOCOL_REGEX.test(val)) {
            outViolations.push(
              `[SUPPLY-CHAIN] Exotic URL/git/file/npm ${field} "${currentDepName}: ${val}" forbidden in ${relPath} (${currentImporter})`
            );
          }
          if (field === 'specifier' && val.startsWith('link:')) {
            outViolations.push(
              `[SUPPLY-CHAIN] Link specifier "${currentDepName}: ${val}" forbidden in ${relPath} (${currentImporter})`
            );
          }
          if (field === 'version') {
            if (val.startsWith('link:')) {
              const linkTarget = val.slice('link:'.length);
              const importerDir = path.resolve(rootDir, currentImporter === '.' ? '.' : currentImporter);
              const resolvedTarget = path.resolve(importerDir, linkTarget);
              const rootWithSep = rootDir.endsWith(path.sep) ? rootDir : rootDir + path.sep;
              if (resolvedTarget !== rootDir && !resolvedTarget.startsWith(rootWithSep)) {
                outViolations.push(
                  `[WORKSPACE-ISOLATION] Relative cross-repo link "${currentDepName}: ${val}" in ${relPath} (${currentImporter}) escapes workspace root`
                );
              }
            } else if (
              currentDepSection === 'dependencies' ||
              currentDepSection === 'devDependencies' ||
              currentDepSection === 'optionalDependencies'
            ) {
              importerSeeds.push(`${currentDepName}@${val}`);
            }
          }
        }
      }
      continue;
    }

    if (topSection === 'packages') {
      if (indent === 2) {
        flushPkgBlock();
        currentPkgKey = trimmed.replace(/:\s*(\{\}\s*)?$/, '');
        currentPkgLines = [];
      } else if (currentPkgKey) {
        currentPkgLines.push(line);
      }
      continue;
    }

    if (topSection === 'snapshots') {
      if (indent === 2) {
        const snapKey = trimmed.replace(/:\s*(\{\}\s*)?$/, '');
        const cleanSnapKey = unquoteYamlToken(snapKey);
        currentSnapKey = cleanSnapKey;
        currentSnapSub = '';
        if (!snapshotsMap.has(cleanSnapKey)) {
          snapshotsMap.set(cleanSnapKey, []);
        }
        if (EXOTIC_LOCK_KEY_PROTOCOL_REGEX.test(cleanSnapKey)) {
          outViolations.push(
            `[SUPPLY-CHAIN] Exotic URL/git/file snapshot key "${cleanSnapKey}" forbidden in ${relPath}`
          );
        }
        const pkgName = extractPackageNameFromLockKey(cleanSnapKey);
        checkForbiddenPackageName(pkgName, `${relPath} snapshots (${cleanSnapKey})`, outViolations);
      } else if (indent === 4 && currentSnapKey) {
        currentSnapSub = trimmed.replace(/:\s*(\{\}\s*)?$/, '');
      } else if (
        indent === 6 &&
        currentSnapKey &&
        (currentSnapSub === 'dependencies' || currentSnapSub === 'optionalDependencies')
      ) {
        const colonIdx = trimmed.indexOf(':');
        if (colonIdx > 0) {
          const childName = unquoteYamlToken(trimmed.slice(0, colonIdx));
          const childVer = unquoteYamlToken(trimmed.slice(colonIdx + 1));
          if (childName && childVer) {
            if (EXOTIC_SPEC_PROTOCOL_REGEX.test(childVer)) {
              outViolations.push(
                `[SUPPLY-CHAIN] Exotic snapshot dependency "${childName}: ${childVer}" under "${currentSnapKey}" in ${relPath}`
              );
            } else if (childVer.startsWith('link:')) {
              const resolvedTarget = path.resolve(rootDir, childVer.slice('link:'.length));
              const rootWithSep = rootDir.endsWith(path.sep) ? rootDir : rootDir + path.sep;
              if (resolvedTarget !== rootDir && !resolvedTarget.startsWith(rootWithSep)) {
                outViolations.push(
                  `[WORKSPACE-ISOLATION] Snapshot link "${childName}: ${childVer}" under "${currentSnapKey}" escapes workspace root in ${relPath}`
                );
              }
            } else {
              snapshotsMap.get(currentSnapKey).push(`${childName}@${childVer}`);
            }
          }
        }
      }
    }
  }

  flushPkgBlock();

  if (packageKeys.size === 0) {
    outViolations.push(`[SUPPLY-CHAIN] ${relPath} must contain at least 1 resolved package entry under packages:`);
  }

  const reachableSnapshots = new Set();
  const queue = [...importerSeeds];
  while (queue.length > 0) {
    const snapKey = queue.shift();
    if (reachableSnapshots.has(snapKey)) continue;
    reachableSnapshots.add(snapKey);
    const deps = snapshotsMap.get(snapKey);
    if (!deps) {
      outViolations.push(
        `[SUPPLY-CHAIN] Unresolved importer/transitive snapshot "${snapKey}" missing from snapshots in ${relPath}`
      );
      continue;
    }
    for (const childKey of deps) {
      if (!reachableSnapshots.has(childKey)) {
        queue.push(childKey);
      }
    }
  }

  for (const snapKey of snapshotsMap.keys()) {
    if (!reachableSnapshots.has(snapKey)) {
      outViolations.push(
        `[SUPPLY-CHAIN] Orphaned lockfile snapshot "${snapKey}" in ${relPath} is unreachable from workspace importers`
      );
    }
  }

  const reachablePackages = new Set([...reachableSnapshots].map(stripLockPeerSuffix));
  for (const pkgKey of packageKeys) {
    if (!reachablePackages.has(pkgKey)) {
      outViolations.push(
        `[SUPPLY-CHAIN] Orphaned lockfile package "${pkgKey}" in ${relPath} is unreachable from workspace importers`
      );
    }
  }

  return { ok: outViolations.length === 0, violations: outViolations };
}

function auditPackageJsonObject(pkg, options = {}) {
  const relPath = options.relPath ?? 'package.json';
  const normRelPath = relPath.replace(/\\/g, '/');
  const pkgDir = options.pkgDir;
  const outViolations = [];
  const isInternal = typeof pkg?.name === 'string' && pkg.name.startsWith('@j-tech-sa/');

  if (isInternal) {
    const isPublishableSubpkg = /^packages\/[^/]+\/package\.json$/.test(normRelPath);
    if (isPublishableSubpkg || pkg.private !== true || pkg.license !== undefined) {
      if (pkg.license !== 'Apache-2.0') {
        outViolations.push(
          `[PUBLIC-LICENSE] Package ${normRelPath} must declare "license": "Apache-2.0" (found "${pkg.license ?? 'missing'}")`
        );
      }
    }
    if (isPublishableSubpkg) {
      if (!Array.isArray(pkg.files) || !pkg.files.includes('dist')) {
        outViolations.push(
          `[PACK-HYGIENE] Publishable tarball package ${normRelPath} must declare "files" containing "dist"`
        );
      }
      if (!Array.isArray(pkg.files) || !pkg.files.includes('LICENSE')) {
        outViolations.push(
          `[PACK-HYGIENE] Publishable tarball package ${normRelPath} must declare "files" containing "LICENSE"`
        );
      }
      if (!Array.isArray(pkg.files) || !pkg.files.includes('NOTICE')) {
        outViolations.push(
          `[PACK-HYGIENE] Publishable tarball package ${normRelPath} must declare "files" containing "NOTICE"`
        );
      }
      if (pkgDir && !fs.existsSync(path.join(pkgDir, 'LICENSE'))) {
        outViolations.push(
          `[PACK-HYGIENE] Publishable tarball package ${normRelPath} is missing LICENSE file on disk in ${path.dirname(normRelPath)}`
        );
      }
      if (pkgDir && !fs.existsSync(path.join(pkgDir, 'NOTICE'))) {
        outViolations.push(
          `[PACK-HYGIENE] Publishable tarball package ${normRelPath} is missing NOTICE file on disk in ${path.dirname(normRelPath)}`
        );
      }
      if (
        pkgDir &&
        Array.isArray(pkg.files) &&
        pkg.files.includes('README.md') &&
        !fs.existsSync(path.join(pkgDir, 'README.md'))
      ) {
        outViolations.push(
          `[PACK-HYGIENE] Publishable tarball package ${normRelPath} declares "README.md" in files but is missing README.md on disk`
        );
      }
      if (normRelPath === 'packages/core/package.json' || pkg.name === '@j-tech-sa/decision') {
        const runtimeDeps = Object.keys(pkg.dependencies ?? {});
        if (runtimeDeps.length > 0) {
          outViolations.push(
            `[ZERO-RUNTIME-DEPS] packages/core (@j-tech-sa/decision) must have 0 runtime dependencies (found: ${runtimeDeps.join(', ')})`
          );
        }
      } else if (
        normRelPath === 'packages/llama-cpp/package.json' ||
        normRelPath === 'packages/taac/package.json' ||
        normRelPath === 'packages/cli/package.json' ||
        pkg.name === '@j-tech-sa/decision-llama' ||
        pkg.name === '@j-tech-sa/decision-taac' ||
        pkg.name === '@j-tech-sa/decision-cli'
      ) {
        const thirdPartyDeps = Object.keys(pkg.dependencies ?? {}).filter(
          (depName) => !depName.startsWith('@j-tech-sa/decision'),
        );
        if (thirdPartyDeps.length > 0) {
          outViolations.push(
            `[ZERO-RUNTIME-DEPS] ${normRelPath} (${pkg.name}) must have 0 third-party runtime dependencies (found: ${thirdPartyDeps.join(', ')})`
          );
        }
      }
    }
  } else {
    const lic = typeof pkg?.license === 'string' ? pkg.license : pkg?.license?.type;
    if (!lic || !lic.trim()) {
      outViolations.push(
        `[GATE-J-LICENSE] Missing required "license" field in ${normRelPath} (fail-closed Gate J enforcement)`
      );
    } else {
      const evalRes = evaluateLicenseExpression(lic);
      if (!evalRes.ok) {
        outViolations.push(
          `[GATE-J-LICENSE] Non-permissive license "${lic}" in ${normRelPath} (${evalRes.error || 'unapproved or copyleft'})`
        );
      }
    }
  }

  const metadataUrls = [
    pkg?.homepage,
    typeof pkg?.repository === 'string' ? pkg.repository : pkg?.repository?.url,
    typeof pkg?.bugs === 'string' ? pkg.bugs : pkg?.bugs?.url,
  ].filter((v) => typeof v === 'string');
  for (const metaUrl of metadataUrls) {
    for (const pat of FORBIDDEN_PRC_REGISTRY_PATTERNS) {
      if (pat.test(metaUrl)) {
        outViolations.push(
          `[ERR_PRC_ORIGIN_DENIED] Forbidden PRC domain/origin matching ${pat} in ${normRelPath}`
        );
      }
    }
  }

  const allDeps = {
    ...(pkg?.dependencies ?? {}),
    ...(pkg?.devDependencies ?? {}),
    ...(pkg?.peerDependencies ?? {}),
    ...(pkg?.optionalDependencies ?? {}),
  };
  for (const [depName, spec] of Object.entries(allDeps)) {
    checkForbiddenPackageName(depName, normRelPath, outViolations);
    if (typeof spec === 'string' && /(^|:)\.\.\/\.\.\//.test(spec)) {
      outViolations.push(
        `[WORKSPACE-ISOLATION] Relative cross-repo dependency "${depName}: ${spec}" forbidden in ${normRelPath}`
      );
    }
    if (typeof spec === 'string' && EXOTIC_SPEC_PROTOCOL_REGEX.test(spec)) {
      outViolations.push(
        `[SUPPLY-CHAIN] Exotic URL/git dependency "${depName}: ${spec}" forbidden in ${normRelPath}`
      );
    }
    if (typeof spec === 'string') {
      for (const pat of FORBIDDEN_PRC_REGISTRY_PATTERNS) {
        if (pat.test(spec)) {
          outViolations.push(
            `[ERR_PRC_ORIGIN_DENIED] Forbidden PRC registry/mirror URL matching ${pat} in "${depName}: ${spec}" (${normRelPath})`
          );
        }
      }
    }
  }

  return { ok: outViolations.length === 0, violations: outViolations };
}

function auditPublishableContent(content, relPath) {
  const normRelPath = relPath.replace(/\\/g, '/');
  const tag = normRelPath === 'README.md' ? '[README-SELF-CONTAINED]' : '[PUBLISH-HYGIENE]';
  const outViolations = [];
  if (typeof content !== 'string') {
    return { ok: true, violations: outViolations };
  }

  if (MACHINE_PATH_LEAK_REGEX.test(content)) {
    outViolations.push(`${tag} ${normRelPath} must contain 0 machine-local home or workspace paths`);
  }

  if (!isInternalDocPath(normRelPath) && normRelPath !== 'scripts/verify-gates.mjs') {
    if (INTERNAL_SOT_REF_REGEX.test(content)) {
      outViolations.push(`${tag} ${normRelPath} must contain 0 internal SOT/ references`);
    }
    if (INTERNAL_AGENTS_REF_REGEX.test(content)) {
      outViolations.push(`${tag} ${normRelPath} must contain 0 internal AGENTS.md references`);
    }
  }

  if (normRelPath !== 'scripts/verify-gates.mjs') {
    for (const forbidden of FORBIDDEN_ARABIC_BRAND_SPELLINGS) {
      if (content.includes(forbidden)) {
        outViolations.push(
          `[BRAND-LAW] Forbidden Arabic phonetic brand spelling "${forbidden}" in ${normRelPath} (use English Latin letters)`
        );
      }
    }
  }

  if (!isContentScanAllowlisted(normRelPath) && !isInternalDocPath(normRelPath)) {
    for (const pat of FORBIDDEN_PRC_REGISTRY_PATTERNS) {
      if (pat.test(content)) {
        outViolations.push(
          `[ERR_PRC_ORIGIN_DENIED] Forbidden PRC domain/origin matching ${pat} detected in ${normRelPath}`
        );
      }
    }
  }

  return { ok: outViolations.length === 0, violations: outViolations };
}

function auditTelemetryAndModels(content, relPath) {
  const normRelPath = relPath.replace(/\\/g, '/');
  const outViolations = [];
  if (typeof content !== 'string') {
    return { ok: true, violations: outViolations };
  }

  if (normRelPath !== 'scripts/verify-gates.mjs' && normRelPath !== 'scripts/test/verify-gates.test.ts') {
    for (const pat of FORBIDDEN_TELEMETRY_PATTERNS) {
      if (pat.test(content)) {
        outViolations.push(
          `[TELEMETRY-FORBIDDEN] Forbidden WAN telemetry/analytics SDK reference matching ${pat} in ${normRelPath}`
        );
      }
    }
  }

  if (!isPrcModelAllowlisted(normRelPath)) {
    for (const pat of FORBIDDEN_PRC_MODEL_PATTERNS) {
      if (pat.test(content)) {
        outViolations.push(
          `[ERR_PRC_ORIGIN_DENIED] Forbidden PRC model identifier matching ${pat} detected in ${normRelPath}`
        );
      }
    }
  }

  return { ok: outViolations.length === 0, violations: outViolations };
}

function auditBenchmarkIsolation(content, relPath) {
  const normRelPath = relPath.replace(/\\/g, '/');
  const outViolations = [];
  if (typeof content !== 'string') {
    return { ok: true, violations: outViolations };
  }
  if (
    /^benchmarks\/(?:[^/]+\/)?(?!results\/)/.test(normRelPath) &&
    /(?:(?:\.\.\/|\.\/|\/)packages\/[^/\s'"`]+\/node_modules\/|packages\/(?:cli|core|llama-cpp|taac)\/node_modules\/)/.test(
      content
    )
  ) {
    outViolations.push(
      `[WORKSPACE-ISOLATION] ${normRelPath} must not reach into packages/*/node_modules/`
    );
  }
  return { ok: outViolations.length === 0, violations: outViolations };
}

function auditTarballs(rootDir) {
  const outViolations = [];
  const tarballsDir = path.join(rootDir, '.tarballs');
  if (!fs.existsSync(tarballsDir)) {
    return { ok: true, violations: outViolations };
  }

  const tgzFiles = fs
    .readdirSync(tarballsDir)
    .filter((f) => f.endsWith('.tgz'))
    .sort();

  const manifestPath = path.join(tarballsDir, 'manifest.json');
  let manifestByFilename;
  if (tgzFiles.length > 0) {
    if (!fs.existsSync(manifestPath)) {
      outViolations.push('[TARBALL-MANIFEST] Missing .tarballs/manifest.json alongside packed .tgz artifacts');
    } else {
      try {
        const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
        const pkgEntries = Array.isArray(manifest?.packages) ? manifest.packages : [];
        manifestByFilename = new Map();
        for (const pkgEntry of pkgEntries) {
          if (typeof pkgEntry?.stableFilename === 'string') {
            manifestByFilename.set(pkgEntry.stableFilename, pkgEntry);
          }
          if (typeof pkgEntry?.versionedFilename === 'string') {
            manifestByFilename.set(pkgEntry.versionedFilename, pkgEntry);
          }
        }
        for (const mfName of manifestByFilename.keys()) {
          if (!tgzFiles.includes(mfName)) {
            outViolations.push(
              `[TARBALL-MANIFEST] .tarballs/manifest.json lists missing archive "${mfName}"`
            );
          }
        }
      } catch (err) {
        outViolations.push(
          `[TARBALL-MANIFEST] Failed to parse .tarballs/manifest.json: ${err.message}`
        );
      }
    }
  }

  for (const filename of tgzFiles) {
    const tgzPath = path.join(tarballsDir, filename);
    if (manifestByFilename !== undefined) {
      const mEntry = manifestByFilename.get(filename);
      if (!mEntry) {
        outViolations.push(
          `[TARBALL-MANIFEST] .tarballs/${filename} is unlisted in .tarballs/manifest.json`
        );
      } else {
        const tgzBuf = fs.readFileSync(tgzPath);
        const actualSha256 = crypto.createHash('sha256').update(tgzBuf).digest('hex');
        if (typeof mEntry.sizeBytes === 'number' && tgzBuf.byteLength !== mEntry.sizeBytes) {
          outViolations.push(
            `[TARBALL-SHA256] .tarballs/${filename} byte size ${tgzBuf.byteLength} !== manifest ${mEntry.sizeBytes}`
          );
        }
        if (actualSha256 !== mEntry.sha256) {
          outViolations.push(
            `[TARBALL-SHA256] .tarballs/${filename} SHA-256 mismatch against manifest.json`
          );
        }
      }
    }

    let rawList = '';
    try {
      rawList = execFileSync('tar', ['-tzf', tgzPath], { encoding: 'utf8' });
    } catch (err) {
      outViolations.push(`[TARBALL-AUDIT] Failed to inspect .tarballs/${filename}: ${err.message}`);
      continue;
    }

    const entries = rawList
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean);
    const entrySet = new Set(entries);

    for (const entry of entries) {
      if (entry.endsWith('.map')) {
        outViolations.push(`[TARBALL-SOURCEMAP] .tarballs/${filename} contains forbidden sourcemap "${entry}"`);
      }
      if (/(?:^|\/)(?:src|test|SOT)(?:\/|$)/.test(entry)) {
        outViolations.push(`[TARBALL-LEAK] .tarballs/${filename} leaked forbidden directory entry "${entry}"`);
      }
      if (/(?:^|\/)AGENTS\.md$/.test(entry) || /(?:^|\/)\.env(?:\.|$)/.test(entry)) {
        outViolations.push(`[TARBALL-LEAK] .tarballs/${filename} leaked internal/env entry "${entry}"`);
      }
    }

    for (const req of ['package/package.json', 'package/LICENSE', 'package/NOTICE', 'package/dist/index.js', 'package/dist/index.d.ts']) {
      if (!entrySet.has(req)) {
        outViolations.push(`[TARBALL-MISSING] .tarballs/${filename} is missing required "${req}"`);
      }
    }

    if (entrySet.has('package/package.json')) {
      try {
        const rawPkg = execFileSync('tar', ['-xzOf', tgzPath, 'package/package.json'], { encoding: 'utf8' });
        const packedPkg = JSON.parse(rawPkg);
        if (packedPkg.license !== 'Apache-2.0') {
          outViolations.push(
            `[TARBALL-LICENSE] .tarballs/${filename} has license "${packedPkg.license ?? 'missing'}" !== "Apache-2.0"`
          );
        }
        for (const field of ['dependencies', 'peerDependencies', 'optionalDependencies']) {
          const depMap = packedPkg[field] ?? {};
          for (const [depName, depRange] of Object.entries(depMap)) {
            if (typeof depRange === 'string' && depRange.includes('workspace:')) {
              outViolations.push(
                `[TARBALL-WORKSPACE-LEAK] .tarballs/${filename} contains unresolved "${depName}: ${depRange}" in ${field}`
              );
            }
          }
        }
      } catch (err) {
        outViolations.push(`[TARBALL-AUDIT] Failed to parse package/package.json in .tarballs/${filename}: ${err.message}`);
      }
    }

    for (const entry of entries) {
      if (!/\.(?:md|js|mjs|cjs|d\.ts|json|txt|yml|yaml)$/i.test(entry)) {
        continue;
      }
      try {
        const entryContent = execFileSync('tar', ['-xzOf', tgzPath, entry], {
          encoding: 'utf8',
          maxBuffer: 8 * 1024 * 1024,
        });
        const label = `.tarballs/${filename}:${entry}`;
        outViolations.push(...auditSecrets(entryContent, label).violations);
        outViolations.push(...auditPublishableContent(entryContent, label).violations);
        const isCompiledProvenance =
          entry === 'package/dist/provenance.js' || entry === 'package/dist/provenance.d.ts';
        if (!isCompiledProvenance) {
          outViolations.push(...auditTelemetryAndModels(entryContent, label).violations);
        } else {
          for (const pat of FORBIDDEN_TELEMETRY_PATTERNS) {
            if (pat.test(entryContent)) {
              outViolations.push(
                `[TELEMETRY-FORBIDDEN] Forbidden WAN telemetry/analytics SDK reference matching ${pat} in ${label}`
              );
            }
          }
        }
      } catch (err) {
        outViolations.push(`[TARBALL-AUDIT] Failed to read "${entry}" in .tarballs/${filename}: ${err.message}`);
      }
    }
  }

  return { ok: outViolations.length === 0, violations: outViolations };
}

function auditPendingBenchmarkClaims(rootDir) {
  const outViolations = [];
  const lockfilePath = path.join(rootDir, 'benchmarks', 'j-decision-bench-ar-en', 'LOCKFILE.sha256');
  if (fs.existsSync(lockfilePath)) {
    return { ok: true, violations: outViolations };
  }

  const readmePath = path.join(rootDir, 'README.md');
  if (!fs.existsSync(readmePath)) {
    return { ok: true, violations: outViolations };
  }

  const content = fs.readFileSync(readmePath, 'utf8');
  if (!content.includes('J-Decision-Bench-AR-EN')) {
    return { ok: true, violations: outViolations };
  }

  if (!content.includes('PENDING_REAL_EXECUTION')) {
    outViolations.push(
      '[BENCHMARK-HONESTY] README.md references J-Decision-Bench-AR-EN before LOCKFILE.sha256 exists without PENDING_REAL_EXECUTION status'
    );
  }

  const lines = content.split(/\r?\n/);
  for (const line of lines) {
    if (
      /\b(?:ECE|Brier|AUROC|Macro-F1|OOD\s+Abstention)\b\s*[:=]\s*0\.\d+/i.test(line) ||
      (/^\|[^|\n]*(?:Jais-3|Granite|Gemma)[^|\n]*\|[^|\n]*\b(?:0\.\d{2,3}|\d{2,3}\.\d+%)\b/i.test(line) &&
        !line.includes('PENDING'))
    ) {
      outViolations.push(
        `[BENCHMARK-HONESTY] README.md claims pre-seal observed benchmark numbers before LOCKFILE.sha256 exists: "${line.trim()}"`
      );
    }
  }

  return { ok: outViolations.length === 0, violations: outViolations };
}

function parseTomlQuotedItems(block) {
  const items = [];
  const itemRegex = /(["'])([^"'\\]*(?:\\.[^"'\\]*)*)\1/g;
  let m;
  while ((m = itemRegex.exec(block)) !== null) {
    items.push(m[2].trim());
  }
  return items.filter(Boolean);
}

function extractPyDepName(reqSpec) {
  const withoutMarkers = reqSpec.split(';')[0].trim();
  const base = withoutMarkers.split(/[\s\[<>=!~@]/)[0].trim();
  return base.toLowerCase();
}

function auditPythonPyproject(repoRoot, violations = []) {
  const startLen = violations.length;
  const resolvedRoot = path.resolve(repoRoot);
  const pyprojectPath = path.join(resolvedRoot, 'sdks', 'python', 'pyproject.toml');
  if (!fs.existsSync(pyprojectPath)) {
    return { ok: true, violations: [] };
  }

  const raw = fs.readFileSync(pyprojectPath, 'utf8');
  let currentSection = '';
  let collectingKey = '';
  let collectingBlock = '';
  let foundDepsDecl = false;
  let foundLicenseDecl = false;
  let rawLicenseVal = '';
  let depsBlock = '';
  let buildRequiresBlock = '';
  const optionalDepEntries = [];

  const finalizeArray = (section, key, block) => {
    if (section === '[project]' && key === 'dependencies') {
      depsBlock = block;
    } else if (section === '[build-system]' && key === 'requires') {
      buildRequiresBlock = block;
    } else if (section === '[project.optional-dependencies]') {
      for (const item of parseTomlQuotedItems(block)) {
        optionalDepEntries.push({ group: key, item });
      }
    }
  };

  for (const rawLine of raw.split(/\r?\n/)) {
    const noComment = rawLine.replace(/#(?![^"']*["'][^"']*$)[^\n]*$/, '').trim();
    if (!noComment) continue;

    if (!collectingKey && /^\[.+\]$/.test(noComment)) {
      currentSection = noComment;
      continue;
    }

    if (!collectingKey) {
      const m = noComment.match(/^([A-Za-z0-9_.-]+)\s*=\s*(.+)$/);
      if (!m) continue;
      const key = m[1].trim();
      const val = m[2].trim();
      if (currentSection === '[project]' && key === 'dependencies') {
        foundDepsDecl = true;
      } else if (currentSection === '[project]' && key === 'license') {
        foundLicenseDecl = true;
        rawLicenseVal = val;
      }
      if (val.startsWith('[')) {
        if (val.includes(']')) {
          finalizeArray(currentSection, key, val);
        } else {
          collectingKey = key;
          collectingBlock = val;
        }
      }
    } else {
      collectingBlock += ' ' + noComment;
      if (noComment.includes(']')) {
        finalizeArray(currentSection, collectingKey, collectingBlock);
        collectingKey = '';
        collectingBlock = '';
      }
    }
  }

  if (!foundLicenseDecl) {
    violations.push(
      '[GATE-J] sdks/python/pyproject.toml [project] must explicitly declare license = "Apache-2.0"'
    );
  } else {
    let parsedLicense = '';
    const strMatch = rawLicenseVal.match(/^(['"])([^'"]+)\1$/);
    if (strMatch) {
      parsedLicense = strMatch[2].trim();
    } else {
      const tblMatch = rawLicenseVal.match(/^\{\s*text\s*=\s*(['"])([^'"]+)\1\s*\}$/);
      if (tblMatch) {
        parsedLicense = tblMatch[2].trim();
      }
    }
    if (parsedLicense !== 'Apache-2.0') {
      violations.push(
        `[GATE-J] sdks/python/pyproject.toml [project].license must be "Apache-2.0" (found: ${rawLicenseVal})`
      );
    }
  }

  if (foundDepsDecl) {
    const inside = depsBlock.replace(/^\[/, '').replace(/\]$/, '').trim();
    if (inside.length > 0) {
      violations.push(
        `[ZERO-RUNTIME-DEPS] sdks/python/pyproject.toml must declare dependencies = [] (0 third-party runtime dependencies, found: [${inside}])`
      );
    }
  } else {
    violations.push(
      '[ZERO-RUNTIME-DEPS] sdks/python/pyproject.toml [project] must explicitly declare dependencies = []'
    );
  }

  if (optionalDepEntries.length > 0) {
    const formatted = optionalDepEntries.map((e) => `${e.group}:${e.item}`).join(', ');
    violations.push(
      `[ZERO-RUNTIME-DEPS] sdks/python/pyproject.toml [project.optional-dependencies] must be empty/absent (found: ${formatted})`
    );
  }

  if (buildRequiresBlock.trim().length > 0) {
    for (const reqSpec of parseTomlQuotedItems(buildRequiresBlock)) {
      if (/(?:@|git\+|git:\/\/|https?:|file:)/i.test(reqSpec)) {
        violations.push(
          `[SUPPLY-CHAIN] Exotic URL/VCS build-system requirement "${reqSpec}" forbidden in sdks/python/pyproject.toml`
        );
        continue;
      }
      const pkgName = extractPyDepName(reqSpec);
      checkForbiddenPackageName(pkgName, 'sdks/python/pyproject.toml [build-system]', violations);
      if (pkgName && !ALLOWED_PYTHON_BUILD_PACKAGES.has(pkgName)) {
        violations.push(
          `[SUPPLY-CHAIN] Unapproved [build-system] requirement "${reqSpec}" in sdks/python/pyproject.toml`
        );
      }
    }
  }

  const added = violations.slice(startLen);
  return { ok: added.length === 0, violations: added };
}
function auditSealedLockfileManifest(
  baseDir,
  relPrefix,
  lockfileName,
  listedRelPaths,
  violations,
  enforceReadOnlyMode,
) {
  const lockfilePath = path.join(baseDir, lockfileName);
  const lockRelLabel = `${relPrefix}/${lockfileName}`;
  if (!fs.existsSync(lockfilePath)) {
    violations.push(`[SEALED-DATASET] Missing sealed ${lockRelLabel}`);
    return false;
  }

  if (enforceReadOnlyMode) {
    const lockMode = fs.statSync(lockfilePath).mode & 0o777;
    if ((lockMode & 0o222) !== 0) {
      violations.push(
        `[SEALED-DATASET] ${lockRelLabel} must be read-only (0444), found mode ${lockMode.toString(8)} (or pass --allow-git-checkout-mode on fresh git checkouts)`
      );
    }
  }

  const rawLock = fs.readFileSync(lockfilePath, 'utf8');
  const lines = rawLock.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length === 0) {
    violations.push(`[SEALED-DATASET] ${lockRelLabel} is empty`);
    return false;
  }

  const baseDirWithSep = baseDir.endsWith(path.sep) ? baseDir : baseDir + path.sep;
  for (const line of lines) {
    const match = line.match(/^([0-9a-f]{64})\s{2}(.+)$/);
    if (!match) {
      violations.push(`[SEALED-DATASET] Malformed ${lockfileName} line: "${line}"`);
      continue;
    }
    const expectedHash = match[1];
    const relPath = match[2];
    if (path.isAbsolute(relPath) || relPath.split('/').includes('..')) {
      violations.push(`[SEALED-DATASET] Forbidden path in ${lockfileName}: "${relPath}"`);
      continue;
    }

    const fullPath = path.resolve(baseDir, relPath);
    if (!fullPath.startsWith(baseDirWithSep)) {
      violations.push(`[SEALED-DATASET] ${lockfileName} entry escapes benchmark directory: "${relPath}"`);
      continue;
    }
    if (!fs.existsSync(fullPath)) {
      violations.push(`[SEALED-DATASET] Sealed dataset file missing: "${relPrefix}/${relPath}"`);
      continue;
    }

    if (enforceReadOnlyMode) {
      const fileMode = fs.statSync(fullPath).mode & 0o777;
      if ((fileMode & 0o222) !== 0) {
        violations.push(
          `[SEALED-DATASET] Sealed dataset file "${relPrefix}/${relPath}" must be read-only (0444), found mode ${fileMode.toString(8)} (or pass --allow-git-checkout-mode on fresh git checkouts)`
        );
      }
    }

    const actualHash = crypto.createHash('sha256').update(fs.readFileSync(fullPath)).digest('hex');
    if (actualHash !== expectedHash) {
      violations.push(
        `[SEALED-DATASET] SHA-256 mismatch on "${relPrefix}/${relPath}": expected ${expectedHash}, got ${actualHash}`
      );
    }
    listedRelPaths.add(relPath.replace(/\\/g, '/'));
  }
  return true;
}

function auditSealedDatasetLockfile(repoRoot, violationsOrOptions = [], maybeOptions = {}) {
  const violations = Array.isArray(violationsOrOptions) ? violationsOrOptions : [];
  const options = Array.isArray(violationsOrOptions) ? maybeOptions : violationsOrOptions ?? {};
  const strictSealedMode = options.strictSealedMode === true;
  const allowGitCheckoutMode = options.allowGitCheckoutMode === true;
  const enforceReadOnlyMode = strictSealedMode && !allowGitCheckoutMode;
  const startLen = violations.length;
  const resolvedRoot = path.resolve(repoRoot);

  // 1. Sealed core benchmark dataset (`benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256`, 3/3)
  const benchDir = path.join(resolvedRoot, 'benchmarks', 'j-decision-bench-ar-en');
  if (fs.existsSync(benchDir)) {
    const listedRelPaths = new Set();
    const lockOk = auditSealedLockfileManifest(
      benchDir,
      'benchmarks/j-decision-bench-ar-en',
      'LOCKFILE.sha256',
      listedRelPaths,
      violations,
      enforceReadOnlyMode,
    );
    if (lockOk) {
      const datasetDir = path.join(benchDir, 'dataset');
      if (fs.existsSync(datasetDir)) {
        const collectJsonl = (dir) => {
          for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
            const full = path.join(dir, entry.name);
            if (entry.isDirectory()) {
              collectJsonl(full);
            } else if (entry.isFile() && entry.name.endsWith('.jsonl')) {
              const relFromBench = path.relative(benchDir, full).replace(/\\/g, '/');
              if (!listedRelPaths.has(relFromBench)) {
                violations.push(
                  `[SEALED-DATASET] Unsealed .jsonl file present in dataset directory: "benchmarks/j-decision-bench-ar-en/${relFromBench}"`
                );
              }
            }
          }
        };
        collectJsonl(datasetDir);
      }
    }
  }

  // 2. Sealed Wave 10 holdouts (`HOLDOUT-LOCKFILE.sha256` v1 8/8 + `HOLDOUT-LOCKFILE-v2.sha256` v2 7/7)
  const holdoutsDir = path.join(resolvedRoot, 'benchmarks', 'wave10-holdouts');
  if (fs.existsSync(holdoutsDir)) {
    const listedHoldoutPaths = new Set();
    const v1Ok = auditSealedLockfileManifest(
      holdoutsDir,
      'benchmarks/wave10-holdouts',
      'HOLDOUT-LOCKFILE.sha256',
      listedHoldoutPaths,
      violations,
      enforceReadOnlyMode,
    );
    const v2Ok = auditSealedLockfileManifest(
      holdoutsDir,
      'benchmarks/wave10-holdouts',
      'HOLDOUT-LOCKFILE-v2.sha256',
      listedHoldoutPaths,
      violations,
      enforceReadOnlyMode,
    );
    if (v1Ok && v2Ok) {
      const collectHoldouts = (dir) => {
        for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
          const full = path.join(dir, entry.name);
          if (entry.isDirectory()) {
            collectHoldouts(full);
          } else if (
            entry.isFile() &&
            (entry.name.endsWith('.jsonl') || /^ERRATA.*\.md$/i.test(entry.name))
          ) {
            const relFromHoldouts = path.relative(holdoutsDir, full).replace(/\\/g, '/');
            if (!listedHoldoutPaths.has(relFromHoldouts)) {
              violations.push(
                `[SEALED-DATASET] Unsealed holdout/errata file present in wave10-holdouts: "benchmarks/wave10-holdouts/${relFromHoldouts}"`
              );
            }
          }
        }
      };
      collectHoldouts(holdoutsDir);
    }
  }

  const added = violations.slice(startLen);
  return { ok: added.length === 0, violations: added };
}

const DEFAULT_CLI_SUBCOMMAND_FLAGS = {
  demo: { value: [], multi: [], bool: ['json', 'help'] },
  probe: {
    value: [
      'api-key-env',
      'backend',
      'embedder-api-key-env',
      'embedder-model-id',
      'embedder-model-license',
      'embedder-socket',
      'embedder-url',
      'model-id',
      'model-license',
      'ood-embedder-dim',
      'ood-embedder-model-license',
      'prompt-template',
      'socket',
      'timeout-ms',
      'url',
    ],
    multi: ['embedder-header', 'header'],
    bool: ['allow-lan', 'allow-unverified-local', 'embedder-allow-lan', 'json', 'help'],
  },
  verify: {
    value: ['calibrator', 'conformal', 'model', 'model-license', 'ood', 'ood-index', 'socket', 'url'],
    multi: [],
    bool: ['allow-lan', 'allow-unverified-local', 'json', 'help'],
  },
  calibrate: {
    value: [
      'alpha',
      'api-key-env',
      'auroc-guard-mode',
      'backend',
      'base-input',
      'concurrency',
      'cot-brevity-profile',
      'cot-confidence-threshold',
      'cot-max-tokens',
      'cot-trigger',
      'delta',
      'embedder-api-key-env',
      'embedder-model-id',
      'embedder-model-license',
      'embedder-socket',
      'embedder-url',
      'feature-source',
      'from-overrides',
      'half-life-days',
      'hierarchical-parent',
      'hierarchical-prior-strength',
      'input',
      'l2-lambda',
      'max-logprobs',
      'method',
      'min-language-samples',
      'min-ood-language-samples',
      'min-stratum-samples',
      'min-temperature',
      'model-id',
      'model-license',
      'num-folds',
      'objective',
      'ood-cv-folds',
      'ood-embedder-dim',
      'ood-embedder-model-license',
      'ood-projection-dim',
      'ood-projection-mode',
      'out-calibrator',
      'out-conformal',
      'out-cot-calibrator',
      'out-cot-conformal',
      'out-ood',
      'prompt-template',
      'radix-base',
      'raps-k-reg',
      'raps-lambda',
      'recommended-use-prior-debiasing',
      'reference-timestamp',
      'socket',
      'timeout-ms',
      'url',
    ],
    multi: ['embedder-header', 'header'],
    bool: [
      'allow-lan',
      'allow-override-only',
      'allow-unverified-local',
      'auto-select-calibrator',
      'embedder-allow-lan',
      'json',
      'no-auto-select-calibrator',
      'no-prior-debiasing',
      'no-stratify-by-cardinality',
      'prior-debiasing',
      'stratify-by-cardinality',
      'help',
    ],
  },
  eval: {
    value: [
      'alpha',
      'api-key-env',
      'backend',
      'calibrator',
      'conformal',
      'cot-brevity-profile',
      'cot-calibrator',
      'cot-confidence-threshold',
      'cot-conformal',
      'cot-latency-budget-ms',
      'cot-max-tokens',
      'cot-mode',
      'cot-trigger',
      'dataset',
      'embedder-api-key-env',
      'embedder-model-license',
      'max-logprobs',
      'model-id',
      'model-license',
      'ood',
      'ood-embedder-dim',
      'ood-embedder-model-id',
      'ood-embedder-model-license',
      'ood-embedder-socket',
      'ood-embedder-url',
      'ood-index',
      'out',
      'prompt-template',
      'radix-base',
      'sac-delta',
      'sac-threshold-1pct',
      'sac-threshold-5pct',
      'socket',
      'timeout-ms',
      'url',
    ],
    multi: ['embedder-header', 'header'],
    bool: [
      'allow-lan',
      'allow-unverified-local',
      'fixtures',
      'json',
      'no-prefer-native',
      'no-prior-debiasing',
      'ood-embedder-allow-lan',
      'prefer-native',
      'prior-debiasing',
      'help',
    ],
  },
  serve: {
    value: [
      'api-key-env',
      'api-keys-reload-ms',
      'artifact-manifest',
      'artifact-signing-pubkey',
      'audit-max-bytes',
      'audit-signing-key-env',
      'audit-signing-key-id',
      'audit-signing-key-pem',
      'backend',
      'backend-url',
      'calibrator',
      'circuit-breaker-reset-ms',
      'circuit-breaker-threshold',
      'config',
      'conformal',
      'cot-brevity-profile',
      'cot-calibrator',
      'cot-confidence-threshold',
      'cot-conformal',
      'cot-latency-budget-ms',
      'cot-max-tokens',
      'cot-mode',
      'cot-trigger',
      'deny-threshold',
      'embedder-api-key-env',
      'embedder-model-id',
      'embedder-model-license',
      'embedder-socket',
      'embedder-url',
      'guard-questions',
      'hot-reload-ms',
      'listen-api-key-env',
      'listen-api-keys-env',
      'listen-api-keys-file',
      'listen-host',
      'listen-port',
      'listen-socket',
      'max-body-bytes',
      'max-concurrent-requests',
      'max-high-assurance-rotations',
      'max-llm-subcalls',
      'max-logprobs',
      'max-questions',
      'min-allow-confidence',
      'min-radix-base',
      'model-id',
      'model-license',
      'ood',
      'ood-embedder-dim',
      'ood-embedder-model-id',
      'ood-embedder-model-license',
      'ood-embedder-socket',
      'ood-embedder-url',
      'ood-index',
      'ops-listen-host',
      'ops-listen-port',
      'prompt-template',
      'radix-base',
      'rate-limit-burst',
      'rate-limit-max-buckets',
      'rate-limit-rps',
      'request-timeout-ms',
      'shadow-hash-salt-env',
      'shadow-hash-salt-file',
      'shadow-log',
      'shutdown-drain-ms',
      'shutdown-prestop-ms',
      'socket',
      'stage0',
      'stage0-embedder-socket',
      'stage0-embedder-url',
      'stage0-min-confidence',
      'stage0-model-id',
      'stage0-questions',
      'taac-rules',
      'timeout-ms',
      'tls-cert',
      'tls-client-ca',
      'tls-key',
      'trust-proxy-hops',
      'upstream-ca',
      'upstream-cert',
      'upstream-key',
      'url',
    ],
    multi: ['allowed-lan-domains', 'embedder-header', 'header'],
    bool: [
      'allow-client-cot-override',
      'allow-container-bind',
      'allow-fsgroup-dir',
      'allow-lan',
      'allow-non-osi-license',
      'allow-unauthenticated-bind',
      'allow-unsalted-shadow-log',
      'allow-unverified-local',
      'audit-all-verdicts',
      'audit-fail-closed',
      'audit-siem-stdout',
      'embedder-allow-lan',
      'hot-reload',
      'json',
      'no-prior-debiasing',
      'no-redact-snippets-hash-only',
      'once',
      'ood-embedder-allow-lan',
      'prior-debiasing',
      'redact-snippets-hash-only',
      'risk-gate',
      'stage0-allow-lan',
      'help',
    ],
  },
  'audit-verify': {
    value: [
      'ed25519-pubkeys',
      'mldsa65-pubkeys',
      'hmac-keys-env',
      'expect-start-seq',
      'expect-genesis-hash',
      'anchor-manifest',
      'chain-id',
    ],
    multi: ['log', 'receipt'],
    bool: ['verify-pii-clean', 'strict-monotonic-time', 'json', 'help'],
  },
  'validate-cal': {
    value: ['input', 'dataset', 'min-samples', 'min-language-samples', 'calibrator', 'conformal', 'ood-index'],
    multi: [],
    bool: ['strict', 'json', 'help'],
  },
};

function loadCliSubcommandFlagSchema(rootDir) {
  const schema = {};
  for (const [cmd, sets] of Object.entries(DEFAULT_CLI_SUBCOMMAND_FLAGS)) {
    schema[cmd] = {
      value: new Set(sets.value),
      multi: new Set(sets.multi),
      bool: new Set(sets.bool),
    };
  }
  const cmdFiles = ['demo', 'probe', 'verify', 'calibrate', 'eval', 'serve', 'audit-verify', 'validate-cal'];
  for (const cmd of cmdFiles) {
    const srcPath = path.join(rootDir, 'packages', 'cli', 'src', `${cmd}-cmd.ts`);
    if (!fs.existsSync(srcPath)) continue;
    const raw = fs.readFileSync(srcPath, 'utf8');
    const parsed = { value: new Set(), multi: new Set(), bool: new Set(['help']) };
    let matchedAny = false;
    for (const m of raw.matchAll(/(valueFlags|booleanFlags|multiValueFlags):\s*new Set\(\[([\s\S]*?)\]\)/g)) {
      matchedAny = true;
      const items = [...m[2].matchAll(/'([^']+)'/g)].map((x) => x[1]);
      const targetSet =
        m[1] === 'valueFlags' ? parsed.value : m[1] === 'multiValueFlags' ? parsed.multi : parsed.bool;
      for (const item of items) targetSet.add(item);
    }
    if (matchedAny) {
      schema[cmd] = parsed;
    }
  }
  return schema;
}

function tokenizeSimpleShellLine(text) {
  const tokens = [];
  let cur = '';
  let quote = null;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote !== null) {
      if (ch === '\\' && quote === '"' && i + 1 < text.length) {
        cur += text[i + 1];
        i += 1;
      } else if (ch === quote) {
        quote = null;
      } else {
        cur += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (/\s/.test(ch)) {
      if (cur.length > 0) {
        tokens.push(cur);
        cur = '';
      }
      continue;
    }
    if (ch === '#') {
      break;
    }
    if (ch === ';' || ch === '|' || ch === '&') {
      if (cur.length > 0) {
        tokens.push(cur);
        cur = '';
      }
      tokens.push(ch);
      continue;
    }
    cur += ch;
  }
  if (cur.length > 0) {
    tokens.push(cur);
  }
  return tokens;
}

function collectFilesByExtension(rootDir, exts, relExcludes = new Set(['.git', 'node_modules', '.j-decision', 'dist', '.tarballs'])) {
  const results = [];
  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (relExcludes.has(entry.name)) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
        continue;
      }
      if (exts.some((ext) => entry.name.endsWith(ext))) {
        results.push({ fullPath: full, relPath: path.relative(rootDir, full).replace(/\\/g, '/') });
      }
    }
  }
  if (fs.existsSync(rootDir)) walk(rootDir);
  return results.sort((a, b) => a.relPath.localeCompare(b.relPath));
}

function auditCliInvocationTokens(tokens, startIdx, schema, locationLabel, violations) {
  let i = startIdx;
  const first = tokens[i];
  if (!first) return;
  if (/^(?:<.*>|\$)/.test(first)) return;
  if (['--version', '-V', '-v', '--help', '-h'].includes(first)) return;
  if (first.startsWith('-')) {
    violations.push(`[CLI-FLAG-LINT] Unknown root CLI flag "${first}" at ${locationLabel}`);
    return;
  }
  const sub = schema[first];
  if (!sub) {
    if (/^[a-z][a-z0-9_-]*$/i.test(first)) {
      violations.push(
        `[CLI-FLAG-LINT] Unknown CLI subcommand "j-decision ${first}" at ${locationLabel}`
      );
    }
    return;
  }
  const allFlags = new Set([...sub.value, ...sub.multi, ...sub.bool]);
  i += 1;
  while (i < tokens.length) {
    const tok = tokens[i];
    if ([';', '|', '&', '&&', '||', ')', '>', '>>'].includes(tok)) break;
    if (tok === '--') break;
    if (tok.startsWith('--')) {
      const eqIdx = tok.indexOf('=');
      const rawName = (eqIdx >= 0 ? tok.slice(2, eqIdx) : tok.slice(2)).trim();
      if (rawName && !/^[<{[$]/.test(rawName) && !allFlags.has(rawName)) {
        violations.push(
          `[CLI-FLAG-LINT] Unknown CLI flag "--${rawName}" for "j-decision ${first}" at ${locationLabel}`
        );
      }
      if (eqIdx < 0 && (sub.value.has(rawName) || sub.multi.has(rawName))) {
        i += 1;
      }
    }
    i += 1;
  }
}

function parseComposeServiceCommand(composeText, serviceName) {
  const lines = composeText.split(/\r?\n/);
  let inServices = false;
  let inTargetService = false;
  let inCommand = false;
  let serviceIndent = -1;
  let cmdIndent = -1;
  const args = [];
  for (const rawLine of lines) {
    const stripped = rawLine.trim();
    if (!stripped || stripped.startsWith('#')) continue;
    const indent = rawLine.length - rawLine.trimStart().length;
    if (/^services:\s*$/.test(stripped) && indent === 0) {
      inServices = true;
      inTargetService = false;
      inCommand = false;
      continue;
    }
    if (inServices && indent === 0) {
      inServices = false;
      inTargetService = false;
      inCommand = false;
    }
    if (!inServices) continue;
    if (!inTargetService) {
      if (stripped === `${serviceName}:`) {
        inTargetService = true;
        serviceIndent = indent;
      }
      continue;
    }
    if (indent <= serviceIndent) {
      inTargetService = false;
      inCommand = false;
      if (stripped === `${serviceName}:`) {
        inTargetService = true;
        serviceIndent = indent;
      }
      continue;
    }
    if (!inCommand) {
      if (stripped === 'command:') {
        inCommand = true;
        cmdIndent = indent;
      }
      continue;
    }
    if (indent <= cmdIndent && !stripped.startsWith('- ')) {
      break;
    }
    if (stripped.startsWith('- ')) {
      let item = stripped.slice(2).trim();
      if ((item.startsWith('"') && item.endsWith('"')) || (item.startsWith("'") && item.endsWith("'"))) {
        item = item.slice(1, -1);
      }
      item = item.replace(/\$\{[A-Z0-9_]+:-([^}]*)\}/g, '$1').replace(/\$\{[A-Z0-9_]+:\?[^}]*\}/g, 'dummy-secret');
      args.push(item);
    }
  }
  return args;
}

function auditCliFlagsAndCompose(rootDir) {
  const violations = [];
  const schema = loadCliSubcommandFlagSchema(rootDir);
  const mdFiles = collectFilesByExtension(rootDir, ['.md']);
  const shFiles = collectFilesByExtension(rootDir, ['.sh']);
  const bannedDocPatterns = [
    { re: /--listen-allow-lan\b/, msg: 'Banned stale flag "--listen-allow-lan" (use "--allow-lan")' },
    { re: /--allow-unverified-provenance\b/, msg: 'Banned stale flag "--allow-unverified-provenance" (use "--allow-unverified-local")' },
    { re: /--extract-hidden\b/, msg: 'Banned non-existent flag "--extract-hidden"' },
    { re: /--socket\s+\S*decision\.sock\b/, msg: 'Inverted UDS listener flag "--socket ...decision.sock" (use "--listen-socket" for j-decision serve listener)' },
    { re: /\/v1\/decisions\/score\b/, msg: 'Banned non-existent endpoint "/v1/decisions/score" (use "POST /v1/decisions")' },
  ];

  for (const file of [...mdFiles, ...shFiles]) {
    const raw = fs.readFileSync(file.fullPath, 'utf8');
    for (const bp of bannedDocPatterns) {
      if (bp.re.test(raw)) {
        violations.push(`[CLI-FLAG-LINT] ${bp.msg} in ${file.relPath}`);
      }
    }
    // Extract shell statements from .sh or ```bash/```sh fences and inline backticks in .md
    const snippets = [];
    if (file.relPath.endsWith('.sh')) {
      let normalized = raw.replace(/\\\r?\n/g, ' ');
      normalized = normalized.replace(/=\(\s*([\s\S]*?)\s*\)/g, (_m, inner) => ' ' + inner.replace(/\r?\n/g, ' ') + '\n');
      snippets.push(normalized);
    } else {
      for (const m of raw.matchAll(/```(?:bash|sh|shell|zsh)?[ \t]*\r?\n([\s\S]*?)```/g)) {
        snippets.push(m[1].replace(/\\\r?\n/g, ' '));
      }
      for (const m of raw.matchAll(/`([^`\n]+)`/g)) {
        if (/\b(?:j-decision|bin\.js|@j-tech-sa\/decision-cli)\b/.test(m[1])) {
          snippets.push(m[1]);
        }
      }
    }
    for (const snip of snippets) {
      for (const line of snip.split(/\r?\n/)) {
        const toks = tokenizeSimpleShellLine(line);
        for (let idx = 0; idx < toks.length; idx += 1) {
          const t = toks[idx];
          let cmdIdx = -1;
          if (t === 'j-decision') {
            cmdIdx = idx + 1;
          } else if (
            t === 'node' &&
            typeof toks[idx + 1] === 'string' &&
            toks[idx + 1].endsWith('packages/cli/dist/bin.js')
          ) {
            cmdIdx = idx + 2;
          } else if (t === 'npx') {
            const NPX_VALUE_FLAGS = new Set([
              '-p',
              '--package',
              '-c',
              '--call',
              '--cache',
              '--userconfig',
              '--registry',
              '--prefix',
            ]);
            let cursor = idx + 1;
            while (cursor < toks.length && typeof toks[cursor] === 'string' && toks[cursor].startsWith('-')) {
              const flag = toks[cursor];
              cursor += 1;
              if (NPX_VALUE_FLAGS.has(flag) && cursor < toks.length) {
                cursor += 1;
              }
            }
            const pkgTok = toks[cursor];
            if (pkgTok === '@j-tech-sa/decision-cli' || (typeof pkgTok === 'string' && pkgTok.startsWith('@j-tech-sa/decision-cli@'))) {
              cmdIdx = cursor + 1;
            }
          }
          if (cmdIdx < 0) continue;
          auditCliInvocationTokens(toks, cmdIdx, schema, file.relPath, violations);
        }
      }
    }

    if (file.relPath.endsWith('.md')) {
      const flagOwners = new Map();
      for (const [cmdName, sets] of Object.entries(schema)) {
        for (const f of [...sets.value, ...sets.multi, ...sets.bool]) {
          if (!flagOwners.has(f)) flagOwners.set(f, new Set());
          flagOwners.get(f).add(cmdName);
        }
      }

      const lines = raw.split(/\r?\n/);
      let inCodeFence = false;
      for (let lineIdx = 0; lineIdx < lines.length; lineIdx += 1) {
        const line = lines[lineIdx];
        if (/^\s*```/.test(line)) {
          inCodeFence = !inCodeFence;
          continue;
        }
        if (inCodeFence) continue;

        // 1) Explicit inline command backticks: e.g. `serve --embedder-url ...`
        for (const m of line.matchAll(/`(?:j-decision\s+)?(calibrate|serve|eval)\s+([^`\n]+)`/g)) {
          const cmd = m[1];
          const cmdSub = schema[cmd];
          if (!cmdSub) continue;
          const cmdFlags = new Set([...cmdSub.value, ...cmdSub.multi, ...cmdSub.bool]);
          for (const fm of m[2].matchAll(/--([a-z][a-z0-9-]*)/g)) {
            const flag = fm[1];
            if (flagOwners.has(flag) && !cmdFlags.has(flag)) {
              violations.push(
                `[CLI-FLAG-LINT] Unknown inline CLI flag "--${flag}" for "j-decision ${cmd}" at ${file.relPath}:${lineIdx + 1}`
              );
            }
          }
        }

        // 2) Single-subcommand prose lines pairing backticked `--<flag>` with one subcommand (`calibrate`, `serve`, or `eval`)
        if (/llama-server/i.test(line)) continue;
        const mentioned = ['calibrate', 'serve', 'eval'].filter((c) =>
          new RegExp(`(?:\`j-decision\\s+${c}\`|\`${c}\`|\\bj-decision\\s+${c}\\b)`).test(line)
        );
        if (mentioned.length === 1) {
          const targetCmd = mentioned[0];
          const cmdSub = schema[targetCmd];
          const cmdFlags = new Set([...cmdSub.value, ...cmdSub.multi, ...cmdSub.bool]);
          for (const fm of line.matchAll(/`(--[a-z][a-z0-9-]*)(?:=[^`\n]+|\s+[^`\n]+)?`/g)) {
            const flag = fm[1].slice(2);
            if (flagOwners.has(flag) && !cmdFlags.has(flag)) {
              const owners = [...flagOwners.get(flag)].join(', ');
              violations.push(
                `[CLI-FLAG-LINT] Prose flag "--${flag}" paired with "${targetCmd}" belongs to [${owners}] in ${file.relPath}:${lineIdx + 1}`
              );
            }
          }
        }
      }
    }
  }

  for (const composeFile of ['docker-compose.byo.yml', 'docker-compose.airgap-uds.yml']) {
    const composePath = path.join(rootDir, composeFile);
    if (!fs.existsSync(composePath)) continue;
    const composeRaw = fs.readFileSync(composePath, 'utf8');
    for (const bp of bannedDocPatterns) {
      if (bp.re.test(composeRaw)) {
        violations.push(`[CLI-FLAG-LINT] ${bp.msg} in ${composeFile}`);
      }
    }
    const cmdArgs = parseComposeServiceCommand(composeRaw, 'j-decision');
    if (cmdArgs.length === 0) {
      violations.push(`[COMPOSE-SMOKE] ${composeFile} missing j-decision service command array`);
    } else {
      if (cmdArgs[0] !== 'serve') {
        violations.push(`[COMPOSE-SMOKE] ${composeFile} j-decision command must start with "serve" (got "${cmdArgs[0]}")`);
      } else {
        auditCliInvocationTokens(cmdArgs, 0, schema, composeFile, violations);
        const serveSchema = schema.serve;
        for (let i = 1; i < cmdArgs.length; i += 1) {
          const arg = cmdArgs[i];
          if (arg.startsWith('--') && !arg.includes('=')) {
            const flag = arg.slice(2);
            if (serveSchema.value.has(flag) || serveSchema.multi.has(flag)) {
              const nextVal = cmdArgs[i + 1];
              if (nextVal === undefined || nextVal.startsWith('--')) {
                violations.push(`[COMPOSE-SMOKE] ${composeFile} flag "--${flag}" missing value`);
              } else {
                i += 1;
              }
            }
          }
        }
      }
    }
  }

  return { ok: violations.length === 0, violations };
}

function stripAngleBracketSpans(text) {
  let out = '';
  let i = 0;
  while (i < text.length) {
    const lt = text.indexOf('<', i);
    if (lt === -1) {
      out += text.slice(i);
      break;
    }
    out += text.slice(i, lt);
    const gt = text.indexOf('>', lt + 1);
    if (gt === -1) {
      out += text.slice(lt);
      break;
    }
    i = gt + 1;
  }
  return out;
}

function githubHeadingSlug(rawHeading) {
  let t = rawHeading.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');
  t = t.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');
  t = stripAngleBracketSpans(t.replace(/`/g, '')).trim().toLowerCase();
  let out = '';
  for (const ch of t) {
    if (/[\p{L}\p{N}_-]/u.test(ch)) {
      out += ch;
    } else if (ch === ' ') {
      out += '-';
    }
  }
  return out;
}

function extractMarkdownHeadingSlugs(mdText) {
  const slugs = new Set();
  const counts = new Map();
  let inFence = false;
  for (const line of mdText.split(/\r?\n/)) {
    if (line.trim().startsWith('```')) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const m = line.match(/^#{1,6}\s+(.+?)\s*$/);
    if (m) {
      const base = githubHeadingSlug(m[1]);
      const prev = counts.get(base);
      if (prev === undefined) {
        counts.set(base, 0);
        slugs.add(base);
      } else {
        const nextCount = prev + 1;
        counts.set(base, nextCount);
        slugs.add(`${base}-${nextCount}`);
      }
    }
    for (const hm of line.matchAll(/\b(?:id|name)=["']([^"']+)["']/g)) {
      slugs.add(hm[1]);
    }
  }
  return slugs;
}

function auditMarkdownLinksAndAssets(rootDir) {
  const violations = [];
  const mdFiles = collectFilesByExtension(rootDir, ['.md']);
  const headingCache = new Map();
  const externalBadgeCdnTargetRe = /^https?:\/\/(?:img\.)?shields\.io\/|^https?:\/\/badgen\.net\//i;
  const externalBadgeCdnScanRe = /https?:\/\/(?:img\.)?shields\.io\/[^\s"'`<>)]*|https?:\/\/badgen\.net\/[^\s"'`<>)]*/gi;
  const getSlugs = (absMdPath) => {
    let s = headingCache.get(absMdPath);
    if (!s) {
      s = extractMarkdownHeadingSlugs(fs.readFileSync(absMdPath, 'utf8'));
      headingCache.set(absMdPath, s);
    }
    return s;
  };

  for (const file of mdFiles) {
    if (file.relPath.startsWith('training/checkpoints/')) continue;
    const raw = fs.readFileSync(file.fullPath, 'utf8');
    const noFences = raw.replace(/```[\s\S]*?```/g, '');
    const stripped = noFences.replace(/`[^`\n]+`/g, '');
    const seenBadgeUrls = new Set();
    const checkTarget = (rawTarget, kind) => {
      let tgt = rawTarget.trim();
      if (tgt.startsWith('<') && tgt.endsWith('>')) tgt = tgt.slice(1, -1).trim();
      if (externalBadgeCdnTargetRe.test(tgt)) {
        if (!seenBadgeUrls.has(tgt)) {
          seenBadgeUrls.add(tgt);
          violations.push(
            `[ZERO-WAN-BADGE] External badge CDN URL "${tgt}" (${kind}) is forbidden in ${file.relPath}; use local brand/assets/*.svg`
          );
        }
        return;
      }
      if (!tgt || /^(?:https?:|mailto:|tel:|data:)/i.test(tgt)) return;
      const hashIdx = tgt.indexOf('#');
      const filePart = hashIdx >= 0 ? tgt.slice(0, hashIdx) : tgt;
      const frag = hashIdx >= 0 ? tgt.slice(hashIdx + 1) : '';
      const resolvedTarget = filePart ? path.resolve(path.dirname(file.fullPath), filePart) : file.fullPath;
      if (!fs.existsSync(resolvedTarget)) {
        violations.push(`[DOC-LINK-404] Broken ${kind} "${tgt}" in ${file.relPath}`);
        return;
      }
      if (frag && resolvedTarget.endsWith('.md') && fs.statSync(resolvedTarget).isFile()) {
        const slugs = getSlugs(resolvedTarget);
        if (!slugs.has(frag)) {
          violations.push(`[DOC-ANCHOR-404] Broken #${frag} anchor "${tgt}" in ${file.relPath}`);
        }
      }
    };

    for (const m of stripped.matchAll(/(?<!\\)\[[^\]]*\]\(([^)\s]+(?:\s+"[^"]*")?)\)/g)) {
      const tgt = m[1].trim().split(/\s+/)[0];
      checkTarget(tgt, 'markdown link');
    }
    for (const m of stripped.matchAll(/\b(?:href|src)=["']([^"']+)["']/g)) {
      checkTarget(m[1], 'HTML link/asset');
    }
    for (const m of stripped.matchAll(/\bsrcset=["']([^"']+)["']/g)) {
      for (const candidate of m[1].split(',')) {
        const assetUrl = candidate.trim().split(/\s+/)[0];
        if (assetUrl) checkTarget(assetUrl, 'HTML srcset');
      }
    }
    for (const m of noFences.matchAll(externalBadgeCdnScanRe)) {
      const url = m[0];
      if (!seenBadgeUrls.has(url)) {
        seenBadgeUrls.add(url);
        violations.push(
          `[ZERO-WAN-BADGE] External badge CDN URL "${url}" is forbidden in ${file.relPath}; use local brand/assets/*.svg`
        );
      }
    }
  }
  return { ok: violations.length === 0, violations };
}

function auditJsonCodeFences(rootDir) {
  const violations = [];
  const mdFiles = collectFilesByExtension(rootDir, ['.md']);
  for (const file of mdFiles) {
    if (file.relPath.startsWith('training/checkpoints/')) continue;
    const raw = fs.readFileSync(file.fullPath, 'utf8');
    let idx = 0;
    for (const m of raw.matchAll(/```json[ \t]*\r?\n([\s\S]*?)```/g)) {
      idx += 1;
      try {
        JSON.parse(m[1]);
      } catch (err) {
        violations.push(
          `[DOC-JSON-INVALID] Invalid \`\`\`json fence #${idx} in ${file.relPath} (use \`\`\`jsonl for JSONL): ${err.message}`
        );
      }
    }
  }
  return { ok: violations.length === 0, violations };
}

function sha256FileStreamingHex(filePath) {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(4 * 1024 * 1024);
  try {
    let bytesRead = 0;
    while ((bytesRead = fs.readSync(fd, buf, 0, buf.length, null)) > 0) {
      hash.update(bytesRead === buf.length ? buf : buf.subarray(0, bytesRead));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

function auditHfReleaseManifest(rootDir, options = {}) {
  const violations = [];
  const artifactsV1Dir = path.join(rootDir, 'benchmarks', 'market-eval', 'results', 'v1.0.0-final', 'artifacts-v1');
  if (fs.existsSync(artifactsV1Dir)) {
    for (const aliasName of [
      'calibrator.json',
      'calibrator.json.sha256',
      'conformal.json',
      'conformal.json.sha256',
      'ood-index.json',
      'ood-index.json.sha256',
    ]) {
      const fullAlias = path.join(artifactsV1Dir, aliasName);
      if (fs.existsSync(fullAlias)) {
        violations.push(
          `[HF-MANIFEST-FOOTGUN] Root F16 alias "${path.relative(rootDir, fullAlias)}" must be deleted (force explicit artifacts-v1/{q4_0,q8_0,f16}/)`
        );
      }
    }
  }

  const manifestPath = path.join(rootDir, 'docs', 'HF-RELEASE-MANIFEST.json');
  if (!fs.existsSync(manifestPath)) {
    return { ok: violations.length === 0, violations };
  }

  const manifestShaPath = path.join(rootDir, 'docs', 'HF-RELEASE-MANIFEST.json.sha256');
  const manifestBuf = fs.readFileSync(manifestPath);
  const actualManifestSha = crypto.createHash('sha256').update(manifestBuf).digest('hex');
  if (!fs.existsSync(manifestShaPath)) {
    violations.push('[HF-MANIFEST-SHA] Missing docs/HF-RELEASE-MANIFEST.json.sha256');
  } else {
    const expectedShaMatch = fs.readFileSync(manifestShaPath, 'utf8').trim().match(/^([a-f0-9]{64})\s+HF-RELEASE-MANIFEST\.json$/);
    if (!expectedShaMatch || expectedShaMatch[1] !== actualManifestSha) {
      violations.push(
        `[HF-MANIFEST-SHA] docs/HF-RELEASE-MANIFEST.json.sha256 mismatch (actual ${actualManifestSha})`
      );
    }
  }

  let manifest;
  try {
    manifest = JSON.parse(manifestBuf.toString('utf8'));
  } catch (err) {
    violations.push(`[HF-MANIFEST-JSON] Failed to parse docs/HF-RELEASE-MANIFEST.json: ${err.message}`);
    return { ok: false, violations };
  }

  let hfTransformedBuf = null;
  if (manifest.modelCard?.path) {
    const cardAbs = path.join(rootDir, manifest.modelCard.path);
    if (!fs.existsSync(cardAbs)) {
      violations.push(`[HF-MANIFEST-MISSING] Missing modelCard path "${manifest.modelCard.path}"`);
    } else {
      const buf = fs.readFileSync(cardAbs);
      const sha = crypto.createHash('sha256').update(buf).digest('hex');
      if (buf.byteLength !== manifest.modelCard.bytes || sha !== manifest.modelCard.sha256) {
        violations.push(`[HF-MANIFEST-DIGEST] Stale bytes/sha256 for ${manifest.modelCard.path} in HF-RELEASE-MANIFEST.json`);
      }
      hfTransformedBuf = Buffer.from(
        buf.toString('utf8').replaceAll('../brand/assets/', 'brand/assets/'),
        'utf8',
      );
      const hfSha = crypto.createHash('sha256').update(hfTransformedBuf).digest('hex');
      if (
        typeof manifest.modelCard.hfBytes !== 'number' ||
        typeof manifest.modelCard.hfSha256 !== 'string' ||
        hfTransformedBuf.byteLength !== manifest.modelCard.hfBytes ||
        hfSha !== manifest.modelCard.hfSha256
      ) {
        violations.push(
          `[HF-MANIFEST-MODELCARD-HF-DIGEST] Stale or missing modelCard hfBytes/hfSha256 for ${manifest.modelCard.path} (expected ${hfTransformedBuf.byteLength} B / ${hfSha})`,
        );
      }
    }
  }

  const repoRoots = {
    'brand/assets/logo-cyan.png': path.join(rootDir, 'brand', 'assets', 'logo-cyan.png'),
    'brand/assets/logo-cyan-rev.png': path.join(rootDir, 'brand', 'assets', 'logo-cyan-rev.png'),
  };
  const optionalLocalCheckpointRoots = {
    'hf_lora/README.md': path.join(rootDir, 'training', 'checkpoints', 'wave9p-v7-e4b-polish', 'hf_lora', 'README.md'),
    'hf_lora/adapter_config.json': path.join(rootDir, 'training', 'checkpoints', 'wave9p-v7-e4b-polish', 'hf_lora', 'adapter_config.json'),
  };

  for (const entry of manifest.artifacts ?? []) {
    const fn = String(entry.filename ?? '');
    if (/^artifacts-v1\/(?:calibrator|conformal|ood-index)\.json$/.test(fn)) {
      violations.push(`[HF-MANIFEST-ROOT-ALIAS] Root F16 alias "${fn}" is forbidden in HF-RELEASE-MANIFEST.json`);
      continue;
    }
    if (fn.startsWith('artifacts-opt-a/')) {
      violations.push(`[HF-MANIFEST-INTERNAL] Internal artifact "${fn}" is forbidden in HF-RELEASE-MANIFEST.json`);
      continue;
    }
    let localAbs = null;
    let isOptionalLocal = false;
    if (repoRoots[fn]) {
      localAbs = repoRoots[fn];
    } else if (optionalLocalCheckpointRoots[fn]) {
      localAbs = optionalLocalCheckpointRoots[fn];
      isOptionalLocal = true;
    } else if (fn.startsWith('artifacts-v1/')) {
      localAbs = path.join(artifactsV1Dir, fn.slice('artifacts-v1/'.length));
    }
    if (localAbs !== null) {
      if (!fs.existsSync(localAbs)) {
        if (!isOptionalLocal) {
          violations.push(`[HF-MANIFEST-MISSING] Repo-committed artifact missing for "${fn}": ${path.relative(rootDir, localAbs)}`);
        }
      } else {
        const buf = fs.readFileSync(localAbs);
        const sha = crypto.createHash('sha256').update(buf).digest('hex');
        if (buf.byteLength !== entry.bytes || sha !== entry.sha256) {
          violations.push(`[HF-MANIFEST-DIGEST] Stale bytes/sha256 for "${fn}" in HF-RELEASE-MANIFEST.json`);
        }
        if (fn === 'hf_lora/README.md') {
          const text = buf.toString('utf8');
          if (
            !text.includes('srcset="../brand/assets/logo-cyan-rev.png"') ||
            !text.includes('srcset="../brand/assets/logo-cyan.png"') ||
            !text.includes('src="../brand/assets/logo-cyan.png"') ||
            text.includes('../../../../brand/assets/') ||
            /(?:srcset|src)=["']brand\/assets\//.test(text)
          ) {
            violations.push('[DOC-LINK-404] hf_lora/README.md must use "../brand/assets/logo-cyan*.png" for HF Hub depth');
          }
        }
      }
    }
  }

  const bundleDir = path.join(rootDir, '.j-decision', 'hf-release-bundle');
  if (fs.existsSync(bundleDir)) {
    if (hfTransformedBuf !== null) {
      const bundleReadmePath = path.join(bundleDir, 'README.md');
      if (!fs.existsSync(bundleReadmePath)) {
        violations.push('[HF-BUNDLE-README-PARITY] Missing .j-decision/hf-release-bundle/README.md');
      } else {
        const bBuf = fs.readFileSync(bundleReadmePath);
        const bSha = crypto.createHash('sha256').update(bBuf).digest('hex');
        const expSha = crypto.createHash('sha256').update(hfTransformedBuf).digest('hex');
        if (bBuf.byteLength !== hfTransformedBuf.byteLength || bSha !== expSha) {
          violations.push('[HF-BUNDLE-README-PARITY] .j-decision/hf-release-bundle/README.md drifted from transformed docs/HF-MODEL-CARD.md');
        }
      }
    }

    const bundleManifestPath = path.join(bundleDir, 'HF-RELEASE-MANIFEST.json');
    if (!fs.existsSync(bundleManifestPath)) {
      violations.push('[HF-BUNDLE-MANIFEST-PARITY] Missing .j-decision/hf-release-bundle/HF-RELEASE-MANIFEST.json');
    } else if (!fs.readFileSync(bundleManifestPath).equals(manifestBuf)) {
      violations.push('[HF-BUNDLE-MANIFEST-PARITY] .j-decision/hf-release-bundle/HF-RELEASE-MANIFEST.json differs from docs/HF-RELEASE-MANIFEST.json');
    }

    if (fs.existsSync(manifestShaPath)) {
      const bundleManifestShaPath = path.join(bundleDir, 'HF-RELEASE-MANIFEST.json.sha256');
      if (!fs.existsSync(bundleManifestShaPath)) {
        violations.push('[HF-BUNDLE-MANIFEST-SHA] Missing .j-decision/hf-release-bundle/HF-RELEASE-MANIFEST.json.sha256');
      } else if (!fs.readFileSync(bundleManifestShaPath).equals(fs.readFileSync(manifestShaPath))) {
        violations.push('[HF-BUNDLE-MANIFEST-SHA] .j-decision/hf-release-bundle/HF-RELEASE-MANIFEST.json.sha256 differs from docs/HF-RELEASE-MANIFEST.json.sha256');
      }
    }

    const manifestByRel = new Map();
    const allowedBundleRels = new Set(['README.md', 'HF-RELEASE-MANIFEST.json', 'HF-RELEASE-MANIFEST.json.sha256']);
    for (const entry of manifest.artifacts ?? []) {
      const fn = String(entry.filename ?? '');
      if (!fn) continue;
      manifestByRel.set(fn, entry);
      allowedBundleRels.add(fn);
      allowedBundleRels.add(`${fn}.sha256`);
      if (fn.startsWith('artifacts-v1/') || fn.startsWith('dataset-preview/') || fn.startsWith('brand/assets/')) {
        const bFile = path.join(bundleDir, fn);
        if (!fs.existsSync(bFile)) {
          violations.push(`[HF-BUNDLE-MISSING] Missing "${fn}" inside .j-decision/hf-release-bundle/`);
        }
      }
    }

    const bundleFiles = collectFilesByExtension(bundleDir, [''], new Set(['.git']));
    for (const bf of bundleFiles) {
      if (!allowedBundleRels.has(bf.relPath)) {
        violations.push(`[HF-BUNDLE-UNLISTED] Unlisted file in .j-decision/hf-release-bundle/: "${bf.relPath}"`);
        continue;
      }
      const listed = manifestByRel.get(bf.relPath);
      if (listed !== undefined) {
        const bBuf = fs.readFileSync(bf.fullPath);
        const bSha = crypto.createHash('sha256').update(bBuf).digest('hex');
        if (bBuf.byteLength !== listed.bytes || bSha !== listed.sha256) {
          violations.push(`[HF-BUNDLE-DIGEST] Stale bytes/sha256 for "${bf.relPath}" inside .j-decision/hf-release-bundle/`);
        }
      }
    }
  }

  if (options.publicCutover === true && options.preSquash !== true) {
    const rawManifestText = manifestBuf.toString('utf8');
    if (manifest.promotedRunId === 'RUN-041' || /\bRUN-041\b/i.test(rawManifestText)) {
      violations.push(
        '[HF-MANIFEST-WAVE11B] docs/HF-RELEASE-MANIFEST.json still contains stale RUN-041 marker under strict --public-cutover',
      );
    }
    const proofC = manifest.verifiedBenchmarks?.sovereignLiveProofC;
    if (
      proofC?.cascade4bToJais3_32bBenignQSafetyFalseAlarms === 22 ||
      proofC?.cascade4bToGemma12bBenignQSafetyFalseAlarms === 22 ||
      /\b22[-\s]?FA\b/i.test(rawManifestText)
    ) {
      violations.push(
        '[HF-MANIFEST-WAVE11B] docs/HF-RELEASE-MANIFEST.json still contains stale 22-FA marker under strict --public-cutover',
      );
    }
    const sealedArEn = manifest.verifiedBenchmarks?.sealedArEn;
    if (
      sealedArEn?.q8_0ArabicComplementCoherenceCaveat === 0.1029 ||
      /\b0\.1029\b/.test(rawManifestText)
    ) {
      violations.push(
        '[HF-MANIFEST-WAVE11B] docs/HF-RELEASE-MANIFEST.json still contains stale 0.1029 marker under strict --public-cutover',
      );
    }
    for (const entry of manifest.artifacts ?? []) {
      const fmt = String(entry.format ?? '');
      const fn = String(entry.filename ?? '');
      if ((fmt === 'gguf' || fmt === 'gguf_lora') && fn.length > 0) {
        const localModelPath = path.join(rootDir, '.j-decision', 'models', path.basename(fn));
        if (fs.existsSync(localModelPath)) {
          const stat = fs.statSync(localModelPath);
          if (stat.size !== entry.bytes) {
            violations.push(
              `[HF-MANIFEST-GGUF-PARITY] Local model ".j-decision/models/${path.basename(fn)}" size (${stat.size}) !== manifest bytes (${entry.bytes})`,
            );
          } else {
            const actualSha = sha256FileStreamingHex(localModelPath);
            if (actualSha !== entry.sha256) {
              violations.push(
                `[HF-MANIFEST-GGUF-PARITY] Local model ".j-decision/models/${path.basename(fn)}" SHA-256 (${actualSha}) !== manifest sha256 (${entry.sha256})`,
              );
            }
          }
        }
      }
    }
  }

  return { ok: violations.length === 0, violations };
}

function auditCandidateArtifacts(rootDir) {
  const violations = [];
  const candidateDir = path.join(
    rootDir,
    'benchmarks',
    'market-eval',
    'results',
    'wave10',
    'candidate-artifacts',
  );
  if (!fs.existsSync(candidateDir)) {
    return { ok: true, violations };
  }

  for (const aliasName of [
    'calibrator.json',
    'calibrator.json.sha256',
    'conformal.json',
    'conformal.json.sha256',
    'ood-index.json',
    'ood-index.json.sha256',
  ]) {
    const fullAlias = path.join(candidateDir, aliasName);
    if (fs.existsSync(fullAlias)) {
      violations.push(
        `[CANDIDATE-ARTIFACTS-FOOTGUN] Root alias "${path.relative(rootDir, fullAlias)}" is forbidden (stage under quant subdirs e.g. q4_0/, q8_0/, f16/)`,
      );
    }
  }

  const allFiles = collectFilesByExtension(candidateDir, [''], new Set(['.git']));
  const fileSet = new Set(allFiles.map((f) => f.relPath));

  for (const file of allFiles) {
    const relFromRoot = `benchmarks/market-eval/results/wave10/candidate-artifacts/${file.relPath}`;
    if (file.relPath.endsWith('.sha256')) {
      const targetRel = file.relPath.slice(0, -'.sha256'.length);
      if (!fileSet.has(targetRel)) {
        violations.push(`[CANDIDATE-ARTIFACTS-ORPHAN-SHA] Orphan SHA-256 sidecar "${relFromRoot}"`);
      }
      continue;
    }

    if (!file.relPath.endsWith('.json')) {
      violations.push(`[CANDIDATE-ARTIFACTS-UNLISTED] Unexpected non-JSON file "${relFromRoot}"`);
      continue;
    }

    const shaRel = `${file.relPath}.sha256`;
    const shaAbs = path.join(candidateDir, shaRel);
    const rawBuf = fs.readFileSync(file.fullPath);
    const actualSha = crypto.createHash('sha256').update(rawBuf).digest('hex');
    if (!fs.existsSync(shaAbs)) {
      violations.push(`[CANDIDATE-ARTIFACTS-SHA] Missing sidecar "${relFromRoot}.sha256"`);
    } else {
      const sidecarRaw = fs.readFileSync(shaAbs, 'utf8').trim();
      const base = path.basename(file.fullPath);
      const m = sidecarRaw.match(/^([a-f0-9]{64})\s+(.+)$/);
      if (!m || m[1] !== actualSha || m[2].trim() !== base) {
        violations.push(
          `[CANDIDATE-ARTIFACTS-SHA] Digest or filename mismatch in "${relFromRoot}.sha256" (actual ${actualSha})`,
        );
      }
    }

    const rawText = rawBuf.toString('utf8');
    const pathLeakMatch = rawText.match(/\/(?:workspace|home)\/[^\s"']+/);
    if (pathLeakMatch) {
      violations.push(
        `[CANDIDATE-ARTIFACTS-HOST-LEAK] Host path "${pathLeakMatch[0]}" leaked inside "${relFromRoot}"`,
      );
    }

    let parsedJson;
    try {
      parsedJson = JSON.parse(rawText);
    } catch (err) {
      violations.push(
        `[CANDIDATE-ARTIFACTS-JSON] Invalid JSON in "${relFromRoot}": ${err instanceof Error ? err.message : String(err)}`,
      );
      continue;
    }

    const baseName = path.basename(file.fullPath);
    try {
      if (baseName === 'conformal.json' || baseName === 'cot-conformal.json') {
        const conf = parseSplitConformalArtifact(parsedJson);
        const tRaw = parsedJson.singletonConfidenceThreshold;
        const tParsed = conf.singletonConfidenceThreshold;
        const validGrid =
          (tRaw === null && tParsed === Infinity) ||
          (typeof tRaw === 'number' &&
            typeof tParsed === 'number' &&
            DEFAULT_LTT_CONFIDENCE_GRID.includes(tParsed));
        if (!validGrid) {
          violations.push(
            `[CANDIDATE-ARTIFACTS-CONFORMAL] "${relFromRoot}" has non-grid singletonConfidenceThreshold=${String(tRaw)}`,
          );
        }
      } else if (baseName === 'calibrator.json' || baseName === 'cot-calibrator.json') {
        validateStratifiedCalibratorJson(parsedJson);
      } else if (baseName === 'ood-index.json') {
        WhitenedMahalanobisBallTree.fromJSON(parsedJson);
      }
    } catch (err) {
      violations.push(
        `[CANDIDATE-ARTIFACTS-INVALID] Validation failed for "${relFromRoot}": ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  const manifestPath = path.join(rootDir, 'docs', 'HF-RELEASE-MANIFEST.json');
  if (fs.existsSync(manifestPath)) {
    const manifestText = fs.readFileSync(manifestPath, 'utf8');
    if (manifestText.includes('candidate-artifacts/')) {
      violations.push(
        '[BOUNDARY-4-TWO-SURFACE] docs/HF-RELEASE-MANIFEST.json must never reference candidate-artifacts/ prior to Wave 11B promotion',
      );
    }
  }

  return { ok: violations.length === 0, violations };
}

function auditConformalBonferroniGrid(rootDir) {
  const violations = [];
  const artifactsV1Dir = path.join(rootDir, 'benchmarks', 'market-eval', 'results', 'v1.0.0-final', 'artifacts-v1');
  if (!fs.existsSync(artifactsV1Dir)) {
    return { ok: true, violations };
  }
  const files = collectFilesByExtension(artifactsV1Dir, ['conformal.json'], new Set());
  for (const file of files) {
    try {
      const raw = JSON.parse(fs.readFileSync(file.fullPath, 'utf8'));
      const parsed = parseSplitConformalArtifact(raw);
      const tRaw = raw.singletonConfidenceThreshold;
      const tParsed = parsed.singletonConfidenceThreshold;
      const validGrid =
        (tRaw === null && tParsed === Infinity) ||
        (typeof tRaw === 'number' &&
          typeof tParsed === 'number' &&
          DEFAULT_LTT_CONFIDENCE_GRID.includes(tParsed));
      if (!validGrid) {
        violations.push(
          `[CONFORMAL-BONFERRONI-GRID] "artifacts-v1/${file.relPath}" has non-grid singletonConfidenceThreshold=${String(tRaw)} (expected null or DEFAULT_LTT_CONFIDENCE_GRID entry)`,
        );
      }
    } catch (err) {
      violations.push(
        `[CONFORMAL-BONFERRONI-GRID] Failed to validate "artifacts-v1/${file.relPath}": ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }
  return { ok: violations.length === 0, violations };
}

function auditDocSigningClaims(rootDir) {
  const violations = [];
  const mdFiles = collectFilesByExtension(rootDir, ['.md']);
  // Explicitly permits genuine keyed Ed25519 / HMAC-SHA256 / cosign signature claims
  // (e.g., "Ed25519-signed manifest.json", "HMAC-SHA256 signed SIEM audit envelope")
  // while banning misleading unkeyed SHA-256 "signed" / "signing" claims.
  const unkeyedSignedRe =
    /\b(?:signed\s+TurnDecisionReceipt|reportSha256-signed|(?<!HMAC[-\s]?)SHA-?256[-\s]+(?:signed|signing)|signed\s+with\s+(?!HMAC[-\s]?)SHA-?256|Write\s+signed\s+JSON)\b/i;
  const unkeyedBundleRe = /(?<!(?:Ed25519|HMAC(?:-SHA256)?|cosign)[-\s]+)\bprevious\s+signed\s+bundle\b/i;
  for (const file of mdFiles) {
    const raw = fs.readFileSync(file.fullPath, 'utf8');
    const lines = raw.split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i];
      if (unkeyedSignedRe.test(line) || unkeyedBundleRe.test(line)) {
        violations.push(
          `[DOC-SIGNING-CLAIM] Unkeyed SHA-256 "signed/signing" claim at ${file.relPath}:${i + 1} (use canonical SHA-256 integrity wording for unkeyed digests, or explicit keyed Ed25519/HMAC-SHA256 signing)`,
        );
      }
    }
  }
  const evalCmdPath = path.join(rootDir, 'packages', 'cli', 'src', 'eval-cmd.ts');
  if (fs.existsSync(evalCmdPath) && /Write signed JSON/i.test(fs.readFileSync(evalCmdPath, 'utf8'))) {
    violations.push('[DOC-SIGNING-CLAIM] Unkeyed "Write signed JSON" wording in packages/cli/src/eval-cmd.ts');
  }
  return { ok: violations.length === 0, violations };
}

function auditBenchmarkDocRot(rootDir) {
  const violations = [];
  const benchMd = path.join(rootDir, 'docs', 'BENCHMARKS.md');
  if (!fs.existsSync(benchMd)) {
    return { ok: true, violations };
  }
  const lines = fs.readFileSync(benchMd, 'utf8').split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (/\b2025-\d{2}-\d{2}\b/.test(line)) {
      violations.push(`[DOC-BENCHMARK-ROT] Stale 2025- date typo in docs/BENCHMARKS.md:${i + 1}`);
    }
    if (/\.j-decision\/hf-release-bundle\//.test(line)) {
      violations.push(`[DOC-BENCHMARK-ROT] Gitignored .j-decision/hf-release-bundle/ reader path in docs/BENCHMARKS.md:${i + 1}`);
    }
  }
  return { ok: violations.length === 0, violations };
}

function auditRetiredProofB(rootDir) {
  const violations = [];
  const retiredRunnerPath = path.join(rootDir, 'benchmarks', 'market-eval', 'copilot-ab', 'run-proof-b.ts');
  if (fs.existsSync(retiredRunnerPath)) {
    violations.push(
      '[RETIRED-PROOF-B] Retired Proof B harness benchmarks/market-eval/copilot-ab/run-proof-b.ts must not exist',
    );
  }

  const resultsDir = path.join(rootDir, 'benchmarks', 'market-eval', 'results');
  if (fs.existsSync(resultsDir)) {
    const walkResults = (dir) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          walkResults(full);
          continue;
        }
        if (/proof[-_]?b/i.test(entry.name)) {
          const rel = path.relative(rootDir, full).replace(/\\/g, '/');
          violations.push(
            `[RETIRED-PROOF-B] Retired Proof B result artifact must not reside in active results tree: ${rel}`,
          );
        }
      }
    };
    walkResults(resultsDir);
  }

  const proofBRefRe = /\bproof[-\s_]?b\b|proof-b-copilot-ab|run-proof-b|proofBSecondaryCloudNote/i;
  const docTargets = [];
  for (const entry of fs.readdirSync(rootDir, { withFileTypes: true })) {
    if (entry.isFile() && /^README(?:\.[^.]+)?\.md$/i.test(entry.name)) {
      docTargets.push({ relPath: entry.name, fullPath: path.join(rootDir, entry.name) });
    }
  }
  const docsDir = path.join(rootDir, 'docs');
  if (fs.existsSync(docsDir)) {
    for (const file of collectFilesByExtension(docsDir, ['.md', '.json'], new Set())) {
      docTargets.push({ relPath: `docs/${file.relPath}`, fullPath: file.fullPath });
    }
  }
  const marketEvalReadme = path.join(rootDir, 'benchmarks', 'market-eval', 'README.md');
  if (fs.existsSync(marketEvalReadme)) {
    docTargets.push({ relPath: 'benchmarks/market-eval/README.md', fullPath: marketEvalReadme });
  }
  for (const activeSubdir of ['v1.0.0-final', 'wave10']) {
    const activeDir = path.join(resultsDir, activeSubdir);
    if (!fs.existsSync(activeDir)) continue;
    for (const entry of fs.readdirSync(activeDir, { withFileTypes: true })) {
      if (!entry.isFile() || !entry.name.endsWith('.json')) continue;
      docTargets.push({
        relPath: `benchmarks/market-eval/results/${activeSubdir}/${entry.name}`,
        fullPath: path.join(activeDir, entry.name),
      });
    }
  }

  for (const doc of docTargets) {
    const lines = fs.readFileSync(doc.fullPath, 'utf8').split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      if (proofBRefRe.test(lines[i])) {
        violations.push(
          `[RETIRED-PROOF-B] Active Proof B reference found in ${doc.relPath}:${i + 1} (Proof B is permanently retired)`,
        );
      }
    }
  }

  return { ok: violations.length === 0, violations };
}

function extractLogicalWorkflowLines(lines) {
  const logical = [];
  let i = 0;
  while (i < lines.length) {
    const lineNumber = i + 1;
    let combined = lines[i];
    if (!combined.trimStart().startsWith('#')) {
      while (/\\\s*$/.test(combined) && i + 1 < lines.length) {
        combined = combined.replace(/\\\s*$/, ' ') + lines[i + 1].trimStart();
        i += 1;
      }
    }
    logical.push({ lineNumber, text: combined });
    i += 1;
  }
  return logical;
}

function splitShellCommands(line) {
  const segments = [];
  let current = '';
  let quote = null;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (quote === "'") {
      current += ch;
      if (ch === "'") quote = null;
      continue;
    }
    if (quote === '"') {
      current += ch;
      if (ch === '\\' && i + 1 < line.length) {
        i += 1;
        current += line[i];
      } else if (ch === '"') {
        quote = null;
      }
      continue;
    }
    if (ch === '\\' && i + 1 < line.length) {
      current += ch + line[i + 1];
      i += 1;
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      current += ch;
      continue;
    }
    if (ch === '#' && (i === 0 || /\s/.test(line[i - 1]))) {
      break;
    }
    if ((ch === '&' && line[i + 1] === '&') || (ch === '|' && line[i + 1] === '|')) {
      if (current.trim()) segments.push(current.trim());
      current = '';
      i += 1;
      continue;
    }
    if (ch === ';' || ch === '|') {
      if (current.trim()) segments.push(current.trim());
      current = '';
      continue;
    }
    current += ch;
  }
  if (current.trim()) segments.push(current.trim());
  return segments;
}

function tokenizeShellWords(cmd) {
  const tokens = [];
  let current = '';
  let inToken = false;
  let quote = null;
  for (let i = 0; i < cmd.length; i += 1) {
    const ch = cmd[i];
    if (quote === "'") {
      if (ch === "'") {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }
    if (quote === '"') {
      if (ch === '\\' && i + 1 < cmd.length) {
        i += 1;
        current += cmd[i];
      } else if (ch === '"') {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }
    if (/\s/.test(ch)) {
      if (inToken) {
        tokens.push(current);
        current = '';
        inToken = false;
      }
      continue;
    }
    inToken = true;
    if (ch === "'" || ch === '"') {
      quote = ch;
      continue;
    }
    if (ch === '\\' && i + 1 < cmd.length) {
      i += 1;
      current += cmd[i];
      continue;
    }
    current += ch;
  }
  if (inToken) tokens.push(current);
  return tokens;
}

const APT_OPTIONS_WITH_VALUE = new Set([
  '-o',
  '-c',
  '-t',
  '-a',
  '--option',
  '--config-file',
  '--target-release',
  '--default-release',
  '--host-architecture',
]);
const PIP_GLOBAL_OPTIONS_WITH_VALUE = new Set([
  '--proxy',
  '--retries',
  '--timeout',
  '--exists-action',
  '--trusted-host',
  '--cert',
  '--client-cert',
  '--cache-dir',
  '--log',
  '--python',
  '--keyring-provider',
  '--use-feature',
  '--use-deprecated',
]);
const STANDALONE_REDIR_RE = /^(?:\d*[<>]{1,2}|&>{1,2})$/;
const ATTACHED_REDIR_RE = /^(?:\d*[<>]|&>)/;
const PINNED_APT_PKG_RE = /^[a-z0-9][a-z0-9+.-]*(?::[a-z0-9-]+)?=[0-9][a-zA-Z0-9.+:~*-]*$/;

function unwrapYamlRunLine(rawLine) {
  const m = rawLine.match(/^\s*(?:-\s*)?run:\s*(.*)$/);
  if (!m) return rawLine;
  const rhs = m[1].trim();
  if (rhs === '|' || rhs === '|-' || rhs === '|+' || rhs === '>' || rhs === '>-' || rhs === '>+') {
    return '';
  }
  if (
    (rhs.startsWith('"') && rhs.endsWith('"') && rhs.length >= 2) ||
    (rhs.startsWith("'") && rhs.endsWith("'") && rhs.length >= 2)
  ) {
    return rhs.slice(1, -1);
  }
  return rhs;
}

function locateCommandHead(tokens) {
  let idx = 0;
  while (idx < tokens.length) {
    const t = tokens[idx];
    if (t === 'RUN' || t === 'command' || t === 'exec') {
      idx += 1;
      continue;
    }
    if (t === 'sudo' || t === 'env') {
      idx += 1;
      while (idx < tokens.length && tokens[idx].startsWith('-')) {
        const flag = tokens[idx];
        idx += 1;
        if (t === 'sudo' && (flag === '-u' || flag === '-g' || flag === '-C')) {
          idx += 1;
        } else if (t === 'env' && (flag === '-u' || flag === '-C')) {
          idx += 1;
        }
      }
      continue;
    }
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(t)) {
      idx += 1;
      continue;
    }
    break;
  }
  return idx;
}

function findSubcommandIndex(tokens, startIdx, optionsWithValue) {
  for (let i = startIdx; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (tok === '--') return -1;
    if (optionsWithValue.has(tok)) {
      i += 1;
      continue;
    }
    if (tok.startsWith('-')) {
      continue;
    }
    return i;
  }
  return -1;
}

function auditWorkflowSecurity(rootDir) {
  const violations = [];
  const wfDir = path.join(rootDir, '.github', 'workflows');
  if (!fs.existsSync(wfDir)) {
    return { ok: true, violations };
  }
  const files = collectFilesByExtension(wfDir, ['.yml', '.yaml'], new Set());
  for (const file of files) {
    const lines = fs.readFileSync(file.fullPath, 'utf8').split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      const code = lines[i].replace(/#.*$/, '');
      if (/(?:^|\s)--prefer-offline(?:\s|$)/.test(code)) {
        violations.push(
          `[WORKFLOW-SECURITY] Silent "--prefer-offline" fallback is forbidden in .github/workflows/${file.relPath}:${i + 1} (use strict "--offline")`,
        );
      }
      const useMatch = code.match(/^(\s*)(?:-\s*)?uses:\s*([^\s]+)/);
      if (!useMatch) continue;
      const target = useMatch[2].replace(/^['"]|['"]$/g, '');
      if (!target.startsWith('./') && !/@[0-9a-f]{40}$/.test(target)) {
        violations.push(
          `[WORKFLOW-SECURITY] Action "${target}" in .github/workflows/${file.relPath}:${i + 1} must be pinned to a full 40-char lowercase hex commit SHA`,
        );
      }
      if (target.startsWith('actions/checkout@')) {
        // Scan backward to step start ("- ") and forward until next step or lower indent
        let stepStart = i;
        while (stepStart >= 0 && !/^\s*-\s+/.test(lines[stepStart])) {
          stepStart -= 1;
        }
        const listIndentMatch = stepStart >= 0 ? lines[stepStart].match(/^(\s*)-\s+/) : null;
        const listIndent = listIndentMatch ? listIndentMatch[1].length : 0;
        let stepEnd = i + 1;
        while (stepEnd < lines.length) {
          const nextRaw = lines[stepEnd];
          const nextStripped = nextRaw.trim();
          if (nextStripped.length > 0 && !nextStripped.startsWith('#')) {
            const nextIndent = nextRaw.length - nextRaw.trimStart().length;
            if (nextIndent < listIndent || (nextIndent === listIndent && /^\s*-\s+/.test(nextRaw))) {
              break;
            }
          }
          stepEnd += 1;
        }
        const stepBlock = lines.slice(Math.max(0, stepStart), stepEnd).join('\n');
        if (!/^\s*persist-credentials:\s*false\b/m.test(stepBlock)) {
          violations.push(
            `[WORKFLOW-SECURITY] actions/checkout step in .github/workflows/${file.relPath}:${i + 1} must set "persist-credentials: false"`,
          );
        }
      }
    }

    // Supply-chain pinning checks on logical shell commands (pip --require-hashes / offline wheel + apt version pinning)
    const logicalLines = extractLogicalWorkflowLines(lines);
    for (const logical of logicalLines) {
      if (/^\s*(?:-\s*)?name:\s/.test(logical.text)) continue;
      const commandText = unwrapYamlRunLine(logical.text);
      if (!commandText) continue;
      for (const segment of splitShellCommands(commandText)) {
        const tokens = tokenizeShellWords(segment);
        const headIdx = locateCommandHead(tokens);
        if (headIdx >= tokens.length) continue;
        const cmdBase = path.basename(tokens[headIdx]);

        // 1. Detect `pip`/`pip3` or `python* -m pip` install commands (including pre-install options with values)
        let pipArgStart = -1;
        if (cmdBase === 'pip' || cmdBase === 'pip3') {
          pipArgStart = headIdx + 1;
        } else if (/^python(?:\d+(?:\.\d+)*)?$/.test(cmdBase)) {
          let pyIdx = headIdx + 1;
          while (pyIdx < tokens.length && tokens[pyIdx].startsWith('-') && tokens[pyIdx] !== '-m') {
            if (tokens[pyIdx] === '-W' || tokens[pyIdx] === '-X') {
              pyIdx += 2;
            } else {
              pyIdx += 1;
            }
          }
          if (tokens[pyIdx] === '-m' && (tokens[pyIdx + 1] === 'pip' || tokens[pyIdx + 1] === 'pip3')) {
            pipArgStart = pyIdx + 2;
          }
        }
        if (pipArgStart >= 0) {
          const subIdx = findSubcommandIndex(tokens, pipArgStart, PIP_GLOBAL_OPTIONS_WITH_VALUE);
          if (subIdx >= 0 && tokens[subIdx] === 'install') {
            const pipArgs = tokens.slice(subIdx + 1);
            const hasRequireHashes = pipArgs.includes('--require-hashes');
            const hasOfflineNoDeps = pipArgs.includes('--no-deps') && pipArgs.includes('--no-index');
            if (!hasRequireHashes && !hasOfflineNoDeps) {
              violations.push(
                `[WORKFLOW-SECURITY] Unpinned pip install in .github/workflows/${file.relPath}:${logical.lineNumber} (require "--require-hashes" or offline "--no-deps --no-index")`,
              );
            }
          }
        }

        // 2. Detect `apt` / `apt-get` install commands (including pre-install `-o ...` options & redirections)
        if (cmdBase === 'apt' || cmdBase === 'apt-get') {
          const subIdx = findSubcommandIndex(tokens, headIdx + 1, APT_OPTIONS_WITH_VALUE);
          if (subIdx >= 0 && tokens[subIdx] === 'install') {
            const aptArgs = tokens.slice(subIdx + 1);
            let afterDoubleDash = false;
            for (let j = 0; j < aptArgs.length; j += 1) {
              const tok = aptArgs[j];
              if (STANDALONE_REDIR_RE.test(tok)) {
                j += 1;
                continue;
              }
              if (ATTACHED_REDIR_RE.test(tok)) {
                continue;
              }
              if (!afterDoubleDash) {
                if (tok === '--') {
                  afterDoubleDash = true;
                  continue;
                }
                if (APT_OPTIONS_WITH_VALUE.has(tok)) {
                  j += 1;
                  continue;
                }
                if (tok.startsWith('-')) {
                  continue;
                }
              }
              if (!PINNED_APT_PKG_RE.test(tok)) {
                const pkgBase = tok.split('=')[0] || tok;
                violations.push(
                  `[WORKFLOW-SECURITY] Unpinned apt package "${tok}" in .github/workflows/${file.relPath}:${logical.lineNumber} (pin explicit version or series wildcard, e.g. ${pkgBase}=<version>.*)`,
                );
              }
            }
          }
        }
      }
    }
  }

  // If .github/requirements-build.txt exists, verify every requirement entry is exact-pinned (==) with strictly valid sha256 hashes
  const reqBuildPath = path.join(rootDir, '.github', 'requirements-build.txt');
  if (fs.existsSync(reqBuildPath)) {
    const reqLines = fs.readFileSync(reqBuildPath, 'utf8').split(/\r?\n/);
    const reqLogical = extractLogicalWorkflowLines(reqLines);
    for (const entry of reqLogical) {
      const cleaned = entry.text.replace(/#.*$/, '').trim();
      if (!cleaned) continue;
      const parts = cleaned.split(/\s+/);
      const specToken = parts[0] ?? '';
      const hashTokens = parts.slice(1);
      const hasExactPin = /^[A-Za-z0-9._-]+==[^\s\\]+$/.test(specToken);
      const allHashesValid =
        hashTokens.length >= 1 &&
        hashTokens.every((h) => /^--hash=sha256:[0-9a-f]{64}$/.test(h));
      if (!hasExactPin || !allHashesValid) {
        violations.push(
          `[WORKFLOW-SECURITY] .github/requirements-build.txt:${entry.lineNumber} must pin exact version (==) and contain only valid --hash=sha256:<64hex> digests`,
        );
      }
    }
  }

  return { ok: violations.length === 0, violations };
}

function runCliVerification(rootDir = ROOT, options = {}) {
  const resolvedRoot = path.resolve(rootDir);
  const preSquash = options.preSquash === true;
  const publicCutover = options.publicCutover === true || preSquash;
  const strictSealedMode = options.strictSealedMode === true || preSquash;
  const allowGitCheckoutMode = options.allowGitCheckoutMode === true;
  const violations = [];

  for (const rel of REQUIRED_ROOT_FILES) {
    const full = path.join(resolvedRoot, rel);
    if (!fs.existsSync(full)) {
      violations.push(`[ROOT-MISSING] Required canonical file is missing: ${rel}`);
    }
  }

  if (publicCutover) {
    if (fs.existsSync(path.join(resolvedRoot, 'SOT'))) {
      violations.push('[PUBLIC-CUTOVER] Internal SOT/ directory must be removed for public cutover');
    }
    if (fs.existsSync(path.join(resolvedRoot, 'AGENTS.md'))) {
      violations.push('[PUBLIC-CUTOVER] Internal AGENTS.md must be removed for public cutover');
    }
    if (fs.existsSync(path.join(resolvedRoot, '.git'))) {
      try {
        const gitObjects = execFileSync('git', ['-C', resolvedRoot, 'rev-list', '--all', '--objects'], {
          encoding: 'utf8',
          maxBuffer: 64 * 1024 * 1024,
        });
        const reflogPaths = execFileSync(
          'git',
          ['-C', resolvedRoot, 'log', '--walk-reflogs', '--format=', '--name-only', '--all'],
          {
            encoding: 'utf8',
            maxBuffer: 64 * 1024 * 1024,
          },
        );
        const seenInternal = new Set();
        for (const rawLine of `${gitObjects}\n${reflogPaths}`.split(/\r?\n/)) {
          const line = rawLine.trim();
          if (!line) continue;
          if (/(?:^|[ \/])(AGENTS\.md|SOT(?:\/|$))/.test(line) && !seenInternal.has(line)) {
            seenInternal.add(line);
            violations.push(
              `[PUBLIC-CUTOVER] Git object history contains internal path "${line}" (must be orphan-scrubbed for public cutover)`
            );
          }
        }
        const countObjectsOut = execFileSync('git', ['-C', resolvedRoot, 'count-objects', '-v'], {
          encoding: 'utf8',
        });
        const garbageMatch = countObjectsOut.match(/^garbage:\s+(\d+)/m);
        if (garbageMatch && Number(garbageMatch[1]) > 0) {
          violations.push(
            `[PUBLIC-CUTOVER] Git object store contains garbage=${garbageMatch[1]} (run git gc --prune=now --aggressive for public cutover)`
          );
        }
        const fsckOut = execFileSync('git', ['-C', resolvedRoot, 'fsck', '--full', '--unreachable'], {
          encoding: 'utf8',
          stdio: ['ignore', 'pipe', 'pipe'],
        });
        const unreachableLines = fsckOut
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter((l) => /^(?:unreachable|dangling)\b/i.test(l));
        if (unreachableLines.length > 0) {
          violations.push(
            `[PUBLIC-CUTOVER] Git object store contains unreachable/dangling objects (${unreachableLines[0]}; expire reflogs and prune for public cutover)`
          );
        }
        const logMetaOut = execFileSync(
          'git',
          ['-C', resolvedRoot, 'log', 'HEAD', '--format=%H%x09%ae%x09%ce%x09%s'],
          {
            encoding: 'utf8',
            maxBuffer: 16 * 1024 * 1024,
          },
        );
        const ALLOWED_AUTHOR_EMAIL_RE =
          /@(?:j-tech|jevent)\.sa$|^(?:\d+\+)?dependabot\[bot\]@users\.noreply\.github\.com$/i;
        const ALLOWED_COMMITTER_EMAIL_RE =
          /@(?:j-tech|jevent)\.sa$|^(?:\d+\+)?dependabot\[bot\]@users\.noreply\.github\.com$|^noreply@github\.com$/i;
        for (const rawLine of logMetaOut.split(/\r?\n/)) {
          const line = rawLine.trim();
          if (!line) continue;
          const parts = line.split('\t');
          const sha = parts[0] ?? '';
          const authorEmail = (parts[1] ?? '').trim();
          const committerEmail = (parts[2] ?? '').trim();
          const subject = parts.slice(3).join('\t').trim();
          if (!ALLOWED_AUTHOR_EMAIL_RE.test(authorEmail) || !ALLOWED_COMMITTER_EMAIL_RE.test(committerEmail)) {
            violations.push(
              `[PUBLIC-CUTOVER] Git commit ${sha.slice(0, 8)} uses non-@j-tech.sa author/committer email (${authorEmail} / ${committerEmail}; public cutover requires org identity)`
            );
          }
          if (!preSquash && /\bwaves?\s*[0-9]+/i.test(subject)) {
            violations.push(
              `[PUBLIC-CUTOVER] Git commit ${sha.slice(0, 8)} subject contains internal Wave label ("${subject}"; orphan-squash for public cutover)`
            );
          }
        }
      } catch (err) {
        violations.push(
          `[PUBLIC-CUTOVER] Failed to inspect git object history for public cutover: ${err.message}`
        );
      }
    }
  }

  const workspaceYamlPath = path.join(resolvedRoot, 'pnpm-workspace.yaml');
  if (fs.existsSync(workspaceYamlPath)) {
    const yaml = fs.readFileSync(workspaceYamlPath, 'utf8');
    if (!yaml.includes('nodeLinker: isolated')) {
      violations.push('[SUPPLY-CHAIN] pnpm-workspace.yaml must enforce "nodeLinker: isolated"');
    }
    if (!yaml.includes('blockExoticSubdeps: true')) {
      violations.push('[SUPPLY-CHAIN] pnpm-workspace.yaml must enforce "blockExoticSubdeps: true"');
    }
  }

  const lockfilePath = path.join(resolvedRoot, 'pnpm-lock.yaml');
  if (fs.existsSync(lockfilePath)) {
    const lockYaml = fs.readFileSync(lockfilePath, 'utf8');
    const lockAudit = auditPnpmLockfile(lockYaml, { rootDir: resolvedRoot, relPath: 'pnpm-lock.yaml' });
    violations.push(...lockAudit.violations);
  }

  const packagesDir = path.join(resolvedRoot, 'packages');
  if (fs.existsSync(packagesDir)) {
    const pkgDirs = fs
      .readdirSync(packagesDir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort();
    const expectedPkgs = ['cli', 'core', 'llama-cpp', 'taac'];
    if (JSON.stringify(pkgDirs) !== JSON.stringify(expectedPkgs)) {
      violations.push(
        `[PACKAGE-CEILING] Expected strictly 4 packages (${expectedPkgs.join(', ')}), found: ${pkgDirs.join(', ')}`
      );
    }
  }

  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (IGNORED_DIRS.has(entry.name)) continue;
      const fullPath = path.join(dir, entry.name);
      const relPath = path.relative(resolvedRoot, fullPath);
      const normRelPath = relPath.replace(/\\/g, '/');

      if (entry.isDirectory()) {
        walk(fullPath);
        continue;
      }

      if (entry.name === 'package.json') {
        try {
          const pkg = JSON.parse(fs.readFileSync(fullPath, 'utf8'));
          const pkgAudit = auditPackageJsonObject(pkg, {
            relPath: normRelPath,
            pkgDir: path.dirname(fullPath),
          });
          violations.push(...pkgAudit.violations);
        } catch (err) {
          violations.push(`[JSON-INVALID] Failed to parse ${normRelPath}: ${err.message}`);
        }
      }

      if (ALLOWED_BRAND_PNG_ASSETS.has(normRelPath) || /\.png$/i.test(normRelPath)) {
        violations.push(...auditBrandPngAsset(fullPath, normRelPath).violations);
        continue;
      }

      const probe = Buffer.allocUnsafe(8192);
      let bytesRead = 0;
      const fd = fs.openSync(fullPath, 'r');
      try {
        bytesRead = fs.readSync(fd, probe, 0, probe.length, 0);
      } finally {
        fs.closeSync(fd);
      }
      const isBinary = probe.subarray(0, bytesRead).includes(0);
      if (isBinary) {
        const isAllowedLocalCheckpoint =
          trackedFiles !== null &&
          !trackedFiles.has(normRelPath) &&
          /^training\/checkpoints\/.*\.(?:gguf|safetensors)$/i.test(normRelPath);
        if (!isAllowedLocalCheckpoint) {
          violations.push(`[BINARY-FILE] Unexpected binary file detected: "${normRelPath}"`);
        }
      } else {
        const content = fs.readFileSync(fullPath, 'utf8');
        violations.push(...auditSecrets(content, normRelPath).violations);
        violations.push(...auditPublishableContent(content, normRelPath).violations);
        violations.push(...auditTelemetryAndModels(content, normRelPath).violations);
        if (/^benchmarks\/(?:[^/]+\/)?(?!results\/).*\.(ts|tsx|js|mjs|cjs|json)$/.test(normRelPath)) {
          violations.push(...auditBenchmarkIsolation(content, normRelPath).violations);
        }
      }
    }
  }

  let trackedFiles = null;
  if (fs.existsSync(path.join(resolvedRoot, '.git'))) {
    try {
      const lsOut = execFileSync('git', ['-C', resolvedRoot, 'ls-files'], {
        encoding: 'utf8',
        maxBuffer: 16 * 1024 * 1024,
      });
      trackedFiles = new Set(
        lsOut
          .split(/\r?\n/)
          .map((l) => l.trim().replace(/\\/g, '/'))
          .filter(Boolean),
      );
    } catch {
      trackedFiles = null;
    }
  }

  walk(resolvedRoot);

  const nodeModulesDir = path.join(resolvedRoot, 'node_modules');
  if (fs.existsSync(nodeModulesDir)) {
    const pnpmDir = path.join(nodeModulesDir, '.pnpm');
    if (fs.existsSync(pnpmDir)) {
      for (const pkgFolder of fs.readdirSync(pnpmDir)) {
        const nmSub = path.join(pnpmDir, pkgFolder, 'node_modules');
        if (!fs.existsSync(nmSub)) continue;
        for (const entry of fs.readdirSync(nmSub)) {
          const checkTargets = entry.startsWith('@')
            ? fs.readdirSync(path.join(nmSub, entry)).map((sub) => path.join(nmSub, entry, sub))
            : [path.join(nmSub, entry)];
          for (const target of checkTargets) {
            const pkgJsonPath = path.join(target, 'package.json');
            if (!fs.existsSync(pkgJsonPath)) continue;
            const pkg = JSON.parse(fs.readFileSync(pkgJsonPath, 'utf8'));
            if (typeof pkg.name === 'string' && pkg.name.startsWith('@j-tech-sa/')) continue;
            const lic = typeof pkg.license === 'string' ? pkg.license : pkg.license?.type;
            if (!lic || !lic.trim()) {
              violations.push(
                `[GATE-J-INSTALLED] Installed package "${pkg.name}@${pkg.version}" is missing a valid "license" field (fail-closed Gate J enforcement)`
              );
            } else {
              const evalRes = evaluateLicenseExpression(lic);
              if (!evalRes.ok) {
                violations.push(
                  `[GATE-J-INSTALLED] Installed package "${pkg.name}@${pkg.version}" has non-Gate-J license "${lic}" (${evalRes.error || 'unapproved or copyleft'})`
                );
              }
            }
          }
        }
      }
    }
  }

  violations.push(...auditTarballs(resolvedRoot).violations);
  violations.push(...auditPendingBenchmarkClaims(resolvedRoot).violations);
  violations.push(...auditCliFlagsAndCompose(resolvedRoot).violations);
  violations.push(...auditMarkdownLinksAndAssets(resolvedRoot).violations);
  violations.push(...auditJsonCodeFences(resolvedRoot).violations);
  violations.push(...auditHfReleaseManifest(resolvedRoot, { publicCutover, preSquash }).violations);
  violations.push(...auditCandidateArtifacts(resolvedRoot).violations);
  violations.push(...auditConformalBonferroniGrid(resolvedRoot).violations);
  violations.push(...auditDocSigningClaims(resolvedRoot).violations);
  violations.push(...auditBenchmarkDocRot(resolvedRoot).violations);
  violations.push(...auditRetiredProofB(resolvedRoot).violations);
  violations.push(...auditWorkflowSecurity(resolvedRoot).violations);
  auditPythonPyproject(resolvedRoot, violations);
  auditSealedDatasetLockfile(resolvedRoot, violations, { strictSealedMode, allowGitCheckoutMode });

  return {
    ok: violations.length === 0,
    violations,
    ...(preSquash ? { publicCutoverGitSquashPendingWave11B: true } : {}),
  };
}

const isMain =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  const args = process.argv.slice(2);
  const preSquash = args.includes('--pre-squash');
  const publicCutover = args.includes('--public-cutover') || preSquash;
  const strictSealedMode = args.includes('--strict-sealed-mode') || preSquash;
  const allowGitCheckoutMode = args.includes('--allow-git-checkout-mode');
  const result = runCliVerification(ROOT, {
    publicCutover,
    preSquash,
    strictSealedMode,
    allowGitCheckoutMode,
  });
  if (!result.ok) {
    console.error('❌ J-Decision Constitutional Gate Verification FAILED:');
    for (const v of result.violations) {
      console.error(`  - ${v}`);
    }
    process.exit(1);
  }
  console.log(
    `✅ J-Decision Constitutional Gates PASSED (${preSquash ? 'Pre-Squash (publicCutoverGitSquashPendingWave11B=true) · ' : publicCutover ? 'Public Cutover · ' : ''}${strictSealedMode && !allowGitCheckoutMode ? 'Strict Sealed 0444 · ' : ''}4 Packages · Gate J Permissive · Lockfile & Tarball Hygiene · Non-PRC · Brand & Telemetry Clean)`
  );
}

export {
  evaluateLicenseExpression,
  isCopyleftLicense,
  ALLOWED_THIRD_PARTY_LICENSES,
  FORBIDDEN_PRC_REGISTRY_PATTERNS,
  FORBIDDEN_PRC_MODEL_PATTERNS,
  FORBIDDEN_TELEMETRY_PATTERNS,
  FORBIDDEN_ARABIC_BRAND_SPELLINGS,
  isContentScanAllowlisted,
  isPrcModelAllowlisted,
  auditPnpmLockfile,
  auditPackageJsonObject,
  auditPythonPyproject,
  auditPublishableContent,
  auditSecrets,
  auditTelemetryAndModels,
  auditBenchmarkIsolation,
  auditTarballs,
  auditPendingBenchmarkClaims,
  auditSealedDatasetLockfile,
  ALLOWED_BRAND_PNG_ASSETS,
  PNG_MAGIC,
  MAX_BRAND_PNG_BYTES,
  auditBrandPngAsset,
  auditCliFlagsAndCompose,
  githubHeadingSlug,
  auditMarkdownLinksAndAssets,
  auditJsonCodeFences,
  auditHfReleaseManifest,
  auditCandidateArtifacts,
  auditConformalBonferroniGrid,
  auditDocSigningClaims,
  auditBenchmarkDocRot,
  auditRetiredProofB,
  auditWorkflowSecurity,
  runCliVerification,
};
