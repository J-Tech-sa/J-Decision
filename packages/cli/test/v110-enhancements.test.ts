import assert from 'node:assert/strict';
import crypto, { generateKeyPairSync } from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import {
  computeSignedNgramSketch128d,
  fitWhitenedOodIndex,
} from '@j-tech-sa/decision';
import {
  ML_DSA_65_PUBLIC_KEY_BYTES,
  ML_DSA_65_SIGNATURE_BYTES,
  ShadowOverrideLogger,
  buildMlDsaPureDomainMessage,
  computeAuditEnvelopeEntrySha256,
  signAuditEnvelopePreimage,
} from '@j-tech-sa/decision-taac';
import {
  CliUsageError,
  runCalibrateCommand,
  runCli,
  runVerifyCommand,
  type CliIo,
} from '../src/index.ts';

function createBufferIo(): {
  readonly io: CliIo;
  readonly getStdout: () => string;
  readonly getStderr: () => string;
} {
  let out = '';
  let err = '';
  return {
    io: {
      stdout: (s) => {
        out += s;
      },
      stderr: (s) => {
        err += s;
      },
    },
    getStdout: () => out,
    getStderr: () => err,
  };
}

// Minimal test-only FIPS 204 ML-DSA-65 signer for CLI end-to-end tests
const Q = 8380417;
const N = 256;
const ZETA = 1753;
const D = 13;
const TAU = 49;
const C_TILDE_BYTES = 48;
const GAMMA1 = 524288;
const GAMMA2 = 261888;
const K = 6;
const L = 5;
const ETA = 4;
const BETA = 196;
const OMEGA = 55;
const TWO_D = 1 << D;
const TWO_D_HALF = 1 << (D - 1);
const Q_HALF = (Q - 1) >> 1;
const INV_N_MOD_Q = 8347681;

function modQ(x: number): number {
  const r = x % Q;
  return r < 0 ? r + Q : r;
}
function centerModQ(x: number): number {
  const r = modQ(x);
  return r > Q_HALF ? r - Q : r;
}
function powModQ(base: number, exp: number): number {
  let result = 1;
  let b = modQ(base);
  let e = exp;
  while (e > 0) {
    if ((e & 1) === 1) result = (result * b) % Q;
    b = (b * b) % Q;
    e >>= 1;
  }
  return result;
}
function bitRev8(x: number): number {
  let r = 0;
  for (let i = 0; i < 8; i += 1) r = (r << 1) | ((x >> i) & 1);
  return r;
}
const ZETAS = (() => {
  const arr = new Int32Array(N);
  for (let i = 0; i < N; i += 1) arr[i] = powModQ(ZETA, bitRev8(i));
  return arr;
})();
function shake128(input: Uint8Array, outputLength: number): Uint8Array {
  return new Uint8Array(crypto.createHash('shake128', { outputLength }).update(input).digest());
}
function shake256(input: Uint8Array, outputLength: number): Uint8Array {
  return new Uint8Array(crypto.createHash('shake256', { outputLength }).update(input).digest());
}
function concatBytes(...chunks: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}
function ntt(w: Int32Array): Int32Array {
  const a = new Int32Array(N);
  for (let i = 0; i < N; i += 1) a[i] = modQ(w[i]!);
  let m = 0;
  for (let len = 128; len >= 1; len >>= 1) {
    for (let start = 0; start < N; start += 2 * len) {
      m += 1;
      const z = ZETAS[m]!;
      for (let j = start; j < start + len; j += 1) {
        const t = (z * a[j + len]!) % Q;
        a[j + len] = modQ(a[j]! - t);
        a[j] = modQ(a[j]! + t);
      }
    }
  }
  return a;
}
function invNtt(wHat: Int32Array): Int32Array {
  const a = new Int32Array(N);
  for (let i = 0; i < N; i += 1) a[i] = modQ(wHat[i]!);
  let m = N;
  for (let len = 1; len < N; len <<= 1) {
    for (let start = 0; start < N; start += 2 * len) {
      m -= 1;
      const z = Q - ZETAS[m]!;
      for (let j = start; j < start + len; j += 1) {
        const t = a[j]!;
        a[j] = modQ(t + a[j + len]!);
        const diff = modQ(t - a[j + len]!);
        a[j + len] = (z * diff) % Q;
      }
    }
  }
  for (let j = 0; j < N; j += 1) a[j] = (INV_N_MOD_Q * a[j]!) % Q;
  return a;
}
function mulNtt(a: Int32Array, b: Int32Array): Int32Array {
  const out = new Int32Array(N);
  for (let i = 0; i < N; i += 1) out[i] = (a[i]! * b[i]!) % Q;
  return out;
}
function addPoly(a: Int32Array, b: Int32Array): Int32Array {
  const out = new Int32Array(N);
  for (let i = 0; i < N; i += 1) out[i] = modQ(a[i]! + b[i]!);
  return out;
}
function subPoly(a: Int32Array, b: Int32Array): Int32Array {
  const out = new Int32Array(N);
  for (let i = 0; i < N; i += 1) out[i] = modQ(a[i]! - b[i]!);
  return out;
}
function normInfVec(vec: readonly Int32Array[]): number {
  let maxAbs = 0;
  for (const p of vec) {
    for (let i = 0; i < N; i += 1) {
      const v = Math.abs(centerModQ(p[i]!));
      if (v > maxAbs) maxAbs = v;
    }
  }
  return maxAbs;
}
function power2Round(r: number): { r1: number; r0: number } {
  const rp = modQ(r);
  let r0 = rp & (TWO_D - 1);
  if (r0 > TWO_D_HALF) r0 -= TWO_D;
  return { r1: (rp - r0) / TWO_D, r0 };
}
function decompose(r: number): { r1: number; r0: number } {
  const rp = modQ(r);
  const twoG2 = 2 * GAMMA2;
  let r0 = rp % twoG2;
  if (r0 > GAMMA2) r0 -= twoG2;
  if (rp - r0 === Q - 1) return { r1: 0, r0: r0 - 1 };
  return { r1: (rp - r0) / twoG2, r0 };
}
function makeHint(z: number, r: number): 0 | 1 {
  return decompose(r).r1 !== decompose(modQ(r + z)).r1 ? 1 : 0;
}
function packBits(vals: Int32Array, bw: number, out: Uint8Array, off: number): void {
  const mask = (1 << bw) - 1;
  let buf = 0;
  let cnt = 0;
  let idx = off;
  for (let i = 0; i < N; i += 1) {
    buf |= (vals[i]! & mask) << cnt;
    cnt += bw;
    while (cnt >= 8) {
      out[idx++] = buf & 0xff;
      buf >>>= 8;
      cnt -= 8;
    }
  }
}
function unpackBits(src: Uint8Array, off: number, bw: number): Int32Array {
  const out = new Int32Array(N);
  const mask = (1 << bw) - 1;
  let buf = 0;
  let cnt = 0;
  let idx = off;
  for (let i = 0; i < N; i += 1) {
    while (cnt < bw) {
      buf |= (src[idx++] ?? 0) << cnt;
      cnt += 8;
    }
    out[i] = buf & mask;
    buf >>>= bw;
    cnt -= bw;
  }
  return out;
}
function rejNttPoly(rhoPrime: Uint8Array): Int32Array {
  const coeffs = new Int32Array(N);
  for (let outLen = 1008; outLen <= 4032; outLen *= 2) {
    const stream = shake128(rhoPrime, outLen);
    let j = 0;
    for (let pos = 0; pos + 2 < stream.length && j < N; pos += 3) {
      const val = stream[pos]! | (stream[pos + 1]! << 8) | ((stream[pos + 2]! & 0x7f) << 16);
      if (val < Q) coeffs[j++] = val;
    }
    if (j === N) return coeffs;
  }
  throw new Error('rejNtt failed');
}
function rejBoundedPoly(seed: Uint8Array): Int32Array {
  const coeffs = new Int32Array(N);
  for (let outLen = 544; outLen <= 2176; outLen *= 2) {
    const stream = shake256(seed, outLen);
    let j = 0;
    for (let pos = 0; pos < stream.length && j < N; pos += 1) {
      const z = stream[pos]!;
      const z0 = z & 0x0f;
      const z1 = z >> 4;
      if (z0 < 9) coeffs[j++] = modQ(ETA - z0);
      if (j < N && z1 < 9) coeffs[j++] = modQ(ETA - z1);
    }
    if (j === N) return coeffs;
  }
  throw new Error('rejBounded failed');
}
function expandA(rho: Uint8Array): Int32Array[][] {
  const matrix: Int32Array[][] = [];
  const seed = new Uint8Array(34);
  seed.set(rho, 0);
  for (let r = 0; r < K; r += 1) {
    const row: Int32Array[] = [];
    for (let s = 0; s < L; s += 1) {
      seed[32] = s;
      seed[33] = r;
      row.push(rejNttPoly(seed));
    }
    matrix.push(row);
  }
  return matrix;
}
function expandS(rhoPrime: Uint8Array): { s1: Int32Array[]; s2: Int32Array[] } {
  const s1: Int32Array[] = [];
  const s2: Int32Array[] = [];
  const seed = new Uint8Array(rhoPrime.length + 2);
  seed.set(rhoPrime, 0);
  for (let r = 0; r < L; r += 1) {
    seed[rhoPrime.length] = r & 0xff;
    seed[rhoPrime.length + 1] = (r >> 8) & 0xff;
    s1.push(rejBoundedPoly(seed));
  }
  for (let r = 0; r < K; r += 1) {
    const idx = r + L;
    seed[rhoPrime.length] = idx & 0xff;
    seed[rhoPrime.length + 1] = (idx >> 8) & 0xff;
    s2.push(rejBoundedPoly(seed));
  }
  return { s1, s2 };
}
function expandMask(rhoDoublePrime: Uint8Array, mu: number): Int32Array[] {
  const y: Int32Array[] = [];
  const seed = new Uint8Array(rhoDoublePrime.length + 2);
  seed.set(rhoDoublePrime, 0);
  for (let r = 0; r < L; r += 1) {
    const idx = mu + r;
    seed[rhoDoublePrime.length] = idx & 0xff;
    seed[rhoDoublePrime.length + 1] = (idx >> 8) & 0xff;
    const raw = unpackBits(shake256(seed, 32 * 20), 0, 20);
    const poly = new Int32Array(N);
    for (let i = 0; i < N; i += 1) poly[i] = modQ(GAMMA1 - raw[i]!);
    y.push(poly);
  }
  return y;
}
function sampleInBall(cTilde: Uint8Array): Int32Array {
  const c = new Int32Array(N);
  for (let outLen = 272; outLen <= 1088; outLen *= 2) {
    const stream = shake256(cTilde, outLen);
    let pos = 8;
    let ok = true;
    c.fill(0);
    for (let i = N - TAU; i < N; i += 1) {
      let j = 256;
      while (pos < stream.length) {
        const cand = stream[pos++]!;
        if (cand <= i) {
          j = cand;
          break;
        }
      }
      if (j > i) {
        ok = false;
        break;
      }
      const signIdx = i + TAU - N;
      const signBit = (stream[signIdx >> 3]! >> (signIdx & 7)) & 1;
      c[i] = c[j]!;
      c[j] = signBit === 0 ? 1 : Q - 1;
    }
    if (ok) return c;
  }
  throw new Error('sampleInBall failed');
}
function matVecMulNtt(matrixNtt: readonly (readonly Int32Array[])[], vecNtt: readonly Int32Array[]): Int32Array[] {
  const out: Int32Array[] = [];
  for (let r = 0; r < K; r += 1) {
    const acc = new Int32Array(N);
    for (let s = 0; s < L; s += 1) {
      const prod = mulNtt(matrixNtt[r]![s]!, vecNtt[s]!);
      for (let j = 0; j < N; j += 1) acc[j] = modQ(acc[j]! + prod[j]!);
    }
    out.push(invNtt(acc));
  }
  return out;
}
function generateMlDsa65ForTest(xi: Uint8Array): { publicKey: Uint8Array; secretKey: Uint8Array } {
  const dom = new Uint8Array(34);
  dom.set(xi, 0);
  dom[32] = K;
  dom[33] = L;
  const expanded = shake256(dom, 128);
  const rho = expanded.slice(0, 32);
  const rhoPrime = expanded.slice(32, 96);
  const kSeed = expanded.slice(96, 128);
  const aHat = expandA(rho);
  const { s1, s2 } = expandS(rhoPrime);
  const s1Hat = s1.map((p) => ntt(p));
  const aS1 = matVecMulNtt(aHat, s1Hat);
  const t1: Int32Array[] = [];
  const t0: Int32Array[] = [];
  for (let i = 0; i < K; i += 1) {
    const ti = addPoly(aS1[i]!, s2[i]!);
    const t1i = new Int32Array(N);
    const t0i = new Int32Array(N);
    for (let j = 0; j < N; j += 1) {
      const pr = power2Round(ti[j]!);
      t1i[j] = pr.r1;
      t0i[j] = modQ(pr.r0);
    }
    t1.push(t1i);
    t0.push(t0i);
  }
  const pk = new Uint8Array(ML_DSA_65_PUBLIC_KEY_BYTES);
  pk.set(rho, 0);
  for (let i = 0; i < K; i += 1) packBits(t1[i]!, 10, pk, 32 + i * 320);
  const tr = shake256(pk, 64);
  const sk = new Uint8Array(4032);
  let off = 0;
  sk.set(rho, off); off += 32;
  sk.set(kSeed, off); off += 32;
  sk.set(tr, off); off += 64;
  const tmp = new Int32Array(N);
  for (let i = 0; i < L; i += 1) {
    for (let j = 0; j < N; j += 1) tmp[j] = ETA - centerModQ(s1[i]![j]!);
    packBits(tmp, 4, sk, off); off += 128;
  }
  for (let i = 0; i < K; i += 1) {
    for (let j = 0; j < N; j += 1) tmp[j] = ETA - centerModQ(s2[i]![j]!);
    packBits(tmp, 4, sk, off); off += 128;
  }
  for (let i = 0; i < K; i += 1) {
    for (let j = 0; j < N; j += 1) tmp[j] = TWO_D_HALF - centerModQ(t0[i]![j]!);
    packBits(tmp, 13, sk, off); off += 416;
  }
  return { publicKey: pk, secretKey: sk };
}
function signMlDsa65ForTest(secretKey: Uint8Array, message: Uint8Array): Uint8Array {
  const mPrime = buildMlDsaPureDomainMessage(message);
  const rho = secretKey.slice(0, 32);
  const kSeed = secretKey.slice(32, 64);
  const tr = secretKey.slice(64, 128);
  let off = 128;
  const s1: Int32Array[] = [];
  for (let i = 0; i < L; i += 1) {
    const raw = unpackBits(secretKey, off, 4);
    const p = new Int32Array(N);
    for (let j = 0; j < N; j += 1) p[j] = modQ(ETA - raw[j]!);
    s1.push(p);
    off += 128;
  }
  const s2: Int32Array[] = [];
  for (let i = 0; i < K; i += 1) {
    const raw = unpackBits(secretKey, off, 4);
    const p = new Int32Array(N);
    for (let j = 0; j < N; j += 1) p[j] = modQ(ETA - raw[j]!);
    s2.push(p);
    off += 128;
  }
  const t0: Int32Array[] = [];
  for (let i = 0; i < K; i += 1) {
    const raw = unpackBits(secretKey, off, 13);
    const p = new Int32Array(N);
    for (let j = 0; j < N; j += 1) p[j] = modQ(TWO_D_HALF - raw[j]!);
    t0.push(p);
    off += 416;
  }
  const aHat = expandA(rho);
  const s1Hat = s1.map((p) => ntt(p));
  const s2Hat = s2.map((p) => ntt(p));
  const t0Hat = t0.map((p) => ntt(p));
  const mu = shake256(concatBytes(tr, mPrime), 64);
  const rhoDoublePrime = shake256(concatBytes(kSeed, new Uint8Array(32), mu), 64);
  let kappa = 0;
  while (kappa < 65536) {
    const y = expandMask(rhoDoublePrime, kappa);
    const w = matVecMulNtt(aHat, y.map((p) => ntt(p)));
    const w1: Int32Array[] = [];
    for (let i = 0; i < K; i += 1) {
      const poly = new Int32Array(N);
      for (let j = 0; j < N; j += 1) poly[j] = decompose(w[i]![j]!).r1;
      w1.push(poly);
    }
    const w1Buf = new Uint8Array(K * 128);
    for (let i = 0; i < K; i += 1) packBits(w1[i]!, 4, w1Buf, i * 128);
    const cTilde = shake256(concatBytes(mu, w1Buf), C_TILDE_BYTES);
    const cHat = ntt(sampleInBall(cTilde));
    const cs1 = s1Hat.map((s1i) => invNtt(mulNtt(cHat, s1i)));
    const cs2 = s2Hat.map((s2i) => invNtt(mulNtt(cHat, s2i)));
    const z = y.map((yi, idx) => addPoly(yi, cs1[idx]!));
    const wMinusCs2 = w.map((wi, idx) => subPoly(wi, cs2[idx]!));
    if (normInfVec(z) >= GAMMA1 - BETA) { kappa += L; continue; }
    let r0Bad = false;
    for (let i = 0; i < K && !r0Bad; i += 1) {
      for (let j = 0; j < N; j += 1) {
        if (Math.abs(decompose(wMinusCs2[i]![j]!).r0) >= GAMMA2 - BETA) { r0Bad = true; break; }
      }
    }
    if (r0Bad) { kappa += L; continue; }
    const ct0 = t0Hat.map((t0i) => invNtt(mulNtt(cHat, t0i)));
    if (normInfVec(ct0) >= GAMMA2) { kappa += L; continue; }
    const h: Uint8Array[] = Array.from({ length: K }, () => new Uint8Array(N));
    let hw = 0;
    for (let i = 0; i < K; i += 1) {
      for (let j = 0; j < N; j += 1) {
        if (makeHint(modQ(-ct0[i]![j]!), modQ(wMinusCs2[i]![j]! + ct0[i]![j]!)) === 1) {
          h[i]![j] = 1;
          hw += 1;
        }
      }
    }
    if (hw > OMEGA) { kappa += L; continue; }
    const out = new Uint8Array(ML_DSA_65_SIGNATURE_BYTES);
    out.set(cTilde, 0);
    let sigOff = C_TILDE_BYTES;
    const tmp = new Int32Array(N);
    for (let i = 0; i < L; i += 1) {
      for (let j = 0; j < N; j += 1) tmp[j] = GAMMA1 - centerModQ(z[i]![j]!);
      packBits(tmp, 20, out, sigOff);
      sigOff += 640;
    }
    const hintPacked = new Uint8Array(OMEGA + K);
    let hIdx = 0;
    for (let i = 0; i < K; i += 1) {
      for (let j = 0; j < N; j += 1) {
        if (h[i]![j] !== 0) hintPacked[hIdx++] = j;
      }
      hintPacked[OMEGA + i] = hIdx;
    }
    out.set(hintPacked, sigOff);
    return out;
  }
  throw new Error('sign failed');
}

describe('v1.1.0 CLI Enhancements (Projected OOD Dimension & Hybrid PQ --mldsa65-pubkeys)', () => {
  const tempDirs: string[] = [];

  afterEach(async () => {
    while (tempDirs.length > 0) {
      await fs.rm(tempDirs.pop()!, { recursive: true, force: true });
    }
  });

  it('verify-cmd accepts projected signed_ngram_jl_128d artifacts and calibrate-cmd rejects --ood-projection-dim > 128', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-cli-ood-'));
    tempDirs.push(dir);

    const calPath = path.join(dir, 'cal.jsonl');
    const outCal = path.join(dir, 'calibrator.json');
    const outConf = path.join(dir, 'conformal.json');
    const outOod = path.join(dir, 'ood.json');

    const rows = Array.from({ length: 30 }, (_, i) => ({
      id: `r_${i}`,
      language: i % 2 === 0 ? 'en' : 'ar',
      type: 'noul',
      contextText: i % 2 === 0 ? `Authorized traffic flow check ${i}` : `فحص أمني مصرح به ${i}`,
      logits: i % 5 === 0 ? [1.1, -1.0] : [2.5, -2.3],
      labelIndex: i % 5 === 0 ? 1 : 0,
    }));
    await fs.writeFile(calPath, rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');

    // Calibrate with projected signed_ngram_jl_128d -> 32D
    const calRes = await runCalibrateCommand(
      [
        '--input',
        calPath,
        '--feature-source',
        'signed_ngram_jl_128d',
        '--ood-projection-dim',
        '32',
        '--ood-projection-mode',
        'pca_residual',
        '--min-stratum-samples',
        '4',
        '--min-language-samples',
        '4',
        '--min-ood-language-samples',
        '4',
        '--out-calibrator',
        outCal,
        '--out-conformal',
        outConf,
        '--out-ood',
        outOod,
        '--json',
      ],
      createBufferIo().io,
    );
    assert.equal(calRes.ood.featureSource, 'signed_ngram_jl_128d');
    assert.equal(calRes.ood.inputDimension, 128);
    assert.equal(calRes.ood.dimension, 32);

    // verify-cmd must accept projected signed_ngram_jl_128d artifact
    const verifyRes = await runVerifyCommand(['--ood', outOod, '--json'], createBufferIo().io);
    assert.equal(verifyRes.ok, true);
    assert.equal(verifyRes.checks.ood?.dimension, 32);

    // Tampered source dimension (127 -> != 128) must still fail
    const badSourceTree = fitWhitenedOodIndex({
      featureSource: 'signed_ngram_jl_128d',
      vectors: Array.from({ length: 24 }, () =>
        computeSignedNgramSketch128d('sample').slice(0, 127),
      ),
      languages: Array.from({ length: 24 }, () => 'en' as const),
      projectionDim: 32,
      projectionMode: 'pca_residual',
    });
    const badOodPath = path.join(dir, 'bad-ood.json');
    await fs.writeFile(badOodPath, JSON.stringify(badSourceTree), 'utf8');
    const badVerify = await runVerifyCommand(['--ood', badOodPath, '--json'], createBufferIo().io);
    assert.equal(badVerify.ok, false);
    assert.match(badVerify.checks.ood?.error ?? '', /source dimension 128/i);

    // calibrate-cmd must throw CliUsageError if explicit --ood-projection-dim > 128 for signed_ngram_jl_128d
    await assert.rejects(
      () =>
        runCalibrateCommand(
          [
            '--input',
            calPath,
            '--feature-source',
            'signed_ngram_jl_128d',
            '--ood-projection-dim',
            '129',
            '--min-stratum-samples',
            '4',
            '--min-language-samples',
            '4',
          ],
          createBufferIo().io,
        ),
      (err: unknown) => err instanceof CliUsageError && /<= 128/.test(err.message),
    );
  });

  it('audit-verify --mldsa65-pubkeys verifies hybrid ed25519+ml-dsa-65 audit logs & anchor manifests from JSON and directory (.b64/.hex/.bin) while failing closed on symlinks, tamper, and downgrade', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-cli-pq-'));
    tempDirs.push(dir);

    const edKp = generateKeyPairSync('ed25519');
    const edPrivPem = edKp.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
    const edPubPem = edKp.publicKey.export({ type: 'spki', format: 'pem' }).toString();
    const mlKp = generateMlDsa65ForTest(new Uint8Array(32).map((_, i) => (i + 7) & 0xff));

    const logPath = path.join(dir, 'hybrid.jsonl');
    const logger = new ShadowOverrideLogger({
      filePath: logPath,
      hashSalt: 'v1:cli-pq-test-salt-0123456789abcdef01234',
      signingKey: {
        keyId: 'hyb1',
        sigAlg: 'ed25519+ml-dsa-65',
        key: edPrivPem,
        mlDsa65Sign: async (msg) => signMlDsa65ForTest(mlKp.secretKey, msg),
      },
      podName: 'cli-pq-pod',
    });
    await logger.append({
      requestSha256: 'c'.repeat(64),
      questionId: 'q_safe',
      modelTopOption: 'no',
      humanSelectedOption: 'no',
      language: 'en',
      domain: 'operations',
      contextSnippet: 'Clean CLI PQ audit record',
      eventKind: 'verdict_audit',
    });
    const anchor = logger.getAnchorManifest()!;
    assert.equal(anchor.tipSigAlg, 'ed25519+ml-dsa-65');

    const edKeysJson = path.join(dir, 'ed-pubkeys.json');
    const mlKeysB64Json = path.join(dir, 'ml-pubkeys-b64.json');
    const mlKeysHexJson = path.join(dir, 'ml-pubkeys-hex.json');
    const anchorPath = path.join(dir, 'anchor.json');
    await fs.writeFile(edKeysJson, JSON.stringify({ hyb1: edPubPem }), { mode: 0o600 });
    await fs.writeFile(
      mlKeysB64Json,
      JSON.stringify({ hyb1: Buffer.from(mlKp.publicKey).toString('base64') }),
      { mode: 0o600 },
    );
    await fs.writeFile(
      mlKeysHexJson,
      JSON.stringify({ hyb1: Buffer.from(mlKp.publicKey).toString('hex') }),
      { mode: 0o600 },
    );
    await fs.writeFile(anchorPath, JSON.stringify(anchor), { mode: 0o600 });

    // 1. Verify JSON Base64 + Hex + Anchor Manifest
    for (const mlPath of [mlKeysB64Json, mlKeysHexJson]) {
      const io = createBufferIo();
      const rc = await runCli(
        [
          'audit-verify',
          '--log',
          logPath,
          '--ed25519-pubkeys',
          edKeysJson,
          '--mldsa65-pubkeys',
          mlPath,
          '--anchor-manifest',
          anchorPath,
          '--verify-pii-clean',
          '--json',
        ],
        io.io,
      );
      assert.equal(rc, 0, `Expected pass for ${mlPath}: ${io.getStdout()} ${io.getStderr()}`);
    }

    // 2. Verify directory loading for .b64, .hex, and .bin
    for (const [ext, content] of [
      ['b64', Buffer.from(mlKp.publicKey).toString('base64')],
      ['hex', Buffer.from(mlKp.publicKey).toString('hex')],
      ['bin', Buffer.from(mlKp.publicKey)],
    ] as const) {
      const pubDir = path.join(dir, `dir-${ext}`);
      await fs.mkdir(pubDir, { mode: 0o700 });
      await fs.writeFile(path.join(pubDir, `hyb1.${ext}`), content, { mode: 0o600 });
      const io = createBufferIo();
      const rc = await runCli(
        [
          'audit-verify',
          '--log',
          logPath,
          '--ed25519-pubkeys',
          edKeysJson,
          '--mldsa65-pubkeys',
          pubDir,
          '--json',
        ],
        io.io,
      );
      assert.equal(rc, 0, `Expected pass for dir-${ext}: ${io.getStdout()} ${io.getStderr()}`);
    }

    // 3. Reject symlink and wrong byte length (usage error exit 2)
    const symlinkPath = path.join(dir, 'ml-symlink.json');
    await fs.symlink(mlKeysB64Json, symlinkPath);
    const rcSym = await runCli(
      ['audit-verify', '--log', logPath, '--ed25519-pubkeys', edKeysJson, '--mldsa65-pubkeys', symlinkPath],
      createBufferIo().io,
    );
    assert.equal(rcSym, 2);

    const badLenJson = path.join(dir, 'ml-badlen.json');
    await fs.writeFile(badLenJson, JSON.stringify({ hyb1: Buffer.alloc(64).toString('base64') }), {
      mode: 0o600,
    });
    const rcBadLen = await runCli(
      ['audit-verify', '--log', logPath, '--ed25519-pubkeys', edKeysJson, '--mldsa65-pubkeys', badLenJson],
      createBufferIo().io,
    );
    assert.equal(rcBadLen, 2);

    // 4. Wrong ML-DSA-65 public key -> exit 1 INVALID_SIGNATURE
    const wrongMlKp = generateMlDsa65ForTest(new Uint8Array(32).fill(0x55));
    const wrongMlJson = path.join(dir, 'ml-wrong.json');
    await fs.writeFile(
      wrongMlJson,
      JSON.stringify({ hyb1: Buffer.from(wrongMlKp.publicKey).toString('base64') }),
      { mode: 0o600 },
    );
    const ioWrong = createBufferIo();
    const rcWrong = await runCli(
      [
        'audit-verify',
        '--log',
        logPath,
        '--ed25519-pubkeys',
        edKeysJson,
        '--mldsa65-pubkeys',
        wrongMlJson,
        '--json',
      ],
      ioWrong.io,
    );
    assert.equal(rcWrong, 1);
    const report = JSON.parse(ioWrong.getStdout()) as { issues: Array<{ code: string }> };
    assert.ok(report.issues.some((i) => i.code === 'INVALID_SIGNATURE'));

    // 5. Algorithm-downgrade rejection via CLI: ed25519-only log for PQ-enrolled keyId "hyb1" -> exit 1
    const baseEnvelopes = await logger.readAllEnvelopes();
    const dgHash = computeAuditEnvelopeEntrySha256({
      schemaVersion: 2,
      chainId: 'cli-downgrade',
      seq: 1,
      prevEntryHash: '0'.repeat(64),
      keyId: 'hyb1',
      sigAlg: 'ed25519',
      payload: baseEnvelopes[0]!.payload,
    });
    const dgSig = signAuditEnvelopePreimage(
      { chainId: 'cli-downgrade', seq: 1, entrySha256: dgHash },
      { keyId: 'hyb1', sigAlg: 'ed25519', key: edPrivPem },
    );
    const dgLogPath = path.join(dir, 'downgraded.jsonl');
    await fs.writeFile(
      dgLogPath,
      `${JSON.stringify({
        schemaVersion: 2,
        chainId: 'cli-downgrade',
        seq: 1,
        prevEntryHash: '0'.repeat(64),
        entrySha256: dgHash,
        keyId: 'hyb1',
        sigAlg: 'ed25519',
        signature: dgSig,
        payload: baseEnvelopes[0]!.payload,
      })}\n`,
      { mode: 0o600 },
    );
    const ioDowngrade = createBufferIo();
    const rcDowngrade = await runCli(
      [
        'audit-verify',
        '--log',
        dgLogPath,
        '--ed25519-pubkeys',
        edKeysJson,
        '--mldsa65-pubkeys',
        mlKeysB64Json,
        '--json',
      ],
      ioDowngrade.io,
    );
    assert.equal(rcDowngrade, 1);
    const dgReport = JSON.parse(ioDowngrade.getStdout()) as {
      issues: Array<{ code: string; message: string }>;
    };
    assert.ok(
      dgReport.issues.some(
        (i) => i.code === 'INVALID_SIGNATURE' && /Algorithm downgrade rejected/i.test(i.message),
      ),
    );

    // 6. Legitimate pre-PQ keyId (k1) -> chain_key_rotation -> hybrid keyId (hyb1) verifies exit 0
    const prePqEd = generateKeyPairSync('ed25519');
    const prePqEdPriv = prePqEd.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
    const prePqEdPub = prePqEd.publicKey.export({ type: 'spki', format: 'pem' }).toString();
    const rotLogPath = path.join(dir, 'cli-rot-hybrid.jsonl');
    const rotLogger = new ShadowOverrideLogger({
      filePath: rotLogPath,
      hashSalt: 'v1:cli-pq-test-salt-0123456789abcdef01234',
      signingKey: { keyId: 'k1', sigAlg: 'ed25519', key: prePqEdPriv },
      podName: 'cli-rot-pod',
    });
    await rotLogger.append({
      requestSha256: 'f'.repeat(64),
      questionId: 'q_safe',
      modelTopOption: 'no',
      humanSelectedOption: 'no',
      language: 'en',
      domain: 'operations',
      contextSnippet: 'Pre-PQ CLI entry',
      eventKind: 'verdict_audit',
    });
    await rotLogger.rotateSigningKey(
      {
        keyId: 'hyb1',
        sigAlg: 'ed25519+ml-dsa-65',
        key: edPrivPem,
        mlDsa65Sign: async (msg) => signMlDsa65ForTest(mlKp.secretKey, msg),
      },
      'enable_hybrid_pq',
    );
    await rotLogger.append({
      requestSha256: '1'.repeat(64),
      questionId: 'q_safe',
      modelTopOption: 'no',
      humanSelectedOption: 'no',
      language: 'en',
      domain: 'operations',
      contextSnippet: 'Hybrid CLI entry after rotation',
      eventKind: 'verdict_audit',
    });
    const combinedEdJson = path.join(dir, 'ed-pubkeys-rot.json');
    await fs.writeFile(combinedEdJson, JSON.stringify({ k1: prePqEdPub, hyb1: edPubPem }), {
      mode: 0o600,
    });
    const ioRot = createBufferIo();
    const rcRot = await runCli(
      [
        'audit-verify',
        '--log',
        rotLogPath,
        '--ed25519-pubkeys',
        combinedEdJson,
        '--mldsa65-pubkeys',
        mlKeysB64Json,
        '--json',
      ],
      ioRot.io,
    );
    assert.equal(rcRot, 0, `Expected pre-PQ -> hybrid rotation CLI verify to pass: ${ioRot.getStdout()} ${ioRot.getStderr()}`);
  });
});
