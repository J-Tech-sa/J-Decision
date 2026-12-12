// SPDX-License-Identifier: Apache-2.0
/**
 * Zero-dependency pure TypeScript NIST FIPS 204 ML-DSA-65 (Security Category 3)
 * offline cryptographic verifier over Node native SHAKE128/SHAKE256 XOF.
 *
 * Exact FIPS 204 ML-DSA-65 parameters:
 * - q = 8380417, n = 256, zeta = 1753, d = 13, tau = 49, lambda = 192 (cTilde = 48 B)
 * - gamma1 = 524288 (2^19), gamma2 = 261888 ((q - 1) / 32), (k, l) = (6, 5), beta = 196, omega = 55
 * - Exact serialized sizes: pk = 1,952 B, sig = 3,309 B
 */

import crypto from 'node:crypto';

export const ML_DSA_65_PUBLIC_KEY_BYTES = 1952 as const;
export const ML_DSA_65_SIGNATURE_BYTES = 3309 as const;

export const ML_DSA_65_PARAMS = Object.freeze({
  algorithm: 'ML-DSA-65' as const,
  fipsStandard: 'NIST FIPS 204' as const,
  q: 8380417,
  n: 256,
  zeta: 1753,
  d: 13,
  tau: 49,
  lambda: 192,
  cTildeBytes: 48,
  gamma1: 524288,
  gamma2: 261888,
  k: 6,
  l: 5,
  eta: 4,
  beta: 196,
  omega: 55,
  publicKeyBytes: ML_DSA_65_PUBLIC_KEY_BYTES,
  signatureBytes: ML_DSA_65_SIGNATURE_BYTES,
});

const Q = ML_DSA_65_PARAMS.q;
const N = ML_DSA_65_PARAMS.n;
const ZETA = ML_DSA_65_PARAMS.zeta;
const D = ML_DSA_65_PARAMS.d;
const TAU = ML_DSA_65_PARAMS.tau;
const C_TILDE_BYTES = ML_DSA_65_PARAMS.cTildeBytes;
const GAMMA1 = ML_DSA_65_PARAMS.gamma1;
const GAMMA2 = ML_DSA_65_PARAMS.gamma2;
const K = ML_DSA_65_PARAMS.k;
const L = ML_DSA_65_PARAMS.l;
const BETA = ML_DSA_65_PARAMS.beta;
const OMEGA = ML_DSA_65_PARAMS.omega;
const TWO_D = 1 << D;
const Q_HALF = (Q - 1) >> 1;
const M_HIGHBITS = (Q - 1) / (2 * GAMMA2);
const INV_N_MOD_Q = 8347681;

export interface MlDsa65VerifyOptions {
  readonly context?: Uint8Array | string | undefined;
}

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
    if ((e & 1) === 1) {
      result = (result * b) % Q;
    }
    b = (b * b) % Q;
    e >>= 1;
  }
  return result;
}

function bitRev8(x: number): number {
  let r = 0;
  for (let i = 0; i < 8; i += 1) {
    r = (r << 1) | ((x >> i) & 1);
  }
  return r;
}

const ZETAS = (() => {
  const arr = new Int32Array(N);
  for (let i = 0; i < N; i += 1) {
    arr[i] = powModQ(ZETA, bitRev8(i));
  }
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
  for (const c of chunks) {
    total += c.length;
  }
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
  for (let i = 0; i < N; i += 1) {
    a[i] = modQ(w[i]!);
  }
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
  for (let i = 0; i < N; i += 1) {
    a[i] = modQ(wHat[i]!);
  }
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
  for (let j = 0; j < N; j += 1) {
    a[j] = (INV_N_MOD_Q * a[j]!) % Q;
  }
  return a;
}

function multiplyNttPoly(a: Int32Array, b: Int32Array): Int32Array {
  const out = new Int32Array(N);
  for (let i = 0; i < N; i += 1) {
    out[i] = (a[i]! * b[i]!) % Q;
  }
  return out;
}

function normInfPoly(p: Int32Array): number {
  let maxAbs = 0;
  for (let i = 0; i < N; i += 1) {
    const v = Math.abs(centerModQ(p[i]!));
    if (v > maxAbs) {
      maxAbs = v;
    }
  }
  return maxAbs;
}

function normInfVec(vec: readonly Int32Array[]): number {
  let maxAbs = 0;
  for (const p of vec) {
    const v = normInfPoly(p);
    if (v > maxAbs) {
      maxAbs = v;
    }
  }
  return maxAbs;
}

function decompose(r: number): { readonly r1: number; readonly r0: number } {
  const rPlus = modQ(r);
  const twoGamma2 = 2 * GAMMA2;
  let r0 = rPlus % twoGamma2;
  if (r0 > GAMMA2) {
    r0 -= twoGamma2;
  }
  if (rPlus - r0 === Q - 1) {
    return { r1: 0, r0: r0 - 1 };
  }
  const r1 = (rPlus - r0) / twoGamma2;
  return { r1, r0 };
}

function useHint(h: number, r: number): number {
  const { r1, r0 } = decompose(r);
  if (h === 1) {
    if (r0 > 0) {
      return (r1 + 1) % M_HIGHBITS;
    }
    return (r1 - 1 + M_HIGHBITS) % M_HIGHBITS;
  }
  return r1;
}

function packBits(vals: Int32Array, bitWidth: number, out: Uint8Array, outOffset: number): void {
  const mask = (1 << bitWidth) - 1;
  let bitBuf = 0;
  let bitCount = 0;
  let idx = outOffset;
  for (let i = 0; i < N; i += 1) {
    bitBuf |= (vals[i]! & mask) << bitCount;
    bitCount += bitWidth;
    while (bitCount >= 8) {
      out[idx] = bitBuf & 0xff;
      idx += 1;
      bitBuf >>>= 8;
      bitCount -= 8;
    }
  }
}

function unpackBits(src: Uint8Array, srcOffset: number, bitWidth: number): Int32Array {
  const out = new Int32Array(N);
  const mask = (1 << bitWidth) - 1;
  let bitBuf = 0;
  let bitCount = 0;
  let idx = srcOffset;
  for (let i = 0; i < N; i += 1) {
    while (bitCount < bitWidth) {
      bitBuf |= (src[idx] ?? 0) << bitCount;
      idx += 1;
      bitCount += 8;
    }
    out[i] = bitBuf & mask;
    bitBuf >>>= bitWidth;
    bitCount -= bitWidth;
  }
  return out;
}

function rejNttPoly(rhoPrime: Uint8Array): Int32Array {
  const coeffs = new Int32Array(N);
  for (let outLen = 1008; outLen <= 4032; outLen *= 2) {
    const stream = shake128(rhoPrime, outLen);
    let j = 0;
    for (let pos = 0; pos + 2 < stream.length && j < N; pos += 3) {
      const b0 = stream[pos]!;
      const b1 = stream[pos + 1]!;
      const b2 = stream[pos + 2]! & 0x7f;
      const val = b0 | (b1 << 8) | (b2 << 16);
      if (val < Q) {
        coeffs[j] = val;
        j += 1;
      }
    }
    if (j === N) {
      return coeffs;
    }
  }
  throw new Error('ERR_MLDSA65_REJ_NTT_EXHAUSTED');
}

function expandA(rho: Uint8Array): Int32Array[][] {
  const matrix: Int32Array[][] = [];
  const seedBuf = new Uint8Array(34);
  seedBuf.set(rho, 0);
  for (let r = 0; r < K; r += 1) {
    const row: Int32Array[] = [];
    for (let s = 0; s < L; s += 1) {
      seedBuf[32] = s;
      seedBuf[33] = r;
      row.push(rejNttPoly(seedBuf));
    }
    matrix.push(row);
  }
  return matrix;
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
        const candidate = stream[pos]!;
        pos += 1;
        if (candidate <= i) {
          j = candidate;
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
    if (ok) {
      return c;
    }
  }
  throw new Error('ERR_MLDSA65_SAMPLE_IN_BALL_EXHAUSTED');
}

function w1Encode(w1: readonly Int32Array[]): Uint8Array {
  const out = new Uint8Array(K * 128);
  for (let i = 0; i < K; i += 1) {
    packBits(w1[i]!, 4, out, i * 128);
  }
  return out;
}

function pkDecode(pk: Uint8Array): { readonly rho: Uint8Array; readonly t1: Int32Array[] } {
  if (pk.length !== ML_DSA_65_PUBLIC_KEY_BYTES) {
    throw new Error(
      `ERR_MLDSA65_INVALID_PK_LENGTH: expected ${ML_DSA_65_PUBLIC_KEY_BYTES}, got ${pk.length}`,
    );
  }
  const rho = pk.slice(0, 32);
  const t1: Int32Array[] = [];
  for (let i = 0; i < K; i += 1) {
    t1.push(unpackBits(pk, 32 + i * 320, 10));
  }
  return { rho, t1 };
}

function hintBitUnpack(y: Uint8Array): Uint8Array[] | null {
  if (y.length !== OMEGA + K) {
    return null;
  }
  const h: Uint8Array[] = Array.from({ length: K }, () => new Uint8Array(N));
  let index = 0;
  for (let i = 0; i < K; i += 1) {
    const limit = y[OMEGA + i]!;
    if (limit < index || limit > OMEGA) {
      return null;
    }
    const first = index;
    while (index < limit) {
      const coeffIdx = y[index]!;
      if (index > first && y[index - 1]! >= coeffIdx) {
        return null;
      }
      h[i]![coeffIdx] = 1;
      index += 1;
    }
  }
  for (let i = index; i < OMEGA; i += 1) {
    if (y[i] !== 0) {
      return null;
    }
  }
  return h;
}

function sigDecode(sig: Uint8Array): {
  readonly cTilde: Uint8Array;
  readonly z: Int32Array[];
  readonly h: Uint8Array[] | null;
} {
  const cTilde = sig.slice(0, C_TILDE_BYTES);
  let offset = C_TILDE_BYTES;
  const z: Int32Array[] = [];
  for (let i = 0; i < L; i += 1) {
    const raw = unpackBits(sig, offset, 20);
    const poly = new Int32Array(N);
    for (let j = 0; j < N; j += 1) {
      poly[j] = modQ(GAMMA1 - raw[j]!);
    }
    z.push(poly);
    offset += 640;
  }
  const h = hintBitUnpack(sig.slice(offset, offset + OMEGA + K));
  return { cTilde, z, h };
}

function encodeMlDsaContextPrefix(context?: Uint8Array | string): Uint8Array {
  if (context === undefined) {
    return new Uint8Array(0);
  }
  const ctxBytes = typeof context === 'string' ? Buffer.from(context, 'utf8') : context;
  if (ctxBytes.length > 255) {
    throw new Error(
      `ERR_MLDSA65_CONTEXT_TOO_LONG: context length ${ctxBytes.length} exceeds 255 bytes`,
    );
  }
  return ctxBytes;
}

/**
 * Formats Pure ML-DSA domain message `M' = 0x00 || len(ctx) || ctx || M` per NIST FIPS 204 Algorithm 3.
 */
export function buildMlDsaPureDomainMessage(
  message: Uint8Array,
  context?: Uint8Array | string,
): Uint8Array {
  const ctxBytes = encodeMlDsaContextPrefix(context);
  const out = new Uint8Array(2 + ctxBytes.length + message.length);
  out[0] = 0x00;
  out[1] = ctxBytes.length;
  out.set(ctxBytes, 2);
  out.set(message, 2 + ctxBytes.length);
  return out;
}

/**
 * Core NIST FIPS 204 Algorithm 8 verification given precomputed `mu` (64 bytes).
 */
export function mlDsa65VerifyFromMu(
  publicKey: Uint8Array,
  mu: Uint8Array,
  signature: Uint8Array,
): boolean {
  if (
    !(publicKey instanceof Uint8Array) ||
    !(mu instanceof Uint8Array) ||
    !(signature instanceof Uint8Array) ||
    publicKey.length !== ML_DSA_65_PUBLIC_KEY_BYTES ||
    mu.length !== 64 ||
    signature.length !== ML_DSA_65_SIGNATURE_BYTES
  ) {
    return false;
  }

  try {
    const { rho, t1 } = pkDecode(publicKey);
    const { cTilde, z, h } = sigDecode(signature);
    if (h === null) {
      return false;
    }
    if (normInfVec(z) >= GAMMA1 - BETA) {
      return false;
    }

    const aHat = expandA(rho);
    const c = sampleInBall(cTilde);
    const cHat = ntt(c);
    const zHat = z.map((zi) => ntt(zi));

    const t1ScaledHat = t1.map((t1i) => {
      const scaled = new Int32Array(N);
      for (let j = 0; j < N; j += 1) {
        scaled[j] = (t1i[j]! * TWO_D) % Q;
      }
      return ntt(scaled);
    });

    const w1Prime: Int32Array[] = [];
    for (let r = 0; r < K; r += 1) {
      const acc = new Int32Array(N);
      const row = aHat[r]!;
      for (let s = 0; s < L; s += 1) {
        const prod = multiplyNttPoly(row[s]!, zHat[s]!);
        for (let j = 0; j < N; j += 1) {
          acc[j] = modQ(acc[j]! + prod[j]!);
        }
      }
      const cT1 = multiplyNttPoly(cHat, t1ScaledHat[r]!);
      for (let j = 0; j < N; j += 1) {
        acc[j] = modQ(acc[j]! - cT1[j]!);
      }
      const wApprox = invNtt(acc);
      const w1r = new Int32Array(N);
      const hr = h[r]!;
      for (let j = 0; j < N; j += 1) {
        w1r[j] = useHint(hr[j]!, wApprox[j]!);
      }
      w1Prime.push(w1r);
    }

    const cTildePrime = shake256(concatBytes(mu, w1Encode(w1Prime)), C_TILDE_BYTES);
    return crypto.timingSafeEqual(cTilde, cTildePrime);
  } catch {
    return false;
  }
}

/**
 * NIST FIPS 204 Algorithm 8: `ML-DSA.Verify_internal(pk, M', sigma)`
 * over pre-formatted `M'` without adding `0x00 || len(ctx) || ctx`.
 */
export function mlDsa65VerifyInternal(
  publicKey: Uint8Array,
  mPrime: Uint8Array,
  signature: Uint8Array,
): boolean {
  if (
    !(publicKey instanceof Uint8Array) ||
    !(mPrime instanceof Uint8Array) ||
    !(signature instanceof Uint8Array) ||
    publicKey.length !== ML_DSA_65_PUBLIC_KEY_BYTES ||
    signature.length !== ML_DSA_65_SIGNATURE_BYTES
  ) {
    return false;
  }
  const tr = shake256(publicKey, 64);
  const mu = shake256(concatBytes(tr, mPrime), 64);
  return mlDsa65VerifyFromMu(publicKey, mu, signature);
}

/**
 * NIST FIPS 204 Algorithm 3: Pure `ML-DSA-65` offline verification (`M' = 0x00 || len(ctx) || ctx || M`).
 */
export function verifyMlDsa65(
  publicKey: Uint8Array,
  message: Uint8Array,
  signature: Uint8Array,
  options?: MlDsa65VerifyOptions,
): boolean {
  if (!(message instanceof Uint8Array)) {
    return false;
  }
  let mPrime: Uint8Array;
  try {
    mPrime = buildMlDsaPureDomainMessage(message, options?.context);
  } catch {
    return false;
  }
  return mlDsa65VerifyInternal(publicKey, mPrime, signature);
}
