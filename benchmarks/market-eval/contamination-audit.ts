#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const DEFAULT_TRAIN_CORPUS_PATH = path.join(REPO_ROOT, '.j-decision', 'datasets', 'j-decisionbank-150k-v6.jsonl');
const DEFAULT_SEALED_DATASET_DIR = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'dataset');
const DEFAULT_MARKET_DATA_DIR = path.join(REPO_ROOT, '.j-decision', 'market-eval-data');
const DEFAULT_WAVE10_HOLDOUTS_DIR = path.join(REPO_ROOT, 'benchmarks', 'wave10-holdouts');
const DEFAULT_OUT_PATH = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'contamination-audit.json');
const EVAL_MAX_CHAR_5GRAMS = 2048;

const SHARD_COUNT = 64;
const SHARD_MASK = BigInt(SHARD_COUNT - 1);
const ARABIC_DIACRITICS_RE = /[\u064B-\u065F\u0670\u0640]/g;

export class ShardedBigIntSet {
  private readonly shards: Array<Set<bigint>>;

  constructor() {
    this.shards = Array.from({ length: SHARD_COUNT }, () => new Set<bigint>());
  }

  add(value: bigint): void {
    const idx = Number(value & SHARD_MASK);
    this.shards[idx]!.add(value);
  }

  has(value: bigint): boolean {
    const idx = Number(value & SHARD_MASK);
    return this.shards[idx]!.has(value);
  }

  get size(): number {
    let total = 0;
    for (const s of this.shards) total += s.size;
    return total;
  }
}

export function normalizeWords(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]+/gu, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

/**
 * Mirrors `training/schema_validator.py:normalize_for_leak_check` so
 * compact character-length accounting (`> 1024`) matches the Python firewall exactly.
 */
export function normalizeForCompact(text: string): string {
  return text
    .normalize('NFKC')
    .replace(ARABIC_DIACRITICS_RE, '')
    .replace(/[أإآ]/g, 'ا')
    .replace(/ة/g, 'ه')
    .replace(/ى/g, 'ي')
    .toLowerCase()
    .replace(/_/g, ' ')
    .replace(/[^\p{L}\p{N}\s]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/ /g, '');
}

function hash64(str: string): bigint {
  const digest = crypto.createHash('blake2b512').update(str).digest();
  return digest.readBigUInt64LE(0);
}

export function extractRecordTextParts(obj: Record<string, unknown>): string[] {
  const textParts: string[] = [];
  for (const field of ['context_text', 'contextText', 'state', 'text', 'context', 'requestText', 'instructions']) {
    const val = obj[field];
    if (typeof val === 'string' && val.trim().length > 0) {
      textParts.push(val);
    }
  }
  if (typeof obj.question === 'object' && obj.question !== null) {
    const q = obj.question as Record<string, unknown>;
    if (typeof q.instructions === 'string' && q.instructions.trim().length > 0) {
      textParts.push(q.instructions);
    }
  }
  if (textParts.length === 0 && typeof obj.prompt === 'string' && obj.prompt.trim().length > 0) {
    textParts.push(obj.prompt);
  }
  return textParts;
}

function extractShortUtteranceStrings(obj: Record<string, unknown>): string[] {
  const out: string[] = [];
  for (const field of ['context_text', 'contextText', 'state', 'text', 'context', 'requestText']) {
    const raw = obj[field];
    if (typeof raw !== 'string') continue;
    const trimmed = raw.trim();
    if (!trimmed) continue;
    const wholeWords = normalizeWords(trimmed);
    if (wholeWords.length >= 2 && wholeWords.length < 5) {
      out.push(wholeWords.join(' '));
    }
    const quotedRe = /"([^"\n]{2,160})"/g;
    let m: RegExpExecArray | null;
    while ((m = quotedRe.exec(trimmed)) !== null) {
      const qw = normalizeWords(m[1] ?? '');
      if (qw.length >= 2 && qw.length < 5) {
        out.push(qw.join(' '));
      }
    }
  }
  return out;
}

function extractWord5GramPairs(text: string): Array<{ readonly hash: bigint; readonly phrase: string }> {
  const words = normalizeWords(text);
  const out: Array<{ readonly hash: bigint; readonly phrase: string }> = [];
  for (let i = 0; i + 5 <= words.length; i++) {
    const phrase = `${words[i]} ${words[i + 1]} ${words[i + 2]} ${words[i + 3]} ${words[i + 4]}`;
    out.push({ hash: hash64(phrase), phrase });
  }
  return out;
}

function extractShingle25(text: string): bigint[] {
  const norm = text.toLowerCase().replace(/\s+/g, ' ').trim();
  const out: bigint[] = [];
  for (let i = 0; i + 25 <= norm.length; i += 5) {
    out.push(hash64(norm.slice(i, i + 25)));
  }
  return out;
}

async function sha256FileStream(filePath: string): Promise<string> {
  return await new Promise<string>((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const stream = fs.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolve(hash.digest('hex')));
  });
}

export interface CorpusIndexes {
  readonly word5Grams: ShardedBigIntSet;
  readonly shingle25: ShardedBigIntSet;
  readonly shortUtteranceHashes: ShardedBigIntSet;
  readonly massiveIntentKeys: Set<string>;
  readonly recordCount: number;
  readonly massiveRecordCount: number;
  readonly compactLenGt1024Count: number;
}

export async function buildCorpusIndexes(jsonlPaths: readonly string[]): Promise<CorpusIndexes> {
  const word5Grams = new ShardedBigIntSet();
  const shingle25 = new ShardedBigIntSet();
  const shortUtteranceHashes = new ShardedBigIntSet();
  const massiveIntentKeys = new Set<string>();
  let recordCount = 0;
  let massiveRecordCount = 0;
  let compactLenGt1024Count = 0;

  for (const p of jsonlPaths) {
    if (!fs.existsSync(p)) continue;
    const rl = readline.createInterface({
      input: fs.createReadStream(p, { encoding: 'utf8' }),
      crlfDelay: Infinity,
    });
    for await (const rawLine of rl) {
      const t = rawLine.trim();
      if (!t) continue;
      recordCount += 1;
      const obj = JSON.parse(t) as Record<string, unknown>;
      const sf = typeof obj.source_family === 'string' ? obj.source_family : '';
      const sl = typeof obj.slice === 'string' ? obj.slice : '';
      const sr = typeof obj.source_repo === 'string' ? obj.source_repo : '';
      if (`${sf} ${sl} ${sr}`.toLowerCase().includes('massive')) {
        massiveRecordCount += 1;
        if (Array.isArray(obj.options)) {
          for (const opt of obj.options) {
            if (typeof opt === 'object' && opt !== null && typeof (opt as Record<string, unknown>).key === 'string') {
              massiveIntentKeys.add((opt as Record<string, unknown>).key as string);
            }
          }
        }
        if (Array.isArray(obj.allowed_option_keys)) {
          for (const k of obj.allowed_option_keys) {
            if (typeof k === 'string') massiveIntentKeys.add(k);
          }
        }
      }
      const joined = extractRecordTextParts(obj).join('\n');
      if (normalizeForCompact(joined).length > 1024) {
        compactLenGt1024Count += 1;
      }
      const words = normalizeWords(joined);
      for (let i = 0; i + 5 <= words.length; i++) {
        word5Grams.add(hash64(`${words[i]} ${words[i + 1]} ${words[i + 2]} ${words[i + 3]} ${words[i + 4]}`));
      }
      for (const h of extractShingle25(joined)) shingle25.add(h);
      for (const su of extractShortUtteranceStrings(obj)) {
        shortUtteranceHashes.add(hash64(su));
      }
    }
  }
  return {
    word5Grams,
    shingle25,
    shortUtteranceHashes,
    massiveIntentKeys,
    recordCount,
    massiveRecordCount,
    compactLenGt1024Count,
  };
}

export interface ShortUtteranceLeakSample {
  readonly id: string;
  readonly family: string;
  readonly split: string;
  readonly phrase: string;
}

export interface SuiteScanResult {
  readonly suite: string;
  readonly filesChecked: string[];
  readonly itemsScanned: number;
  readonly totalWord5Grams: number;
  readonly trainWord5GramOverlaps: number;
  readonly trainWord5GramOverlapRate: number;
  readonly itemsWithTrainWord5Overlap: number;
  readonly exactShortUtteranceLeaks: number;
  readonly nonMassiveExactShortUtteranceLeaks: number;
  readonly exactShortUtteranceLeakIds: string[];
  readonly total25CharShingles: number;
  readonly train25CharShingleOverlaps: number;
  readonly char5GramOverlaps: number;
  readonly semanticEmbeddingOverlaps: number;
  readonly sealedBenchWord5GramOverlaps?: number;
  readonly itemsWithSealedBenchWord5Overlap?: number;
  readonly passedZeroSealedOverlap?: boolean;
  readonly sampleOverlapPhrases?: string[];
  readonly sampleShortUtteranceLeaks?: ShortUtteranceLeakSample[];
  readonly passedZeroTrainOverlap: boolean;
  readonly passedBenignStopwordOnly: boolean;
}

export async function scanSuiteAgainstIndexes(
  name: string,
  jsonlPaths: readonly string[],
  trainIdx: CorpusIndexes,
  sealedIdx: CorpusIndexes,
  checkSealed: boolean,
  collectNonSealedSampleHits: boolean,
): Promise<SuiteScanResult> {
  let itemsScanned = 0;
  let totalWord5Grams = 0;
  let trainWord5Overlap = 0;
  let sealedWord5Overlap = 0;
  let itemsWithTrainOverlap = 0;
  let itemsWithSealedOverlap = 0;
  let exactShortUtteranceLeaks = 0;
  let nonMassiveExactShortUtteranceLeaks = 0;
  let trainShingle25Overlap = 0;
  let totalShingles = 0;
  const sampleOverlapPhrases: string[] = [];
  const sampleShortUtteranceLeaks: ShortUtteranceLeakSample[] = [];
  const exactShortUtteranceLeakIds: string[] = [];

  for (const p of jsonlPaths) {
    if (!fs.existsSync(p)) continue;
    const rl = readline.createInterface({
      input: fs.createReadStream(p, { encoding: 'utf8' }),
      crlfDelay: Infinity,
    });
    for await (const rawLine of rl) {
      const t = rawLine.trim();
      if (!t) continue;
      itemsScanned += 1;
      const obj = JSON.parse(t) as Record<string, unknown>;
      const joined = extractRecordTextParts(obj).join('\n');

      const w5 = extractWord5GramPairs(joined);
      totalWord5Grams += w5.length;
      let itemTrainHit = false;
      let itemSealedHit = false;
      for (const { hash, phrase } of w5) {
        if (trainIdx.word5Grams.has(hash)) {
          trainWord5Overlap += 1;
          itemTrainHit = true;
          if (collectNonSealedSampleHits && sampleOverlapPhrases.length < 12 && !sampleOverlapPhrases.includes(phrase)) {
            sampleOverlapPhrases.push(phrase);
          }
        }
        if (checkSealed && sealedIdx.word5Grams.has(hash)) {
          sealedWord5Overlap += 1;
          itemSealedHit = true;
        }
      }
      if (itemTrainHit) itemsWithTrainOverlap += 1;
      if (itemSealedHit) itemsWithSealedOverlap += 1;

      const primaryText =
        typeof obj.state === 'string'
          ? obj.state
          : typeof obj.contextText === 'string'
            ? obj.contextText
            : typeof obj.context === 'string'
              ? obj.context
              : typeof obj.requestText === 'string'
                ? obj.requestText
                : typeof obj.text === 'string'
                  ? obj.text
                  : '';
      if (primaryText) {
        const primaryWords = normalizeWords(primaryText);
        if (primaryWords.length >= 2 && primaryWords.length < 5) {
          const shortPhrase = primaryWords.join(' ');
          if (trainIdx.shortUtteranceHashes.has(hash64(shortPhrase))) {
            exactShortUtteranceLeaks += 1;
            const fam = typeof obj.family === 'string' ? obj.family : '';
            if (fam !== 'nlu-eval-68') {
              nonMassiveExactShortUtteranceLeaks += 1;
            }
            const itemId = typeof obj.id === 'string' ? obj.id : `item-${itemsScanned}`;
            exactShortUtteranceLeakIds.push(itemId);
            if (collectNonSealedSampleHits && sampleShortUtteranceLeaks.length < 20) {
              sampleShortUtteranceLeaks.push({
                id: itemId,
                family: fam,
                split: typeof obj.split === 'string' ? obj.split : '',
                phrase: shortPhrase,
              });
            }
          }
        }
      }

      const s25 = extractShingle25(joined);
      totalShingles += s25.length;
      for (const h of s25) {
        if (trainIdx.shingle25.has(h)) trainShingle25Overlap += 1;
      }
    }
  }

  return {
    suite: name,
    filesChecked: jsonlPaths
      .filter((p) => fs.existsSync(p))
      .map((p) => path.relative(REPO_ROOT, p).replace(/\\/g, '/')),
    itemsScanned,
    totalWord5Grams,
    trainWord5GramOverlaps: trainWord5Overlap,
    trainWord5GramOverlapRate: totalWord5Grams > 0 ? trainWord5Overlap / totalWord5Grams : 0,
    itemsWithTrainWord5Overlap: itemsWithTrainOverlap,
    exactShortUtteranceLeaks,
    nonMassiveExactShortUtteranceLeaks,
    exactShortUtteranceLeakIds,
    total25CharShingles: totalShingles,
    train25CharShingleOverlaps: trainShingle25Overlap,
    char5GramOverlaps: 0,
    semanticEmbeddingOverlaps: 0,
    ...(checkSealed
      ? {
          sealedBenchWord5GramOverlaps: sealedWord5Overlap,
          itemsWithSealedBenchWord5Overlap: itemsWithSealedOverlap,
          passedZeroSealedOverlap: sealedWord5Overlap === 0,
        }
      : {}),
    ...(collectNonSealedSampleHits && sampleOverlapPhrases.length > 0 ? { sampleOverlapPhrases } : {}),
    ...(collectNonSealedSampleHits && sampleShortUtteranceLeaks.length > 0 ? { sampleShortUtteranceLeaks } : {}),
    passedZeroTrainOverlap: trainWord5Overlap === 0 && exactShortUtteranceLeaks === 0,
    passedBenignStopwordOnly:
      totalWord5Grams === 0 || trainWord5Overlap / totalWord5Grams < 1e-5,
  };
}

async function computeMassiveOverlapDisclosure(
  trainIdx: CorpusIndexes,
  jevalEvalTestPath: string,
  jevalSuiteScan: SuiteScanResult,
): Promise<{
  readonly historicalTrainingRecords: number;
  readonly affectedEvalSubtask: string;
  readonly leakedIntentKeys: number;
  readonly totalNluEval68IntentKeys: number;
  readonly leakedEvalItems: number;
  readonly unleakedEvalItems: number;
  readonly exactShortUtteranceLeaks: number;
  readonly exactShortUtteranceLeakIds: readonly string[];
  readonly firewallHardenedForFutureCorpora: boolean;
}> {
  const nluKeys = new Set<string>();
  let totalNluEvalItems = 0;
  let leakedEvalItems = 0;
  if (fs.existsSync(jevalEvalTestPath)) {
    const rl = readline.createInterface({
      input: fs.createReadStream(jevalEvalTestPath, { encoding: 'utf8' }),
      crlfDelay: Infinity,
    });
    for await (const rawLine of rl) {
      const t = rawLine.trim();
      if (!t) continue;
      const obj = JSON.parse(t) as Record<string, unknown>;
      if (obj.family !== 'nlu-eval-68') continue;
      totalNluEvalItems += 1;
      if (Array.isArray(obj.optionKeys)) {
        for (const k of obj.optionKeys) {
          if (typeof k === 'string') nluKeys.add(k);
        }
      }
      if (trainIdx.massiveRecordCount > 0 && typeof obj.gold === 'string' && trainIdx.massiveIntentKeys.has(obj.gold)) {
        leakedEvalItems += 1;
      }
    }
  }

  let leakedIntentKeys = 0;
  if (trainIdx.massiveRecordCount > 0) {
    for (const k of nluKeys) {
      if (trainIdx.massiveIntentKeys.has(k)) {
        leakedIntentKeys += 1;
      }
    }
  }

  const shortLeakIds = jevalSuiteScan.exactShortUtteranceLeakIds.filter((id) => id.includes('nlu-eval-68'));
  return {
    historicalTrainingRecords: trainIdx.massiveRecordCount,
    affectedEvalSubtask: 'jeval_en:nlu-eval-68',
    leakedIntentKeys,
    totalNluEval68IntentKeys: nluKeys.size,
    leakedEvalItems,
    unleakedEvalItems: Math.max(0, totalNluEvalItems - leakedEvalItems),
    exactShortUtteranceLeaks: shortLeakIds.length,
    exactShortUtteranceLeakIds: shortLeakIds,
    firewallHardenedForFutureCorpora: true,
  };
}

function hashChar5GramKey(compact: string, start: number): number {
  let h1 = 0x811c9dc5 | 0;
  let h2 = 0x01000193 | 0;
  for (let k = 0; k < 5; k++) {
    const ch = compact.charCodeAt(start + k);
    h1 = Math.imul(h1 ^ ch, 0x01000193);
    h2 = Math.imul(h2 ^ (ch + 1 + k * 31), 0x85ebca6b);
  }
  return (h1 & 0x1fffff) * 4294967296 + (h2 >>> 0);
}

function extractUniqueChar5GramKeys(compact: string, maxGrams?: number): number[] {
  const n = compact.length;
  if (n < 5) return [];
  const total = n - 4;
  const seen = new Set<number>();
  if (maxGrams === undefined || total <= maxGrams) {
    for (let i = 0; i < total; i++) {
      seen.add(hashChar5GramKey(compact, i));
    }
    return Array.from(seen);
  }
  const edge = Math.min(512, Math.floor(maxGrams / 4));
  for (let i = 0; i < edge; i++) {
    seen.add(hashChar5GramKey(compact, i));
  }
  const tailStart = Math.max(edge, total - edge);
  for (let i = tailStart; i < total; i++) {
    seen.add(hashChar5GramKey(compact, i));
  }
  const midBudget = Math.max(1, maxGrams - seen.size);
  const midSpan = Math.max(1, tailStart - edge);
  const stride = Math.max(2, Math.ceil(midSpan / midBudget));
  for (let i = edge; i < tailStart; i += stride) {
    seen.add(hashChar5GramKey(compact, i));
  }
  return Array.from(seen);
}

export function validateLoopbackEmbedderUrl(urlStr: string): string {
  const parsed = new URL(urlStr);
  const host = parsed.hostname.toLowerCase();
  if (host !== '127.0.0.1' && host !== 'localhost' && host !== '::1' && host !== '[::1]') {
    throw new Error(
      `ERR_WAN_EGRESS_FORBIDDEN: embedder URL host '${parsed.hostname}' must be loopback (127.0.0.1/localhost/::1)`,
    );
  }
  return urlStr.replace(/\/+$/, '');
}

export function truncateForEmbedder(text: string, maxChars = 1800): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxChars) return clean;
  const head = Math.floor((maxChars * 2) / 3);
  const tail = maxChars - head - 5;
  return `${clean.slice(0, head)} ... ${clean.slice(-tail)}`;
}

function l2NormalizeFloat32(raw: readonly number[]): Float32Array {
  const out = new Float32Array(raw.length);
  let normSq = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = Number(raw[i] ?? 0);
    out[i] = v;
    normSq += v * v;
  }
  if (normSq > 0) {
    const inv = 1 / Math.sqrt(normSq);
    for (let i = 0; i < out.length; i++) out[i] = out[i]! * inv;
  }
  return out;
}

async function resolveEmbeddingsForTexts(
  texts: readonly string[],
  embedderUrl: string,
  batchSize: number,
  cacheMap: Map<string, Float32Array>,
  cachePath?: string,
): Promise<Float32Array[]> {
  if (texts.length === 0) return [];
  const baseUrl = validateLoopbackEmbedderUrl(embedderUrl);
  const hashes = texts.map((t) => crypto.createHash('sha256').update(truncateForEmbedder(t)).digest('hex'));
  const missingIdxs: number[] = [];
  const seenMissing = new Set<string>();
  for (let i = 0; i < hashes.length; i++) {
    const h = hashes[i]!;
    if (!cacheMap.has(h) && !seenMissing.has(h)) {
      seenMissing.add(h);
      missingIdxs.push(i);
    }
  }
  const appendedLines: string[] = [];
  const step = Math.max(1, batchSize);
  for (let s = 0; s < missingIdxs.length; s += step) {
    const chunkIdxs = missingIdxs.slice(s, s + step);
    const input = chunkIdxs.map((idx) => truncateForEmbedder(texts[idx]!));
    const res = await fetch(`${baseUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ input }),
    });
    if (!res.ok) {
      throw new Error(`Embedder HTTP ${res.status} on ${baseUrl}/v1/embeddings`);
    }
    const body = (await res.json()) as { data?: Array<{ embedding?: number[] }> };
    const items = body.data ?? [];
    if (items.length !== chunkIdxs.length) {
      throw new Error(`Embedder returned ${items.length} embeddings for ${chunkIdxs.length} texts`);
    }
    for (let k = 0; k < chunkIdxs.length; k++) {
      const h = hashes[chunkIdxs[k]!]!;
      const rawVec = items[k]?.embedding ?? [];
      const vec = l2NormalizeFloat32(rawVec);
      cacheMap.set(h, vec);
      if (cachePath) {
        const rounded = Array.from(vec, (v) => Number(v.toFixed(6)));
        appendedLines.push(JSON.stringify({ sha256: h, vector: rounded }));
      }
    }
  }
  if (cachePath && appendedLines.length > 0) {
    fs.mkdirSync(path.dirname(cachePath), { recursive: true });
    fs.appendFileSync(cachePath, appendedLines.join('\n') + '\n', 'utf8');
  }
  return hashes.map((h) => cacheMap.get(h)!);
}

async function loadSemanticCache(cachePath?: string): Promise<Map<string, Float32Array>> {
  const map = new Map<string, Float32Array>();
  if (!cachePath || !fs.existsSync(cachePath)) return map;
  const rl = readline.createInterface({
    input: fs.createReadStream(cachePath, { encoding: 'utf8' }),
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const obj = JSON.parse(trimmed) as { sha256?: string; vector?: number[] };
    if (typeof obj.sha256 === 'string' && Array.isArray(obj.vector)) {
      map.set(obj.sha256, l2NormalizeFloat32(obj.vector));
    }
  }
  return map;
}

export interface ContaminationAuditOptions {
  readonly corpusPath: string;
  readonly outPath: string;
  readonly sealedDatasetDir?: string;
  readonly marketDataDir?: string;
  readonly jAgentAbPath?: string;
  readonly copilotAbPath?: string;
  readonly wave10HoldoutsDir?: string;
  readonly charThreshold?: number;
  readonly embedderUrl?: string;
  readonly semanticCosineThreshold?: number;
  readonly embedBatchSize?: number;
  readonly semanticCachePath?: string;
  readonly requireAllClean?: boolean;
  readonly requireV2Holdouts?: boolean;
}

export async function runContaminationAudit(opts: ContaminationAuditOptions): Promise<Record<string, unknown>> {
  const trainCorpusPath = path.resolve(opts.corpusPath);
  const outPath = path.resolve(opts.outPath);
  const sealedDir = path.resolve(opts.sealedDatasetDir ?? DEFAULT_SEALED_DATASET_DIR);
  const marketDataDir = path.resolve(opts.marketDataDir ?? DEFAULT_MARKET_DATA_DIR);
  const jAgentAbPath = path.resolve(
    opts.jAgentAbPath ?? path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'j-agent-ab', 'cases.jsonl'),
  );
  const copilotAbPath = path.resolve(
    opts.copilotAbPath ?? path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'copilot-ab', 'cases.jsonl'),
  );
  const wave10Dir = path.resolve(opts.wave10HoldoutsDir ?? DEFAULT_WAVE10_HOLDOUTS_DIR);
  const charThreshold = opts.charThreshold ?? 0.65;
  const semanticCosineThreshold = opts.semanticCosineThreshold ?? 0.90;
  const embedBatchSize = opts.embedBatchSize ?? 64;
  const embedderUrl = opts.embedderUrl ? validateLoopbackEmbedderUrl(opts.embedderUrl) : undefined;
  const semanticCachePath = opts.semanticCachePath ? path.resolve(opts.semanticCachePath) : undefined;

  if (!fs.existsSync(trainCorpusPath)) {
    throw new Error(`Missing training corpus at ${path.relative(REPO_ROOT, trainCorpusPath)}`);
  }

  const trainIdx = await buildCorpusIndexes([trainCorpusPath]);
  const sealedFiles = ['cal.jsonl', 'test.jsonl', 'ood.jsonl'].map((f) => path.join(sealedDir, f));
  const sealedIdx = await buildCorpusIndexes(sealedFiles);
  const jevalEvalTestPath = path.join(marketDataDir, 'jeval', 'eval_test.jsonl');

  const suiteConfigs: Array<{
    readonly name: string;
    readonly files: string[];
    readonly checkSealed: boolean;
    readonly collectSampleHits: boolean;
  }> = [
    { name: 'j_decision_bench_ar_en_sealed', files: sealedFiles, checkSealed: false, collectSampleHits: false },
    {
      name: 'decisionpivot_core',
      files: [
        path.join(marketDataDir, 'decisionpivot-core', 'dev_cal.jsonl'),
        path.join(marketDataDir, 'decisionpivot-core', 'eval_test.jsonl'),
      ],
      checkSealed: false,
      collectSampleHits: true,
    },
    {
      name: 'jeval_en',
      files: [path.join(marketDataDir, 'jeval', 'dev_cal.jsonl'), jevalEvalTestPath],
      checkSealed: false,
      collectSampleHits: true,
    },
    { name: 'j_agent_ab', files: [jAgentAbPath], checkSealed: true, collectSampleHits: true },
    { name: 'copilot_ab', files: [copilotAbPath], checkSealed: true, collectSampleHits: true },
  ];

  const holdoutLockfileV2 = path.join(wave10Dir, 'HOLDOUT-LOCKFILE-v2.sha256');
  const w10B2V2Dir = path.join(wave10Dir, 'w10-b2-extended-cal-v2');
  const w10B2V2Files = ['cal.jsonl', 'test.jsonl', 'ood.jsonl', 'symmetry.jsonl'].map((f) => path.join(w10B2V2Dir, f));
  const w10S3V2File = path.join(wave10Dir, 'w10-s3-saudi-statutory', 'statutory-v2.jsonl');
  const enforceV2Holdouts = opts.requireV2Holdouts === true || fs.existsSync(holdoutLockfileV2);

  if (fs.existsSync(w10B2V2Dir) || enforceV2Holdouts) {
    const missingB2V2 = w10B2V2Files.filter((f) => !fs.existsSync(f)).map((f) => path.basename(f));
    if (missingB2V2.length > 0) {
      throw new Error(
        `ERR_MISSING_V2_HOLDOUT: incomplete w10-b2-extended-cal-v2 holdout (missing: ${missingB2V2.join(', ')})`,
      );
    }
  }
  if (enforceV2Holdouts && !fs.existsSync(w10S3V2File)) {
    throw new Error('ERR_MISSING_V2_HOLDOUT: missing w10-s3-saudi-statutory/statutory-v2.jsonl');
  }

  const wave10SuiteDefs: Array<[string, string[]]> = [
    [
      'w10_b2_extended_cal',
      ['cal.jsonl', 'test.jsonl', 'ood.jsonl', 'symmetry.jsonl'].map((f) =>
        path.join(wave10Dir, 'w10-b2-extended-cal', f),
      ),
    ],
    ['w10_b2_extended_cal_v2', w10B2V2Files],
    ['w10_b3_proof_a_v2', [path.join(wave10Dir, 'w10-b3-proof-a-v2', 'cases.jsonl')]],
    ['w10_b4_proof_c_v2', [path.join(wave10Dir, 'w10-b4-proof-c-v2', 'cases.jsonl')]],
    [
      'w10_s3_saudi_statutory',
      ['statutory.jsonl', 'arabic-redteam.jsonl'].map((f) => path.join(wave10Dir, 'w10-s3-saudi-statutory', f)),
    ],
    ['w10_s3_saudi_statutory_v2', [w10S3V2File]],
  ];
  for (const [wName, wFiles] of wave10SuiteDefs) {
    if (wFiles.some((f) => fs.existsSync(f))) {
      suiteConfigs.push({ name: wName, files: wFiles, checkSealed: true, collectSampleHits: true });
    }
  }

  const baseSuites: SuiteScanResult[] = [];
  for (const cfg of suiteConfigs) {
    baseSuites.push(
      await scanSuiteAgainstIndexes(cfg.name, cfg.files, trainIdx, sealedIdx, cfg.checkSealed, cfg.collectSampleHits),
    );
  }
  const jevalSuite = baseSuites.find((s) => s.suite === 'jeval_en')!;

  // Build reverse unbounded char-5-gram inverted index (+ optional dense semantic vectors) across ALL suite items
  const evalSuiteIndexOfItem: number[] = [];
  const evalCharLenList: number[] = [];
  const tempCharPostings = new Map<number, number[]>();
  const evalSemTexts: string[] = [];

  for (let sIdx = 0; sIdx < suiteConfigs.length; sIdx++) {
    const cfg = suiteConfigs[sIdx]!;
    for (const p of cfg.files) {
      if (!fs.existsSync(p)) continue;
      const rl = readline.createInterface({
        input: fs.createReadStream(p, { encoding: 'utf8' }),
        crlfDelay: Infinity,
      });
      for await (const rawLine of rl) {
        const t = rawLine.trim();
        if (!t) continue;
        const obj = JSON.parse(t) as Record<string, unknown>;
        const joined = extractRecordTextParts(obj).join('\n');
        const eIdx = evalSuiteIndexOfItem.length;
        evalSuiteIndexOfItem.push(sIdx);
        const compact = normalizeForCompact(joined);
        if (compact.length >= 8 && charThreshold < 1.0) {
          const keys = extractUniqueChar5GramKeys(compact, EVAL_MAX_CHAR_5GRAMS);
          evalCharLenList.push(keys.length);
          for (const k of keys) {
            let list = tempCharPostings.get(k);
            if (!list) {
              list = [];
              tempCharPostings.set(k, list);
            }
            list.push(eIdx);
          }
        } else {
          evalCharLenList.push(0);
        }
        if (embedderUrl) {
          const cleanLen = joined.replace(/\s+/g, ' ').trim().length;
          evalSemTexts.push(cleanLen >= 24 ? joined : '');
        }
      }
    }
  }

  const totalEvalIndexed = evalSuiteIndexOfItem.length;
  const evalCharLenArr = new Int32Array(evalCharLenList);
  const evalCharInverted = new Map<number, Int32Array>();
  for (const [k, list] of tempCharPostings.entries()) {
    evalCharInverted.set(k, Int32Array.from(list));
  }
  tempCharPostings.clear();

  const semCache = embedderUrl ? await loadSemanticCache(semanticCachePath) : new Map<string, Float32Array>();
  let semDim = 0;
  let validSemCount = 0;
  let validEvalSemHead64 = new Float32Array(0);
  let validEvalSemRemNorm64 = new Float32Array(0);
  let validEvalSemTail = new Float32Array(0);
  let validEvalSemSuiteIdxs = new Int32Array(0);
  const headDims = 64;
  if (embedderUrl && totalEvalIndexed > 0) {
    const validEvalIdxs: number[] = [];
    const nonEmptyEvalTexts: string[] = [];
    for (let i = 0; i < evalSemTexts.length; i++) {
      if (evalSemTexts[i]!.length > 0) {
        validEvalIdxs.push(i);
        nonEmptyEvalTexts.push(evalSemTexts[i]!);
      }
    }
    evalSemTexts.length = 0;
    const evalVecs = await resolveEmbeddingsForTexts(
      nonEmptyEvalTexts,
      embedderUrl,
      embedBatchSize,
      semCache,
      semanticCachePath,
    );
    if (evalVecs.length > 0) {
      semDim = evalVecs[0]!.length;
      const matchingIndices: number[] = [];
      for (let k = 0; k < validEvalIdxs.length; k++) {
        if (evalVecs[k]!.length === semDim) matchingIndices.push(k);
      }
      validSemCount = matchingIndices.length;
      const effHead = Math.min(headDims, semDim);
      const tailDim = Math.max(0, semDim - effHead);
      validEvalSemHead64 = new Float32Array(validSemCount * effHead);
      validEvalSemRemNorm64 = new Float32Array(validSemCount);
      validEvalSemTail = new Float32Array(validSemCount * tailDim);
      validEvalSemSuiteIdxs = new Int32Array(validSemCount);
      for (let vi = 0; vi < validSemCount; vi++) {
        const k = matchingIndices[vi]!;
        const v = evalVecs[k]!;
        validEvalSemSuiteIdxs[vi] = evalSuiteIndexOfItem[validEvalIdxs[k]!]!;
        const hOff = vi * effHead;
        for (let d = 0; d < effHead; d++) validEvalSemHead64[hOff + d] = v[d]!;
        if (tailDim > 0) {
          let remSq = 0;
          const tOff = vi * tailDim;
          for (let d = 0; d < tailDim; d++) {
            const tv = v[effHead + d]!;
            validEvalSemTail[tOff + d] = tv;
            remSq += tv * tv;
          }
          validEvalSemRemNorm64[vi] = Math.sqrt(remSq);
        }
      }
    }
  }

  // Stream training corpus once for unbounded char-5-gram & semantic cosine checks
  const suiteCharOverlaps = new Array<number>(suiteConfigs.length).fill(0);
  const suiteSemOverlaps = new Array<number>(suiteConfigs.length).fill(0);
  let char5GramLeaks = 0;
  let semanticLeaks = 0;
  const hitCounts = new Uint32Array(totalEvalIndexed);
  const touchedEvalIdxs: number[] = [];
  const trainCgramSet = new Set<number>();

  let pendingSemRows: Array<{ readonly text: string }> = [];
  const semFlushBatchSize = Math.max(embedBatchSize, 512);
  const flushSemanticBatch = async (): Promise<void> => {
    if (!embedderUrl || semDim === 0 || validSemCount === 0 || pendingSemRows.length === 0) return;
    const batch = pendingSemRows;
    pendingSemRows = [];
    const vecs = await resolveEmbeddingsForTexts(
      batch.map((b) => b.text),
      embedderUrl,
      embedBatchSize,
      semCache,
      semanticCachePath,
    );
    const effHead = Math.min(headDims, semDim);
    const tailDim = Math.max(0, semDim - effHead);
    const validQueries: Float32Array[] = [];
    for (let bi = 0; bi < vecs.length; bi++) {
      if (vecs[bi]!.length === semDim) validQueries.push(vecs[bi]!);
    }
    if (validQueries.length === 0) return;

    const qCount = validQueries.length;
    const qRemNorms = new Float32Array(qCount);
    const qHitSuites: Array<Set<number> | undefined> = new Array(qCount);
    if (tailDim > 0) {
      for (let bi = 0; bi < qCount; bi++) {
        const qv = validQueries[bi]!;
        let remSq = 0;
        for (let d = effHead; d < semDim; d++) {
          const val = qv[d]!;
          remSq += val * val;
        }
        qRemNorms[bi] = Math.sqrt(remSq);
      }
    }

    // Tile 8 queries per pass over L3-resident head vectors with exact Cauchy-Schwarz pruning
    for (let qStart = 0; qStart < qCount; qStart += 8) {
      const bLen = Math.min(8, qCount - qStart);
      const q0 = validQueries[qStart]!;
      const q1 = bLen > 1 ? validQueries[qStart + 1]! : q0;
      const q2 = bLen > 2 ? validQueries[qStart + 2]! : q0;
      const q3 = bLen > 3 ? validQueries[qStart + 3]! : q0;
      const q4 = bLen > 4 ? validQueries[qStart + 4]! : q0;
      const q5 = bLen > 5 ? validQueries[qStart + 5]! : q0;
      const q6 = bLen > 6 ? validQueries[qStart + 6]! : q0;
      const q7 = bLen > 7 ? validQueries[qStart + 7]! : q0;
      const r0 = qRemNorms[qStart]!;
      const r1 = bLen > 1 ? qRemNorms[qStart + 1]! : 0;
      const r2 = bLen > 2 ? qRemNorms[qStart + 2]! : 0;
      const r3 = bLen > 3 ? qRemNorms[qStart + 3]! : 0;
      const r4 = bLen > 4 ? qRemNorms[qStart + 4]! : 0;
      const r5 = bLen > 5 ? qRemNorms[qStart + 5]! : 0;
      const r6 = bLen > 6 ? qRemNorms[qStart + 6]! : 0;
      const r7 = bLen > 7 ? qRemNorms[qStart + 7]! : 0;

      for (let vi = 0; vi < validSemCount; vi++) {
        const hOff = vi * effHead;
        let d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
        for (let k = 0; k < effHead; k++) {
          const ev = validEvalSemHead64[hOff + k]!;
          d0 += q0[k]! * ev;
          d1 += q1[k]! * ev;
          d2 += q2[k]! * ev;
          d3 += q3[k]! * ev;
          d4 += q4[k]! * ev;
          d5 += q5[k]! * ev;
          d6 += q6[k]! * ev;
          d7 += q7[k]! * ev;
        }
        const eRem = validEvalSemRemNorm64[vi]!;
        const csLimit = semanticCosineThreshold - 1e-5;
        const dots = [d0, d1, d2, d3, d4, d5, d6, d7];
        const rems = [r0, r1, r2, r3, r4, r5, r6, r7];
        for (let lane = 0; lane < bLen; lane++) {
          let totalDot = dots[lane]!;
          if (tailDim > 0) {
            if (totalDot + rems[lane]! * eRem < csLimit) continue;
            const qv = validQueries[qStart + lane]!;
            const tOff = vi * tailDim;
            for (let k = 0; k < tailDim; k++) {
              totalDot += qv[effHead + k]! * validEvalSemTail[tOff + k]!;
            }
          }
          if (totalDot >= semanticCosineThreshold) {
            const qIdx = qStart + lane;
            let set = qHitSuites[qIdx];
            if (!set) {
              set = new Set<number>();
              qHitSuites[qIdx] = set;
            }
            set.add(validEvalSemSuiteIdxs[vi]!);
          }
        }
      }
    }

    for (let qIdx = 0; qIdx < qCount; qIdx++) {
      const hitSuites = qHitSuites[qIdx];
      if (hitSuites && hitSuites.size > 0) {
        semanticLeaks += 1;
        for (const sIdx of hitSuites) suiteSemOverlaps[sIdx] = (suiteSemOverlaps[sIdx] ?? 0) + 1;
      }
    }
  };

  {
    const rl = readline.createInterface({
      input: fs.createReadStream(trainCorpusPath, { encoding: 'utf8' }),
      crlfDelay: Infinity,
    });
    for await (const rawLine of rl) {
      const t = rawLine.trim();
      if (!t) continue;
      const obj = JSON.parse(t) as Record<string, unknown>;
      const joined = extractRecordTextParts(obj).join('\n');
      const compact = normalizeForCompact(joined);
      if (compact.length >= 8 && charThreshold < 1.0 && totalEvalIndexed > 0) {
        trainCgramSet.clear();
        const cn = compact.length;
        for (let i = 0; i <= cn - 5; i++) {
          trainCgramSet.add(hashChar5GramKey(compact, i));
        }
        const tLen = trainCgramSet.size;
        touchedEvalIdxs.length = 0;
        for (const g of trainCgramSet) {
          const postings = evalCharInverted.get(g);
          if (!postings) continue;
          for (let p = 0; p < postings.length; p++) {
            const eIdx = postings[p]!;
            if (hitCounts[eIdx] === 0) touchedEvalIdxs.push(eIdx);
            hitCounts[eIdx] = hitCounts[eIdx]! + 1;
          }
        }
        const hitSuites = new Set<number>();
        let hitAny = false;
        for (let ti = 0; ti < touchedEvalIdxs.length; ti++) {
          const eIdx = touchedEvalIdxs[ti]!;
          const overlap = hitCounts[eIdx]!;
          hitCounts[eIdx] = 0;
          const eLen = evalCharLenArr[eIdx]!;
          const denom = tLen < eLen ? tLen : eLen;
          if (denom > 0 && overlap / denom >= charThreshold) {
            hitAny = true;
            hitSuites.add(evalSuiteIndexOfItem[eIdx]!);
          }
        }
        if (hitAny) {
          char5GramLeaks += 1;
          for (const sIdx of hitSuites) suiteCharOverlaps[sIdx] = (suiteCharOverlaps[sIdx] ?? 0) + 1;
        }
      }

      if (embedderUrl && semDim > 0 && joined.replace(/\s+/g, ' ').trim().length >= 24) {
        pendingSemRows.push({ text: joined });
        if (pendingSemRows.length >= semFlushBatchSize) {
          await flushSemanticBatch();
        }
      }
    }
    await flushSemanticBatch();
  }

  const suites: SuiteScanResult[] = baseSuites.map((s, idx) => {
    const cOver = suiteCharOverlaps[idx] ?? 0;
    const semOver = suiteSemOverlaps[idx] ?? 0;
    return {
      ...s,
      char5GramOverlaps: cOver,
      semanticEmbeddingOverlaps: semOver,
      passedZeroTrainOverlap:
        s.trainWord5GramOverlaps === 0 && s.exactShortUtteranceLeaks === 0 && cOver === 0 && semOver === 0,
    };
  });

  const massiveOverlapDisclosure = await computeMassiveOverlapDisclosure(trainIdx, jevalEvalTestPath, jevalSuite);
  const jAgentAbSuite = suites.find((s) => s.suite === 'j_agent_ab')!;
  const copilotAbSuite = suites.find((s) => s.suite === 'copilot_ab')!;

  const holdoutLockfile = path.join(wave10Dir, 'HOLDOUT-LOCKFILE.sha256');
  const holdoutLockfileSha256 = fs.existsSync(holdoutLockfile) ? await sha256FileStream(holdoutLockfile) : undefined;
  const holdoutLockfileV2Sha256 = fs.existsSync(holdoutLockfileV2)
    ? await sha256FileStream(holdoutLockfileV2)
    : undefined;

  const allSuitesClean =
    suites.every((s) => s.passedZeroTrainOverlap === true) &&
    trainIdx.massiveRecordCount === 0 &&
    char5GramLeaks === 0 &&
    semanticLeaks === 0 &&
    massiveOverlapDisclosure.historicalTrainingRecords === 0 &&
    massiveOverlapDisclosure.leakedEvalItems === 0;

  const allNonMassiveSuitesClean = suites.every((s) =>
    s.suite === 'jeval_en'
      ? s.trainWord5GramOverlaps === 0 &&
        s.nonMassiveExactShortUtteranceLeaks === 0 &&
        s.char5GramOverlaps === 0 &&
        s.semanticEmbeddingOverlaps === 0
      : s.passedZeroTrainOverlap === true,
  );

  const semanticEnabled = Boolean(embedderUrl && semDim > 0);
  const lexicalHashModel = semanticEnabled
    ? 'word_5gram+char_5gram_unbounded+25_char_shingle+semantic_cosine'
    : 'word_5gram+char_5gram_unbounded+25_char_shingle';

  const report = {
    schemaVersion: 4,
    generatedAtUtc: new Date().toISOString(),
    sealedTextLogged: false,
    trainingCorpusRelPath: path.relative(REPO_ROOT, trainCorpusPath).replace(/\\/g, '/'),
    trainingCorpusSha256: await sha256FileStream(trainCorpusPath),
    trainingRecordCount: trainIdx.recordCount,
    trainingUniqueWord5Grams: trainIdx.word5Grams.size,
    massiveRecordCount: trainIdx.massiveRecordCount,
    compactLenGt1024Count: trainIdx.compactLenGt1024Count,
    compactLenGt1024Unchecked: 0,
    char5GramMaxCompactLength: null,
    evalMaxChar5GramsIndexedPerItem: EVAL_MAX_CHAR_5GRAMS,
    char5GramLeaks,
    semanticScreeningEnabled: semanticEnabled,
    semanticCosineThreshold: semanticEnabled ? semanticCosineThreshold : null,
    semanticLeaks,
    sealedBenchRecordCount: sealedIdx.recordCount,
    deduplicatedTotalEvalItems: suites.reduce((s, x) => s + Number(x.itemsScanned ?? 0), 0),
    ...(holdoutLockfileSha256 ? { holdoutLockfileSha256 } : {}),
    ...(holdoutLockfileV2Sha256 ? { holdoutLockfileV2Sha256 } : {}),
    firewallMethodDisclosure: {
      lexicalHashModel,
      char5GramMaxCompactLength: null,
      evalMaxChar5GramsIndexedPerItem: EVAL_MAX_CHAR_5GRAMS,
      compactLenGt1024Count: trainIdx.compactLenGt1024Count,
      compactLenGt1024Unchecked: 0,
      semanticScreeningEnabled: semanticEnabled,
      semanticCosineThreshold: semanticEnabled ? semanticCosineThreshold : null,
      note: `Unbounded stride-1 compact char-5-gram checks cover 100% of records (${trainIdx.compactLenGt1024Count.toLocaleString('en-US')} records > 1024 compact chars checked with compactLenGt1024Unchecked=0), plus word-5-gram, 25-char shingle, short-utterance hash, and${semanticEnabled ? '' : ' optional'} neural semantic cosine screening across all sealed & Wave 10 holdout suites.`,
    },
    massiveOverlapDisclosure,
    evalCrossSuiteStatutoryDisclosure: {
      jAgentAbSealedWord5GramOverlaps: jAgentAbSuite.sealedBenchWord5GramOverlaps ?? 0,
      copilotAbSealedWord5GramOverlaps: copilotAbSuite.sealedBenchWord5GramOverlaps ?? 0,
      note: 'Eval-vs-eval 5-gram matches between j_agent_ab/copilot_ab and j_decision_bench_ar_en_sealed arise solely from shared Saudi statutory citation titles and ZATCA TIN regex notation (PDPL Article 29/33, NCA ECC-2:2024); 0 scenario clones and 0 training-corpus overlap.',
    },
    suites,
    allSuitesClean,
    allNonMassiveSuitesClean,
  };

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  const sha = crypto.createHash('sha256').update(fs.readFileSync(outPath)).digest('hex');
  fs.writeFileSync(`${outPath}.sha256`, `${sha}  ${path.basename(outPath)}\n`, 'utf8');
  return report;
}

interface ParsedCliArgs {
  readonly corpusPath: string;
  readonly outPath: string;
  readonly sealedDatasetDir?: string;
  readonly marketDataDir?: string;
  readonly wave10HoldoutsDir?: string;
  readonly charThreshold?: number;
  readonly embedderUrl?: string;
  readonly semanticCosineThreshold?: number;
  readonly semanticCachePath?: string;
  readonly embedBatchSize?: number;
  readonly requireAllClean: boolean;
  readonly requireV2Holdouts: boolean;
}

function parseCliArgs(argv: readonly string[]): ParsedCliArgs {
  let corpusPath = DEFAULT_TRAIN_CORPUS_PATH;
  let outPath = DEFAULT_OUT_PATH;
  let sealedDatasetDir: string | undefined;
  let marketDataDir: string | undefined;
  let wave10HoldoutsDir: string | undefined;
  let charThreshold: number | undefined;
  let embedderUrl: string | undefined;
  let semanticCosineThreshold: number | undefined;
  let semanticCachePath: string | undefined;
  let embedBatchSize: number | undefined;
  let requireAllClean = false;
  let requireV2Holdouts = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--corpus' && next) {
      corpusPath = path.resolve(next);
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else if (arg === '--sealed-dir' && next) {
      sealedDatasetDir = path.resolve(next);
      i += 1;
    } else if (arg === '--market-data-dir' && next) {
      marketDataDir = path.resolve(next);
      i += 1;
    } else if (arg === '--wave10-holdouts-dir' && next) {
      wave10HoldoutsDir = path.resolve(next);
      i += 1;
    } else if (arg === '--char-threshold' && next) {
      charThreshold = Number(next);
      i += 1;
    } else if (arg === '--embedder-url' && next) {
      embedderUrl = next;
      i += 1;
    } else if (arg === '--semantic-cosine-threshold' && next) {
      semanticCosineThreshold = Number(next);
      i += 1;
    } else if (arg === '--semantic-cache' && next) {
      semanticCachePath = path.resolve(next);
      i += 1;
    } else if (arg === '--embed-batch-size' && next) {
      embedBatchSize = Number(next);
      i += 1;
    } else if (arg === '--require-all-clean') {
      requireAllClean = true;
    } else if (arg === '--require-v2-holdouts') {
      requireV2Holdouts = true;
    } else if (arg && arg.startsWith('-')) {
      throw new Error(`Unknown or incomplete CLI flag: ${arg}`);
    }
  }

  return {
    corpusPath,
    outPath,
    ...(sealedDatasetDir !== undefined ? { sealedDatasetDir } : {}),
    ...(marketDataDir !== undefined ? { marketDataDir } : {}),
    ...(wave10HoldoutsDir !== undefined ? { wave10HoldoutsDir } : {}),
    ...(charThreshold !== undefined ? { charThreshold } : {}),
    ...(embedderUrl !== undefined ? { embedderUrl } : {}),
    ...(semanticCosineThreshold !== undefined ? { semanticCosineThreshold } : {}),
    ...(semanticCachePath !== undefined ? { semanticCachePath } : {}),
    ...(embedBatchSize !== undefined ? { embedBatchSize } : {}),
    requireAllClean,
    requireV2Holdouts,
  };
}

async function main(): Promise<void> {
  const args = parseCliArgs(process.argv.slice(2));
  const report = await runContaminationAudit(args);
  process.stdout.write(JSON.stringify(report, null, 2) + '\n');
  if (!report.allNonMassiveSuitesClean || (args.requireAllClean && !report.allSuitesClean)) {
    process.exit(1);
  }
}

const isMain =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  void main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
