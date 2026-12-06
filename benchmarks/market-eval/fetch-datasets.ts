#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { QuestionSpec } from '../../packages/core/dist/index.js';
import type { ExternalDecisionItem, JevalSubtrack } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const DATA_DIR = path.join(REPO_ROOT, '.j-decision', 'market-eval-data');
const MANIFEST_PATH = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'splits-manifest.json');

const DECISIONPIVOT_COMMIT = '3e3854f18f7aa27c9f9140a2ce35bd1dd470e02a';
const DECISIONPIVOT_CORE_FAMILIES = [
  'answerable_facts',
  'clause_change',
  'dep_resolve',
  'filter_match',
  'ledger_reconcile',
  'log_count_check',
  'perm_inherit',
  'policy_case',
  'record_rule',
  'sched_conflict',
  'state_goal',
  'toolcall_valid',
  'triage_order',
] as const;

const JEVAL_COMMIT = '5d0253c34cf5e371b3ae99c21f0a7170d7289f63';

// Chinese subtasks excluded strictly per Wave 2.7C protocol (JEVal English Localized-Decision Subset ONLY)
const JEVAL_EXCLUDED_SUBTASKS = new Set([
  'ceval',
  'cmb',
  'cmexam',
  'cmmlu',
  'disc-law-multi',
  'disc-law-single',
  'longbench-lsht',
  'longbench-retrieval-zh',
  'med-qa',
]);

// Context / Evidence-Grounded vs Latent Specialist-Knowledge classification over JEVal EN subtasks
const JEVAL_EVIDENCE_GROUNDED_SUBTASKS = new Set([
  'agentharm',
  'boolq',
  'cuad',
  'decider',
  'fever',
  'financebench-yes-no',
  'finqa-yes-no',
  'halueval-dialogue',
  'halueval-general',
  'halueval-qa',
  'halueval-summarization',
  'helmet',
  'jevbench',
  'jevforge',
  'lex-glue-case-hold',
  'lex-glue-ecthr-a',
  'lex-glue-ecthr-b',
  'lex-glue-ledgar',
  'lex-glue-scotus',
  'lex-glue-unfair-tos',
  'longbench-retrieval-en',
  'longbench-retrieval-en-e',
  'longbench-trec',
  'longbench-trec-e',
  'nlu-eval-68',
  'prism-alignment',
  'prism-alignment-score',
  'scifact',
]);

const CJK_REGEX = /[\u4e00-\u9fff\u3400-\u4dbf]/;

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function deterministicShuffle<T>(arr: readonly T[], seed: number): T[] {
  const out = arr.slice();
  const rng = mulberry32(seed);
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = out[i]!;
    out[i] = out[j]!;
    out[j] = tmp;
  }
  return out;
}

function sha256File(filePath: string): string {
  return crypto.createHash('sha256').update(fs.readFileSync(filePath)).digest('hex');
}

async function downloadFileIfMissing(url: string, destPath: string): Promise<void> {
  if (fs.existsSync(destPath) && fs.statSync(destPath).size > 0) {
    return;
  }
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Download failed (${res.status}) for ${url}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(destPath, buf);
}

function convertRawQuestionToSpec(rawQ: {
  type: string;
  instructions: string;
  criteria?: Record<string, string> | string[];
}): { question: QuestionSpec; optionKeys: string[]; isScoreFromArray: boolean } {
  if (rawQ.type === 'noul') {
    return {
      question: { type: 'noul', instructions: rawQ.instructions },
      optionKeys: ['yes', 'no'],
      isScoreFromArray: false,
    };
  }
  if (rawQ.type === 'score' || Array.isArray(rawQ.criteria)) {
    const arr = Array.isArray(rawQ.criteria)
      ? rawQ.criteria
      : Object.values(rawQ.criteria ?? {});
    const levels = arr.map((_, idx) => idx);
    const levelDescriptions: Record<string, string> = {};
    for (let idx = 0; idx < arr.length; idx++) {
      levelDescriptions[String(idx)] = String(arr[idx] ?? `Level ${idx}`);
    }
    return {
      question: {
        type: 'score',
        instructions: rawQ.instructions,
        levels,
        levelDescriptions,
      },
      optionKeys: levels.map(String),
      isScoreFromArray: true,
    };
  }
  const options = (rawQ.criteria ?? {}) as Record<string, string>;
  const optionKeys = Object.keys(options);
  return {
    question: {
      type: 'choice',
      instructions: rawQ.instructions,
      options,
    },
    optionKeys,
    isScoreFromArray: false,
  };
}

async function fetchAndSplitDecisionPivotCore(): Promise<{
  readonly totalItems: number;
  readonly devCalCount: number;
  readonly evalTestCount: number;
  readonly phase0Groups: number;
  readonly phase0Items: number;
  readonly familyFilesSha256: Record<string, string>;
}> {
  const dpDir = path.join(DATA_DIR, 'decisionpivot-core');
  fs.mkdirSync(dpDir, { recursive: true });

  const devCalItems: ExternalDecisionItem[] = [];
  const evalTestItems: ExternalDecisionItem[] = [];
  const familyTestGroups = new Map<string, string[]>();
  const familyFilesSha256: Record<string, string> = {};

  for (let fIdx = 0; fIdx < DECISIONPIVOT_CORE_FAMILIES.length; fIdx++) {
    const family = DECISIONPIVOT_CORE_FAMILIES[fIdx]!;
    const rawItemsPath = path.join(dpDir, `${family}.items.jsonl`);
    const url = `https://huggingface.co/datasets/startlux-models/DecisionPivot/raw/${DECISIONPIVOT_COMMIT}/tasks/${family}/items.jsonl`;
    await downloadFileIfMissing(url, rawItemsPath);
    familyFilesSha256[family] = sha256File(rawItemsPath);

    const lines = fs
      .readFileSync(rawItemsPath, 'utf8')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);

    const byGroup = new Map<string, ExternalDecisionItem[]>();
    for (const line of lines) {
      const rec = JSON.parse(line) as {
        id: string;
        state: string | Record<string, unknown>;
        questions: Record<string, { type: string; instructions: string; criteria?: Record<string, string> | string[] }>;
        gold: string | number | null;
        group: string | null;
        meta?: Record<string, unknown>;
      };
      const qId = Object.keys(rec.questions)[0] ?? 'q';
      const rawQ = rec.questions[qId]!;
      const conv = convertRawQuestionToSpec(rawQ);
      const stateStr = typeof rec.state === 'string' ? rec.state : JSON.stringify(rec.state, null, 2);
      const goldStr = String(rec.gold ?? '');
      if (!conv.optionKeys.includes(goldStr)) {
        throw new Error(`DecisionPivot item ${rec.id} gold="${goldStr}" missing from options [${conv.optionKeys.join(', ')}]`);
      }
      const groupId = rec.group ?? rec.id;
      const item: ExternalDecisionItem = {
        id: rec.id,
        suite: 'decisionpivot_core',
        split: 'eval_test',
        family,
        language: 'en',
        groupId,
        state: stateStr,
        questionId: qId,
        question: conv.question,
        optionKeys: conv.optionKeys,
        gold: goldStr,
        ...(rec.meta !== undefined ? { meta: rec.meta } : {}),
      };
      const arr = byGroup.get(groupId) ?? [];
      arr.push(item);
      byGroup.set(groupId, arr);
    }

    const groupIds = deterministicShuffle(Array.from(byGroup.keys()).sort(), 0x4a443237 + fIdx);
    const devGroupTarget = Math.round(groupIds.length * 0.25);
    const testGroupsForFamily: string[] = [];

    for (let gIdx = 0; gIdx < groupIds.length; gIdx++) {
      const gid = groupIds[gIdx]!;
      const members = byGroup.get(gid)!;
      const targetSplit = gIdx < devGroupTarget ? 'dev_cal' : 'eval_test';
      for (const m of members) {
        const dated = { ...m, split: targetSplit as 'dev_cal' | 'eval_test' };
        if (targetSplit === 'dev_cal') {
          devCalItems.push(dated);
        } else {
          evalTestItems.push(dated);
        }
      }
      if (targetSplit === 'eval_test') {
        testGroupsForFamily.push(gid);
      }
    }
    familyTestGroups.set(family, testGroupsForFamily);
  }

  // Select first 500 contrast groups stratified round-robin across the 13 families from eval_test
  const phase0GroupSet = new Set<string>();
  let roundIdx = 0;
  while (phase0GroupSet.size < 500) {
    let addedInRound = false;
    for (const family of DECISIONPIVOT_CORE_FAMILIES) {
      if (phase0GroupSet.size >= 500) break;
      const list = familyTestGroups.get(family) ?? [];
      const gid = list[roundIdx];
      if (gid !== undefined) {
        phase0GroupSet.add(gid);
        addedInRound = true;
      }
    }
    if (!addedInRound) break;
    roundIdx += 1;
  }

  const phase0Items = evalTestItems
    .filter((it) => it.groupId && phase0GroupSet.has(it.groupId))
    .map((it) => ({ ...it, split: 'phase0_pilot' as const }));

  fs.writeFileSync(
    path.join(dpDir, 'dev_cal.jsonl'),
    devCalItems.map((x) => JSON.stringify(x)).join('\n') + '\n',
    'utf8',
  );
  fs.writeFileSync(
    path.join(dpDir, 'eval_test.jsonl'),
    evalTestItems.map((x) => JSON.stringify(x)).join('\n') + '\n',
    'utf8',
  );
  fs.writeFileSync(
    path.join(dpDir, 'phase0_pilot.jsonl'),
    phase0Items.map((x) => JSON.stringify(x)).join('\n') + '\n',
    'utf8',
  );

  return {
    totalItems: devCalItems.length + evalTestItems.length,
    devCalCount: devCalItems.length,
    evalTestCount: evalTestItems.length,
    phase0Groups: phase0GroupSet.size,
    phase0Items: phase0Items.length,
    familyFilesSha256,
  };
}

async function fetchAndSplitJevalEn(): Promise<{
  readonly parquetSha256: string;
  readonly rawTotalRows: number;
  readonly excludedZhAndNonEnRows: number;
  readonly excludedMultiTurnRows: number;
  readonly retainedEnRows: number;
  readonly devCalCount: number;
  readonly evalTestCount: number;
  readonly evidenceGroundedCount: number;
  readonly latentSpecialistCount: number;
  readonly retainedSubtasks: Record<string, number>;
}> {
  const jevalDir = path.join(DATA_DIR, 'jeval');
  fs.mkdirSync(jevalDir, { recursive: true });
  const parquetPath = path.join(jevalDir, 'test.parquet');
  const rawJsonlPath = path.join(jevalDir, 'raw_all.jsonl');
  const url = `https://huggingface.co/datasets/carlosxiang/JEVal/resolve/${JEVAL_COMMIT}/data/test.parquet`;
  await downloadFileIfMissing(url, parquetPath);
  const parquetSha256 = sha256File(parquetPath);

  if (!fs.existsSync(rawJsonlPath) || fs.statSync(rawJsonlPath).size === 0) {
    execFileSync(
      'uv',
      [
        'run',
        '--with',
        'pyarrow',
        'python3',
        '-c',
        [
          'import json, sys, pyarrow.parquet as pq',
          't = pq.read_table(sys.argv[1])',
          'cols = t.column_names',
          'with open(sys.argv[2], "w", encoding="utf-8") as f:',
          '  for batch in t.to_batches():',
          '    d = batch.to_pydict()',
          '    n = len(d[cols[0]])',
          '    for i in range(n):',
          '      f.write(json.dumps({c: d[c][i] for c in cols}, ensure_ascii=False) + "\\n")',
        ].join('\n'),
        parquetPath,
        rawJsonlPath,
      ],
      { stdio: 'inherit' },
    );
  }

  const lines = fs
    .readFileSync(rawJsonlPath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  let excludedZhAndNonEnRows = 0;
  let excludedMultiTurnRows = 0;
  const bySource = new Map<string, ExternalDecisionItem[]>();
  const retainedSubtasks: Record<string, number> = {};

  for (const line of lines) {
    const row = JSON.parse(line) as {
      id: string;
      source: string;
      state: string;
      question_type: string;
      questions_json: string;
      label_json: string;
      source_item_id: string;
    };

    if (JEVAL_EXCLUDED_SUBTASKS.has(row.source) || CJK_REGEX.test(row.state) || CJK_REGEX.test(row.questions_json)) {
      excludedZhAndNonEnRows += 1;
      continue;
    }
    if (/tau[-_]?bench/i.test(row.source) || /tau[-_]?bench/i.test(row.source_item_id)) {
      excludedMultiTurnRows += 1;
      continue;
    }

    const qDict = JSON.parse(row.questions_json) as Record<
      string,
      { type: string; instructions: string; criteria?: Record<string, string> | string[] }
    >;
    const labelVal = JSON.parse(row.label_json) as string | number | boolean | Record<string, unknown>;
    const qId = Object.keys(qDict)[0];
    if (!qId) continue;
    const rawQ = qDict[qId]!;
    const conv = convertRawQuestionToSpec(rawQ);

    let goldStr: string;
    if (typeof labelVal === 'boolean') {
      goldStr = labelVal ? 'yes' : 'no';
    } else if (typeof labelVal === 'object' && labelVal !== null) {
      goldStr = String(labelVal[qId] ?? Object.values(labelVal)[0] ?? '');
    } else {
      goldStr = String(labelVal);
    }

    if (!conv.optionKeys.includes(goldStr)) {
      // Handle 1-based vs 0-based score labels cleanly if present
      if (conv.question.type === 'score' && typeof labelVal === 'number' && conv.optionKeys.includes(String(labelVal - 1))) {
        goldStr = String(labelVal - 1);
      } else {
        continue;
      }
    }

    const subtrack: JevalSubtrack = JEVAL_EVIDENCE_GROUNDED_SUBTASKS.has(row.source)
      ? 'evidence_grounded'
      : 'latent_specialist';

    const item: ExternalDecisionItem = {
      id: row.id,
      suite: 'jeval_en',
      split: 'eval_test',
      family: row.source,
      language: 'en',
      subtrack,
      state: row.state,
      questionId: qId,
      question: conv.question,
      optionKeys: conv.optionKeys,
      gold: goldStr,
      meta: { source_item_id: row.source_item_id },
    };
    const arr = bySource.get(row.source) ?? [];
    arr.push(item);
    bySource.set(row.source, arr);
    retainedSubtasks[row.source] = (retainedSubtasks[row.source] ?? 0) + 1;
  }

  const devCalItems: ExternalDecisionItem[] = [];
  const evalTestItems: ExternalDecisionItem[] = [];
  let evidenceGroundedCount = 0;
  let latentSpecialistCount = 0;

  const sources = Array.from(bySource.keys()).sort();
  for (let sIdx = 0; sIdx < sources.length; sIdx++) {
    const src = sources[sIdx]!;
    const shuffled = deterministicShuffle(bySource.get(src)!, 0x4a443237 + 1000 + sIdx);
    const devTarget = Math.round(shuffled.length * 0.20);
    for (let i = 0; i < shuffled.length; i++) {
      const it = shuffled[i]!;
      const split = i < devTarget ? 'dev_cal' : 'eval_test';
      const dated = { ...it, split: split as 'dev_cal' | 'eval_test' };
      if (split === 'dev_cal') devCalItems.push(dated);
      else evalTestItems.push(dated);
      if (it.subtrack === 'evidence_grounded') evidenceGroundedCount += 1;
      else latentSpecialistCount += 1;
    }
  }

  fs.writeFileSync(
    path.join(jevalDir, 'dev_cal.jsonl'),
    devCalItems.map((x) => JSON.stringify(x)).join('\n') + '\n',
    'utf8',
  );
  fs.writeFileSync(
    path.join(jevalDir, 'eval_test.jsonl'),
    evalTestItems.map((x) => JSON.stringify(x)).join('\n') + '\n',
    'utf8',
  );

  return {
    parquetSha256,
    rawTotalRows: lines.length,
    excludedZhAndNonEnRows,
    excludedMultiTurnRows,
    retainedEnRows: devCalItems.length + evalTestItems.length,
    devCalCount: devCalItems.length,
    evalTestCount: evalTestItems.length,
    evidenceGroundedCount,
    latentSpecialistCount,
    retainedSubtasks,
  };
}

async function main(): Promise<void> {
  process.stderr.write('Fetching DecisionPivot Core (13 families)...\n');
  const dp = await fetchAndSplitDecisionPivotCore();
  process.stderr.write(`DecisionPivot Core ready: ${dp.totalItems} items (${dp.devCalCount} dev_cal / ${dp.evalTestCount} eval_test, phase0=${dp.phase0Groups} groups / ${dp.phase0Items} items)\n`);

  process.stderr.write('Fetching & filtering JEVal English Localized-Decision subset...\n');
  const jeval = await fetchAndSplitJevalEn();
  process.stderr.write(`JEVal EN ready: ${jeval.retainedEnRows} items (${jeval.devCalCount} dev_cal / ${jeval.evalTestCount} eval_test; excluded ZH/CJK=${jeval.excludedZhAndNonEnRows})\n`);

  const manifest = {
    schemaVersion: 1,
    seed: '0x4A443237',
    generatedAtUtc: new Date().toISOString(),
    decisionPivotCore: {
      repo: 'https://huggingface.co/datasets/startlux-models/DecisionPivot',
      revision: DECISIONPIVOT_COMMIT,
      families: DECISIONPIVOT_CORE_FAMILIES,
      ...dp,
      devCalSha256: sha256File(path.join(DATA_DIR, 'decisionpivot-core', 'dev_cal.jsonl')),
      evalTestSha256: sha256File(path.join(DATA_DIR, 'decisionpivot-core', 'eval_test.jsonl')),
      phase0PilotSha256: sha256File(path.join(DATA_DIR, 'decisionpivot-core', 'phase0_pilot.jsonl')),
    },
    jevalEn: {
      repo: 'https://huggingface.co/datasets/carlosxiang/JEVal',
      revision: JEVAL_COMMIT,
      excludedSubtasks: Array.from(JEVAL_EXCLUDED_SUBTASKS),
      ...jeval,
      devCalSha256: sha256File(path.join(DATA_DIR, 'jeval', 'dev_cal.jsonl')),
      evalTestSha256: sha256File(path.join(DATA_DIR, 'jeval', 'eval_test.jsonl')),
    },
  };

  const jsonStr = JSON.stringify(manifest, null, 2) + '\n';
  fs.writeFileSync(MANIFEST_PATH, jsonStr, 'utf8');
  const hash = sha256File(MANIFEST_PATH);
  fs.writeFileSync(`${MANIFEST_PATH}.sha256`, `${hash}  splits-manifest.json\n`, 'utf8');
  process.stdout.write(`Wrote ${MANIFEST_PATH} (sha256=${hash})\n`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
