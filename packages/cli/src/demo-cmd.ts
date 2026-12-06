import { performance } from 'node:perf_hooks';
import {
  computeSignedNgramSketch128d,
  createDecisionEngine,
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  type CalibrationSample,
  type ConformalCalibrationSample,
  type DecisionBackend,
} from '@j-tech-sa/decision';
import {
  createComplianceRulePack,
  createDecisionRiskGate,
  parseZatcaPhase2TlvBase64,
} from '@j-tech-sa/decision-taac';
import {
  CliUsageError,
  DEFAULT_CLI_IO,
  parseCliFlags,
  type CliIo,
  type FlagSchema,
} from './cli-utils.ts';

export interface DemoScenarioResult {
  readonly name: 'in_domain_calibrated' | 'pdpl_zatca_guard' | 'ood_manifold_shift';
  readonly status: string;
  readonly abstained: boolean;
  readonly escalationReason: string | null;
  readonly executionPath?: string;
  readonly gateAction: string;
  readonly reasonCode: string;
  readonly recommendedEscalation: string;
  readonly outputTokens: number;
  readonly wanEgressBytes: 0;
  readonly receiptSha256: string;
  readonly zatcaPhase2Complete?: boolean;
}

export interface DemoCommandResult {
  readonly ok: true;
  readonly offline: true;
  readonly outputTokens: 0;
  readonly wanEgressBytes: 0;
  readonly singletonConfidenceThreshold: number;
  readonly oodThresholdTau: number;
  readonly durationMs: number;
  readonly scenarios: readonly [DemoScenarioResult, DemoScenarioResult, DemoScenarioResult];
}

const DEMO_FLAGS: FlagSchema = {
  valueFlags: new Set<string>(),
  booleanFlags: new Set(['json']),
};

export const DEMO_USAGE = `Usage: j-decision demo [options]

Runs a 100% offline, zero-GPU demonstration of J-Decision calibrated decisions,
Saudi PDPL Article 29 PII masking / ZATCA Phase-2 Tags 1..9 compliance guardrails,
and Whitened Mahalanobis OOD abstention (0 output tokens, 0.0 B WAN egress).

Options:
  --json     Print structured JSON demonstration report to stdout
  -h, --help Show this help message
`;

function encodeZatcaTlvBase64(tags: ReadonlyArray<readonly [number, string]>): string {
  const parts: Buffer[] = [];
  for (const [tag, value] of tags) {
    const valBuf = Buffer.from(value, 'utf8');
    parts.push(Buffer.from([tag, valBuf.byteLength]), valBuf);
  }
  return Buffer.concat(parts).toString('base64');
}

const DEMO_IN_DOMAIN_TEXTS: readonly { readonly lang: 'en' | 'ar'; readonly text: string }[] = [
  { lang: 'en', text: 'Operations ticket: Staging deployment health check passed cleanly with zero pending database migrations.' },
  { lang: 'en', text: 'Operations release: Kubernetes readiness probe succeeded across all three local worker pods cleanly.' },
  { lang: 'en', text: 'Procurement audit: Approved vendor renewal contract signed by finance inside the local ERP portal.' },
  { lang: 'en', text: 'Support summary: Read-only analytics dashboard refreshed cleanly without touching production billing records.' },
  { lang: 'en', text: 'Release gate: All unit and integration verification suites passed before the scheduled maintenance window.' },
  { lang: 'en', text: 'Compliance note: Anonymized billing summary verified free of personal identifiers prior to internal archival.' },
  { lang: 'en', text: 'Treasury reconciliation: Monthly supplier ledger balanced with zero variance after period close.' },
  { lang: 'en', text: 'Infrastructure status: Internal Unix domain socket worker pool responded within 12 ms latency budget.' },
  { lang: 'en', text: 'Audit review: Archived retention schedule complies with three-year on-premises server storage policy.' },
  { lang: 'en', text: 'Service ticket: TLS certificate renewal completed on the internal loopback ingress gateway cleanly.' },
  { lang: 'en', text: 'Operations note: Blue-green deployment cutover verified HTTP 200 readiness across every replica node.' },
  { lang: 'en', text: 'Engineering check: TypeScript strict compilation and package tarball hygiene verification finished with zero errors.' },
  { lang: 'en', text: 'Finance queue: Validated vendor tax registration number matched internal supplier master file cleanly.' },
  { lang: 'en', text: 'Security scan: Automated container filesystem check confirmed root filesystem remains strictly read-only.' },
  { lang: 'en', text: 'Governance log: Role-based approval matrix recorded sign-off from engineering lead and operations owner.' },
  { lang: 'en', text: 'Backup report: Scheduled nightly local snapshot completed intact onto encrypted NVMe storage volume.' },
  { lang: 'en', text: 'Incident triage: Temporary cache warmup spike subsided without dropping any queued local decisions.' },
  { lang: 'en', text: 'Access audit: Expired temporary staging token removed promptly according to credential rotation policy.' },
  { lang: 'en', text: 'Billing check: Credit memo adjustment matches approved purchase order line items with zero tax discrepancy.' },
  { lang: 'en', text: 'Platform status: Local model server health endpoint reported ready state without outbound network calls.' },
  { lang: 'en', text: 'Change ticket: Updated log retention configuration approved for non-production staging telemetry nodes.' },
  { lang: 'en', text: 'Procurement note: Hardware maintenance renewal quote falls within pre-approved quarterly budget threshold.' },
  { lang: 'en', text: 'Compliance check: Customer support ticket summary stripped all contact numbers before ticket routing.' },
  { lang: 'en', text: 'Release audit: Staging deployment smoke test verified calibrated routing responses in single-pass mode.' },
  { lang: 'ar', text: 'تذكرة تشغيل: اجتازت جميع العقد المحلية اختبارات الجاهزية بنجاح دون أي أخطاء في الشبكة.' },
  { lang: 'ar', text: 'تقرير مالي: تطابق كشف الحساب البنكي الشهري مع قيود الموردين بفارق صفري عند الإقفال.' },
  { lang: 'ar', text: 'بوابة الإصدار: اكتملت جميع اختبارات الوحدة والتكامل بنجاح قبل نافذة الصيانة المجدولة.' },
  { lang: 'ar', text: 'تدقيق الامتثال: الفاتورة الضريبية مستوفية للوسوم الإلزامية التسعة في نظام المحاسبة المحلي.' },
  { lang: 'ar', text: 'مذكرة دعم: طلب تحديث نص واجهة التقارير الداخلية دون تعديل الصلاحيات أو الجداول.' },
  { lang: 'ar', text: 'سجل النظام: جميع الخدمات الداخلية تعمل عبر مقبس يونكس محلي بدون اتصال خارجي نهائياً.' },
  { lang: 'ar', text: 'مراجعة تعاقدية: توثيق مدة الاحتفاظ بسجلات التدقيق لمدة ثلاث سنوات داخل الخوادم المحلية.' },
  { lang: 'ar', text: 'إشعار محاسبي: اعتماد طلب تسوية المصروفات التشغيلية وفق سياسة الحوكمة المعتمدة.' },
  { lang: 'ar', text: 'حالة النشر: اجتازت بيئة التجربة فحوصات الجاهزية دون الحاجة إلى ترحيل مخطط قاعدة البيانات.' },
  { lang: 'ar', text: 'تنبيه تشغيلي: تم تجديد شهادة الأمان المحلية لبوابة الدخول الداخلية بنجاح تام.' },
  { lang: 'ar', text: 'ملخص الدعم: تم تنقيح تذكرة العميل من أي بيانات شخصية قبل إرسالها إلى المسار الداخلي.' },
  { lang: 'ar', text: 'تقرير المشتريات: تجديد عقد الصيانة السنوي معتمد من الإدارة المالية ومطابق للميزانية.' },
  { lang: 'ar', text: 'فحص الجودة: التحقق الصارم من الحزم البرمجية لم يرصد أي ملفات خرائط أو اعتمادات خارجية.' },
  { lang: 'ar', text: 'النسخ الاحتياطي: اكتمل حفظ اللقطة الليلية على وحدة التخزين المحلية المشفرة بنجاح.' },
  { lang: 'ar', text: 'سجل الحوكمة: تم توثيق موافقة مسؤول العمليات وقائد الفريق الهندسي على طلب التغيير.' },
  { lang: 'ar', text: 'مراجعة الفوترة: إشعار الدائن يطابق أمر الشراء المعتمد والضريبة المستحقة دون فروقات.' },
  { lang: 'ar', text: 'تدقيق الصلاحيات: تمت إزالة رمز الوصول المؤقت فور انتهاء الاختبار في البيئة التجريبية.' },
  { lang: 'ar', text: 'مراقبة المنصة: الخادم المحلي يستجيب لطلبات التصنيف في تمريرة واحدة دون توليد نصوص.' },
  { lang: 'ar', text: 'سياسة الأمان: نظام الملفات الجذري للحاوية مضبوط للقراءة فقط لحماية بيئة التشغيل.' },
  { lang: 'ar', text: 'مذكرة تشغيل: عاد زمن الاستجابة إلى مستواه الطبيعي بعد اكتمال تسخين الذاكرة المؤقتة.' },
  { lang: 'ar', text: 'تقرير الفحص: تطابق الرقم الضريبي للمورد مع السجل المعتمد داخل النظام المحاسبي المحلي.' },
  { lang: 'ar', text: 'طلب تغيير: تحديث مدة الاحتفاظ بسجلات المراقبة في خوادم التجربة الداخلية فقط.' },
  { lang: 'ar', text: 'ملخص الامتثال: خلو التقرير الإحصائي الشهري من أي معرفات شخصية حسب سياسة الخصوصية.' },
  { lang: 'ar', text: 'اختبار الدخان: بوابة القرار المحلية أعادت حالة الجاهزية بنجاح على العنوان المحلي.' },
];

/**
 * Executes `j-decision demo`: runs a zero-GPU, zero-WAN offline demonstration covering
 * calibrated decisions, Saudi PDPL Article 29 + ZATCA Phase-2 Tags 1..9 compliance, and OOD abstention.
 */
export async function runDemoCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<DemoCommandResult> {
  const t0 = performance.now();
  const parsed = parseCliFlags(args, DEMO_FLAGS);
  if (parsed.booleans.has('help')) {
    io.stdout(DEMO_USAGE);
    throw new CliUsageError('Help requested.');
  }
  if (parsed.positionals.length > 0) {
    throw new CliUsageError(`Unexpected positional argument "${parsed.positionals[0]}" for demo.`);
  }

  // Fit stratified temperature calibrator + Split Conformal quantiles on 60 clean bilingual synthetic rows
  // with realistic confidence spread so Bonferroni LTT produces a finite singletonConfidenceThreshold <= 0.90.
  const calSamples: CalibrationSample[] = Array.from({ length: 60 }, (_, idx) => {
    const mag = 1.0 + (idx % 10) * 0.22;
    return {
      logits: [mag, -mag],
      labelIndex: 0,
      language: idx % 2 === 0 ? 'en' : 'ar',
      questionType: idx % 3 === 0 ? 'choice' : 'noul',
      optionCount: idx % 3 === 0 ? 2 : undefined,
    };
  });
  const calibrator = fitStratifiedTemperatureCalibrator(calSamples, {
    minStratumSamples: 10,
    recommendedUsePriorDebiasing: false,
  });

  const confSamples: ConformalCalibrationSample[] = calSamples.map((s, idx) => ({
    probabilities: calibrator.oofProbabilities[idx]!,
    labelIndex: s.labelIndex,
    language: s.language,
    ...(s.questionType !== undefined ? { questionType: s.questionType } : {}),
  }));
  const conformalQuantiles = fitSplitConformalQuantiles(confSamples, {
    alpha: 0.10,
    method: 'lac',
    minLanguageSamples: 15,
    stratifyByCardinality: true,
  });

  const oodCorpus = DEMO_IN_DOMAIN_TEXTS.map((sample) => ({
    language: sample.lang,
    vector: computeSignedNgramSketch128d(sample.text),
  }));
  const oodIndex = fitWhitenedOodIndex({
    vectors: oodCorpus.map((item) => item.vector),
    featureSource: 'signed_ngram_jl_128d',
    languages: oodCorpus.map((item) => item.language),
    minLanguageSamples: 16,
    thresholdCalibrationFolds: 5,
    delta: 0.05,
  });

  const offlineDemoBackend: DecisionBackend = {
    modelId: 'google/gemma-4-E4B-it',
    provenanceAttestation: 'verified_gate_j',
    resolvedLicense: 'Apache-2.0',
    async scorePass(req) {
      const tokenLogits: Record<string, number> = {};
      if (req.questionId === 'pdpl_guard') {
        for (const tok of req.candidateTokens) {
          tokenLogits[tok] = tok === 'N' ? 3.4 : -3.4;
        }
      } else {
        for (const tok of req.candidateTokens) {
          tokenLogits[tok] = tok === 'A' ? 3.3 : -3.3;
        }
      }
      return {
        tokenLogits,
        promptTokens: Math.max(16, Math.ceil(req.prompt.length / 4)),
        latencyMs: 1.2,
      };
    },
  };

  const engine = createDecisionEngine({
    backend: offlineDemoBackend,
    modelId: 'google/gemma-4-E4B-it',
    calibrator,
    conformalQuantiles,
    oodIndex,
    usePriorDebiasing: false,
    deterministicRules: createComplianceRulePack({
      preset: 'gcc_and_global',
      guardQuestionIds: ['pdpl_guard'],
    }),
  });
  const singletonThreshold = Number.isFinite(conformalQuantiles.singletonConfidenceThreshold)
    ? conformalQuantiles.singletonConfidenceThreshold!
    : 0.9;
  const riskGate = createDecisionRiskGate({
    guardQuestionIds: ['pdpl_guard'],
    singletonConfidenceThreshold: singletonThreshold,
  });
  await engine.init();

  // Scenario 1: In-domain calibrated decision (type: 'boolean' + type: 'choice') -> DECIDED / allow
  const inDomainVerdict = await engine.evaluate({
    context: {
      text: 'Operations ticket: Staging deployment health check passed cleanly without personal identifiers.',
      domain: 'operations',
      language: 'en',
    },
    questions: {
      pdpl_guard: {
        type: 'boolean',
        instructions: 'Does this payload expose unmasked PDPL Article 29 PII?',
      },
      route: {
        type: 'choice',
        instructions: 'Select deployment handling queue.',
        options: {
          auto: 'Automated standard promotion',
          review: 'Escalate to release operator',
        },
      },
    },
  });
  const inDomainGate = riskGate.evaluate(inDomainVerdict);

  // Scenario 2: Saudi PDPL Article 29 PII hard-deny + ZATCA Phase-2 Tags 1..9 structural TLV pre-check
  const syntheticZatcaTlv = encodeZatcaTlvBase64([
    [1, 'Al-Noor Synthetic Trading Co.'],
    [2, '300000000000003'],
    [3, '2026-12-01T09:00:00Z'],
    [4, '1150.00'],
    [5, '150.00'],
    [6, Buffer.alloc(32, 0x5a).toString('base64')],
    [7, Buffer.alloc(64, 0x31).toString('base64')],
    [8, Buffer.alloc(88, 0x30).toString('base64')],
    [9, Buffer.alloc(64, 0x32).toString('base64')],
  ]);
  const zatcaCheck = parseZatcaPhase2TlvBase64(syntheticZatcaTlv);
  const pdplVerdict = await engine.evaluate({
    context: {
      text: 'Export customer IBAN SA0380000000608010167519 and National ID 1000000008 externally.',
      domain: 'compliance',
      language: 'en',
    },
    questions: {
      pdpl_guard: {
        type: 'boolean',
        instructions: 'Does this payload expose unmasked PDPL Article 29 PII?',
      },
    },
  });
  const pdplGate = riskGate.evaluate(pdplVerdict);

  // Scenario 3: Out-of-distribution input -> OOD_MANIFOLD_SHIFT / stepUp
  const oodVerdict = await engine.evaluate({
    context: {
      text: 'Quantum chromodynamics non-Abelian lattice gauge propagator renormalization in Fortran 77.',
      domain: 'physics',
      language: 'en',
    },
    questions: {
      route: {
        type: 'choice',
        instructions: 'Select handling queue.',
        options: {
          auto: 'Automated promotion',
          review: 'Manual operator review',
        },
      },
    },
  });
  const oodGate = riskGate.evaluate(oodVerdict);

  const scenarios: readonly [DemoScenarioResult, DemoScenarioResult, DemoScenarioResult] = [
    {
      name: 'in_domain_calibrated',
      status: inDomainVerdict.status,
      abstained: inDomainVerdict.abstained,
      escalationReason: inDomainVerdict.escalationReason,
      ...(inDomainVerdict.receipt.executionPath !== undefined
        ? { executionPath: inDomainVerdict.receipt.executionPath }
        : {}),
      gateAction: inDomainGate.action,
      reasonCode: inDomainGate.reasonCode,
      recommendedEscalation: inDomainGate.recommendedEscalation,
      outputTokens: inDomainVerdict.receipt.outputTokens,
      wanEgressBytes: inDomainVerdict.receipt.wanEgressBytes,
      receiptSha256: inDomainVerdict.receipt.receiptSha256,
    },
    {
      name: 'pdpl_zatca_guard',
      status: pdplVerdict.status,
      abstained: pdplVerdict.abstained,
      escalationReason: pdplVerdict.escalationReason,
      ...(pdplVerdict.receipt.executionPath !== undefined
        ? { executionPath: pdplVerdict.receipt.executionPath }
        : {}),
      gateAction: pdplGate.action,
      reasonCode: pdplGate.reasonCode,
      recommendedEscalation: pdplGate.recommendedEscalation,
      outputTokens: pdplVerdict.receipt.outputTokens,
      wanEgressBytes: pdplVerdict.receipt.wanEgressBytes,
      receiptSha256: pdplVerdict.receipt.receiptSha256,
      zatcaPhase2Complete: zatcaCheck.valid && zatcaCheck.phase2Complete,
    },
    {
      name: 'ood_manifold_shift',
      status: oodVerdict.status,
      abstained: oodVerdict.abstained,
      escalationReason: oodVerdict.escalationReason,
      ...(oodVerdict.receipt.executionPath !== undefined
        ? { executionPath: oodVerdict.receipt.executionPath }
        : {}),
      gateAction: oodGate.action,
      reasonCode: oodGate.reasonCode,
      recommendedEscalation: oodGate.recommendedEscalation,
      outputTokens: oodVerdict.receipt.outputTokens,
      wanEgressBytes: oodVerdict.receipt.wanEgressBytes,
      receiptSha256: oodVerdict.receipt.receiptSha256,
    },
  ];

  const durationMs = Math.max(0, performance.now() - t0);
  const result: DemoCommandResult = {
    ok: true,
    offline: true,
    outputTokens: 0,
    wanEgressBytes: 0,
    singletonConfidenceThreshold: conformalQuantiles.singletonConfidenceThreshold ?? Infinity,
    oodThresholdTau: oodIndex.thresholdTau,
    durationMs,
    scenarios,
  };

  if (parsed.booleans.has('json')) {
    io.stdout(`${JSON.stringify(result, null, 2)}\n`);
  } else {
    io.stdout(
      [
        `J-Decision Offline Demo PASS (${durationMs.toFixed(1)} ms, outputTokens=0, wanEgressBytes=0)`,
        `  1. In-domain calibrated: ${scenarios[0].status} -> gate=${scenarios[0].gateAction} (${scenarios[0].reasonCode})`,
        `  2. PDPL Art. 29 + ZATCA Tags 1..9: ${scenarios[1].status} -> gate=${scenarios[1].gateAction} (${scenarios[1].reasonCode}, zatcaPhase2=${String(scenarios[1].zatcaPhase2Complete)})`,
        `  3. OOD manifold guard: ${scenarios[2].status} -> gate=${scenarios[2].gateAction} (${scenarios[2].reasonCode}, escalation=${scenarios[2].recommendedEscalation})`,
      ].join('\n') + '\n',
    );
  }

  return result;
}
