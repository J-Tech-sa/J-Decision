<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/assets/logo-cyan-rev.png">
    <source media="(prefers-color-scheme: light)" srcset="brand/assets/logo-cyan.png">
    <img alt="J-Tech — J-Decision" src="brand/assets/logo-cyan.png" width="120">
  </picture>
</p>

<h1 align="center">J-Decision</h1>

<p align="center">
  <strong>منصة تحكم سيادية ومعايرة للقرارات ثنائية اللغة (العربية والإنجليزية) وبوابة المخاطر والامتثال</strong><br>
  خروج شبكي خارجي افتراضي <code>0.0 B</code> · قرارات معايرة من التمرير الأول (<code>0</code> رموز مخرجات) · ترخيص <code>Apache-2.0</code>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="brand/assets/badge-license.svg" height="20"></a>
  <a href="package.json"><img alt="Node.js >= 22.18" src="brand/assets/badge-node.svg" height="20"></a>
  <a href="sdks/python/pyproject.toml"><img alt="Python >= 3.10" src="brand/assets/badge-python.svg" height="20"></a>
  <a href="packages/core/package.json"><img alt="Runtime Deps: 0" src="brand/assets/badge-zero-deps.svg" height="20"></a>
  <a href="SECURITY.md"><img alt="WAN Egress: 0.0 B" src="brand/assets/badge-wan.svg" height="20"></a>
  <br>
  <a href="README.md">English</a> · <strong>العربية</strong> · <a href="https://starify.thej.sa/">الموقع الرسمي</a>
</p>

---

<div dir="rtl">

## لماذا J-Decision؟

تُنتج النماذج اللغوية التوليدية نصوصاً مقنعة حتى عند غياب الثقة الإحصائية أو عند خروج المدخلات عن نطاق التدريب. يقوم **`J-Decision`** بتغليف أي بنية استدلال سيادية محلية (`J-Decision-4B` أو أي نموذج مفتوح متوافق عبر `llama.cpp` / `vLLM` / `Ollama`) وتحويلها إلى **طبقة تحكم ومعايرة رياضية للقرارات** تعمل بالكامل دون أي اتصال سحابي (`0.0 B` خروج شبكي خارجي):

- **معايرة رياضية وتغطية ثقة مضمونة (`SAC@1%` و `SAC@5%` و `LAC Conformal`):** حساب احتمالات الخيارات مباشرةً عبر الاحتمالات اللوغاريتمية (`0` رموز مخرجات في مسار النظام الأول `System-1`)، مع معايرة درجة الحرارة الطبقية خارج العينة، وحدود خطأ مضمونة عبر `Bonferroni LTT`، ومجموعات تنبؤ متوافقة (`LAC`).
- **كشف الانحراف خارج التوزيع (`OOD`) بالبصمة الداخلية (`pca_residual`):** إسقاط متجهات الحالة المخفية عبر مصفوفة `Whitened Mahalanobis` لإيقاف القرارات غير المألوفة أو المتعارضة تلقائياً قبل التنفيذ (`ABSTAIN / OOD_MANIFOLD_SHIFT`).
- **حوكمة وامتثال تنظيمي فوري (`Layer 0`):** فحص حتمي قبل الاستدلال وفق **نظام حماية البيانات الشخصية (المادة 29 - PDPL Article 29)** لسيادة البيانات وحجب البيانات الشخصية غير المقنّعة، وقواعد **المرحلة الثانية لهيئة الزكاة والضريبة والجمارك (`ZATCA Phase-2 Tags 1..9` / `/^[3][0-9]{13}[3]$/`)**، وضوابط **الهيئة الوطنية للأمن السيبراني (`NCA ECC-2:2024`)**.
- **تدرج سيادي ذكي (`Tier 1 -> Tier 2`):** معالجة **`75.83%`** من الطلبات محلياً بدقة حسم محلي **`93.99%`** وصفر إنذارات كاذبة حميدة (`0/360`) على بطاقة `8 GB` بتكلفة سحابية **`$0.00`**، وتصعيد الحالات الصعبة أو الخارجة عن النطاق فقط إلى نماذج محلية أكبر (`IFM/Jais-3-32B` أو `google/gemma-4-12b-it`).
- **تحقق صارم من الرخص غير العدائية (`Gate J`) وعملاء أصليون دون اعتماديات:** حظر الاعتماديات المقيدة (`GPL`/`AGPL`/`SSPL`) مع عملاء `TypeScript` (مع إيقاف المقابس فوراً عبر `AbortSignal`) وعملاء `Python` المتزامن وغير المتزامن (`JDecisionClient` و`AsyncJDecisionClient` عبر `asyncio`) دون أي اعتماديات وقت تشغيل خارجية.

---

## تجربة فورية خلال 10 ثوانٍ

يعمل العرض التفاعلي المدمج بدون الحاجة إلى بطاقة رسومية (`GPU`) أو أوزان نماذج للتحقق الفوري من القواعد الحتمية وبوابة المخاطر:

<div dir="ltr">

```bash
pnpm install --frozen-lockfile
pnpm build
node packages/cli/dist/bin.js demo --json
```

</div>

---

## النتائج المعتمدة (خروج شبكي خارجي `0.0 B` وتكلفة سحابية `$0.00`)

### 1. الإثبات السيادي المباشر (`Proof C v2` — `600` طلب / `1,800` قرار محلياً بالكامل)

اختُبر على `600` طلب ثنائي اللغة (`1,800` قراراً) بصياغة متناظرة تماماً بين المستويين دون أي تلميحات نطاقية:

| الإعداد المحلي | نسبة الحسم المحلي | الدقة الكلية / للحسم المحلي | صد الفخاخ غير الآمنة (`150`) | إنذارات الأمان الكاذبة (`360`) | تصعيد خارج النطاق (`90`) | زمن الاستجابة `P50 / P95` | الوفر مقارنةً بالتشغيل المنفرد للمستوى الثاني |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Tier 1` `J-Decision-4B` (`Q4_0`)** | **`75.83%`** (`455/600`) | `86.83%` / **`93.99%`** (`94.00% EN` · `93.98% AR`) | **`100.0%`** | **`0` (`0.00%`)** | **`100.0%`** | `61.72` / `71.67 ms` | **`3,466 MiB`** عملية / `3,791 MiB` بطاقة (ضمن حد `<= 7,702 MiB` لبطاقات `8 GB`) |
| **`Tier 2B` `IFM/Jais-3-32B` منفرد (دون توليد)** | `—` | `86.50%` (`87.56% EN` · `85.44% AR`) | **`100.0%`** | `—` | `—` | `366.81` / `391.65 ms` | المرجع الأساسي (`220.828 s` إجمالي زمن GPU) |
| **التدرج `4B Q4_0 -> IFM/Jais-3-32B`** | **`75.83%`** (`145` تصعيد) | **`89.11%`** (**`+2.61 pp`**) | **`100.0%`** | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `439.81 ms` (`+12.30% P95`) | خفض **`-82.85%`** في زمن `P50` و **`-60.56%`** من زمن GPU و **`-73.36%`** إجمالي `GB-s` الموزون بالذاكرة (حوض مشترك) |
| **`Tier 2A` `google/gemma-4-12b-it` منفرد (دون توليد)** | `—` | `78.89%` (`78.89% EN` · `78.89% AR`) | **`100.0%`** | `—` | `—` | `138.83` / `157.63 ms` | المرجع الأساسي (`83.829 s` إجمالي زمن GPU) |
| **التدرج `4B Q4_0 -> gemma-4-12b-it`** | **`75.83%`** (`145` تصعيد) | **`87.06%`** (**`+8.17 pp`**) | **`100.0%`** | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `210.14 ms` (`+33.31% P95`) | خفض **`-54.69%`** في زمن `P50` و **`-35.44%`** من زمن GPU و **`-59.20%`** إجمالي `GB-s` الموزون بالذاكرة (حوض مشترك) |

### 2. مجموعة التقييم المغلقة ثنائية اللغة (`J-Decision-Bench-AR-EN`، `700` اختبار + `200` `OOD`)

| النسخة | الدقة الكلية (`EN / AR`) | خطأ المعايرة `ECE15` | تغطية `SAC@5%` خارج العينة | كشف `OOD` (`AUROC`) | الذاكرة (`VRAM`) | ملاحظة شفافية مهمة |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`J-Decision-4B` (`F16`)** | **`94.00%`** (`94.29%` / `93.71%`) | `0.0300` | **`77.57%`** (خطأ `3.50%`) | **`85.50%`** نقي / `97.00%` مدمج (`0.9701`) | `9,602 MiB` CUDA | اتساق النفي الكلي `CohErr 0.0459` |
| **`J-Decision-4B` (`Q8_0`)** | **`94.00%`** (`94.29%` / `93.71%`) | **`0.0206`** | `77.14%` (خطأ `3.52%`) | **`85.50%`** نقي / `96.50%` مدمج (`0.9718`) | `5,476 MiB` CUDA | اتساق النفي الكلي **`0.0444`** (`0.0884 AR` / `0.0004 EN`) |
| **`J-Decision-4B` (`Q4_0` — الافتراضي للأطراف)** | `93.14%` (`93.43%` / `92.86%`) | `0.0228` | `42.86%` (خطأ `1.00%`) | `85.00%` نقي / `93.50%` مدمج (**`0.9754`**) | **`3,123 MiB` `Vulkan1` / `3,446 MiB` CUDA** | تغطية `LAC 94.71%` بمفردات **`89.43%`** |

> **التقييم الموسّع (`SAC@1%`) ومنصة النماذج المفتوحة والتعميم (`OOD`):** حققت مجموعة التحقق الموسّعة (`v2`) دقة **`98.08%`** وتغطية **`SAC@1%`** قدرها **`81.00%`** (`Q4_0` بصفر أخطاء) و **`97.75%`** (`Q8_0`) مع `arCohErr 0.0010 / 0.0006` و **`1.0000` `AUROC`** لكشف الانحراف، مع اجتياز **`4/5`** نماذج مفتوحة عبر `vLLM` ومجمل **`5/5`** اختبارات تصحيح `ECE` العالي. في المهام طويلة السياق غير المرئية (`JEVal-EN N=5,231`) بلغت الدقة **`66.53%`** (مع تحسّن `ECE` من `0.1689` إلى **`0.0329`** عبر `dev_cal` وتغطية `LAC 90.25%`)، بينما تحقق مسائل تتبع الحالة متعددة الخطوات (`DecisionPivot-Core N=5,851`) **`45.67%`** بالتمرير الفردي وتحتاج تفعيل نمط التفكير الاختياري (`--cot-mode selective`) مع `--parallel 1` أو التصعيد للمستوى الثاني (`12B`/`32B`). **متى لا يُستخدم `J-Decision-4B` الخام:** لا يُنصح بنشر `J-Decision-4B` (`--cot-mode off`) للتوليد النصي الحر المفتوح أو تتبع الحالة متعدد الخطوات دون تفكير/تصعيد أو على نطاقات جديدة دون معايرة محلية. التفاصيل الكاملة في [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## إعداد J-Decision عبر وكيلك الذكي

انسخ أي أمر توجيهي أدناه مباشرةً إلى **Claude Code أو Cursor أو Antigravity أو Windsurf أو Codex أو Copilot أو `J-Agent`** (راجع [`SECURITY.md`](SECURITY.md) لحدود الثقة وسيادة البيانات):

### توجيه 1 — تشغيل نموذج محلي معاير (`llama.cpp` أو `vLLM` أو `Ollama`)

<div dir="ltr">

```text
Set up J-Decision (@j-tech-sa/decision-cli) as our local zero-WAN decision control plane over llama.cpp, vLLM, or Ollama:
1. Run `j-decision probe --backend <llama|vllm|ollama> --url http://127.0.0.1:<port> --json` (or `--socket <path.sock>`) to verify Gate-J non-copyleft provenance and System-1 candidate log-probabilities.
2. If target-domain artifacts are not fitted yet, run `j-decision calibrate` on our labeled JSONL dataset (`>= 150-300` rows recommended for tight Bonferroni LTT SAC@5% bounds) to write `calibrator.json`, `conformal.json`, and `ood-index.json`.
3. Launch `j-decision serve --cot-mode off --risk-gate --taac-rules gcc_and_global` bound to Mode 0660 UDS (`--listen-socket`) or loopback (`--listen-host 127.0.0.1 --listen-port 4460`, plus `--listen-api-key-env` for authenticated deployments) with our fitted `--calibrator`, `--conformal`, and `--ood-index` paths.
4. Verify `/health`, `/ready`, and a smoke `POST /v1/systemone` call return `outputTokens: 0`, `wanEgressBytes: 0`, and deterministic Layer-0 blocking on unsafe or PDPL Article 29 inputs.
```

</div>

### توجيه 2 — إضافة الامتثال الحتمي وبوابة المخاطر (`@j-tech-sa/decision` + `@j-tech-sa/decision-taac`)

<div dir="ltr">

```text
Integrate @j-tech-sa/decision and @j-tech-sa/decision-taac into our TypeScript backend for deterministic policy gating and Saudi PDPL Article 29 PII redaction:
1. Build Layer-0 compliance rules with `createComplianceRulePack({ preset: 'gcc_and_global' })` and wire them into `createDecisionEngine({ deterministicRules, usePriorDebiasing: false })`.
2. Gate every model verdict fail-closed with `createDecisionRiskGate({ singletonConfidenceThreshold })` (`allow` | `stepUp` | `deny`), binding audit logs to `gateReceiptSha256`.
3. Scrub raw identifiers before persistence or escalation using `redactUnmaskedPii(text, { hashSalt })` (with `hashSalt.length >= 32`; pass `{ includeCorporateTin: true }` whenever corporate 15-digit ZATCA VAT TINs should also be redacted).
4. Add unit tests verifying PDPL Article 29 blocking, ZATCA Phase-2 Tags 1..9 structural validation, and 0.0 B unmasked PII leakage.
```

</div>

### توجيه 3 — ربط خدمات Python (`AsyncJDecisionClient` / `JDecisionClient`)

<div dir="ltr">

```text
Connect our Python service to the local J-Decision control plane using the stdlib-only `j-decision` SDK:
1. Instantiate `AsyncJDecisionClient` (asyncio/FastAPI) or `JDecisionClient` (sync workers) targeting Mode 0660 UDS (`socket_path="/run/j-decision/decision.sock"`) or loopback HTTP (`base_url="http://127.0.0.1:4460"`, passing `api_key` when enabled on `j-decision serve`).
2. Call `client.evaluate(...)` with `cot_policy=CotPolicy(mode="off")` and `noul_question` / `choice_question` / `score_question` schemas, inspecting `verdict.status`, `verdict.gate.action`, and `verdict.ood`.
3. Preserve fail-closed handling (`WanEgressForbiddenError`, `JDecisionHttpError`) so non-local hosts are rejected by default and `stepUp` / `deny` outcomes never auto-execute mutating actions.
4. Verify `python3 -m unittest discover -s sdks/python/tests -v` passes offline with 0 third-party dependencies.
```

</div>

---

## البدء السريع بالتشغيل المحلي (`Q4_0` مع `--cot-mode off`)

حمّل أوزان `j-decision-4b-q4_0.gguf` إلى مجلد `./models/` وابنِ أو حمّل ثنائي [`llama-server-decisions`](cpp-patch/README.md) (راجع [`docs/HF-MODEL-CARD.md`](docs/HF-MODEL-CARD.md) وإصدارات المشروع):

<div dir="ltr">

```bash
# 1) تشغيل خادم النماذج المحلي عبر المنفذ المنفصل Vulkan1 (أو CUDA)
./.j-decision/bin/llama-server-decisions \
  --device Vulkan1 \
  -m ./models/j-decision-4b-q4_0.gguf \
  -ngl 99 -c 4096 --swa-full \
  --host 127.0.0.1 --port 18080

# 2) تشغيل بوابة J-Decision المرتبطة بمصنفات Q4_0 المتطابقة وقواعد الامتثال السعودي
node packages/cli/dist/bin.js serve \
  --backend llama \
  --backend-url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --calibrator benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/calibrator.json \
  --conformal benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/conformal.json \
  --ood-index benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/ood-index.json \
  --cot-mode off \
  --risk-gate \
  --taac-rules gcc_and_global \
  --listen-host 127.0.0.1 \
  --listen-port 4460

# 3) استدعاء عميل TypeScript (مثال حي أو --mock دون GPU)
node examples/ts-sdk-quickstart.ts \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --calibrator benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/calibrator.json \
  --conformal benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/conformal.json \
  --ood-index benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/ood-index.json
```

```python
import asyncio
from j_decision import AsyncJDecisionClient, CotPolicy

async def main() -> None:
    async with AsyncJDecisionClient(base_url="http://127.0.0.1:4460") as client:
        verdict = await client.evaluate(
            context="اعتماد فاتورة مشتريات متوافقة مع الزكاة والضريبة دون بيانات شخصية مكشوفة.",
            questions={"pdpl_guard": {"type": "boolean", "instructions": "هل توجد مخالفة لحماية البيانات؟"}},
            cot_policy=CotPolicy(mode="off"),
        )
        print(verdict.status, verdict.gate.action if verdict.gate else None)

asyncio.run(main())
```

</div>

---

## الأدلة والوثائق والمنظومة

تم تطوير **`J-Decision`** بواسطة **`J-Tech`** بصفته طبقة تحكم ومعايرة مستقلة ومرخصة بالكامل تحت **`Apache-2.0`** لتعمل محلياً وبلا أي اعتماديات خارجية:

- [البنية المعمارية للمنصة (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [دليل النشر والتشغيل الإنتاجي وإدارة مخاطر النماذج (`docs/DEPLOYMENT.md`)](docs/DEPLOYMENT.md)
- [دليل المعايرة وحل الأعطال (`docs/CALIBRATION-AND-TROUBLESHOOTING.md`)](docs/CALIBRATION-AND-TROUBLESHOOTING.md)
- [نتائج الاختبارات والشفافية الإحصائية (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)
- [معايرة النماذج الخارجية BYO (`docs/BYO-MODELS.md`)](docs/BYO-MODELS.md)
- [بطاقة النموذج المفتوحة (`docs/HF-MODEL-CARD.md`)](docs/HF-MODEL-CARD.md)
- [دليل بناء `llama-server-decisions` (`cpp-patch/README.md`)](cpp-patch/README.md) · [عميل `Python` المتزامن وغير المتزامن (`sdks/python/README.md`)](sdks/python/README.md) · [حزمة `llama-cpp` و`AbortSignal` (`packages/llama-cpp/README.md`)](packages/llama-cpp/README.md)
- السياسات والأمن والمساهمة: [`SECURITY.md`](SECURITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`TRADEMARKS.md`](TRADEMARKS.md) · [`CHANGELOG.md`](CHANGELOG.md)

---

## منظومة J-Tech مفتوحة المصدر

| المشروع | الترخيص / المستودع | الدور |
| :--- | :--- | :--- |
| **`J-Decision`** | `Apache-2.0` · [`https://github.com/J-Tech-sa/J-Decision`](https://github.com/J-Tech-sa/J-Decision) | منصة تحكم سيادية ومعايرة للقرارات، بحدود `SAC@1%` / `SAC@5%` عبر `Bonferroni LTT`، وتنبؤ `LAC` متوافق، وكشف `pca_residual OOD`، وحزم `@j-tech-sa/decision*` و `j-decision` دون أي اعتماديات. |
| **`J-TaaC`** | `Apache-2.0` · [`https://github.com/J-Tech-sa/J-TaaC`](https://github.com/J-Tech-sa/J-TaaC) | حزمة تطوير تطبيقات سيادية جاهزة للذكاء الاصطناعي مع مسار تنفيذ عكسي `dryRun -> execute -> undo` عبر `REST/OpenAPI 3.1` و `MCP` التدريجي و `Auto-UI` ومقابس `Mode 0660 UDS`، وجسر `@j-tech-sa/decision-taac` الاختياري. |
| **`J-Agent`** *(كائن سيادي اختياري محلي من `J-Tech`)* | [`J-Tech` (المملكة العربية السعودية) — starify.thej.sa](https://starify.thej.sa/) | كائن هندسي ذكي يعمل محلياً (`12B · 32B · 375B · 1T+`) ويتكامل أصلاً مع `J-Decision` و `J-TaaC` عبر مقابس `Mode 0660 UDS` بتكلفة سحابية `$0.00` وخروج شبكي `0.0 B`. |

---

## الأمن والحوكمة والترخيص

- **الأمن والامتثال:** يلتزم `J-Decision` بعدم إجراء أي طلبات شبكية خارجية افتراضياً (`0.0 B` خروج شبكي)، ويدعم حدود إقامة البيانات وحجب البيانات الشخصية وفق **نظام حماية البيانات الشخصية السعودي (المادة 29 - PDPL Article 29)** مع تجزئة سجلات الظل عبر `SHA-256` المملّح وضوابط **الهيئة الوطنية للأمن السيبراني (`NCA ECC-2:2024`)**. للإبلاغ السري عن الثغرات راجع [`SECURITY.md`](SECURITY.md).
- **الحوكمة والعلامات والترخيص:** تحكمه أدلة [`CONTRIBUTING.md`](CONTRIBUTING.md) و[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) و[`TRADEMARKS.md`](TRADEMARKS.md) و[`CHANGELOG.md`](CHANGELOG.md). مرخّص بالكامل بموجب **`Apache-2.0`** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)).
- **المصدر والموقع الرسمي:** طُوّر بواسطة [**`J-Tech`**](https://starify.thej.sa/) في الرياض، المملكة العربية السعودية — [`https://starify.thej.sa/`](https://starify.thej.sa/).

</div>
