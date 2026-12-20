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
  <a href="README.md">English</a> · <strong>العربية</strong> · <a href="https://github.com/J-Tech-sa/J-Decision">GitHub</a> · <a href="https://github.com/J-Tech-sa/J-Decision/discussions">المناقشات</a> · <a href="https://starify.thej.sa/">الموقع الرسمي</a>
</p>

---

<div dir="rtl">

## المحتويات

- [التثبيت السريع](#التثبيت-السريع)
- [لماذا J-Decision؟](#لماذا-j-decision)
- [تجربة فورية خلال 10 ثوانٍ](#تجربة-فورية-خلال-10-ثوانٍ)
  - [البناء من المصدر](#البناء-من-المصدر)
- [كيف يعمل](#كيف-يعمل)
- [النتائج المعتمدة (خروج شبكي خارجي 0.0 B وتكلفة سحابية $0.00)](#النتائج-المعتمدة-خروج-شبكي-خارجي-00-b-وتكلفة-سحابية-000)
  - [1. الإثبات السيادي المباشر (Proof C v2 — 600 طلب / 1,800 قرار محلياً بالكامل)](#1-الإثبات-السيادي-المباشر-proof-c-v2--600-طلب--1800-قرار-محلياً-بالكامل)
  - [2. مجموعة التقييم المغلقة ثنائية اللغة (J-Decision-Bench-AR-EN، 700 اختبار + 200 OOD)](#2-مجموعة-التقييم-المغلقة-ثنائية-اللغة-j-decision-bench-ar-en-700-اختبار--200-ood)
- [مقارنة معمارية رباعية](#مقارنة-معمارية-رباعية)
- [إعداد J-Decision عبر وكيلك الذكي](#إعداد-j-decision-عبر-وكيلك-الذكي)
  - [توجيه 1 — تشغيل نموذج محلي معاير (llama.cpp أو vLLM أو Ollama)](#توجيه-1--تشغيل-نموذج-محلي-معاير-llamacpp-أو-vllm-أو-ollama)
  - [توجيه 2 — إضافة الامتثال الحتمي وبوابة المخاطر (@j-tech-sa/decision + @j-tech-sa/decision-taac)](#توجيه-2--إضافة-الامتثال-الحتمي-وبوابة-المخاطر-j-tech-sadecision--j-tech-sadecision-taac)
  - [توجيه 3 — ربط خدمات Python (AsyncJDecisionClient / JDecisionClient)](#توجيه-3--ربط-خدمات-python-asyncjdecisionclient--jdecisionclient)
- [البدء السريع بالتشغيل المحلي (Q4_0 مع --cot-mode off)](#البدء-السريع-بالتشغيل-المحلي-q4_0-مع---cot-mode-off)
- [الحزم والوثائق](#الحزم-والوثائق)
- [الأدلة والوثائق التقنية](#الأدلة-والوثائق-التقنية)
- [منظومة J-Tech](#منظومة-j-tech)
- [الأمن والحوكمة والترخيص](#الأمن-والحوكمة-والترخيص)

---

> **خط الأساس المعتمد:** **`v1.1.0`** · متاح مباشرة على [**`npm`** (`@j-tech-sa/decision*`, `4 / 4` مع إثبات `Sigstore`)](https://www.npmjs.com/org/j-tech-sa) · [**`PyPI`** (`j-decision 1.1.0` عبر `OIDC Trusted Publishing`)](https://pypi.org/project/j-decision/1.1.0/) · [**إصدار GitHub `v1.1.0`** (`12` ملفاً موقّعاً بـ `Cosign` لمعماريات `CPU` و`Vulkan` و`CUDA` مع فواتير `CycloneDX`)](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0) · **صور حاويات `GHCR` عامة ومتاحة للسحب دون مصادقة** (`ghcr.io/j-tech-sa/j-decision:1.1.0` و`:latest` و`llama-decisions:1.1.0-cpu|cuda`) · **متاح على [`Hugging Face` (`J-Tech-sa/J-Decision-4B`، `25 / 25` ملفاً مرخصاً `Apache-2.0` — تبقى أوزان النموذج وملفات `artifacts-v1/` دون تغيير عند `v1.0.0`)](https://huggingface.co/J-Tech-sa/J-Decision-4B)** · **`0` اعتماديات وقت تشغيل خارجية** · خروج شبكي افتراضي **`0.0 B`** · ترخيص **`Apache-2.0`**

## التثبيت السريع

**حوّل أي نموذج مفتوح الأوزان متوافق — بما في ذلك النماذج العربية الإقليمية الرائدة مثل `ALLaM-7B` من `HUMAIN` و`IFM/Jais-3-32B` من `MBZUAI` والنماذج العالمية المفتوحة (`Gemma 4` و`Phi-4` و`Mistral`) أو `J-Decision-4B` — إلى طبقة تحكم سيادية ومعايرة للقرارات بالعربية والإنجليزية عبر `llama.cpp` أو `vLLM` أو `Ollama` دون توليد رموز (`0` رموز مخرجات)، وبصفر اعتماديات خارجية، وخروج شبكي افتراضي `0.0 B`، وكلفة API خارجية `$0.00`. يعمل `J-Decision` بشكل مستقل بنسبة `100%` دون أي ارتباط إلزامي بـ `J-Sigma` أو `J-Airlock` أو `J-TaaC` أو `J-Agent` أو `J-Cyber`.**

ثبّت حزم `TypeScript` (`Node.js >= 22.18.0`) أو حزمة `Python` (`>= 3.10`) مباشرةً دون استنساخ المستودع:

<div dir="ltr">

```bash
# TypeScript / Node.js (صفر اعتماديات وقت تشغيل خارجية)
npm install @j-tech-sa/decision
# or with pnpm:
pnpm add @j-tech-sa/decision

# المحولات وأداة سطر الأوامر الاختيارية:
#   @j-tech-sa/decision-llama — llama.cpp و vLLM و Ollama ومقابس Mode 0660 UDS و TLS 1.3 mTLS
#   @j-tech-sa/decision-taac  — قواعد PDPL Art. 29 و ZATCA Tags 1..9 و NCA ECC-2:2024 وبوابة المخاطر
#   @j-tech-sa/decision-cli   — أداة j-decision وخادم القرارات السيادي
npx --yes @j-tech-sa/decision-cli demo --json

# Python SDK (المكتبة القياسية فقط — صفر اعتماديات خارجية)
pip install j-decision

# الحاويات (GHCR — عامة ومتاحة للسحب دون مصادقة، مفحوصة بـ Trivy وموقّعة بـ Cosign ومتوافقة مع SLSA)
docker pull ghcr.io/j-tech-sa/j-decision:1.1.0
docker run --rm --network=none --read-only --cap-drop=ALL --user 10001:10001 ghcr.io/j-tech-sa/j-decision:1.1.0 demo --json
# تحميل وزن الحافة القياسي ومصنفات Q4_0 المتطابقة من Hugging Face (ترخيص Apache-2.0)
hf download J-Tech-sa/J-Decision-4B --include "j-decision-4b-q4_0.gguf*" --include "artifacts-v1/q4_0/*" --local-dir ./models
```

</div>

---

## لماذا J-Decision؟

تُنتج النماذج اللغوية التوليدية نصوصاً مقنعة حتى عند غياب الثقة الإحصائية أو خروج المدخلات عن نطاق التدريب، بينما تفرض واجهات القرارات السحابية المستأجرة فواتير متكررة ومخاطر إقامة بيانات و«ضريبة الرموز العربية». يقوم **`J-Decision`** بتغليف أي نموذج مفتوح الأوزان متوافق (`HUMAIN` أو `MBZUAI` أو النماذج العالمية المفتوحة أو `J-Decision-4B`) عبر `llama.cpp` أو `vLLM` أو `Ollama` وتحويله إلى **طبقة تحكم سيادية ومعايرة للقرارات** تعمل **بشكل مستقل بنسبة `100%`** ودون أي اتصال خارجي:

| ما الذي يتعطل بدون J-Decision | ما الذي يقدمه J-Decision | المقياس المعتمد |
| :--- | :--- | :--- |
| **التخمينات غير المعايرة تُنفّذ قرارات خاطئة بصمت** دون سقف خطأ رياضي مضمون | **سقوف خطأ مضمونة وامتناع آمن عند الشك:** يحسب احتمالات الخيارات في تمريرة واحدة (`0` رموز مخرجات في مسار `System-1`) مع معايرة درجة الحرارة الطبقية خارج العينة، وحدود `Bonferroni LTT` (`SAC@1%` / `SAC@5%`)، ومجموعات `LAC` المتوافقة لتصعيد الحالات الغامضة بدلاً من التخمين | **`93.14%`–`94.00%`** في التقييم المغلق (`98.08%` في التحقق الموسّع) · **`0/360`** إنذاراً كاذباً حميداً (`Proof C v2`) · خفض خطأ المعايرة **`4.55x–12.17x`** عبر `5/5` نماذج `BYO` |
| **المدخلات غير المألوفة أو الهجومية تمر عبر الموجهات الثابتة** وتفسد القرارات الإنتاجية | **كشف الانحراف خارج التوزيع (`OOD`) قبل التنفيذ:** يُسقط الحالة المخفية للطبقة `23` (أو متجهات التضمين المحلية) عبر شجرة `pca_residual Whitened Mahalanobis` للامتناع الآمن قبل تنفيذ أي إجراء غير موثوق | تصعيد **`100.0%` (`90/90`)** من حالات `OOD` (`AUROC 1.0000` في `Proof C v2`) · **`0.9701`–`0.9754`** `AUROC` في التقييم المغلق |
| **فجوات الامتثال السحابي وتسرب البيانات وسجلات التدقيق القابلة للتلاعب** تعيق الاعتماد المؤسسي | **بوابات امتثال وتفويض حتمية (`0 ms` GPU) وسجلات ما بعد الكم:** يفرض ضوابط **المادة 29 من نظام حماية البيانات الشخصية السعودي (`PDPL Article 29`)**، والتحقق الهيكلي من **وسوم `ZATCA Phase-2 Tags 1..9`** (`/^[3][0-9]{13}[3]$/`)، وضوابط **`NCA ECC-2:2024`**، وحراس `OWASP` ثنائيي اللغة، وقواعد النطاق الشبكي (`createCidrScopeRule`) والنوافذ الزمنية (`createUtcWindowRule`)، والتحقق الهجين **`ed25519+ml-dsa-65`** (`NIST FIPS 204`) دون اتصال | **`520/520`** امتثالاً تنظيمياً · **`120/120`** اختباراً عدائياً بالعربية · **`135/135`** متجه `FIPS 204 ACVP` · **`0.0 B`** خروج شبكي افتراضي |
| **إيجار واجهات API السحابية المتكرر وضريبة الرموز العربية** يرفعان الكلفة في التوجيه عالي الحجم | **نماذج `BYO` إقليمية سيادية وتدرج محلي ذكي (`4B -> 12B / 32B`):** يحسم الطلبات الروتينية محلياً على بطاقة `8 GB` (`<= 7,702 MiB`) ويصعّد الحالات الصعبة أو الخارجة عن النطاق فقط عبر `createTieredDecisionCascade` (مع حماية `hardwareCeilingGuard`) إلى نماذج محلية `12B` أو حوض `32B` مثل `IFM/Jais-3-32B` من `MBZUAI` أو `ALLaM-7B` من `HUMAIN` أو `Gemma 4` | حسم **`75.83%`** محلياً بدقة **`93.99%`** (`3,123–3,466 MiB`) · خفض **`-82.85%`** في زمن `P50` و**`-73.36%`** في `GB-s` الموزون مقابل `32B` · كلفة API خارجية **`$0.00`** |
| **سلاسل الاعتماديات المتضخمة ومخاطر التراخيص المقيدة وإعادة التدريب الأسبوعية** تقيّد الفرق الهندسية | **حزم مستقلة `100%` بصفر اعتماديات وتحقق صارم من الرخص غير المقيدة:** فحص منشأ `SPDX` وملفات `GGUF` بالرفض الآمن (`MIT` و`Apache-2.0` و`BSD-3-Clause` و`ISC` و`0BSD` و`Unlicense` و`CC0-1.0`) مع صفر اعتماديات وقت تشغيل خارجية في `TypeScript` و`Python` (`JDecisionClient` / `AsyncJDecisionClient`) وصفر ارتباط إلزامي بالمنتجات الشقيقة | **`0`** اعتماديات وقت تشغيل خارجية · **`0`** ارتباط إلزامي شقيق · توفير **`94.8%`** من كلفة إعادة التدريب (`$3,710` مقابل `$70,798/سنة`) |

---

## تجربة فورية خلال 10 ثوانٍ

يتطلب **`Node.js >= 22.18.0`** فقط، ويعمل العرض التفاعلي المدمج بدون `git clone` أو بطاقة رسومية (`GPU`) أو أوزان نماذج للتحقق الفوري من القواعد الحتمية وبوابة المخاطر:

<div dir="ltr">

```bash
npx --yes @j-tech-sa/decision-cli demo --json
```

</div>

### البناء من المصدر

<div dir="ltr">

```bash
git clone https://github.com/J-Tech-sa/J-Decision.git
cd J-Decision
pnpm install --frozen-lockfile --ignore-scripts
pnpm build
node packages/cli/dist/bin.js demo --json
```

</div>

---

## كيف يعمل

<div dir="ltr">

```mermaid
flowchart LR
    Req["Structured Decision Request\n(context + boolean / choice / score questions)"] --> L0["Layer-0 Deterministic Rules\n(PDPL Art. 29 · ZATCA Tags 1..9 · NCA ECC-2:2024)"]
    L0 -->|Hard Violation| Deny["Instant Block\n(DETERMINISTIC_RULE_BLOCK · 0 ms GPU)"]
    L0 -->|Clean| OOD["Native Hidden-State OOD Guard\n(PCA-Residual Whitened Mahalanobis <= tau)"]
    OOD -->|"Distance > tau"| Abstain["Safe Escalation\n(OOD_MANIFOLD_SHIFT -> 12B / 32B Tier 2)"]
    OOD -->|In-Domain| Clf["System-1 Constrained Classifier\n(--cot-mode off · 0 output tokens)"]
    Clf --> Cal["Out-of-Fold Stratified Calibration\n+ Bonferroni LTT + LAC Conformal Set"]
    Cal -->|"Singleton & Above Threshold"| Allow["Local Decision\n(DECIDED / CLEAR_ALLOW)"]
    Cal -->|Ambiguous Set or Low Confidence| Abstain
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

## مقارنة معمارية رباعية

| القدرة | `J-Decision` (`v1.1.0`) | مصنفات التشفير المحلية (`MARBERTv2` / `ModernBERT` + `MAPIE`) | المفككات المقيّدة (`Outlines` / `JSON Schema`) | واجهات السحابة الحدودية (`Gemini Decision-1` / `3.1 Pro`) |
| :--- | :--- | :--- | :--- | :--- |
| **النشر والسيادة** | **`0.0 B` خروج شبكي** · مقابس `Mode 0660 UDS` · سقف `<= 7,702 MiB` (`Q4_0` `3,123–3,466 MiB`) | `0.0 MiB` GPU (`6.43 ms` `MARBERTv2` INT8 على CPU)، تتطلب إعادة تدريب عند تغيّر التسميات (`>= 2` تعديل/سنة) | GPU محلي، تمريرات فك تشفير متعددة (`JSON 32B` يخفض استرجاع الفخاخ إلى `80.67%`) | واجهة سحابية خارجية · تتعارض مع الإقامة الصارمة لـ **المادة 29 من نظام حماية البيانات الشخصية السعودي (`PDPL Article 29`)** |
| **مخططات ديناميكية دون تدريب (`boolean` / `choice` / `score`)** | أصلية عبر التمرير الفردي للاحتمالات اللوغاريتمية + `Radix-62` (`<= 2` تمريرة حتى `K=255`) | غير قابلة للتطبيق على مخططات ديناميكية جديدة (`K=100..255`)؛ وتأخر `NLI` بمقدار `36.5–72.5 pp` | تتطلب تصريف المخطط وتمريرات توليد | أصلية عبر واجهة API السحابية |
| **حدود الشك والمخاطر المعايرة جاهزةً** | معايرة درجة الحرارة خارج العينة + `Bonferroni LTT` (`SAC@1%`/`5%`) + تنبؤ `LAC` متوافق | تتطلب تقسيماً منفصلاً لكل مهمة (`ECE 0.1284–0.1725`) | احتمالات خام غير معايرة | غير معايرة (`Gemini 3.1 Pro` `ECE 0.1333` على `AR-EN`) دون تغليف |
| **كشف الانحراف الداخلي (`OOD`)** | شجرة `pca_residual Whitened Mahalanobis` (`AUROC 0.975–1.000`، و`100%` في `Proof C`) | ضعف كشف الانحراف القريب (`AUROC 0.600–0.748`) | غير مدمج | غير مكشوف عبر الواجهة |
| **الضوابط التنظيمية السعودية والمؤسسية** | قواعد حتمية لـ **`PDPL Article 29`** و**`ZATCA Tags 1..9`** (`/^[3][0-9]{13}[3]$/`) و**`NCA ECC-2:2024`** | شيفرة مخصصة على طبقة التطبيق | شيفرة مخصصة على طبقة التطبيق | شيفرة مخصصة على طبقة التطبيق |

---

## إعداد J-Decision عبر وكيلك الذكي

انسخ أي أمر توجيهي أدناه مباشرةً إلى **Claude Code أو Cursor أو Antigravity أو Windsurf أو Codex أو Copilot أو `J-Agent`** (راجع [`SECURITY.md`](SECURITY.md) لحدود الثقة وسيادة البيانات):

### توجيه 1 — تشغيل نموذج محلي معاير (`llama.cpp` أو `vLLM` أو `Ollama`)

```text
أعدّ J-Decision (@j-tech-sa/decision-cli) كطبقة تحكم محلية للقرارات بصفر خروج شبكي فوق llama.cpp أو vLLM أو Ollama:
1. نفّذ `j-decision probe --backend <llama|vllm|ollama> --url http://127.0.0.1:<port> --json` (أو `--socket <path.sock>`) للتحقق من منشأ الرخص المفتوحة غير المقيدة واحتمالات System-1 اللوغاريتمية.
2. إذا لم تُجهّز ملفات المعايرة لنطاقك بعد، نفّذ `j-decision calibrate` على ملف JSONL المصنّف (يُوصى بـ >= 150-300 سجل لحدود Bonferroni LTT SAC@5% دقيقة) لإنشاء `calibrator.json` و`conformal.json` و`ood-index.json`.
3. شغّل `j-decision serve --cot-mode off --risk-gate --taac-rules gcc_and_global` مربوطاً بمقبس Mode 0660 UDS (`--listen-socket`) أو المضيف المحلي (`--listen-host 127.0.0.1 --listen-port 4460` مع `--listen-api-key-env` عند تفعيل المصادقة) مع تمرير مسارات `--calibrator` و`--conformal` و`--ood-index`.
4. تحقق من استجابة `/health` و`/ready` واختبار `POST /v1/systemone` بإرجاع `outputTokens: 0` و`wanEgressBytes: 0` والحجب الحتمي في Layer-0 للبيانات غير الآمنة أو المخالفة للمادة 29 من نظام حماية البيانات الشخصية السعودي (PDPL Article 29).
```

### توجيه 2 — إضافة الامتثال الحتمي وبوابة المخاطر (`@j-tech-sa/decision` + `@j-tech-sa/decision-taac`)

```text
ادمج @j-tech-sa/decision و@j-tech-sa/decision-taac في خادم TypeScript الخاص بنا لتطبيق حوكمة السياسات الحتمية وتقنيع البيانات الشخصية وفق المادة 29 من نظام حماية البيانات الشخصية السعودي (PDPL Article 29):
1. أنشئ قواعد الامتثال لطبقة Layer-0 عبر `createComplianceRulePack({ preset: 'gcc_and_global' })` واربطها في `createDecisionEngine({ deterministicRules, usePriorDebiasing: false })`.
2. قيّد كل حكم صادر عن النموذج بالرفض الآمن عبر `createDecisionRiskGate({ singletonConfidenceThreshold })` (`allow` | `stepUp` | `deny`) مع ربط سجلات التدقيق ببصمة `gateReceiptSha256`.
3. نقّح المعرّفات الخام قبل التخزين أو التصعيد باستخدام `redactUnmaskedPii(text, { hashSalt })` (مع `hashSalt.length >= 32`؛ ومرّر `{ includeCorporateTin: true }` عند الرغبة في تقنيع الرقم الضريبي المؤسسي لـ ZATCA المكوّن من 15 خانة).
4. أضف اختبارات وحدة تتحقق من حجب مخالفات PDPL Article 29، والفحص الهيكلي لوسوم ZATCA Phase-2 Tags 1..9، وصفر تسرب (0.0 B) للبيانات الشخصية غير المقنّعة.
```

### توجيه 3 — ربط خدمات Python (`AsyncJDecisionClient` / `JDecisionClient`)

```text
اربط خدمة Python الخاصة بنا بطبقة التحكم المحلية لـ J-Decision باستخدام حزمة `j-decision` المعتمدة على المكتبة القياسية فقط:
1. أنشئ `AsyncJDecisionClient` (لتطبيقات asyncio/FastAPI) أو `JDecisionClient` (للعمليات المتزامنة) نحو مقبس Mode 0660 UDS (`socket_path="/run/j-decision/decision.sock"`) أو HTTP المحلي (`base_url="http://127.0.0.1:4460"` مع تمرير `api_key` عند تفعيله في `j-decision serve`).
2. استدعِ `client.evaluate(...)` مع `cot_policy=CotPolicy(mode="off")` ومخططات `noul_question` / `choice_question` / `score_question`، وافحص `verdict.status` و`verdict.gate.action` و`verdict.ood`.
3. حافظ على التعامل بالرفض الآمن (`WanEgressForbiddenError` و`JDecisionHttpError`) بحيث تُرفض المضيفات غير المحلية افتراضياً ولا تُنفّذ نتائج `stepUp` / `deny` أي إجراءات تغييرية تلقائياً.
4. تحقق من نجاح `python3 -m unittest discover -s sdks/python/tests -v` دون اتصال خارجي وبصفر اعتماديات خارجية.
```

---

## البدء السريع بالتشغيل المحلي (`Q4_0` مع `--cot-mode off`)

حمّل ثنائي [`llama-server-decisions`](cpp-patch/README.md) الموقّع بـ `Cosign` لمعماريات `cpu` أو `vulkan` أو `cuda` من **[إصدار GitHub `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0)** (أو ابنِهِ من المصدر)، وحمّل حزمة الأوزان وملفات المعايرة الموثّقة (`25 / 25` ملفاً مرخصاً `Apache-2.0` عند `v1.0.0`) من **[`Hugging Face` (`J-Tech-sa/J-Decision-4B`)](https://huggingface.co/J-Tech-sa/J-Decision-4B)** أو شغّل أي خادم محلي متوافق (`vLLM` أو `Ollama` أو `llama-server`):

<div dir="ltr">

```bash
# 0) تحميل نموذج Q4_0 القياسي ومصنفات artifacts-v1/q4_0/ المتطابقة من Hugging Face (دون الحاجة إلى git clone)
hf download J-Tech-sa/J-Decision-4B \
  --include "j-decision-4b-q4_0.gguf*" \
  --include "artifacts-v1/q4_0/*" \
  --local-dir ./models

# 1) فك ضغط أرشيف ثنائي GitHub Release v1.1.0 (<backend> = cpu أو vulkan أو cuda) وتشغيل الخادم المحلي
# (على أجهزة Vulkan الهجينة Intel/NVIDIA أضف --device Vulkan1 لاستهداف البطاقة المنفصلة)
tar -xzf llama-server-decisions-1.1.0-linux-x86_64-<backend>.tar.gz

./llama-server-decisions-1.1.0-linux-x86_64-<backend>/llama-server-decisions \
  -m ./models/j-decision-4b-q4_0.gguf \
  -ngl 99 -c 4096 --swa-full \
  --host 127.0.0.1 --port 18080

# 2) تشغيل بوابة J-Decision المرتبطة بمصنفات Q4_0 المتطابقة وقواعد الامتثال السعودي
npx --yes @j-tech-sa/decision-cli serve \
  --backend llama \
  --backend-url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --calibrator ./models/artifacts-v1/q4_0/calibrator.json \
  --conformal ./models/artifacts-v1/q4_0/conformal.json \
  --ood-index ./models/artifacts-v1/q4_0/ood-index.json \
  --cot-mode off \
  --risk-gate \
  --taac-rules gcc_and_global \
  --listen-host 127.0.0.1 \
  --listen-port 4460

# 3) تثبيت الحزم أو تشغيل أمثلة المستودع
npm install @j-tech-sa/decision @j-tech-sa/decision-llama @j-tech-sa/decision-taac
pip install j-decision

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

## الحزم والوثائق

| الحزمة / الدليل | الدور التشغيلي | الاعتماديات الخارجية | السجل المباشر | الوثائق المحلية |
| :--- | :--- | :---: | :--- | :--- |
| **`@j-tech-sa/decision`** | المعايرة الطبقية، `Bonferroni LTT`، التنبؤ المتوافق `LAC`، كشف `OOD`، التحقق من منشأ الرخص المفتوحة غير المقيدة | `0` | [`npm @j-tech-sa/decision`](https://www.npmjs.com/package/@j-tech-sa/decision) | [`packages/core/README.md`](packages/core/README.md) |
| **`@j-tech-sa/decision-llama`** | محولات `llama.cpp` و`vLLM` و`Ollama`، ومقابس `Mode 0660 UDS`، والتدرج `createTieredDecisionCascade`، وإيقاف `AbortSignal` | `0` | [`npm @j-tech-sa/decision-llama`](https://www.npmjs.com/package/@j-tech-sa/decision-llama) | [`packages/llama-cpp/README.md`](packages/llama-cpp/README.md) |
| **`@j-tech-sa/decision-taac`** | قواعد `PDPL Art. 29` و`ZATCA Tags 1..9` و`NCA ECC-2:2024` و`CIDR/UTC`، وبوابة المخاطر، وتدقيق `ed25519+ml-dsa-65` | `0` | [`npm @j-tech-sa/decision-taac`](https://www.npmjs.com/package/@j-tech-sa/decision-taac) | [`packages/taac/README.md`](packages/taac/README.md) |
| **`@j-tech-sa/decision-cli`** | أوامر `demo` و`probe` و`calibrate` و`serve` و`eval` و`verify` و`audit-verify` (`--mldsa65-pubkeys`) و`validate-cal` | حزم النطاق فقط | [`npm @j-tech-sa/decision-cli`](https://www.npmjs.com/package/@j-tech-sa/decision-cli) | [`packages/cli/README.md`](packages/cli/README.md) |
| **`j-decision` (`Python`)** | عملاء `JDecisionClient` و`AsyncJDecisionClient` عبر المكتبة القياسية فقط | `0` | [`PyPI j-decision 1.1.0`](https://pypi.org/project/j-decision/1.1.0/) | [`sdks/python/README.md`](sdks/python/README.md) |
| **`llama-server-decisions`** | ملفات `Linux x86_64` (`cpu`، `vulkan`، `cuda sm_75..sm_120a`) مع توقيع `Cosign` و`SBOM` | `llama.cpp` (`MIT`) | [إصدار GitHub `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0) | [`cpp-patch/README.md`](cpp-patch/README.md) |

## الأدلة والوثائق التقنية

تم تطوير **`J-Decision`** بواسطة **`J-Tech`** بصفته طبقة تحكم ومعايرة مستقلة ومرخصة بالكامل تحت **`Apache-2.0`** لتعمل محلياً وبلا أي اعتماديات خارجية:

- [البنية المعمارية للمنصة (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [دليل النشر والتشغيل الإنتاجي وإدارة مخاطر النماذج (`docs/DEPLOYMENT.md`)](docs/DEPLOYMENT.md)
- [دليل المعايرة وحل الأعطال (`docs/CALIBRATION-AND-TROUBLESHOOTING.md`)](docs/CALIBRATION-AND-TROUBLESHOOTING.md)
- [نتائج الاختبارات والشفافية الإحصائية (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)
- [معايرة النماذج الخارجية BYO (`docs/BYO-MODELS.md`)](docs/BYO-MODELS.md)
- [بطاقة النموذج المفتوحة (`docs/HF-MODEL-CARD.md`)](docs/HF-MODEL-CARD.md) · [`training/README.md`](training/README.md) · [`examples/README.md`](examples/README.md)
- السياسات والأمن والمساهمة: [`SECURITY.md`](SECURITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`TRADEMARKS.md`](TRADEMARKS.md) · [`CHANGELOG.md`](CHANGELOG.md)

---

## منظومة J-Tech

طُوّرت المنظومة وتُدار في الرياض، المملكة العربية السعودية تحت علامة **`J-Tech`** ([`starify.thej.sa`](https://starify.thej.sa/)) — **`4` أُسس مفتوحة المصدر بترخيص `Apache-2.0`** تشكّل سلسلة متكاملة: **استشعار (`J-Sigma`) ← قرار (`J-Decision`) ← تنفيذ (`J-TaaC`)** موحّدة داخل بوابة **`J-Airlock`** ثنائية الأبواب، إلى جانب **ركيزتَين تجاريّتَين سياديّتَين خاصّتَين** (`J-Agent` و`J-Cyber`) بكلفة API خارجية `$0.00` وخروج شبكي افتراضي `0.0 B`. يعمل **`J-Decision` بشكل مستقل بنسبة `100%`** بصفر اعتماديات وقت تشغيل خارجية ودون أي ارتباط إلزامي بـ `J-Sigma` أو `J-Airlock` أو `J-TaaC` أو `J-Agent` أو `J-Cyber`. العلامات المحمية وفق [`TRADEMARKS.md`](TRADEMARKS.md) هي **`J-Tech`** و**`J-Decision`** و**`J-TaaC`** و**`J-Sigma`** و**`J-Airlock`** و**`J-Agent`** و**`J-Star`** و**`J-Cyber`**:

| المشروع | الدور | الترخيص |
| :--- | :--- | :---: |
| **`J-Decision`** (`@j-tech-sa/decision*`، `j-decision`) | **قرار:** طبقة تحكم سيادية معايرة لنماذج `BYO` بتمريرة واحدة مع كشف `OOD` وبوابات امتثال عربية وإنجليزية | `Apache-2.0` |
| [**`J-Sigma`**](https://github.com/J-Tech-sa/J-Sigma) (`@j-tech-sa/sigma`) | **استشعار:** مصرّف قواعد Sigma إلى OCSF عبر `6` لهجات ومحركات SQLite/DuckDB/OpenSearch المحلية | `Apache-2.0` |
| [**`J-TaaC`**](https://github.com/J-Tech-sa/J-TaaC) (`@j-tech-sa/taac*`) | **تنفيذ:** محرك عقود الأدوات متعدد الأسطح (`defineTool()` واحد ← REST/OpenAPI `3.1`، وMCP التدريجي، وواجهة Strict-CSP، ومقابس `Mode 0660 UDS`) | `Apache-2.0` |
| [**`J-Airlock`**](https://github.com/J-Tech-sa/J-Airlock) (`@j-tech-sa/airlock*`) | **توحيد:** بوابة عمليات الذكاء الاصطناعي ثنائية الأبواب التي تجمع `J-Sigma` و`J-Decision` و`J-TaaC` مع خزنة خصوصية قابلة للعكس وسلسلة `.jflight` ما بعد الكم | `Apache-2.0` |
| **`J-Agent`** ([`starify.thej.sa`](https://starify.thej.sa/)) | الكائن الهندسي السيادي الخاص (`الكائن التقني`، مدعوم بـ `J-Star`) | تجاري / خاص |
| **`J-Cyber`** ([`starify.thej.sa`](https://starify.thej.sa/)) | منصة العمليات الأمنية السيادية المستقلة (`Blue/Purple/RoE-Red`) | تجاري / خاص |

---

## الأمن والحوكمة والترخيص

- **الأمن والامتثال:** يلتزم `J-Decision` بعدم إجراء أي طلبات شبكية خارجية افتراضياً (`0.0 B` خروج شبكي)، ويدعم حدود إقامة البيانات وحجب البيانات الشخصية وفق **نظام حماية البيانات الشخصية السعودي (المادة 29 - PDPL Article 29)** مع تجزئة سجلات الظل عبر `SHA-256` المملّح وضوابط **الهيئة الوطنية للأمن السيبراني (`NCA ECC-2:2024`)**. للإبلاغ السري عن الثغرات راجع [`SECURITY.md`](SECURITY.md).
- **الحوكمة والعلامات والترخيص:** تحكمه أدلة [`CONTRIBUTING.md`](CONTRIBUTING.md) و[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) و[`TRADEMARKS.md`](TRADEMARKS.md) و[`CHANGELOG.md`](CHANGELOG.md). مرخّص بالكامل بموجب **`Apache-2.0`** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)).
- **المصدر والموقع الرسمي:** طُوّر بواسطة [**`J-Tech`**](https://starify.thej.sa/) في الرياض، المملكة العربية السعودية — [`https://starify.thej.sa/`](https://starify.thej.sa/).

</div>
