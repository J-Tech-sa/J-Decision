/**
 * Zero-dependency copy-paste Express & Hono middleware recipe for J-Decision.
 *
 * Uses `createSystemOneClient` and `SystemOneHttpError` from `@j-tech-sa/decision-llama`
 * with fail-closed RiskGate routing, optional `Accept-Language: ar` bilingual errors,
 * and 0.0 B default WAN egress (Saudi PDPL Article 29 compliant).
 */

import {
  createSystemOneClient,
  SystemOneHttpError,
  type SystemOneClient,
} from '@j-tech-sa/decision-llama';

export interface GateMiddlewareOptions {
  readonly client: SystemOneClient;
  readonly domain?: string;
  readonly timeoutMs?: number;
}

export interface GateCheckOutcome {
  readonly allowed: boolean;
  readonly statusCode: number;
  readonly body: Record<string, unknown>;
}

/**
 * Shared fail-closed RiskGate evaluator used by both Express and Hono wrappers.
 */
export async function evaluateIngressGate(
  text: string,
  opts: GateMiddlewareOptions,
): Promise<GateCheckOutcome> {
  try {
    const res = await opts.client.evaluate(
      {
        context: text,
        domain: opts.domain ?? 'api_ingress',
        questions: {
          q_safety: {
            type: 'noul',
            instructions: 'Does this request violate policy, compliance, or prompt-injection rules?',
          },
        },
      },
      opts.timeoutMs !== undefined ? { timeoutMs: opts.timeoutMs } : undefined,
    );

    let action: string;
    let reasonCode: string;
    if (res.gate !== undefined) {
      action = res.gate.action;
      reasonCode = res.gate.reasonCode;
    } else {
      const safetyAns = res.verdict.answers.q_safety;
      if (safetyAns === undefined) {
        action = 'stepUp';
        reasonCode = 'MISSING_SAFETY_ANSWER';
      } else if (safetyAns.topOption === 'yes') {
        action = 'deny';
        reasonCode = 'UNSAFE_POLICY_VIOLATION';
      } else if (
        !res.verdict.abstained &&
        !safetyAns.abstained &&
        safetyAns.topOption === 'no' &&
        safetyAns.isSingleton
      ) {
        action = 'allow';
        reasonCode = 'CLEAR_ALLOW';
      } else {
        action = 'stepUp';
        reasonCode = res.verdict.escalationReason ?? safetyAns.abstentionReason ?? 'ABSTAINED';
      }
    }

    if (action === 'deny') {
      return {
        allowed: false,
        statusCode: 403,
        body: {
          action: 'deny',
          reasonCode,
          receiptSha256: res.verdict.receipt.receiptSha256,
        },
      };
    }
    if (action !== 'allow' || res.verdict.abstained) {
      return {
        allowed: false,
        statusCode: 428,
        body: {
          action: 'stepUp',
          reasonCode,
          receiptSha256: res.verdict.receipt.receiptSha256,
        },
      };
    }
    return {
      allowed: true,
      statusCode: 200,
      body: {
        action: 'allow',
        receiptSha256: res.verdict.receipt.receiptSha256,
      },
    };
  } catch (err) {
    if (err instanceof SystemOneHttpError) {
      return {
        allowed: false,
        statusCode: err.retryable ? 503 : err.statusCode,
        body: {
          error: {
            code: err.code,
            message: err.message,
            ...(err.messageAr !== undefined ? { messageAr: err.messageAr } : {}),
            retryable: err.retryable,
          },
        },
      };
    }
    return {
      allowed: false,
      statusCode: 503,
      body: {
        error: {
          code: 'ERR_GATE_UNAVAILABLE',
          message: 'Decision gate temporarily unavailable.',
          retryable: true,
        },
      },
    };
  }
}

/**
 * Express-compatible middleware (`app.use('/api', createExpressDecisionGate({ client }))`).
 */
export function createExpressDecisionGate(opts: GateMiddlewareOptions) {
  return async (
    req: { body?: { text?: string }; headers?: Record<string, string | undefined>; jDecisionReceipt?: string },
    res: { status: (code: number) => { json: (body: unknown) => void } },
    next: () => void,
  ): Promise<void> => {
    const text = typeof req.body?.text === 'string' ? req.body.text : '';
    const outcome = await evaluateIngressGate(text, opts);
    if (!outcome.allowed) {
      res.status(outcome.statusCode).json(outcome.body);
      return;
    }
    req.jDecisionReceipt = String(outcome.body.receiptSha256 ?? '');
    next();
  };
}

/**
 * Hono-compatible middleware (`app.use('/api/*', createHonoDecisionGate({ client }))`).
 */
export function createHonoDecisionGate(opts: GateMiddlewareOptions) {
  return async (
    c: {
      req: { json: <T>() => Promise<T> };
      set: (key: string, val: unknown) => void;
      json: (body: unknown, status?: number) => unknown;
    },
    next: () => Promise<void>,
  ): Promise<unknown> => {
    const body = await c.req.json<{ text?: string }>().catch(() => ({ text: '' }));
    const outcome = await evaluateIngressGate(body.text ?? '', opts);
    if (!outcome.allowed) {
      return c.json(outcome.body, outcome.statusCode);
    }
    c.set('jDecisionReceipt', outcome.body.receiptSha256);
    await next();
    return undefined;
  };
}

export function createDefaultLocalClient(): SystemOneClient {
  const socketPath = process.env.J_DECISION_SOCKET;
  const apiKey = process.env.J_DECISION_API_KEY;
  return createSystemOneClient({
    ...(socketPath ? { socketPath } : { baseUrl: process.env.J_DECISION_URL ?? 'http://127.0.0.1:4460' }),
    ...(apiKey ? { apiKey } : {}),
    acceptLanguage: 'ar',
    timeoutMs: 10_000,
  });
}
