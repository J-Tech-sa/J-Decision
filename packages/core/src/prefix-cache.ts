import { DecisionValidationError } from './schema.ts';

export interface PrefixCacheOptions {
  readonly maxEntries?: number;
  readonly ttlMs?: number;
  readonly now?: () => number;
}

export interface PrefixCacheStats {
  readonly size: number;
  readonly maxEntries: number;
  readonly hits: number;
  readonly misses: number;
  readonly evictions: number;
  readonly expirations: number;
}

interface CacheEntry<T> {
  readonly value: T;
  readonly insertedAtMs: number;
}

/**
 * Bounded LRU + optional TTL cache for content-free prior logits and compiled prompt prefixes.
 */
export class PrefixCache<T = unknown> {
  readonly maxEntries: number;
  readonly ttlMs?: number;

  private readonly now: () => number;
  private readonly entries = new Map<string, CacheEntry<T>>();
  private hits = 0;
  private misses = 0;
  private evictions = 0;
  private expirations = 0;

  constructor(options: PrefixCacheOptions = {}) {
    const maxEntries = options.maxEntries ?? 256;
    if (!Number.isInteger(maxEntries) || maxEntries < 1) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `PrefixCache maxEntries must be an integer >= 1 (got ${String(maxEntries)}).`,
      );
    }
    if (options.ttlMs !== undefined && (!Number.isFinite(options.ttlMs) || options.ttlMs <= 0)) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `PrefixCache ttlMs must be finite and > 0 (got ${String(options.ttlMs)}).`,
      );
    }
    this.maxEntries = maxEntries;
    if (options.ttlMs !== undefined) {
      this.ttlMs = options.ttlMs;
    }
    this.now = options.now ?? (() => Date.now());
  }

  get size(): number {
    this.pruneExpired();
    return this.entries.size;
  }

  has(key: string): boolean {
    const existing = this.entries.get(key);
    if (existing === undefined) {
      return false;
    }
    if (this.isExpired(existing)) {
      this.entries.delete(key);
      this.expirations += 1;
      return false;
    }
    return true;
  }

  get(key: string): T | undefined {
    const existing = this.entries.get(key);
    if (existing === undefined) {
      this.misses += 1;
      return undefined;
    }
    if (this.isExpired(existing)) {
      this.entries.delete(key);
      this.expirations += 1;
      this.misses += 1;
      return undefined;
    }
    // Refresh LRU order
    this.entries.delete(key);
    this.entries.set(key, existing);
    this.hits += 1;
    return existing.value;
  }

  set(key: string, value: T): this {
    if (this.entries.has(key)) {
      this.entries.delete(key);
    } else if (this.entries.size >= this.maxEntries) {
      this.pruneExpired();
      while (this.entries.size >= this.maxEntries) {
        const oldestKey = this.entries.keys().next().value;
        if (oldestKey === undefined) {
          break;
        }
        this.entries.delete(oldestKey);
        this.evictions += 1;
      }
    }
    this.entries.set(key, {
      value,
      insertedAtMs: this.now(),
    });
    return this;
  }

  delete(key: string): boolean {
    return this.entries.delete(key);
  }

  clear(): void {
    this.entries.clear();
  }

  stats(): PrefixCacheStats {
    this.pruneExpired();
    return {
      size: this.entries.size,
      maxEntries: this.maxEntries,
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      expirations: this.expirations,
    };
  }

  private isExpired(entry: CacheEntry<T>): boolean {
    return this.ttlMs !== undefined && this.now() - entry.insertedAtMs > this.ttlMs;
  }

  private pruneExpired(): void {
    if (this.ttlMs === undefined) {
      return;
    }
    for (const [key, entry] of this.entries.entries()) {
      if (this.isExpired(entry)) {
        this.entries.delete(key);
        this.expirations += 1;
      }
    }
  }
}
