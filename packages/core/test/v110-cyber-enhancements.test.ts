import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  computeSignedNgramSketch128d,
  fitWhitenedOodIndex,
  WhitenedMahalanobisBallTree,
} from '../src/index.ts';

describe('v1.1.0 Core OOD signed_ngram_jl_128d projection consistency', () => {
  it('supports projected signed_ngram_jl_128d artifacts with inputDimension === 128 and rejects > 128 projectionDim on leading_slice', () => {
    const samples = Array.from({ length: 30 }, (_, i) =>
      computeSignedNgramSketch128d(
        i % 2 === 0
          ? `Enterprise network containment check #${i} inside authorized VLAN`
          : `فحص أمني روتيني رقم ${i} ضمن النطاق المصرح به`,
      ),
    );
    const languages = samples.map((_, i) => (i % 2 === 0 ? ('en' as const) : ('ar' as const)));

    const projected = fitWhitenedOodIndex({
      vectors: samples,
      featureSource: 'signed_ngram_jl_128d',
      languages,
      minLanguageSamples: 10,
      projectionDim: 32,
      projectionMode: 'pca_residual',
    });

    assert.equal(projected.featureSource, 'signed_ngram_jl_128d');
    assert.equal(projected.inputDimension, 128);
    assert.equal(projected.dimension, 32);

    const tree = WhitenedMahalanobisBallTree.fromJSON(projected);
    assert.equal(tree.inputDimension, 128);
    assert.equal(tree.dimension, 32);

    const nearQuery = tree.queryNearest(samples[0]!, 'signed_ngram_jl_128d', 'en');
    assert.equal(nearQuery.isOod, false);

    assert.throws(
      () =>
        fitWhitenedOodIndex({
          vectors: samples,
          featureSource: 'signed_ngram_jl_128d',
          languages,
          minLanguageSamples: 10,
          projectionDim: 129,
          projectionMode: 'leading_slice',
        }),
      /exceeds vector dimension/i,
    );
  });
});
