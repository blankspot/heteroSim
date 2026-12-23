import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  deriveModelLayerProfile,
  parseLockstepLayersSpec,
  resolveGlobalClusterGpus,
} from './lockstepLayers';
import type { ModelSpec } from '../types';

const DEEPSEEK_R1: ModelSpec = {
  id: 'deepseek-r1-671b',
  name: 'DeepSeek-R1 671B',
  attn_type: 'mla',
  num_layers: 61,
  dense_layers: 3,
  moe_layers: 58,
  total_params_b: 671,
  n_routed: 256,
  topk: 8,
};

const KIMI_K25: ModelSpec = {
  id: 'kimi-k2.5',
  name: 'Kimi K2.5',
  attn_type: 'mla',
  num_layers: 61,
  dense_layers: 1,
  moe_layers: 60,
  total_params_b: 1000,
  n_routed: 384,
  topk: 8,
};

const LLAMA_70B: ModelSpec = {
  id: 'llama-3.3-70b',
  name: 'Llama-3.3 70B',
  attn_type: 'gqa',
  num_layers: 80,
  dense_layers: 80,
  moe_layers: 0,
  total_params_b: 70,
  n_routed: 0,
  topk: 0,
};

describe('deriveModelLayerProfile', () => {
  it('detects heterogeneous Dense + MoE segments for DeepSeek-R1', () => {
    const p = deriveModelLayerProfile(DEEPSEEK_R1);
    assert.equal(p.totalLayers, 61);
    assert.equal(p.denseLayers, 3);
    assert.equal(p.moeLayers, 58);
    assert.equal(p.isHeterogeneous, true);
    assert.deepEqual(p.segments, [
      { kind: 'dense', start: 0, end: 2, count: 3 },
      { kind: 'moe', start: 3, end: 60, count: 58 },
    ]);
    assert.deepEqual(p.representativeLayers, [
      { index: 0, kind: 'dense' },
      { index: 3, kind: 'moe' },
    ]);
  });

  it('detects 1 Dense + 60 MoE for Kimi K2.5 and pure Dense for Llama-3.3', () => {
    const k = deriveModelLayerProfile(KIMI_K25);
    assert.equal(k.isHeterogeneous, true);
    assert.deepEqual(k.representativeLayers, [
      { index: 0, kind: 'dense' },
      { index: 1, kind: 'moe' },
    ]);

    const l = deriveModelLayerProfile(LLAMA_70B);
    assert.equal(l.isHeterogeneous, false);
    assert.equal(l.denseLayers, 80);
    assert.equal(l.moeLayers, 0);
    assert.deepEqual(l.representativeLayers, [{ index: 0, kind: 'dense' }]);
  });
});

describe('parseLockstepLayersSpec', () => {
  const dsProfile = deriveModelLayerProfile(DEEPSEEK_R1);

  it('resolves representative, all, dense, and moe presets accurately', () => {
    const rep = parseLockstepLayersSpec('representative', dsProfile);
    assert.equal(rep.mode, 'representative');
    assert.deepEqual(rep.selectedLayers, [
      { index: 0, kind: 'dense' },
      { index: 3, kind: 'moe' },
    ]);

    const all = parseLockstepLayersSpec('all', dsProfile);
    assert.equal(all.mode, 'all');
    assert.equal(all.isFullModel, true);
    assert.equal(all.selectedLayers.length, 61);
    assert.equal(all.denseCount, 3);
    assert.equal(all.moeCount, 58);

    const dense = parseLockstepLayersSpec('dense', dsProfile);
    assert.equal(dense.selectedLayers.length, 3);
    assert.deepEqual(
      dense.selectedLayers.map((x) => x.index),
      [0, 1, 2]
    );

    const moe = parseLockstepLayersSpec('moe', dsProfile);
    assert.equal(moe.selectedLayers.length, 58);
    assert.equal(moe.selectedLayers[0].index, 3);
    assert.equal(moe.selectedLayers[57].index, 60);
  });

  it('parses custom layer indices and inclusive ranges without duplicates', () => {
    const custom = parseLockstepLayersSpec('0-2, 3, L60, 2, 999', dsProfile);
    assert.equal(custom.mode, 'custom');
    assert.deepEqual(custom.selectedLayers, [
      { index: 0, kind: 'dense' },
      { index: 1, kind: 'dense' },
      { index: 2, kind: 'dense' },
      { index: 3, kind: 'moe' },
      { index: 60, kind: 'moe' },
    ]);
    assert.deepEqual(custom.invalidTokens, ['999']);
  });
});

describe('resolveGlobalClusterGpus', () => {
  it('syncs single-node and multi-node GPU counts from global parallel & gpus_per_node', () => {
    const ep8 = resolveGlobalClusterGpus({
      parallel: 'ep8',
      deployment_mode: 'colocated',
    });
    assert.equal(ep8.gpus, 8);
    assert.equal(ep8.nodes, 1);
    assert.equal(ep8.multiNode, false);

    const ep16 = resolveGlobalClusterGpus({
      parallel: 'ep16',
      deployment_mode: 'colocated',
    });
    assert.equal(ep16.gpus, 16);
    assert.equal(ep16.nodes, 2);
    assert.equal(ep16.multiNode, true);

    const tp4 = resolveGlobalClusterGpus({
      parallel: 'tp4',
      deployment_mode: 'colocated',
    });
    assert.equal(tp4.gpus, 4);
    assert.equal(tp4.nodes, 1);
  });

  it('derives pool GPU count and total cluster GPUs in PD disaggregated mode', () => {
    const pd = resolveGlobalClusterGpus({
      parallel: 'ep8',
      deployment_mode: 'pd_disaggregated',
      prefill_parallel: 'tp8',
      decode_parallel: 'ep16',
      prefill_instances: 1,
      decode_instances: 2,
    });
    assert.equal(pd.gpus, 16);
    assert.equal(pd.nodes, 2);
    assert.equal(pd.multiNode, true);
    assert.equal(pd.totalClusterGpus, 40);
  });
});
