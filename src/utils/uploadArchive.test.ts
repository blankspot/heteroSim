import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CHUNK_UPLOAD_BYTES,
  formatUploadMb,
  planArchiveUploadChunks,
  shouldUseChunkedUpload,
} from './uploadArchive.ts';

test('CHUNK_UPLOAD_BYTES is exactly 30 MiB (safely below 32 MiB proxy limit)', () => {
  assert.equal(CHUNK_UPLOAD_BYTES, 30 * 1024 * 1024);
  assert.equal(shouldUseChunkedUpload(CHUNK_UPLOAD_BYTES), false);
  assert.equal(shouldUseChunkedUpload(CHUNK_UPLOAD_BYTES + 1), true);
  assert.equal(shouldUseChunkedUpload(100 * 1024 * 1024), true);
});

test('planArchiveUploadChunks partitions arbitrary sizes into exact contiguous 30 MB slices', () => {
  const total = 95 * 1024 * 1024 + 123;
  const slices = planArchiveUploadChunks(total);
  assert.equal(slices.length, 4);
  assert.deepEqual(
    slices.map((s) => s.index),
    [0, 1, 2, 3]
  );
  assert.equal(slices[0].start, 0);
  assert.equal(slices[0].size, CHUNK_UPLOAD_BYTES);
  assert.equal(slices[1].start, CHUNK_UPLOAD_BYTES);
  assert.equal(slices[1].size, CHUNK_UPLOAD_BYTES);
  assert.equal(slices[2].start, CHUNK_UPLOAD_BYTES * 2);
  assert.equal(slices[2].size, CHUNK_UPLOAD_BYTES);
  assert.equal(slices[3].start, CHUNK_UPLOAD_BYTES * 3);
  assert.equal(slices[3].size, 5 * 1024 * 1024 + 123);
  assert.equal(slices[3].end, total);

  // Exact multiple produces no empty trailing chunk
  const exact = planArchiveUploadChunks(CHUNK_UPLOAD_BYTES * 2);
  assert.equal(exact.length, 2);
  assert.equal(exact[1].end, CHUNK_UPLOAD_BYTES * 2);

  // Zero or negative produces empty array
  assert.deepEqual(planArchiveUploadChunks(0), []);
  assert.deepEqual(planArchiveUploadChunks(-10), []);
});

test('formatUploadMb formats megabytes cleanly', () => {
  assert.equal(formatUploadMb(30 * 1024 * 1024), '30.0 MB');
  assert.equal(formatUploadMb(150 * 1024 * 1024), '150 MB');
});
