import test from 'node:test';
import assert from 'node:assert/strict';
import { validatePythonScriptContent } from './download.ts';

test('validatePythonScriptContent accepts valid Python extractor script', () => {
  const sample = [
    '#!/usr/bin/env python3',
    '"""Demo script"""',
    'import sys',
    '',
    'def main(argv=None):',
    '    return 0',
    '',
    'if __name__ == "__main__":',
    '    sys.exit(main())',
  ].join('\n');

  const res = validatePythonScriptContent(sample);
  assert.equal(res.ok, true);
  assert.equal(res.lines, 9);
  assert.ok(res.sizeBytes > 80);
});

test('validatePythonScriptContent rejects HTML proxy/login redirect pages', () => {
  const html = '<!DOCTYPE html><html><head><title>Sign in</title></head><body>Redirect</body></html>';
  const res = validatePythonScriptContent(html);
  assert.equal(res.ok, false);
  assert.match(res.reason || '', /HTML/i);
});

test('validatePythonScriptContent rejects JSON error responses and truncated files', () => {
  const jsonErr = '{"error":"Extractor script not found"}';
  assert.equal(validatePythonScriptContent(jsonErr).ok, false);

  const truncated = '#!/usr/bin/env python3\nprint("hello")\n';
  assert.equal(validatePythonScriptContent(truncated).ok, false);
});
