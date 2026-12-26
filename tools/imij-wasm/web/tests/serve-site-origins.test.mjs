import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import os from 'node:os';

const scriptPath = resolve(fileURLToPath(new URL('../scripts/serve-site-origins.mjs', import.meta.url)));

function freePort() {
  return new Promise((resolvePort, reject) => {
    const s = http.createServer();
    s.listen(0, '127.0.0.1', () => {
      const { port } = s.address();
      s.close(() => resolvePort(port));
    });
    s.on('error', reject);
  });
}

function rawHttpStatus(port, target) {
  return new Promise((resolveStatus, reject) => {
    const sock = net.connect(port, '127.0.0.1', () => {
      sock.write(`GET ${target} HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\n\r\n`);
    });
    let data = '';
    sock.setEncoding('utf8');
    sock.on('data', chunk => { data += chunk; });
    sock.on('end', () => {
      const m = /^HTTP\/1\.1 (\d{3})/.exec(data);
      resolveStatus(m ? Number(m[1]) : 0);
    });
    sock.on('error', reject);
  });
}

test('serve-site-origins rejects SSRF, path traversal, and protocol-relative targets', async () => {
  const tmpBase = process.env.TMPDIR || join(os.homedir(), 'tmp');
  mkdirSync(tmpBase, { recursive: true });
  const stage = mkdtempSync(join(tmpBase, 'imi-serve-origin-test-'));
  writeFileSync(join(stage, 'index.html'), '<!doctype html><title>ok</title>');
  writeFileSync(join(stage, '404.html'), '<!doctype html><title>404</title>');

  let upstreamHits = 0;
  const upstream = http.createServer((req, res) => {
    upstreamHits++;
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    res.end(`upstream:${req.url}`);
  });
  await new Promise(r => upstream.listen(0, '127.0.0.1', r));
  const upPort = upstream.address().port;
  const pagePort = await freePort();
  const dataPort = await freePort();

  const proc = spawn(
    process.execPath,
    [scriptPath, stage, String(pagePort), String(dataPort), '--data-mode', 'proxy', '--upstream', `http://127.0.0.1:${upPort}`],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  );
  await new Promise((resolveReady, reject) => {
    let out = '';
    proc.stdout.on('data', d => {
      out += d.toString();
      if (out.includes('page origin')) resolveReady();
    });
    proc.on('exit', code => reject(new Error(`server exited early (${code})`)));
  });

  try {
    // Valid data path proxies to upstream.
    const ok = await fetch(`http://127.0.0.1:${dataPort}/d/test_scene-1.imij?x=1`);
    assert.equal(ok.status, 200);
    assert.equal(await ok.text(), 'upstream:/d/test_scene-1.imij?x=1');
    assert.equal(upstreamHits, 1);

    // Valid page path serves staged index.
    const pageOk = await fetch(`http://127.0.0.1:${pagePort}/`);
    assert.equal(pageOk.status, 200);
    assert.match(await pageOk.text(), /<title>ok<\/title>/);

    // SSRF / host-override / path-traversal targets MUST be rejected with 400 and never hit upstream.
    const badDataTargets = [
      '//evil.example/foo',
      `http://127.0.0.1:${dataPort}//evil.example/foo`,
      'https://evil.example/foo',
      '/\\evil.example/foo',
      '/%5cevil.example/foo',
      '/d/../../secret',
      '/d/%2e%2e/secret',
      '/d//double-slash',
    ];
    for (const bad of badDataTargets) {
      const status = await rawHttpStatus(dataPort, bad);
      assert.equal(status, 400, `expected 400 for data target ${bad}, got ${status}`);
    }
    assert.equal(upstreamHits, 1, 'rejected requests must never reach upstream');

    // Page origin rejects protocol-relative, backslash, and malformed targets.
    for (const bad of ['//evil.example/index.html', '/\\evil.example/index.html', 'http://evil.example/', '/%ZZ']) {
      const status = await rawHttpStatus(pagePort, bad);
      assert.equal(status, 400, `expected 400 for page target ${bad}, got ${status}`);
    }
  } finally {
    proc.kill();
    await new Promise(r => upstream.close(r));
    rmSync(stage, { recursive: true, force: true });
  }
});
