/**
 * Unit-test BackendManager's process lifecycle without the Electron GUI.
 * Stubs the `paths` module (electron.app is unavailable in plain Node) by
 * requiring the compiled backend with a require cache shim.
 */
const path = require('path');
const Module = require('module');

const OUT = path.join(__dirname, '.fake-app-key.txt');
const SETTINGS = {
  python: process.execPath, // run fake-app.py with a python shim below
  port: 0,
  device: 'auto',
  extraArgs: [],
  language: '',
  maxRestarts: 1,
};

// Stub electron module so paths.ts can be imported in plain Node.
const origLoad = Module._load;
Module._load = function (request, parent, isMain) {
  if (request === 'electron') {
    return {
      app: {
        isPackaged: false,
        getPath: () => path.join(__dirname, '.test-userdata'),
      },
    };
  }
  return origLoad(request, parent, isMain);
};

const { BackendManager } = require('../dist/main/backend.js');
const { repoRoot } = require('../dist/main/paths.js');
process.env.FAKE_APP_KEY_OUT = OUT;

// Point repoRoot at this scripts dir so app.py resolves to fake-app.py.
// We monkey-patch by creating a fake app.py that execs fake-app.py via python3 shim.
const fs = require('fs');
const fakeRepo = path.join(__dirname, '.test-repo');
fs.mkdirSync(fakeRepo, { recursive: true });
if (!fs.existsSync(path.join(fakeRepo, 'app.py'))) {
  fs.writeFileSync(path.join(fakeRepo, 'app.py'), 'print("stub")');
}

const settings = { ...SETTINGS };
// Override python to a wrapper that runs fake-app.py with the exact argv app.py gets.
const wrapper = path.join(__dirname, '.python-wrapper.sh');
fs.writeFileSync(wrapper, `#!/bin/sh\nexec python3 "${path.join(__dirname, 'fake-app.py')}" "$@"\n`, { mode: 0o755 });
settings.python = wrapper;

const key = 'test-session-key-12345';
const backend = new BackendManager(settings, key);

(async () => {
  console.log('1. starting backend...');
  const status = await backend.start();
  console.log('   status:', JSON.stringify(status));
  if (status.state !== 'running') throw new Error('backend not running after start()');
  if (!status.url.includes('http://127.0.0.1:')) throw new Error('bad url');

  console.log('2. checking session key propagation...');
  await new Promise((r) => setTimeout(r, 100));
  const receivedKey = fs.readFileSync(OUT, 'utf8');
  if (receivedKey !== key) throw new Error(`session key mismatch: ${receivedKey}`);
  console.log('   key propagated OK');

  console.log('3. stopping backend (kill process group)...');
  const pid = status.pid;
  backend.stop();
  if (backend.status.state !== 'stopped') throw new Error('backend not stopped');
  await new Promise((r) => setTimeout(r, 200));
  let alive = true;
  try { process.kill(pid, 0); } catch { alive = false; }
  console.log(`   pid ${pid} alive after stop: ${alive}`);
  if (alive) throw new Error('backend process still alive after stop()');

  console.log('4. ALL BACKEND TESTS PASSED');
  process.exit(0);
})().catch((error) => {
  console.error('TEST FAILED:', error.message);
  process.exit(1);
});
