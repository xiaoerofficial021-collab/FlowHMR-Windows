/**
 * Verify BackendManager auto-detects a project-local .venv.
 * Stubs electron + repoRoot via require cache so no real repo/Electron needed.
 */
const path = require('path');
const fs = require('fs');
const Module = require('module');

const fakeRepo = path.join(__dirname, '.venv-test-repo');
const venvPython = path.join(fakeRepo, '.venv', 'bin', 'python');
fs.mkdirSync(path.dirname(venvPython), { recursive: true });

// The venv "python" is just a wrapper that reports a version and runs fake-app.py.
const wrapper = path.join(path.dirname(venvPython), 'python');
fs.writeFileSync(wrapper, `#!/bin/sh
if [ "$1" = "--version" ]; then echo "Python 3.10.14"; exit 0; fi
exec python3 "${path.join(__dirname, 'fake-app.py')}" "$@"
`, { mode: 0o755 });
fs.writeFileSync(path.join(fakeRepo, 'app.py'), 'print("stub")');

const origLoad = Module._load;
Module._load = function (request, parent, isMain) {
  if (request === 'electron') {
    return { app: { isPackaged: false, getPath: () => path.join(__dirname, '.venv-test-userdata') } };
  }
  if (request === './paths') {
    // Intercept the compiled paths module's exports for the backend's import.
    const result = origLoad(request, parent, isMain);
    result.repoRoot = () => fakeRepo;
    result.logsDir = () => { const d = path.join(__dirname, '.venv-test-logs'); fs.mkdirSync(d, { recursive: true }); return d; };
    return result;
  }
  return origLoad(request, parent, isMain);
};

const { BackendManager } = require('../dist/main/backend.js');

const settings = {
  python: '', port: 0, device: 'auto', extraArgs: [], language: '', maxRestarts: 0,
};
const backend = new BackendManager(settings, 'venv-test-key');

(async () => {
  console.log('1. resolving python with auto-detection (no explicit setting)...');
  const status = await backend.start();
  console.log('   status:', JSON.stringify(status));
  if (status.state !== 'running') throw new Error('backend not running');
  backend.stop();
  console.log('2. VENV DETECTION TEST PASSED');
  process.exit(0);
})().catch((error) => {
  console.error('TEST FAILED:', error.message);
  process.exit(1);
});
