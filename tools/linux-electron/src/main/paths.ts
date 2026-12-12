import { app } from 'electron';
import * as fs from 'fs';
import * as path from 'path';

/**
 * Resolve the FlowHMR source tree root in both development and packaged builds.
 * - dev: tools/linux-electron/ is at <repo>/tools/linux-electron, so repo root
 *   is three levels up from the compiled dist/main directory.
 * - packaged: extraResources puts the repo at <resources>/flowhmr.
 */
export function repoRoot(): string {
  if (app.isPackaged) {
    const packaged = path.join(process.resourcesPath, 'flowhmr');
    if (fs.existsSync(path.join(packaged, 'app.py'))) return packaged;
    throw new Error(`Packaged FlowHMR source not found at ${packaged}`);
  }
  // Walk upward from the compiled main dir until we find app.py. This keeps
  // the shell working whether it lives at <repo>/linux-electron or
  // <repo>/tools/linux-electron.
  let dir = __dirname;
  for (let i = 0; i < 6; i += 1) {
    if (fs.existsSync(path.join(dir, 'app.py'))) return dir;
    dir = path.dirname(dir);
  }
  const dev = path.resolve(__dirname, '..', '..', '..', '..');
  if (fs.existsSync(path.join(dev, 'app.py'))) return dev;
  // Fallback: current working directory (useful for `electron .` from repo root).
  const cwd = process.cwd();
  if (fs.existsSync(path.join(cwd, 'app.py'))) return cwd;
  throw new Error('Cannot locate FlowHMR repository root (app.py not found).');
}

/** User data directory for settings, logs and the desktop session key. */
export function userDataDir(): string {
  return app.getPath('userData');
}

export function settingsPath(): string {
  return path.join(userDataDir(), 'settings.json');
}

/** Where backend stdout/stderr is written. */
export function logsDir(): string {
  const dir = path.join(userDataDir(), 'logs');
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}
