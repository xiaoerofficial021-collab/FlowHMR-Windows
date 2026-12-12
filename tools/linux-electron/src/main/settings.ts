import * as fs from 'fs';
import { settingsPath } from './paths';

export interface Settings {
  /** Python interpreter used to launch app.py. Empty means auto-detect. */
  python: string;
  /** Fixed backend port. 0 means pick a free port automatically. */
  port: number;
  /** Inference device passed to app.py --device (auto, cuda, cpu, ...). */
  device: string;
  /** Extra CLI args appended to app.py. */
  extraArgs: string[];
  /** Remembered UI language, mirrored to the web frontend. */
  language: string;
  /** How many times to auto-restart a crashed backend. */
  maxRestarts: number;
}

const DEFAULTS: Settings = {
  python: '',
  port: 0,
  device: 'auto',
  extraArgs: [],
  language: '',
  maxRestarts: 3,
};

export function loadSettings(): Settings {
  try {
    const raw = fs.readFileSync(settingsPath(), 'utf8');
    const parsed = JSON.parse(raw) as Partial<Settings>;
    return { ...DEFAULTS, ...parsed };
  } catch {
    return { ...DEFAULTS };
  }
}

export function saveSettings(patch: Partial<Settings>): Settings {
  const current = loadSettings();
  const next = { ...current, ...patch };
  try {
    fs.mkdirSync(require('path').dirname(settingsPath()), { recursive: true });
    fs.writeFileSync(settingsPath(), JSON.stringify(next, null, 2), 'utf8');
  } catch (error) {
    console.error('[settings] failed to save:', error);
  }
  return next;
}
