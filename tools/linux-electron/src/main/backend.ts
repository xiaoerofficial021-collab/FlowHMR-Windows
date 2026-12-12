import { ChildProcess, spawn, spawnSync } from 'child_process';
import * as fs from 'fs';
import * as net from 'net';
import * as path from 'path';
import { logsDir, repoRoot } from './paths';
import { Settings } from './settings';

export type BackendState = 'stopped' | 'starting' | 'running' | 'stopping' | 'crashed';

export interface BackendStatus {
  state: BackendState;
  port: number;
  url: string;
  pid: number | null;
  restarts: number;
  lastError: string;
}

/**
 * Owns the Python web backend process.
 *
 * Responsibilities:
 *  - pick a free port and spawn `app.py --host 127.0.0.1 --port <port>`
 *  - wait until BOTH the stdout "ready" marker and a real TCP connect succeed
 *    (server.py prints "ready" before binding the socket)
 *  - capture stdout/stderr into rotating-ish log files under userData/logs
 *  - auto-restart a crashed backend a bounded number of times
 *  - kill the entire process group on shutdown (detached spawn + -pid)
 */
export class BackendManager {
  private child: ChildProcess | null = null;
  private state: BackendState = 'stopped';
  private port = 0;
  private restarts = 0;
  private lastError = '';
  private intentionalStop = false;
  private logStream: fs.WriteStream | null = null;
  private stateListeners = new Set<(s: BackendStatus) => void>();

  constructor(
    private settings: Settings,
    public readonly sessionKey: string,
  ) {}

  get status(): BackendStatus {
    return {
      state: this.state,
      port: this.port,
      url: this.state === 'running' ? `http://127.0.0.1:${this.port}` : '',
      pid: this.child?.pid ?? null,
      restarts: this.restarts,
      lastError: this.lastError,
    };
  }

  onState(fn: (s: BackendStatus) => void): () => void {
    this.stateListeners.add(fn);
    return () => this.stateListeners.delete(fn);
  }

  private emit(): void {
    const snapshot = this.status;
    for (const fn of this.stateListeners) {
      try { fn(snapshot); } catch (error) { console.error('[backend] listener error', error); }
    }
  }

  private setState(next: BackendState, detail = ''): void {
    this.state = next;
    if (detail) this.lastError = detail;
    console.log(`[backend] state -> ${next}${detail ? ` (${detail})` : ''}`);
    this.emit();
  }

  /** Start or restart the backend. Resolves when ready (or throws). */
  async start(): Promise<BackendStatus> {
    if (this.state === 'running' || this.state === 'starting') return this.status;
    this.intentionalStop = false;
    this.setState('starting');

    const repo = repoRoot();
    const python = await this.resolvePython();
    const port = await findFreePort(this.settings.port);
    this.port = port;

    const args = [
      path.join(repo, 'app.py'),
      '--host', '127.0.0.1',
      '--port', String(port),
      '--device', this.settings.device,
      ...this.settings.extraArgs,
    ];

    const logPath = path.join(logsDir(), `backend-${stamp()}.log`);
    this.logStream = fs.createWriteStream(logPath, { flags: 'a' });
    this.writeLog(`[shell] spawning ${python} ${args.join(' ')} (cwd=${repo})`);

    const env: NodeJS.ProcessEnv = { ...process.env };
    env.PYTHONUNBUFFERED = '1';
    env.FLOWHMR_DESKTOP_CHARACTER_KEY = this.sessionKey;
    // Use the pinned local DINOv3 source instead of downloading from GitHub.
    const localDinov3 = path.join(repo, '.cache', 'dinov3');
    if (fs.existsSync(path.join(localDinov3, 'hubconf.py'))) {
      env.FLOWHMR_DINOV3_LOCAL = localDinov3;
    }
    // Local IPC must never go through an HTTP proxy (WorkBuddy-style proxies break 127.0.0.1).
    env.NO_PROXY = appendNoProxy(env.NO_PROXY || env.no_proxy);
    env.no_proxy = env.NO_PROXY;
    for (const key of ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']) {
      delete env[key];
    }

    let stdoutBuf = '';
    let readyFromStdout = false;
    let resolveReady: (() => void) | null = null;
    let rejectReady: ((e: Error) => void) | null = null;
    const readyPromise = new Promise<void>((resolve, reject) => {
      resolveReady = resolve;
      rejectReady = reject;
    });
    let settled = false;
    const settleReady = (fn: () => void) => {
      if (settled) return;
      settled = true;
      fn();
    };

    const child = spawn(python, args, {
      cwd: repo,
      env,
      detached: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    this.child = child;

    const handleOutput = (chunk: Buffer, stream: 'stdout' | 'stderr') => {
      const text = chunk.toString('utf8');
      this.writeLog(text, stream);
      const combined = stream === 'stdout' ? (stdoutBuf + text) : '';
      if (stream === 'stdout') {
        stdoutBuf = combined.length > 8192 ? combined.slice(-4096) : combined;
        if (!readyFromStdout && combined.includes(READY_MARKER)) {
          readyFromStdout = true;
          // stdout marker is printed before the socket binds; poll the port.
          void waitForPort(port, 30_000).then(() => {
            settleReady(() => resolveReady?.());
          }).catch((error) => {
            settleReady(() => rejectReady?.(new Error(`Backend printed ready but port ${port} never opened: ${error}`)));
          });
        }
      }
    };

    child.stdout?.on('data', (chunk: Buffer) => handleOutput(chunk, 'stdout'));
    child.stderr?.on('data', (chunk: Buffer) => handleOutput(chunk, 'stderr'));
    child.on('error', (error) => {
      this.writeLog(`[shell] spawn error: ${error.message}`);
      settleReady(() => rejectReady?.(error));
    });
    child.on('exit', (code, signal) => {
      this.writeLog(`[shell] process exited code=${code} signal=${signal ?? ''}`);
      if (this.child === child) this.child = null;
      if (!this.intentionalStop && this.state !== 'stopped' && this.state !== 'stopping') {
        this.handleCrash(`backend exited (code=${code}, signal=${signal ?? ''})`);
      }
    });

    const timeout = new Promise<never>((_, reject) => {
      const timer = setTimeout(() => reject(new Error(`Backend did not become ready within ${START_TIMEOUT / 1000}s`)), START_TIMEOUT);
      readyPromise.finally(() => clearTimeout(timer));
    });

    try {
      await Promise.race([readyPromise, timeout]);
    } catch (error) {
      this.stop();
      this.lastError = error instanceof Error ? error.message : String(error);
      this.setState('crashed', this.lastError);
      throw error;
    }

    this.state = 'running';
    this.emit();
    return this.status;
  }

  /** Stop the backend and its whole process group. */
  stop(): void {
    this.intentionalStop = true;
    this.setState('stopping');
    const child = this.child;
    this.child = null;
    if (child?.pid) killGroup(child.pid, 'SIGTERM');
    this.closeLog();
    this.state = 'stopped';
    this.emit();
  }

  /** Restart the backend (used by the "restart runtime" native API). */
  async restart(): Promise<BackendStatus> {
    this.stop();
    await wait(400);
    return this.start();
  }

  private handleCrash(detail: string): void {
    this.lastError = detail;
    this.closeLog();
    if (this.restarts < this.settings.maxRestarts) {
      this.restarts += 1;
      console.warn(`[backend] crash #${this.restarts}: ${detail}; restarting...`);
      this.setState('crashed', detail);
      void wait(1000).then(() => this.start()).catch((error) => {
        this.setState('crashed', error instanceof Error ? error.message : String(error));
      });
    } else {
      this.setState('crashed', `${detail} (max restarts reached)`);
    }
  }

  private async resolvePython(): Promise<string> {
    // 1. Explicit setting wins.
    if (this.settings.python) {
      if (!fs.existsSync(this.settings.python)) throw new Error(`Configured Python not found: ${this.settings.python}`);
      return this.settings.python;
    }

    // 2. Project-local virtual environments (venv / conda-created .venv).
    //    These take priority over system Python so a correctly prepared venv
    //    is picked up automatically without touching settings.json.
    const repo = repoRoot();
    const venvCandidates = [
      path.join(repo, '.venv', 'bin', 'python'),
      path.join(repo, '.venv', 'bin', 'python3'),
      path.join(repo, 'venv', 'bin', 'python'),
      path.join(repo, 'runtime', 'venv', 'bin', 'python'),
    ];
    for (const candidate of venvCandidates) {
      if (!fs.existsSync(candidate)) continue;
      const probe = spawnSync(candidate, ['--version'], { encoding: 'utf8' });
      if (probe.status === 0) {
        console.log(`[shell] using project venv: ${candidate} (${(probe.stdout || probe.stderr).trim()})`);
        return candidate;
      }
    }

    // 3. Fall back to system Python.
    for (const candidate of ['python3', 'python']) {
      const result = spawnSync(candidate, ['--version'], { encoding: 'utf8' });
      if (result.status === 0) {
        const version = (result.stdout || result.stderr).trim();
        console.log(`[shell] using system Python: ${candidate} (${version})`);
        if (!/Python 3\.10\b/.test(version)) {
          console.warn(`[shell] ${candidate} is ${version}; this project is validated with Python 3.10.`);
        }
        return candidate;
      }
    }
    throw new Error(
      'No Python interpreter found. Create a venv (python3.10 -m venv .venv) or set settings.python.',
    );
  }

  private writeLog(text: string, stream?: 'stdout' | 'stderr'): void {
    const prefix = stream ? `[${stream}] ` : '';
    try {
      this.logStream?.write(stream ? prefix + text : text);
    } catch { /* logging must never break the backend */ }
    if (stream === 'stderr') {
      // Also surface to the Electron console for developers.
      process.stderr.write(`[python] ${text}`);
    }
  }

  private closeLog(): void {
    this.logStream?.end();
    this.logStream = null;
  }
}

// ------------------------------------------------------------------ helpers

const READY_MARKER = 'FlowHMR web demo ready';
const PORT_POLL_MS = 300;
const START_TIMEOUT = 120_000;

function stamp(): string {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function appendNoProxy(existing?: string): string {
  const parts = (existing || '').split(',').map((p) => p.trim()).filter(Boolean);
  for (const host of ['127.0.0.1', 'localhost', '::1']) {
    if (!parts.includes(host)) parts.push(host);
  }
  return parts.join(',');
}

/** Ask the OS for a free TCP port, or validate a fixed one. */
export function findFreePort(preferred = 0): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on('error', reject);
    server.listen(preferred, '127.0.0.1', () => {
      const address = server.address();
      const port = typeof address === 'object' && address ? address.port : preferred;
      server.close(() => resolve(port));
    });
  });
}

async function waitForPort(port: number, timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await canConnect(port)) return;
    await wait(PORT_POLL_MS);
  }
  throw new Error(`Timed out waiting for port ${port}`);
}

function canConnect(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = new net.Socket();
    socket.setTimeout(500);
    const done = (ok: boolean) => {
      socket.destroy();
      resolve(ok);
    };
    socket.once('connect', () => done(true));
    socket.once('error', () => done(false));
    socket.once('timeout', () => done(false));
    socket.connect(port, '127.0.0.1');
  });
}

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Kill a detached process group (negative pid) so workers die with Python. */
function killGroup(pid: number, signal: NodeJS.Signals): void {
  try {
    process.kill(-pid, signal);
  } catch (error) {
    // Fallback to killing just the process if group kill fails.
    try { process.kill(pid, signal); } catch { /* already gone */ }
  }
}
