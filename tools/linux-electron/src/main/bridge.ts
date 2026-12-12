import { BrowserWindow, dialog, ipcMain, shell } from 'electron';
import * as http from 'http';
import * as path from 'path';
import { repoRoot } from './paths';
import { loadSettings, saveSettings } from './settings';
import { BackendManager } from './backend';

/**
 * Implements the exact `window.pywebview.api` surface that tools/web/static/js
 * expects, so the existing frontend needs zero changes.
 *
 * Frontend calls observed in the web UI:
 *   get_ui_language / set_ui_language        (i18n.js)
 *   choose_model_folder / choose_model_archive (models.js)
 *   open_models_folder                        (models.js)
 *   choose_character_file                     (preview-character.js)
 *   open_runtime_folder                       (runtime.js)
 *   restart_runtime                           (runtime.js)
 *   mcp_settings / mcp_activity               (mcp.js)
 *   check_updates and friends                 (update.js)
 */
/** Set by main process in shell-test mode so bridge HTTP calls reach the mock. */
let testBaseUrl = '';
export function setTestBaseUrl(url: string): void { testBaseUrl = url; }

export function registerBridge(backend: BackendManager, getWindow: () => BrowserWindow | null): void {
  // Language preference, persisted in settings.json.
  ipcMain.handle('native:get_ui_language', async () => loadSettings().language || '');
  ipcMain.handle('native:set_ui_language', async (_e, language: string) => {
    saveSettings({ language: String(language || '') });
    return true;
  });

  // Native folder/file pickers. Electron dialog returns paths directly.
  ipcMain.handle('native:choose_model_folder', async () => pickPath(getWindow(), 'folder'));
  ipcMain.handle('native:choose_model_archive', async () =>
    pickPath(getWindow(), 'file', [
      { name: 'Model archives', extensions: ['zip', 'tar', 'xz', 'gz', 'npz', 'pt', 'pth', 'ckpt', 'safetensors'] },
      { name: 'All files', extensions: ['*'] },
    ])
  );
  ipcMain.handle('native:choose_character_file', async () => {
    const picked = await pickPath(getWindow(), 'file', [
      { name: 'Characters', extensions: ['pmx', 'vrm', 'fbx'] },
      { name: 'All files', extensions: ['*'] },
    ]);
    if (!picked) return null;
    return registerCharacterFile(backend, picked);
  });

  // Open folders in the desktop file manager.
  ipcMain.handle('native:open_models_folder', async () => shell.openPath(path.join(repoRoot(), 'models')));
  ipcMain.handle('native:open_runtime_folder', async () =>
    shell.openPath(path.join(repoRoot(), 'runtime')));

  // Restart the whole backend ("restart runtime" button).
  ipcMain.handle('native:restart_runtime', async () => {
    await backend.restart();
    return true;
  });
  ipcMain.handle('native:reload_backend', async () => {
    await backend.restart();
    return true;
  });
  ipcMain.handle('native:backend_status', async () => backend.status);

  // MCP settings bridge: POST to the local backend with the desktop key header.
  ipcMain.handle('native:mcp_settings', async (_e, body: unknown) =>
    localJsonRequest(backend, '/api/mcp', body ?? null)
  );
  ipcMain.handle('native:mcp_activity', async () =>
    localJsonRequest(backend, '/api/mcp/activity', null)
  );

  // Update endpoints: the Electron build has no in-app self-updater yet, so we
  // report "not available" in the exact shape update.js expects.
  const updateStub = { enabled: false, state: 'idle', available: false, message: 'Updates are managed by your package manager on Linux.' };
  ipcMain.handle('native:get_update_state', async () => updateStub);
  ipcMain.handle('native:check_updates', async () => updateStub);
  ipcMain.handle('native:download_update', async () => ({ error: 'updates_unavailable' }));
  ipcMain.handle('native:stop_update', async () => true);
  ipcMain.handle('native:manual_update', async () => null);
  ipcMain.handle('native:select_update_version', async () => null);
  ipcMain.handle('native:confirm_update_boot', async () => true);
}

// ------------------------------------------------------------------ helpers

async function pickPath(
  win: BrowserWindow | null,
  kind: 'folder' | 'file',
  filters?: Electron.FileFilter[],
): Promise<string | null> {
  const properties: Array<'openDirectory' | 'openFile'> = kind === 'folder' ? ['openDirectory'] : ['openFile'];
  const options: Electron.OpenDialogOptions = {
    title: kind === 'folder' ? '选择文件夹' : '选择文件',
    properties,
    ...(filters ? { filters } : {}),
  };
  const result = win ? await dialog.showOpenDialog(win, options) : await dialog.showOpenDialog(options);
  if (result.canceled || result.filePaths.length === 0) return null;
  return result.filePaths[0];
}

/** Register a chosen character file with the backend, mirroring desktop.py. */
async function registerCharacterFile(backend: BackendManager, filePath: string): Promise<unknown> {
  const body = JSON.stringify({ file: filePath });
  const status = backend.status;
  if (status.state !== 'running') return { error: 'character_file', error_code: 'backend_offline' };
  return localRawRequest(backend, 'POST', '/api/desktop/character-file', body, {
    'Content-Type': 'application/json',
  });
}

function localJsonRequest(backend: BackendManager, endpoint: string, body: unknown): Promise<unknown> {
  const payload = body === null ? undefined : JSON.stringify(body);
  return localRawRequest(backend, body === null ? 'GET' : 'POST', endpoint, payload,
    body === null ? {} : { 'Content-Type': 'application/json' });
}

function localRawRequest(
  backend: BackendManager,
  method: string,
  endpoint: string,
  body?: string,
  headers: Record<string, string> = {},
): Promise<unknown> {
  return new Promise((resolve) => {
    const status = backend.status;
    let port = status.port;
    if (testBaseUrl) {
      try { port = Number(new URL(testBaseUrl).port) || port; } catch { /* keep resolved port */ }
    } else if (status.state !== 'running') {
      resolve({ error: 'backend_offline' });
      return;
    }
    const req = http.request({
      host: '127.0.0.1',
      port,
      path: endpoint,
      method,
      headers: {
        ...headers,
        'X-FlowHMR-Desktop-Key': backend.sessionKey, // same key desktop.py uses
      },
      timeout: 15000,
    }, (res) => {
      let data = '';
      res.setEncoding('utf8');
      res.on('data', (chunk) => { data += chunk; });
      res.on('end', () => {
        if (res.statusCode && res.statusCode >= 400) {
          resolve({ error: `http_${res.statusCode}`, detail: data.slice(0, 300) });
          return;
        }
        try {
          resolve(data ? JSON.parse(data) : {});
        } catch {
          resolve(data || {});
        }
      });
    });
    req.on('error', (error) => resolve({ error: 'request_failed', detail: error.message }));
    req.on('timeout', () => { req.destroy(); resolve({ error: 'request_timeout' }); });
    if (body) req.write(body);
    req.end();
  });
}
