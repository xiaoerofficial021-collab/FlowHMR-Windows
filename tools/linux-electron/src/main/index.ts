import {
  app, BrowserWindow, Menu, MenuItemConstructorOptions, nativeImage, Tray,
  shell, dialog, ipcMain,
} from 'electron';
import * as crypto from 'crypto';
import * as path from 'path';
import { BackendManager } from './backend';
import { registerBridge, setTestBaseUrl } from './bridge';
import { loadSettings } from './settings';
import { repoRoot } from './paths';

const isDev = process.argv.includes('--dev');

let mainWindow: BrowserWindow | null = null;
let tray: Tray | null = null;
let backend: BackendManager | null = null;
let testBackendUrl = '';

// Generate the same kind of session key desktop.py creates with token_urlsafe(32).
const sessionKey = crypto.randomBytes(32).toString('base64url');

// Single instance: a second launch focuses the existing window (replaces C# Mutex).
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });
  void bootstrap();
}

async function bootstrap(): Promise<void> {
  await app.whenReady();

  const settings = loadSettings();
  backend = new BackendManager(settings, sessionKey);
  registerBridge(backend, () => mainWindow);

  // SHELL_TEST_URL lets us smoke-test the Electron shell against a mock HTTP
  // backend without installing Python/torch. Not used in normal operation.
  const shellTestUrl = process.env.SHELL_TEST_URL;
  if (shellTestUrl) {
    testBackendUrl = shellTestUrl;
    setTestBaseUrl(shellTestUrl);
    createWindow();
    installMenu();
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) createWindow();
    });
    return;
  }

  backend.onState((status) => {
    // Push backend status to the renderer for a small native status badge.
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('backend:state', status);
    }
    updateTray(status.state);
  });

  createTray();

  // Start the Python backend before showing the window so the page loads once.
  try {
    await backend.start();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    void dialog.showErrorBox(
      'FlowHMR backend failed to start',
      `${message}\n\nCheck logs in ${app.getPath('userData')}/logs and make sure Python 3.10 + dependencies are installed (see docs/install.md).`,
    );
    app.quit();
    return;
  }

  createWindow();
  installMenu();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
}

function createWindow(): void {
  const status = backend?.status;
  const url = testBackendUrl || `http://127.0.0.1:${status!.port}`;
  mainWindow = new BrowserWindow({
    title: 'FlowHMR',
    width: 1440,
    height: 900,
    minWidth: 960,
    minHeight: 640,
    backgroundColor: '#252525',
    show: false,
    icon: path.join(__dirname, '..', '..', 'resources', 'icon.png'),
    webPreferences: {
      preload: path.join(__dirname, '..', 'preload', 'index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  mainWindow.once('ready-to-show', () => mainWindow?.show());

  // Route external links to the system browser, keep local UI in the window.
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('http://127.0.0.1') || url.startsWith('http://localhost')) {
      return { action: 'allow' };
    }
    void shell.openExternal(url);
    return { action: 'deny' };
  });

  // If a tray exists, minimize to tray on close; otherwise let the app quit
  // (before-quit handles backend cleanup).
  mainWindow.on('close', (event) => {
    if (tray && mainWindow?.isVisible()) {
      event.preventDefault();
      mainWindow.hide();
    }
  });

  mainWindow.on('closed', () => { mainWindow = null; });

  if (testBackendUrl) {
    // Capture page JS errors for diagnostics (Electron 45 event signature).
    mainWindow.webContents.on('console-message', (event) => {
      if (event.level === 'error' || event.level === 'warning') {
        console.log(`[renderer:${event.level}] ${event.message}`);
      }
    });
    void mainWindow.loadURL(url).then(async () => {
      // Automated bridge verification for shell smoke tests.
      await new Promise((r) => setTimeout(r, 2500)); // let the real UI render
      const result = await mainWindow!.webContents.executeJavaScript(`
        (() => {
          const s = window.__shellTest || { readyFired: false, checks: {} };
          return {
            readyFired: s.readyFired,
            checks: s.checks,
            allPass: s.readyFired && Object.keys(s.checks).length >= 14 && Object.values(s.checks).every(Boolean),
            bodyText: (document.getElementById('log')?.textContent || '').trim().slice(0, 500),
            realUI: {
              title: document.title,
              hasDropzone: !!document.getElementById('dropzone'),
              hasImport: !!document.getElementById('menuImport'),
              hasLanguage: !!document.getElementById('languageSelect'),
              hasPreview: !!document.getElementById('previewBox'),
              bodyLen: document.body.innerText.length,
              errors: Reflect.get(window, '__shellErrors') || [],
              bodySnippet: document.body.innerText.slice(0, 200)
            }
          };
        })()
      `).catch((error) => ({ error: String(error) }));
      const fs = require('fs');
      fs.writeFileSync(
        path.join(app.getPath('userData'), 'shell-test-result.json'),
        JSON.stringify(result, null, 2),
      );
      console.log('[shell-test] result:', JSON.stringify(result));
    });
  } else if (isDev) {
    void mainWindow.loadURL(`${url}?dev=1`);
    mainWindow.webContents.openDevTools({ mode: 'detach' });
  } else {
    void mainWindow.loadURL(url);
  }
}

function installMenu(): void {
  const template: MenuItemConstructorOptions[] = [
    {
      label: 'FlowHMR',
      submenu: [
        { label: 'About', click: () => void dialog.showMessageBox({
          type: 'info', title: 'FlowHMR (Linux)', message: 'FlowHMR Linux desktop shell',
          detail: `Source: ${repoRoot()}\nBackend: ${backend?.status.url || testBackendUrl || 'not started'}`,
        }) },
        { type: 'separator' },
        { label: 'Quit', accelerator: 'CmdOrCtrl+Q', click: () => app.quit() },
      ],
    },
    {
      label: 'View',
      submenu: [
        { label: 'Reload', accelerator: 'CmdOrCtrl+R', click: () => mainWindow?.reload() },
        { label: 'Toggle DevTools', accelerator: 'F12', click: () => mainWindow?.webContents.toggleDevTools() },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { role: 'togglefullscreen' },
      ],
    },
    {
      label: 'Backend',
      submenu: [
        { label: 'Restart backend', click: () => void backend?.restart() },
        { label: 'Open logs folder', click: () => void shell.openPath(path.join(app.getPath('userData'), 'logs')) },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function createTray(): void {
  try {
    const iconPath = path.join(__dirname, '..', '..', 'resources', 'icon.png');
    const icon = nativeImage.createFromPath(iconPath).resize({ width: 22, height: 22 });
    tray = new Tray(icon.isEmpty() ? nativeImage.createEmpty() : icon);
    tray.setToolTip('FlowHMR');
    updateTray('stopped');
    tray.on('click', () => {
      if (mainWindow?.isVisible()) mainWindow.hide();
      else mainWindow?.show();
    });
    const contextMenu = Menu.buildFromTemplate([
      { label: 'Open FlowHMR', click: () => mainWindow?.show() },
      { label: 'Restart backend', click: () => void backend?.restart() },
      { type: 'separator' },
      { label: 'Quit', click: () => app.quit() },
    ]);
    tray.setContextMenu(contextMenu);
  } catch (error) {
    // Tray is optional (e.g. no system tray in a minimal WM); don't block startup.
    console.warn('[shell] tray unavailable:', error);
    tray = null;
  }
}

function updateTray(state: string): void {
  if (!tray) return;
  const labels: Record<string, string> = {
    stopped: 'FlowHMR — backend stopped',
    starting: 'FlowHMR — starting…',
    running: 'FlowHMR — ready',
    ready: 'FlowHMR — ready',
    stopping: 'FlowHMR — stopping…',
    crashed: 'FlowHMR — backend crashed',
  };
  tray.setToolTip(labels[state] || 'FlowHMR');
}

// Cleanup: kill the whole backend process group on quit.
app.on('before-quit', () => {
  backend?.stop();
});
app.on('will-quit', () => {
  backend?.stop();
});
process.on('exit', () => {
  backend?.stop();
});
