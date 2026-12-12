import { contextBridge, ipcRenderer } from 'electron';

/**
 * Reproduce the pywebview JS contract used by tools/web/static/js/*.js.
 * The frontend checks `window.pywebview?.api?.<method>` for feature detection
 * and listens for the `pywebviewready` event, so we must provide both.
 */
const api = {
  get_ui_language: (): Promise<string> => ipcRenderer.invoke('native:get_ui_language'),
  set_ui_language: (language: string): Promise<boolean> =>
    ipcRenderer.invoke('native:set_ui_language', language),

  choose_model_folder: (): Promise<string | null> => ipcRenderer.invoke('native:choose_model_folder'),
  choose_model_archive: (): Promise<string | null> => ipcRenderer.invoke('native:choose_model_archive'),
  choose_character_file: (): Promise<unknown> => ipcRenderer.invoke('native:choose_character_file'),

  open_models_folder: (): Promise<unknown> => ipcRenderer.invoke('native:open_models_folder'),
  open_runtime_folder: (): Promise<unknown> => ipcRenderer.invoke('native:open_runtime_folder'),

  restart_runtime: (): Promise<boolean> => ipcRenderer.invoke('native:restart_runtime'),
  reload_backend: (): Promise<boolean> => ipcRenderer.invoke('native:reload_backend'),
  backend_status: (): Promise<unknown> => ipcRenderer.invoke('native:backend_status'),

  mcp_settings: (body: unknown): Promise<unknown> => ipcRenderer.invoke('native:mcp_settings', body),
  mcp_activity: (): Promise<unknown> => ipcRenderer.invoke('native:mcp_activity'),

  get_update_state: (): Promise<unknown> => ipcRenderer.invoke('native:get_update_state'),
  check_updates: (manual?: boolean): Promise<unknown> => ipcRenderer.invoke('native:check_updates', manual),
  download_update: (): Promise<unknown> => ipcRenderer.invoke('native:download_update'),
  stop_update: (): Promise<unknown> => ipcRenderer.invoke('native:stop_update'),
  manual_update: (): Promise<unknown> => ipcRenderer.invoke('native:manual_update'),
  select_update_version: (version: string): Promise<unknown> =>
    ipcRenderer.invoke('native:select_update_version', version),
  confirm_update_boot: (): Promise<unknown> => ipcRenderer.invoke('native:confirm_update_boot'),
};

contextBridge.exposeInMainWorld('pywebview', { api });

// pywebview fires this once its API bridge is ready. The frontend listens for
// it to sync language, MCP settings and update state. Dispatch after a tick so
// all listeners registered during initial script evaluation are attached.
window.addEventListener('DOMContentLoaded', () => {
  setTimeout(() => {
    window.dispatchEvent(new Event('pywebviewready'));
  }, 0);
});

// Record uncaught errors so the shell smoke test can report them.
const errors: string[] = [];
window.addEventListener('error', (e) => {
  errors.push(`${e.message} @ ${e.filename}:${e.lineno}`);
});
window.addEventListener('unhandledrejection', (e) => {
  errors.push(`unhandledrejection: ${String((e as PromiseRejectionEvent).reason)}`);
});
contextBridge.exposeInMainWorld('__shellErrors', errors);
