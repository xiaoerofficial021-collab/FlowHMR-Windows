/**
 * Mock backend for smoke-testing the Electron shell without a Python/torch env.
 * Serves a page that exercises the pywebview bridge contract and prints PASS/FAIL.
 */
const http = require('http');

const PORT = Number(process.argv[2] || 18080);
const KEY = process.env.FLOWHMR_DESKTOP_CHARACTER_KEY || '';

const html = `<!doctype html><html><head><meta charset="utf-8"><title>FlowHMR shell test</title>
<style>body{background:#1e1e1e;color:#ddd;font:14px sans-serif;padding:24px}
.ok{color:#5DCAA5}.fail{color:#F09595}#log{white-space:pre-line;line-height:1.8}</style></head>
<body><h2>FlowHMR Linux shell — bridge smoke test</h2><div id="log">running…</div>
<script>
window.__shellTest = { readyFired: false, checks: {} };
window.addEventListener('pywebviewready', () => { window.__shellTest.readyFired = true; });
const out = [];
function log(ok, name, extra='') { out.push('<span class="'+(ok?'ok':'fail')+'">'+(ok?'PASS':'FAIL')+'</span> '+name+(extra?' — '+extra:'')); document.getElementById('log').innerHTML = out.join('\\n'); window.__shellTest.checks[name] = !!ok; }
const api = window.pywebview && window.pywebview.api;
log(!!api, 'window.pywebview.api injected');
const expected = ['get_ui_language','set_ui_language','choose_model_folder','choose_model_archive','choose_character_file','open_models_folder','open_runtime_folder','restart_runtime','mcp_settings','mcp_activity','check_updates'];
expected.forEach(k => log(!!(api && api[k]), 'api.'+k));
(async () => {
  if (!api) return;
  try { const lang = await api.get_ui_language(); log(typeof lang === 'string', 'get_ui_language()'); } catch(e){ log(false,'get_ui_language threw'); }
  try { const r = await api.mcp_activity(); log(!!r && r.ok === true, 'mcp_activity()'); } catch(e){ log(false,'mcp_activity threw'); }
  try { const r = await api.get_update_state(); log(r && r.enabled === false, 'get_update_state()'); } catch(e){ log(false,'get_update_state threw'); }
})();
</script></body></html>`;

windowReadyFlag();

function windowReadyFlag() {
  // noop placeholder to keep script simple; flag set below via inline listener
}

const server = http.createServer((req, res) => {
  if (req.url === '/api/mcp/activity') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, items: [] }));
    return;
  }
  if (req.url === '/api/mcp' || req.url.startsWith('/api/mcp?')) {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true }));
    return;
  }
  if (req.url.startsWith('/api/desktop/character-file')) {
    const authenticated = req.headers['x-flowhmr-desktop-key'] === KEY;
    res.writeHead(authenticated ? 200 : 403, { 'Content-Type': 'application/json' });
    res.end(authenticated ? JSON.stringify({ ticket: 'mock', name: 'mock.pmx' }) : JSON.stringify({ error: 'forbidden' }));
    return;
  }
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
  res.end(html);
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`MOCK_READY http://127.0.0.1:${PORT}`);
});
