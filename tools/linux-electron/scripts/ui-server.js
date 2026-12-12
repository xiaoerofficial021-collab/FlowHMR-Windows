/**
 * UI preview server: serves the REAL web frontend (tools/web/index.html) with
 * minimal mock API responses so the full FlowHMR interface renders immediately,
 * without waiting for torch/models. Once the real backend is ready, run app.py
 * instead — this is only a bootstrapping preview.
 *
 *   node scripts/ui-server.js [port]   (default 18090)
 */
const http = require('http');
const fs = require('fs');
const path = require('path');

const REPO = path.resolve(__dirname, '..', '..', '..');
const WEB = path.join(REPO, 'tools', 'web');
const PORT = Number(process.argv[2] || 18090);
const KEY = process.env.FLOWHMR_DESKTOP_CHARACTER_KEY || 'preview';

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.png': 'image/png',
  '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.wasm': 'application/wasm',
  '.ico': 'image/x-icon', '.mp4': 'video/mp4', '.woff': 'font/woff',
  '.woff2': 'font/woff2', '.ttf': 'font/ttf',
};

const STAGES = [
  { name: 'upload', label: '导入', detail: '' },
  { name: 'detect', label: '人物检测', detail: '' },
  { name: 'slam', label: '相机估计', detail: '' },
  { name: 'sam', label: 'SAM 3D Body', detail: '' },
  { name: 'v2m', label: '动作生成', detail: '' },
];

const DEFAULTS = {
  ckpt: 'flowhmr_latest', steps: 20, cfg_scale: 1.0, seed: 0,
  camera_mode: 'static', vggt_interval: 1, sam_chunk_size: 16,
  sam_hand_stride: 1, postprocess: false,
};

const MODEL_ITEMS = [
  { id: 'flowhmr_latest', name: 'FlowHMR', status: 'missing', required: true, blocking: true },
  { id: 'yolox', name: 'YOLOX', status: 'missing', required: true, blocking: true },
  { id: 'sam-3d-body', name: 'SAM 3D Body', status: 'missing', required: true, blocking: true },
  { id: 'vggt-omega', name: 'VGGT-Omega', status: 'missing', required: true, blocking: true },
  { id: 'body', name: 'SMPL-H 体型', status: 'missing', required: true, blocking: true },
];

function info() {
  return {
    model: 'flowhmr_latest', device: 'cuda:0',
    device_backend: { kind: 'nvidia', device: 'cuda:0', runtime: null },
    models_loaded: false,
    model_files: { items: MODEL_ITEMS, downloadable: [], download_sizes: {}, download_bytes: 0,
      download: { status: 'idle' }, 'import': { status: 'idle' } },
    runtime: { supported: false, ready: true, active: null, selected: null, label: '预览模式' },
    steps: 20, fps: 30, defaults: DEFAULTS, stages: STAGES, max_upload_mb: 512,
    postprocess_available: false, hamer_available: false, torso_available: false,
    crossing_available: false, body_variants: [], body_reference: null,
    sam_manual_default: 16, camera_on_cpu_for_amd_igpu: false, sam_hybrid_available: false,
    preview_mode: true,
  };
}

function json(res, data, status = 200) {
  const body = JSON.stringify(data);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body), 'Cache-Control': 'no-store' });
  res.end(body);
}

function serveStatic(req, res, urlPath) {
  let rel = decodeURIComponent(urlPath.split('?')[0]);
  if (rel === '/' || rel === '') rel = '/index.html';
  const file = path.join(WEB, rel.replace(/^\/+/, ''));
  if (!file.startsWith(WEB)) { res.writeHead(403); res.end(); return; }
  fs.stat(file, (err, st) => {
    if (err || !st.isFile()) { res.writeHead(404); res.end('not found'); return; }
    const ext = path.extname(file).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
}

const server = http.createServer((req, res) => {
  const url = req.url || '/';

  if (url.startsWith('/api/info')) return json(res, info());
  if (url.startsWith('/api/jobs')) {
    if (/\/api\/jobs\/[^/]+\/select$/.test(url)) return json(res, { ok: true });
    if (req.method === 'GET' && /\/api\/jobs\/[^/?]+$/.test(url)) {
      return json(res, { id: url.split('/')[3], status: 'preview', scene: null, progress: 0 });
    }
    if (req.method === 'DELETE') return json(res, { ok: true });
    // history.js expects { jobs: [...], next_cursor, total, ... }, not a bare array.
    return json(res, { cursor: null, next_cursor: null, deletable_count: 0,
      jobs: [], total: 0, now: Math.floor(Date.now() / 1000) });
  }
  if (url.startsWith('/api/models')) {
    if (url.includes('/verify')) return json(res, { ok: true });
    return json(res, { status: 'idle', items: [], downloadable: [] });
  }
  if (url.startsWith('/api/runtime')) return json(res, { supported: false, ready: true, active: null, label: '预览' });
  if (url.startsWith('/api/desktop/session')) { res.writeHead(204); res.end(); return; }
  if (url.startsWith('/api/mcp/activity')) return json(res, { items: [] });
  if (url.startsWith('/api/mcp')) return json(res, { ok: true, enabled: false });
  if (url.startsWith('/api/ui/events')) { res.writeHead(200, { 'Content-Type': 'text/event-stream' }); res.end(); return; }
  if (url.startsWith('/api/')) return json(res, { ok: true });
  // Frontend references /static/*, files live in tools/web/static/*
  if (url.startsWith('/static/')) {
    const rel = url.replace('/static/', '/');
    const file = path.join(WEB, 'static', rel.replace(/^\/+/, ''));
    if (!file.startsWith(path.join(WEB, 'static'))) { res.writeHead(403); res.end(); return; }
    fs.stat(file, (err, st) => {
      if (err || !st.isFile()) { res.writeHead(404); res.end('not found'); return; }
      res.writeHead(200, { 'Content-Type': MIME[path.extname(file).toLowerCase()] || 'application/octet-stream' });
      fs.createReadStream(file).pipe(res);
    });
    return;
  }

  return serveStatic(req, res, url);
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`UI_PREVIEW_READY http://127.0.0.1:${PORT}`);
});
