import assert from "node:assert/strict";
import { test } from "node:test";
import { videoLayout } from "../tools/web/static/js/preview-overlay.js";
import { dragRegion, initCrossingRegion, regionPoint } from "../tools/web/static/js/crossing-region.js";
import { rerunJob, uploadVideo } from "../tools/web/static/js/api.js";

const square = { clientWidth: 400, clientHeight: 400 };
const portrait = { ...square, videoWidth: 800, videoHeight: 1600 };
const box = [0.25, 0.25, 0.75, 0.75];

test("contain excludes bars in either orientation, clamps captured drags and ignores clicks", () => {
  assert.equal(videoLayout(square), null);
  const tall = videoLayout(portrait);
  const wide = videoLayout({ ...square, videoWidth: 1600, videoHeight: 800 });
  assert.equal(regionPoint(90, 100, tall), null);
  assert.equal(regionPoint(100, 310, wide), null);
  assert.deepEqual(regionPoint(150, 100, tall), [.25, .25]);
  assert.deepEqual(regionPoint(100, 150, wide), [.25, .25]);
  assert.deepEqual(regionPoint(-10, 500, wide, true), [0, 1]);
  assert.deepEqual(dragRegion([.75, .25], [.25, .75], wide), box);
  assert.equal(dragRegion([0, 0], [.005, 1], wide), null);
});

test("source edits survive resize and cancellation but cannot leak to another video", () => {
  const nodes = {};
  const get = id => nodes[id] ??= Object.assign(new EventTarget(), {
    setAttribute() {}, classList: { toggle(name, on) { this[name] = on; } },
  });
  globalThis.window = new EventTarget();
  globalThis.document = { getElementById: get };
  globalThis.MutationObserver = class {
    constructor(fn) { this.fn = fn; }
    observe(toggle) { toggle.change = this.fn; }
  };
  const toggle = get("optCrossing");
  toggle.getAttribute = () => "true";
  get("trimStartValue").valueAsNumber = 31;
  const video = Object.assign(get("video"), portrait, { readyState: 0, duration: 10, pause() { this.paused = true; } });
  const canvas = Object.assign(get("canvas"), square, {
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 200, height: 200 }),
    setPointerCapture() {}, hasPointerCapture: () => false, scrollIntoView() {},
  });
  const clock = { ready: true, timeOf: f => f / 30 };
  const editor = initCrossingRegion({ video, canvas, clock, refreshOverlay() {}, syncControls() {} });
  const click = id => get(id).dispatchEvent(new Event("click"));
  const point = (type, clientX, clientY) => canvas.dispatchEvent(Object.assign(new Event(type),
    { pointerId: 1, isPrimary: true, button: 0, clientX, clientY }));
  editor.setEditable(true);
  assert.ok(get("crossingRegion").classList.hidden);
  video.readyState = 2;
  video.dispatchEvent(new Event("loadeddata"));
  assert.ok(!get("crossingRegion").classList.hidden);
  click("crossingDraw");
  assert.equal(video.currentTime, 0.5 / 30); // seed at source opening, even for a trimmed job
  assert.equal(get("trimStartValue").valueAsNumber, 31);
  point("pointerdown", 135, 170);
  point("pointerup", 85, 70);
  assert.deepEqual(editor.read(), box);
  const strokes = [];
  const ctx = { save() {}, restore() {}, setLineDash() {}, strokeRect(...args) { strokes.push(args); } };
  editor.draw(ctx, videoLayout({ ...portrait, clientWidth: 200, clientHeight: 200 }), 0);
  editor.draw(ctx, videoLayout(portrait), 30);
  assert.deepEqual(strokes, [[75, 50, 50, 100]]);
  click("crossingDraw");
  point("pointerdown", 110, 120);
  point("pointermove", 160, 200);
  window.dispatchEvent(Object.assign(new Event("keydown"), { key: "Escape" }));
  point("pointerup", 160, 200);
  assert.deepEqual(editor.read(), box);
  toggle.disabled = true;
  toggle.change();
  assert.equal(editor.read(), null);
  toggle.disabled = false;
  toggle.change();
  assert.deepEqual(editor.read(), box);
  click("crossingClear");
  assert.equal(editor.read(), null);
  editor.reset(box);
  assert.deepEqual(editor.read(), box);
  editor.reset();
  assert.equal(editor.read(), null);
});

test("multipart uploads encode the region as JSON or empty; reruns preserve arrays, null and omission", async t => {
  let form, body;
  globalThis.XMLHttpRequest = class {
    upload = {};
    open() {}
    send(data) { form = data; this.status = 200; this.responseText = '{"job_id":"a"}'; this.onload(); }
  };
  t.mock.method(globalThis, "fetch", async (_, options) => {
    body = JSON.parse(options.body);
    return { ok: true, json: () => ({ job_id: "b" }) };
  });
  for (const region of [box, null]) {
    const params = { crossing_opt: true, crossing_seed_region: region };
    await uploadVideo(new Blob(), params);
    assert.equal(form.get("crossing_seed_region"), region ? JSON.stringify(region) : "");
    assert.equal(form.get("crossing_opt"), "true");
    await rerunJob("a", params);
    assert.deepEqual(body, params);
  }
  await rerunJob("other", { crossing_opt: true });
  assert.ok(!Object.hasOwn(body, "crossing_seed_region"));
});
