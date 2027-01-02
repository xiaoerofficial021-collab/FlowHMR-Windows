import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { initCapture28 } from '../tools/web/static/js/capture28.js';
import { catalogs, setLanguage } from '../tools/web/static/js/i18n.js';

const markup = readFileSync(new URL('../tools/web/index.html', import.meta.url), 'utf8');

// Settings do not require WebGL, a loaded video, a real PMX or a camera service.
test('capture settings keep the selected area and opt-in switches across language changes', () => {
  const nodes = [];
  class Element extends EventTarget {
    constructor(id) { super(); this.id=id; nodes.push(this); }
    attrs = new Map();
    classList = {toggle() {}};
    dataset = {};
    style = {};
    append() {}
    setAttribute(k,v) { this.attrs.set(k, String(v)); }
    getAttribute(k) { return this.attrs.get(k); }
    removeAttribute(k) { this.attrs.delete(k); }
    getBoundingClientRect() { return {width:0,height:0}; }
  }
  for (const match of markup.matchAll(/\sid="([^"]+)"/g)) new Element(match[1]);
  const get = id => nodes.find(e => e.id===id);
  const saved = ['document','window','ResizeObserver'].map(k => [k, Object.getOwnPropertyDescriptor(globalThis,k)]);
  try {
    globalThis.document = Object.assign(new EventTarget(), {
      documentElement: {}, getElementById: get, createElement: () => new Element(),
      querySelectorAll: () => nodes.filter(e => e.attrs.has('data-live-text')),
    });
    globalThis.window = new EventTarget();
    globalThis.ResizeObserver = class { observe() {} };
    const bind = id => {
      const button = get(id);
      assert.ok(button, id);
      const toggle = {get: () => button.getAttribute('aria-checked')==='true',
        set: value => button.setAttribute('aria-checked', !!value)};
      button.addEventListener('click', () => toggle.set(!toggle.get()));
      return toggle;
    };

    const controls = initCapture28(bind, () => {});
    controls.apply({});
    assert.equal(controls.read().contact32, false);
    assert.equal(controls.read().auto_camera_export, false);
    assert.equal(controls.read().image_fit31, true);
    const region = [.1,0,.7,1];
    controls.apply({capture_style:'game', capture_area:region, auto_camera_export:true,
      camera_name28:'  Side view  ', contact32:true, gesture_guard:false});
    const settings = controls.read();
    assert.deepEqual(JSON.parse(settings.capture_area), region);
    assert.equal(settings.contact32, true);
    assert.equal(settings.camera_name28, 'Side view');
    for (const [language, strings] of Object.entries(catalogs)) {
      setLanguage(language);
      assert.equal(get('motion28_contact32').getAttribute('aria-label'), strings['capture.contact']);
      assert.equal(get('pickArea28').textContent, strings['capture.repick']);
      assert.deepEqual(controls.read(), settings);
    }
    get('motion28_contact32').dispatchEvent(new Event('click'));
    assert.equal(controls.read().contact32, false);
    get('optStyle28').value='live';
    get('optStyle28').onchange();
    assert.equal(controls.read().capture_area, '');
    assert.equal(controls.read().gesture_guard, false);
    assert.equal(controls.read().auto_camera_export, true);
  } finally {
    setLanguage('zh-CN');
    for (const [k,desc] of saved) {
      if (desc) Object.defineProperty(globalThis,k,desc);
      else delete globalThis[k];
    }
  }
});
