// Run with node --test tests/hand_contact.mjs (Node 22+).
import { readFile } from "node:fs/promises";
import test from "node:test";
import assert from "node:assert/strict";

const base = new URL("../tools/web/static/", import.meta.url);
const three = new URL("vendor/three/three.module.min.js", base);
async function load(name) {
  const src = await readFile(new URL("js/" + name + ".js", base), "utf8");
  return import("data:text/javascript;base64," +
    Buffer.from(src.replace(/from ['"]three['"]/, "from " + JSON.stringify(three.href))).toString("base64"));
}
const { contactWeights31 } = await load("pmx-pair31");
const { decodeGuide31 } = await load("guide31");

function fixture(n) {
  const guide = decodeGuide31(new ArrayBuffer(315 * 4 * n), n);
  guide.measured.fill(1);
  guide.reliability.fill(1);
  for (let f = 0; f < n; ++f) {
    for (let s = 0; s < 2; ++s) {
      const side = s ? -1 : 1, start = f * 84 + 42 * s;
      const p = (i, x, y) => guide.xy.set([120 + x * side, 100 + y], start + i * 2);
      p(0, 37, 0);
      p(4, 1, 2);
      p(5, 25, -16);
      p(6, 14, -22);
      p(8, 1, -12);
    }
  }
  return { frames: n, guide31: guide };
}

test("reject malformed guidance lengths", () => {
  assert.equal(decodeGuide31(new ArrayBuffer(100), 10), null);
  assert.deepEqual([...contactWeights31({ frames: 2 })], [0, 0]);
});
test("require repeated two-handed observations", () => {
  const m = fixture(12);
  assert.ok(contactWeights31(m).some(x => x > 0));
  m.guide31.measured.fill(0, 4);
  assert.ok(contactWeights31(m).every(x => x === 0));
});
test("cut boundaries and duplicate cels cannot confirm a transient pose", () => {
  const m = fixture(4);
  m.guide31.cut[2] = 1;
  assert.ok(contactWeights31(m).every(x => x === 0));
  m.guide31.cut.fill(2, 1);
  assert.ok(contactWeights31(m).every(x => x === 0));
});
