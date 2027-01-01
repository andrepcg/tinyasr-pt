// The dictation page's own parts: held-back names and the microphone's resampler. Run by tests/test_page.py: node --test tests/page.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Safe, toText, toWords } from "../runtime/safe/safe.mjs";
import { unzip } from "../runtime/safe/engine.mjs";
import { holdBack, parts } from "../page/preview.mjs";
import { Resampler } from "../page/mic.mjs";

const data = JSON.parse(new TextDecoder().decode(await unzip(await readFile(new URL("../runtime/safe/names.json.gz", import.meta.url)))));
const safe = new Safe(data), held = text => holdBack(toWords(text), safe);

test("preview: no listed drug is ever shown, brand or substance, in any spelling of its accents and capitals", () => {
  for (const [name] of [...data.names, ...data.rivals]) {
    for (const said of [name, name.toUpperCase(), name.normalize("NFD"), `${name},`]) {
      const words = held(`Tome ${said} à noite`).split(" ");
      const big = name.split(/[^\p{L}\p{N}]+/u).filter(w => w.length > 3);
      for (const w of big) assert.ok(!words.some(x => x.toLowerCase().includes(w.toLowerCase())), `${said}: ${words}`);
    }
  }
});

test("preview: near misses are held back too, ordinary words are not", () => {
  assert.equal(held("Tome patoprazol, em jejum"), "Tome … em jejum");
  assert.equal(held("Tome ampla gliflozina de manhã"), "Tome ampla … de manhã");
  assert.equal(held("Bom dia, sente-se por favor."), "Bom dia, sente-se por favor.");
  assert.equal(held("Tome parace"), "Tome …");
  assert.equal(held("Vou para"), "Vou para");
  assert.equal(held("omeprazol paracetamol"), "…");
  assert.equal(held(""), "");
});

test("finished text: a doubtful word is marked, and the text stays the same", () => {
  const words = safe.mark(toWords("Tome cetocornazol, dois por dia.")), p = parts(words);
  assert.deepEqual(p.filter(x => x.doubt).map(x => x.text), ["cetocornazol,"]);
  assert.equal(p.map(x => x.text).join(""), toText(words));
  assert.deepEqual(parts([]), []);
});

const tone = (hz, rate, seconds = 0.5) => Float32Array.from({ length: rate * seconds }, (_, i) => Math.sin((2 * Math.PI * hz * i) / rate));
const loud = x => Math.sqrt(x.slice(800, -800).reduce((s, v) => s + v * v, 0) / (x.length - 1600));
const run = (x, rate, step) => { const r = new Resampler(rate), out = []; for (let i = 0; i < x.length; i += step) out.push(...r.push(x.subarray(i, i + step))); return [...out, ...r.end()]; };

test("microphone: speech passes, sound above 8 kHz does not fold back", () => {
  for (const rate of [48000, 44100, 96000, 16000]) {
    for (const hz of [200, 3000, 6500]) {
      const y = run(tone(hz, rate), rate, 128), want = tone(hz, 16000);
      assert.ok(Math.abs(y.length - want.length) <= 1, `${rate}: ${y.length}`);
      assert.ok(Math.max(...want.slice(800, 7000).map((v, i) => Math.abs(v - y[i + 800]))) < 0.02, `${rate} Hz, ${hz}`);
    }
    if (rate > 24000) assert.ok(loud(run(tone(9500, rate), rate, 128)) < 0.003, `${rate}`);
  }
  assert.ok(Math.abs(loud(run(tone(1000, 8000), 8000, 128)) - Math.SQRT1_2) < 0.01);
});

test("microphone: the same sound in pieces of any size", () => {
  const x = tone(777, 44100);
  assert.deepEqual(run(x, 44100, 128), run(x, 44100, 5000));
  assert.deepEqual(run(x, 44100, 1), run(x, 44100, 128));
});
