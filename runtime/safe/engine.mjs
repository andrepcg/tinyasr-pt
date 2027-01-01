// The speech engine with the safe settings on: beam 8, hint score 2, brake, doubt marks and loudness. The correction is off: after hints
// it found almost nothing and sometimes wrote a wrong drug (research/engine.md). The same in the browser and in Node.
//
//   const engine = await Engine.open({ read: async name => bytes, model });     read(name) fetches a file of this folder
//   const job = engine.start();  job.push(samples);  for (const piece of job.pieces()) ...;  job.finish();  job.pieces();  job.free();
//
// samples: 16 kHz mono Float32Array, in chunks of any size, live or from a file. A piece is a finished sentence:
// { words: [{ text, start, end, sure }], log: [what the brake and the correction decided] }. A word with doubt: true may be a misspelt drug name,
// or a number or unit that the two passes heard differently or that the model was unsure of (sure: log-probability of a word's least sure token).
import { Safe, besideDoubt, shaky, thousands, unsure } from "./safe.mjs";

export const SETTINGS = { lang: "pt", beam: 8, hintScore: 2, hints: true, brake: true, correct: false, mark: true, loudness: true, quick: false }; // quick: for live dictation, a sentence comes out as soon as its pause is long enough

// A module of nothing but i32x4.relaxed_dot_i8x16_i7x16_add_s: valid only where the browser has relaxed SIMD.
const RELAXED = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0, 65, 0, 253, 15, 65, 0, 253, 15, 65, 0, 253, 15, 253, 147, 2, 11]);
export const hasRelaxedSimd = () => WebAssembly.validate(RELAXED);

export async function unzip(b) {
  if (b[0] !== 0x1f || b[1] !== 0x8b) return b;
  return new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}

/** The engine file for this browser: relaxed SIMD where it works, else plain SIMD. simd: "auto", "relaxed" or "plain". */
export async function loadEngine(read, simd = "auto") {
  const env = { env: { now: () => performance.now() / 1000 } };
  const open = async name => (await WebAssembly.instantiate(await unzip(await read(name)), env)).instance.exports;
  if (simd === "relaxed" || (simd === "auto" && hasRelaxedSimd())) {
    try {
      return { x: await open("tinyasr-relaxed.wasm"), simd: "relaxed" };
    } catch (e) {
      if (simd === "relaxed") throw e; // asked for by name: say what is wrong
    }
  }
  return { x: await open("tinyasr.wasm"), simd: "plain" };
}

export class Engine {
  /** read(name): bytes of a file of this folder (gzip or not). model: bytes of the recognizer (gzip or not). data: names.json, if read already. */
  static async open({ read, model, simd = "auto", data }) {
    const e = new Engine(), { x, simd: used } = await loadEngine(read, simd);
    e.x = x;
    e.simd = used;
    const err = (e.err = x.tinyasr_alloc(512)), v = e.put(await unzip(await read("silero_vad.onnx.gz"))), m = e.put(await unzip(model));
    e.m = x.tinyasr_load(m[0], m[1], v[0], v[1], err, 512);
    if (!e.m) throw new Error(e.str(err));
    x.tinyasr_dealloc(...m);
    x.tinyasr_dealloc(...v);
    e.data = data ?? JSON.parse(new TextDecoder().decode(await unzip(await read("names.json.gz"))));
    e.safe = new Safe(e.data);
    return e;
  }
  put(b) {
    const p = this.x.tinyasr_alloc(b.length);
    if (!p) throw new Error("out of memory");
    new Uint8Array(this.x.memory.buffer).set(b, p);
    return [p, b.length];
  }
  str(p) {
    if (!p) return null;
    const m = new Uint8Array(this.x.memory.buffer);
    let e = p;
    while (m[e]) e++;
    return new TextDecoder().decode(m.slice(p, e));
  }
  text(s, use) { // a NUL-terminated string for one call
    const p = this.put(new TextEncoder().encode(s + "\0"));
    try { return use(p[0]); } finally { this.x.tinyasr_dealloc(...p); }
  }
  start(settings = {}) {
    return new Job(this, { ...SETTINGS, ...settings });
  }
}

class Job {
  constructor(engine, s) {
    const x = engine.x;
    this.e = engine;
    this.s = s;
    this.f = engine.text(s.lang, p => x.tinyasr_file_new(engine.m, p, s.beam, engine.err, 512));
    if (!this.f) throw new Error(engine.str(engine.err));
    if (s.hints && s.beam > 1) engine.text(engine.data.names.map(n => n[0]).join("\n"), p => x.tinyasr_file_set_hints(this.f, p, s.hintScore));
    this.check = s.brake && s.hints && s.beam > 1;
    if (this.check) x.tinyasr_file_set_check(this.f, 1);
    if (s.loudness) x.tinyasr_file_set_level(this.f, 1);
    if (s.quick) x.tinyasr_file_set_quick(this.f, 1);
  }
  push(samples) {
    const { x } = this.e, p = x.tinyasr_alloc(samples.length * 4);
    new Float32Array(x.memory.buffer, p, samples.length).set(samples);
    x.tinyasr_file_push(this.f, p, samples.length);
    x.tinyasr_dealloc(p, samples.length * 4);
  }
  finish() {
    this.e.x.tinyasr_file_finish(this.f);
  }
  /** Where the sentence still open starts, in samples: everything before it is finished. */
  position() {
    return Math.round(this.e.x.tinyasr_file_position(this.f) * 16000);
  }
  /** The sentences finished since the last call. */
  *pieces() {
    const { x, safe } = this.e;
    for (let r; (r = x.tinyasr_file_next(this.f));) {
      let words = JSON.parse(this.e.str(r)), log = [], plain = null;
      if (this.check) ({ words, log } = safe.brake((plain = JSON.parse(this.e.str(x.tinyasr_file_unhinted(this.f)))), words));
      if (this.s.correct) {
        const c = safe.correct(words);
        words = c.words;
        log = log.concat(c.log);
      }
      if (this.s.mark) words = plain ? unsure(plain, safe.mark(words)) : safe.mark(words);
      words = thousands(words);
      yield { words: this.s.mark ? safe.besideUnheard(shaky(besideDoubt(words))) : words, log }; // shaky last: its marks do not spread to the doses around
    }
  }
  free() {
    this.e.x.tinyasr_file_free(this.f);
    this.f = 0;
  }
}
