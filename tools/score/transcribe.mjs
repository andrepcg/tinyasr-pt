// Transcribe WAV files with an exported model through the browser's WebAssembly runtime, in Node, several at a time.
//   node transcribe.mjs --model M.tzf.gz --runtime DIR --clips REF.jsonl --out HYP.jsonl [--lang pt] [--beam 1] [--workers 8]
//     [--hints NAMES.txt] [--hint-score 2]    names to expect, one per line; needs --beam 8 and the engine from runtime/
// DIR holds tinyasr.wasm and silero_vad.onnx.gz. REF.jsonl lines need "id" and "audio" (16 kHz mono 16-bit WAV, relative to
// the file). Same code path as "transcribe a file" on the demo page; beam 1 (greedy) is what that page uses.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve, join } from "node:path";
import { gunzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { fileURLToPath } from "node:url";

const load = p => { const b = readFileSync(p); return b[0] === 0x1f && b[1] === 0x8b ? gunzipSync(b) : b; };

function wav(path) {
  const b = readFileSync(path);
  if (b.toString("latin1", 0, 4) !== "RIFF") throw new Error(`${path}: not a WAV file`);
  let ok = false;
  for (let p = 12; p + 8 <= b.length;) {
    const id = b.toString("latin1", p, p + 4), n = b.readUInt32LE(p + 4), s = p + 8;
    if (id === "fmt ") ok = b.readUInt16LE(s + 2) === 1 && b.readUInt32LE(s + 4) === 16000 && b.readUInt16LE(s + 14) === 16;
    if (id === "data") {
      if (!ok) throw new Error(`${path}: need 16 kHz mono 16-bit`);
      const x = new Float32Array(Math.min(n, b.length - s) >> 1);
      for (let i = 0; i < x.length; i++) x[i] = b.readInt16LE(s + 2 * i) / 32768;
      return x;
    }
    p = s + n + (n & 1);
  }
  throw new Error(`${path}: no audio`);
}

async function work() {
  const o = workerData;
  const x = (await WebAssembly.instantiate(load(join(o.runtime, "tinyasr.wasm")), { env: { now: () => performance.now() / 1000 } })).instance.exports;
  const mem = () => new Uint8Array(x.memory.buffer);
  const str = p => { if (!p) return null; const m = mem(); let e = p; while (m[e]) e++; return new TextDecoder().decode(m.slice(p, e)); };
  const put = b => { const p = x.tinyasr_alloc(b.length); mem().set(b, p); return [p, b.length]; };
  const err = x.tinyasr_alloc(512), v = put(load(join(o.runtime, "silero_vad.onnx.gz"))), a = put(load(o.model));
  const m = x.tinyasr_load(a[0], a[1], v[0], v[1], err, 512);
  if (!m) throw new Error(str(err));
  x.tinyasr_dealloc(...a); x.tinyasr_dealloc(...v);
  const lang = put(new TextEncoder().encode(o.lang + "\0"));
  if (o.hints && !x.tinyasr_file_set_hints) throw new Error("this tinyasr.wasm has no hint lists: build it as runtime/README.md says");
  const hints = o.hints && put(new TextEncoder().encode(readFileSync(o.hints, "utf8") + "\0"));
  parentPort.on("message", clip => {
    if (!clip) process.exit(0);
    const said = wav(clip.path), pcm = new Float32Array(said.length + Math.round(o.lead * 16000)), t = performance.now();
    pcm.set(said, pcm.length - said.length); // --lead: seconds of silence in front
    const f = x.tinyasr_file_new(m, lang[0], o.beam, err, 512);
    if (!f) throw new Error(str(err));
    if (hints) x.tinyasr_file_set_hints(f, hints[0], +o["hint-score"]);
    const words = [], drain = () => { for (let r; (r = x.tinyasr_file_next(f));) words.push(...JSON.parse(str(r))); };
    for (let i = 0; i < pcm.length; i += 80000) {
      const part = pcm.subarray(i, i + 80000), p = x.tinyasr_alloc(part.length * 4);
      new Float32Array(x.memory.buffer, p, part.length).set(part);
      x.tinyasr_file_push(f, p, part.length);
      x.tinyasr_dealloc(p, part.length * 4);
      drain();
    }
    x.tinyasr_file_finish(f); drain(); x.tinyasr_file_free(f);
    const text = words.map((w, i) => (i && !w.join && w.text.trim() ? " " : "") + w.text).join("").replace(/\s+/g, " ").trim();
    parentPort.postMessage({ id: clip.id, text, audio: pcm.length / 16000, seconds: (performance.now() - t) / 1000 });
  });
  parentPort.postMessage(null);
}

async function main() {
  const o = { lang: "pt", beam: "1", workers: "8", "hint-score": "2", lead: "0" };
  for (let i = 2; i < process.argv.length; i += 2) o[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
  for (const k of ["model", "runtime", "clips", "out"]) if (!o[k]) throw new Error(`--${k} is missing`);
  o.beam = +o.beam;
  if (o.hints && o.beam < 2) throw new Error("hints need beam search: --beam 8");
  const clips = readFileSync(o.clips, "utf8").split("\n").filter(l => l.trim()).map(l => JSON.parse(l))
    .map(c => ({ id: c.id, path: resolve(dirname(o.clips), c.audio) }));
  const done = new Map(), t = performance.now();
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(+o.workers, clips.length) }, () => new Promise((ok, fail) => {
    const w = new Worker(fileURLToPath(import.meta.url), { workerData: o });
    w.on("error", fail);
    w.on("exit", code => (code ? fail(new Error(`worker stopped with code ${code}`)) : ok()));
    w.on("message", r => { if (r) done.set(r.id, r); w.postMessage(clips[next++] ?? null); });
  })));
  if (done.size !== clips.length) throw new Error(`${done.size} of ${clips.length} clips transcribed`);
  writeFileSync(o.out, clips.map(c => JSON.stringify({ id: c.id, text: done.get(c.id).text })).join("\n") + "\n");
  const sum = k => [...done.values()].reduce((s, r) => s + r[k], 0);
  console.log(JSON.stringify({ clips: clips.length, hours: +(sum("audio") / 3600).toFixed(2), minutes: +((performance.now() - t) / 6e4).toFixed(1),
    speed_per_thread: +(sum("audio") / sum("seconds")).toFixed(2), beam: o.beam, hints: o.hints ?? null,
    model_sha256: createHash("sha256").update(readFileSync(o.model)).digest("hex").slice(0, 12) }));
}

await (isMainThread ? main() : work());
