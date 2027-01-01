// Transcribe WAV files in Node with the safe engine of this folder, several at a time. Recordings stay on this computer.
//   node transcribe.mjs --model M.tzf.gz --clips REF.jsonl --out HYP.jsonl [--workers 5] [--simd auto|relaxed|plain] [--chunk 5]
//     [--beam 8] [--hintScore 2] [--hints 0] [--brake 0] [--loudness 0] [--correct 1]     switches; the correction is off unless 1
// --chunk: seconds of sound given at a time; 0.1 is what a live microphone does. --gain 1.01: a little louder, to see which results are close calls.
// REF.jsonl lines need "id" and "audio" (16 kHz mono 16-bit WAV, relative to the file). HYP.jsonl: id, text, doubt (the
// marked words, if any), and log when the brake refused or the correction changed something.
import { readFileSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { createHash } from "node:crypto";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { fileURLToPath } from "node:url";
import { Engine, SETTINGS } from "./engine.mjs";
import { toText } from "./safe.mjs";

function wav(path) {
  const b = readFileSync(path);
  if (b.toString("latin1", 0, 4) !== "RIFF") throw new Error(`${path}: not a WAV file`);
  let ok = false;
  for (let p = 12; p + 8 <= b.length;) {
    const id = b.toString("latin1", p, p + 4), n = b.readUInt32LE(p + 4), s = p + 8;
    if (id === "fmt ") ok = b.readUInt16LE(s + 2) === 1 && b.readUInt32LE(s + 4) === 16000 && b.readUInt16LE(s + 14) === 16;
    if (id === "data") {
      if (!ok) throw new Error(`${path}: need 16 kHz mono 16-bit`);
      return Float32Array.from({ length: Math.min(n, b.length - s) >> 1 }, (_, i) => b.readInt16LE(s + 2 * i) / 32768);
    }
    p = s + n + (n & 1);
  }
  throw new Error(`${path}: no audio`);
}

async function work() {
  const { o, settings } = workerData, step = Math.round(o.chunk * 16000);
  const engine = await Engine.open({ read: name => readFile(new URL(name, import.meta.url)), model: readFileSync(o.model), simd: o.simd });
  parentPort.on("message", clip => {
    if (!clip) process.exit(0);
    const pcm = wav(clip.path).map(v => v * o.gain), t = performance.now(), job = engine.start(settings), words = [], log = [];
    const drain = () => { for (const p of job.pieces()) { words.push(...p.words); log.push(...p.log); } };
    for (let i = 0; i < pcm.length; i += step) { job.push(pcm.subarray(i, i + step)); drain(); }
    job.finish(); drain(); job.free();
    parentPort.postMessage({ id: clip.id, text: toText(words), doubt: words.filter(w => w.doubt).map(w => w.text), log: log.filter(l => !l.kept), simd: engine.simd, audio: pcm.length / 16000, seconds: (performance.now() - t) / 1000 });
  });
  parentPort.postMessage(null);
}

async function main() {
  const o = { workers: "5", simd: "auto", chunk: "5", gain: "1" }, settings = { ...SETTINGS };
  for (let i = 2; i < process.argv.length; i += 2) {
    const k = process.argv[i].replace(/^--/, ""), v = process.argv[i + 1];
    if (v === undefined) throw new Error(`--${k} needs a value`);
    if (!(k in SETTINGS)) o[k] = v;
    else settings[k] = typeof SETTINGS[k] === "boolean" ? v !== "0" : typeof SETTINGS[k] === "number" ? +v : v;
  }
  for (const k of ["model", "clips", "out"]) if (!o[k]) throw new Error(`--${k} is missing`);
  const unknown = Object.keys(o).filter(k => !["model", "clips", "out", "workers", "simd", "chunk", "gain"].includes(k));
  if (unknown.length) throw new Error(`unknown option --${unknown[0]}`);
  if (!(+o.chunk > 0)) throw new Error("--chunk needs a number of seconds");
  const clips = readFileSync(o.clips, "utf8").split("\n").filter(l => l.trim()).map(l => JSON.parse(l)).map(c => ({ id: c.id, path: resolve(dirname(o.clips), c.audio) }));
  const done = new Map(), t = performance.now();
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(+o.workers, clips.length) }, () => new Promise((ok, fail) => {
    const w = new Worker(fileURLToPath(import.meta.url), { workerData: { o, settings } });
    w.on("error", fail);
    w.on("exit", code => (code ? fail(new Error(`worker stopped with code ${code}`)) : ok()));
    w.on("message", r => { if (r) done.set(r.id, r); w.postMessage(clips[next++] ?? null); });
  })));
  if (done.size !== clips.length) throw new Error(`${done.size} of ${clips.length} clips transcribed`);
  writeFileSync(o.out, clips.map(c => done.get(c.id)).map(({ id, text, doubt, log }) => JSON.stringify({ id, text, ...(doubt.length ? { doubt } : {}), ...(log.length ? { log } : {}) })).join("\n") + "\n");
  const sum = k => [...done.values()].reduce((s, r) => s + r[k], 0);
  console.log(JSON.stringify({ clips: clips.length, hours: +(sum("audio") / 3600).toFixed(2), minutes: +((performance.now() - t) / 6e4).toFixed(1), speed_per_thread: +(sum("audio") / sum("seconds")).toFixed(2),
    ...settings, simd: done.values().next().value?.simd, model_sha256: createHash("sha256").update(readFileSync(o.model)).digest("hex").slice(0, 12) }));
}

await (isMainThread ? main() : work());
