// The engine, off the page's own thread. Sound comes in, finished sentences and a grey preview go out. Nothing is stored or sent anywhere else.
import { Engine } from "../runtime/safe/engine.mjs";
import { holdBack, parts } from "./preview.mjs";

const RAW = { beam: 1, hints: false, brake: false, correct: false, mark: false }; // safe mode off, and the preview: what the model hears, no drug list
const EVERY = 0.6, LONGEST = 0.7, LATE = 0.3; // seconds: new sound between two previews; no preview expected to take longer, or while the sound waits this long
let engine, now = null, speed = 4; // speed: of previews, seconds of sound per second

const send = (type, more) => postMessage({ type, ...more });
const memory = () => engine.x.memory.buffer.byteLength;

async function read(url, progress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  if (!progress) return new Uint8Array(await r.arrayBuffer());
  const all = new Uint8Array(+r.headers.get("Content-Length"));
  let n = 0;
  for (const s = r.body.getReader(); ;) {
    const { done, value } = await s.read();
    if (done) break;
    all.set(value, n);
    progress((n += value.length) / all.length);
  }
  if (n !== all.length) throw new Error(`${url}: incomplete`);
  return all;
}

function drain() {
  const t = performance.now(), found = [...now.job.pieces()];
  now.busy += performance.now() - t;
  if (now.live) {
    // sound of finished sentences is dropped; the preview starts where the engine's next sentence does
    const from = now.job.position();
    while (now.open.length && now.start + now.open[0].length <= from) now.start += now.open.shift().length;
    if (from > now.start && now.open.length) { now.open[0] = now.open[0].subarray(from - now.start); now.start = from; }
  }
  for (const p of found) send("sentence", { parts: parts(p.words) });
  if (found.length) { now.shown = ""; now.fresh = 0; }
  stats();
}

const stats = () => send("stats", { heard: now.heard / 16000, busy: now.busy / 1000, late: now.late, memory: memory() });

function preview() {
  if (!now?.live || now.ending) return;
  now.timer = 0;
  const n = now.open.reduce((s, x) => s + x.length, 0);
  if (now.fresh < EVERY * 16000 || now.late > LATE || n / 16000 / speed > LONGEST) return;
  now.fresh = 0;
  const x = new Float32Array(n);
  let at = 0;
  for (const c of now.open) { x.set(c, at); at += c.length; }
  const t = performance.now(), job = engine.start({ ...RAW, quick: true }), words = [];
  try {
    job.push(x);
    job.finish();
    for (const p of job.pieces()) words.push(...p.words);
  } finally { job.free(); }
  const took = (performance.now() - t) / 1000;
  if (words.length) speed = 0.5 * speed + 0.5 * (n / 16000 / took);
  now.wait = performance.now() + 1000 * took; // at most half of the time goes to previews
  // the model closes every sound with a full stop: this sentence is still open
  const text = holdBack(words, engine.safe).replace(/[.!?]+$/, "");
  if (text !== now.shown) send("preview", { text: (now.shown = text) });
}

const on = {
  async load({ model }) {
    const bytes = await read(`models/${model}.tzf.gz`, share => send("loading", { share }));
    engine = await Engine.open({ read: name => read(`runtime/safe/${name}`), model: bytes });
    send("ready", { simd: engine.simd, memory: memory() });
  },
  start({ safe, live }) {
    now = { job: engine.start({ ...(safe ? {} : RAW), quick: live }), live, heard: 0, busy: 0, open: [], start: 0, fresh: 0, wait: 0, timer: 0, shown: "", late: 0 };
  },
  audio({ x, sent }) {
    const t = performance.now();
    now.late = sent ? (Date.now() - sent) / 1000 : 0;
    now.job.push(x);
    now.busy += performance.now() - t;
    now.heard += x.length;
    now.fresh += x.length;
    if (now.live) now.open.push(x);
    drain();
    // after the messages that are already waiting: finished sentences come first
    if (now.live && !now.timer) now.timer = setTimeout(preview, Math.max(0, now.wait - performance.now()));
  },
  stop() {
    now.ending = true;
    clearTimeout(now.timer);
    now.job.finish();
    drain();
    now.job.free();
    now = null;
    send("done");
  },
};

let queue = Promise.resolve();
onmessage = ({ data }) => { queue = queue.then(() => (now || data.type === "load" || data.type === "start" ? on[data.type](data) : undefined)).catch(e => { now = null; send("error", { text: e.message, loading: !engine }); }); };
