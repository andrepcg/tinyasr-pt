// The landing page: the demo, the comparison table from results.json and the code shown from the example's own files.
import { Dictation } from "./dictation.mjs";

const $ = id => document.getElementById(id), pt = document.documentElement.lang.startsWith("pt"), locale = pt ? "pt-PT" : "en-GB";
const T = pt ? {
  idle: "Carregar a demonstração", loading: "Cancelar", ready: "Começar a ditar", asking: "À espera do microfone", live: "Parar", file: "A transcrever", ending: "A terminar", broken: "Tentar de novo", unsupported: "Não disponível",
  size: mb => `Descarrega ${mb} MB uma vez e só depois pede o microfone.`, got: (a, b) => `A descarregar o modelo: ${a}${b ? ` de ${b}` : ""} MB`, starting: "A preparar o motor…",
  slow: ". A ligação está lenta. Pode continuar a ler a página.", stalled: ". A descarga está parada há algum tempo. Pode esperar ou cancelar.",
  ask: "Autorize o microfone no pedido do navegador.", hear: "A ouvir…", loud: "O som está demasiado alto. Afaste-se um pouco do microfone.", silent: "Não chega som deste microfone.", lost: "O microfone foi desligado.",
  nothing: "Não se ouviu fala.", reading: "A ler o ficheiro…", heard: s => `A transcrever: ${s} s de áudio`, unreadable: "O navegador não conseguiu ler este ficheiro de áudio.",
  copied: n => (n ? `Texto copiado, com ${n} ${n === 1 ? "parte" : "partes"} por confirmar.` : "Texto copiado."), nocopy: "O navegador não deixou copiar.",
  failed: "Não foi possível carregar o modelo. Verifique a ligação e tente de novo.", stopped: "O motor parou. O texto continua aqui; carregue de novo para continuar a ditar.",
  old: "Este navegador não tem o que a demonstração precisa. Experimente uma versão recente do Chrome, Edge, Firefox ou Safari.",
  mic: { NotAllowedError: "Microfone sem autorização. Autorize-o nas definições da página ou abra um ficheiro de áudio.", NotFoundError: "Não foi encontrado nenhum microfone. Pode abrir um ficheiro de áudio.", NotReadableError: "Outro programa está a usar o microfone.", SecurityError: "O microfone só funciona em páginas HTTPS. Pode abrir um ficheiro de áudio." },
  micelse: "Não foi possível abrir o microfone.", speed: x => `${x}× mais rápido do que a fala neste dispositivo`, slower: "Este dispositivo é lento para o modelo: o texto pode atrasar-se.", model: "Modelo", mb: "Tamanho", confirm: "a confirmar", notable: "Não foi possível carregar a comparação.", nocode: "Não foi possível carregar este ficheiro.",
} : {
  idle: "Load the demo", loading: "Cancel", ready: "Start dictating", asking: "Waiting for the microphone", live: "Stop", file: "Transcribing", ending: "Finishing", broken: "Try again", unsupported: "Not available",
  size: mb => `Downloads ${mb} MB once, and only then asks for the microphone.`, got: (a, b) => `Downloading the model: ${a}${b ? ` of ${b}` : ""} MB`, starting: "Starting the engine…",
  slow: ". The connection is slow. You can keep reading the page.", stalled: ". The download has been stuck for a while. You can wait or cancel.",
  ask: "Allow the microphone when the browser asks.", hear: "Listening…", loud: "The sound is too loud. Move a little away from the microphone.", silent: "No sound is coming from this microphone.", lost: "The microphone was disconnected.",
  nothing: "No speech was heard.", reading: "Reading the file…", heard: s => `Transcribing: ${s} s of audio`, unreadable: "The browser could not read this audio file.",
  copied: n => (n ? `Text copied, with ${n} ${n === 1 ? "part" : "parts"} to confirm.` : "Text copied."), nocopy: "The browser did not allow copying.",
  failed: "The model could not be loaded. Check the connection and try again.", stopped: "The engine stopped. The text is still here; load it again to keep dictating.",
  old: "This browser lacks what the demo needs. Try a recent version of Chrome, Edge, Firefox or Safari.",
  mic: { NotAllowedError: "Microphone not allowed. Allow it in the page settings or open an audio file.", NotFoundError: "No microphone was found. You can open an audio file.", NotReadableError: "Another program is using the microphone.", SecurityError: "The microphone only works on HTTPS pages. You can open an audio file." },
  micelse: "The microphone could not be opened.", speed: x => `${x}× faster than speech on this device`, slower: "This device is slow for the model: the text may lag behind.", model: "Model", mb: "Size", confirm: "to confirm", notable: "The comparison could not be loaded.", nocode: "This file could not be loaded.",
};
const number = (v, d = 1) => v.toLocaleString(locale, { maximumFractionDigits: d, minimumFractionDigits: d });

// ---- demo
let state = "idle", d = null, cancel = null, stats = null, sizeNote = "";

function say(text = "", bad = false) {
  if ($("msg").textContent !== text) $("msg").textContent = text;
  $("msg").classList.toggle("bad", bad);
}

function show(next) {
  if (next) state = next;
  const written = $("final").textContent !== "", ready = state === "ready";
  $("go").textContent = T[state];
  $("go").disabled = ["asking", "file", "ending", "unsupported"].includes(state);
  $("go").classList.toggle("on", state === "live");
  $("go").classList.toggle("quiet", state === "loading");
  $("pick").disabled = !ready;
  $("copy").disabled = $("clear").disabled = !written || ["live", "file", "ending"].includes(state);
  $("empty").hidden = written || $("preview").textContent !== "";
  $("bar").hidden = state !== "loading";
  $("msg").setAttribute("aria-live", state === "loading" ? "off" : "polite"); // the count of MB is not read out
  $("trace").hidden = state === "loading";
}

async function load() {
  cancel = new AbortController();
  const began = performance.now();
  let last = began, bytes = 0, size = 0;
  $("bar").removeAttribute("value");
  say(T.got(0, 0));
  show("loading");
  const tick = setInterval(() => {
    const now = performance.now(), whole = size && bytes === size;
    // under 1 MB a second after eight seconds is slow; ten seconds without a byte is stuck
    const extra = whole ? "" : now - last > 10000 ? T.stalled : now - began > 8000 && bytes / (now - began) < 1000 ? T.slow : "";
    say(whole ? T.starting : T.got(number(bytes / 1e6, 0), size && number(size / 1e6, 0)) + extra);
  }, 500);
  try {
    d = await Dictation.open({
      signal: cancel.signal,
      onProgress(p) { ({ bytes, size } = p); last = performance.now(); if (size) $("bar").value = bytes / size; },
      onSentence: write,
      onPreview(text) { $("preview").textContent = text; show(); },
      onStats(s) {
        if (state === "file") say(T.heard(number(s.heard, 0)));
        stats = s;
      },
      onLevel: level,
      onLost() { lost = true; show("ending"); d.done?.then(ended); },
      onError(e) { console.error(e); $("preview").textContent = ""; trace.clear(); say(T.stopped, true); show("broken"); },
    });
    say();
    show("ready");
  } catch (e) {
    if (cancel.signal.aborted) { say(sizeNote); show("idle"); }
    else { console.error(e); say(T.failed, true); show("broken"); }
  } finally { clearInterval(tick); }
}

function write(parts) {
  $("final").append($("final").textContent ? " " : "", ...parts.map(p => {
    if (!p.doubt) return p.text;
    const m = document.createElement("mark");
    m.title = T.confirm;
    m.textContent = p.text;
    return m;
  }));
  show();
}

let peak = 0, seconds = 0, lost = false;
function level(v, s) {
  peak = Math.max(peak, v);
  seconds += s;
  trace.add(v);
  if (state !== "live") return;
  if (v >= 0.99) say(T.loud);
  else if (peak < 0.001 && seconds > 3) say(T.silent, true);
  else if ($("msg").classList.contains("bad")) say(T.hear);
}

async function dictate() {
  peak = seconds = 0;
  lost = false;
  say(T.ask);
  show("asking");
  try {
    await d.start();
    if (state !== "asking") return;
    say(T.hear);
    show("live");
  } catch (e) {
    say(T.mic[e.name] ?? T.micelse, true);
    show("ready");
  }
}

function ended() {
  if (state === "broken" || state === "ready") return;
  trace.clear();
  // only now is all the sound worked through: before, the speed would look far too good
  if (stats?.heard > 3 && stats.busy > 0) $("speed").textContent = stats.heard > 1.5 * stats.busy ? T.speed(number(stats.heard / stats.busy, 0)) : T.slower;
  say(lost ? T.lost : $("final").textContent ? "" : T.nothing, lost);
  show("ready");
}

async function stop() { say(); show("ending"); await d.stop(); ended(); }

async function open(file) {
  if (state !== "ready" || !file) return;
  lost = false;
  say(T.reading);
  show("file");
  try { await d.file(file); ended(); } catch { say(T.unreadable, true); show("ready"); }
}

/** The voice as a pen line on the sheet. */
const trace = {
  peaks: [],
  add(v) { this.peaks.push(v ** 0.7); this.draw(); },
  clear() { this.peaks = []; this.draw(); },
  draw() {
    const c = $("trace"), w = c.clientWidth, h = c.clientHeight, r = devicePixelRatio || 1, g = c.getContext("2d");
    if (!w) return;
    c.width = w * r; c.height = h * r;
    g.scale(r, r);
    g.strokeStyle = getComputedStyle(c).color;
    g.lineWidth = 2; g.lineJoin = g.lineCap = "round";
    const step = 5, shown = this.peaks.slice(-Math.floor((w - 4) / step));
    let x = 2, y = h / 2;
    g.beginPath();
    g.moveTo(x, y);
    shown.forEach((p, i) => { const to = h / 2 + (i % 2 ? 1 : -1) * p * (h / 2 - 3); g.quadraticCurveTo(x + step / 2, y, x + step / 2, (y + to) / 2); g.quadraticCurveTo(x + step / 2, to, x += step, to); y = to; });
    g.stroke();
  },
};

$("go").onclick = () => ({ idle: load, broken: load, loading: () => cancel.abort(), ready: dictate, live: stop })[state]?.();
$("pick").onclick = () => $("file").click();
$("file").onchange = e => { open(e.target.files[0]); e.target.value = ""; };
$("clear").onclick = () => { $("final").textContent = ""; say(); show(); $("go").focus(); };
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("final").textContent); say(T.copied($("final").querySelectorAll("mark").length)); } catch { say(T.nocopy, true); }
};
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); open(e.dataTransfer.files[0]); });
new ResizeObserver(() => trace.draw()).observe($("trace"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => trace.draw());
if (Dictation.supported()) show(); else { say(T.old, true); show("unsupported"); }

// ---- comparison and code
const make = (tag, text = "", cls = "") => { const e = document.createElement(tag); e.textContent = text; if (cls) e.className = cls; return e; };
const size = mb => (mb >= 1000 ? `${number(mb / 1000)} GB` : `${mb} MB`);

function table(results) {
  const { tests, rows } = results;
  const key = pt ? "pt" : "en", head = make("tr"), body = make("tbody");
  for (const [t, cls] of [[T.model], [T.mb, "size"], ...tests.map(t => [t[key], "n"])]) { const th = make("th", t, cls); th.scope = "col"; head.append(th); }
  for (const r of rows) {
    const tr = make("tr", "", r.ours ? "ours" : ""), name = make("th", r.model.replaceAll("-", "\u2060-\u2060")); // no line break at the hyphen
    name.scope = "row";
    name.append(make("small", size(r.mb), "small-size"));
    if (r[`note_${key}`]) name.append(make("small", r[`note_${key}`]));
    tr.append(name, make("td", size(r.mb), "size"), ...tests.map(t => make("td", r[t.id] == null ? (pt ? "por testar" : "not tested") : number(r[t.id]), Math.min(...rows.map(x => x[t.id] ?? Infinity)) === r[t.id] ? "n best" : "n")));
    body.append(tr);
  }
  const top = make("thead");
  top.append(head);
  $("table").replaceChildren(top, body);
  $("tests").replaceChildren(...tests.flatMap(t => [make("dt", t[key]), make("dd", t[`about_${key}`])]));
  const ours = rows.find(r => r.ours);
  // every number in the page's own text and in the medicines table: data-val is its path in results.json
  for (const e of document.querySelectorAll("[data-val]")) {
    const v = e.dataset.val.split(".").reduce((o, k) => o?.[k], results);
    if (v != null) e.textContent = number(v, Number.isInteger(v) ? 0 : 1);
  }
  sizeNote = T.size(ours.mb);
  if (state === "idle") say(sizeNote);
}

const get = async (name, as) => { const r = await fetch(name); if (!r.ok) throw new Error(`${name}: ${r.status}`); return r[as](); };
get("results.json", "json").then(table).catch(e => { console.error(e); $("table").replaceChildren(make("caption", T.notable)); });
for (const e of document.querySelectorAll("[data-file]")) get(e.dataset.file, "text").then(t => { e.textContent = t.trimEnd(); }).catch(() => { e.textContent = T.nocode; });
