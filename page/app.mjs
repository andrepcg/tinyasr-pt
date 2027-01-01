// The dictation page. The engine runs in worker.mjs; this file only moves sound to it and text to the screen.
const MODEL = "win-seven-k88"; // models/NAME.tzf.gz; ?model=NAME opens another one

const $ = id => document.getElementById(id), asked = new URLSearchParams(location.search).get("model") ?? MODEL;
const model = /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(asked) ? asked.replace(/\.tzf\.gz$/, "") : MODEL;
const worker = new Worker("worker.mjs", { type: "module" });
let state = "loading", mic = null, simd = "", stats = null, trouble = ""; // loading, ready, live, file, ending, broken

const say = (text = "", bad = false) => { $("msg").textContent = text; $("msg").classList.toggle("bad", bad); };
const number = (v, digits = 1) => v.toLocaleString("pt-PT", { maximumFractionDigits: digits, minimumFractionDigits: digits });

function show(next) {
  if (next) state = next;
  const ready = state === "ready", written = $("final").textContent !== "";
  $("go").disabled = !ready && state !== "live";
  $("go").textContent = { loading: "A carregar…", ready: "Começar a ditar", live: "Parar", file: "A transcrever…", ending: "A terminar…", broken: "Não disponível" }[state];
  $("go").classList.toggle("on", state === "live");
  for (const id of ["mic", "safe", "pick"]) $(id).disabled = !ready;
  for (const id of ["copy", "clear"]) $(id).disabled = !ready || !written;
  $("empty").hidden = written || $("preview").textContent !== "";
  const s = stats && stats.heard > 1 && stats.busy > 0 ? `${number(stats.heard / stats.busy)}× tempo real` : "velocidade: ainda por medir";
  $("info").textContent = `Modelo ${model}${stats ? ` · ${s} · ${number(stats.memory / 2 ** 20, 0)} MB de memória do motor` : ""}${simd ? ` · SIMD ${simd === "relaxed" ? "rápido" : "normal"}` : ""}`;
}

worker.onmessage = ({ data }) => {
  if (data.type === "loading") say(`A carregar o modelo: ${Math.round(100 * data.share)}%`);
  else if (data.type === "ready") { simd = data.simd; stats = { heard: 0, busy: 0, memory: data.memory }; say(); show("ready"); }
  else if (data.type === "stats") { stats = data; if (state === "file") say(`A transcrever: ${number(data.heard, 0)} s de áudio`); show(); }
  else if (data.type === "preview") { $("preview").textContent = data.text; show(); }
  else if (data.type === "sentence") {
    $("preview").textContent = "";
    if (data.parts.length) $("final").append($("final").textContent ? " " : "", ...data.parts.map(p => {
      if (!p.doubt) return p.text;
      const m = document.createElement("mark");
      m.title = "Por confirmar";
      m.textContent = p.text;
      return m;
    }));
    show();
  } else if (data.type === "done") {
    $("preview").textContent = "";
    say(trouble || ($("final").textContent ? "" : "Não se ouviu fala."), !!trouble);
    trouble = "";
    show("ready");
  } else if (data.type === "error") {
    mic?.close();
    mic = null;
    $("preview").textContent = "";
    say(data.loading ? `Não foi possível carregar o modelo ${model}. ${data.text}` : `O motor parou: ${data.text}. Recarregue a página.`, true);
    show("broken");
  }
};
worker.onerror = e => worker.onmessage({ data: { type: "error", text: e.message ?? "erro desconhecido", loading: state === "loading" } });

const begin = (next, live) => { stats = { ...stats, heard: 0, busy: 0 }; worker.postMessage({ type: "start", safe: $("safe").checked, live }); say(); show(next); };

// ---- microphone
async function openMic(id, onSound, onLost) {
  // raw sound: the browser's own cleaning was not part of the training
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { ...(id ? { deviceId: { exact: id } } : {}), echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  let context;
  const close = () => { stream.getTracks().forEach(t => t.stop()); context?.close(); };
  try {
    context = new AudioContext();
    await context.audioWorklet.addModule("mic.mjs");
    const node = new AudioWorkletNode(context, "mic");
    context.createMediaStreamSource(stream).connect(node);
    if (context.state === "suspended") await context.resume();
    let flushed;
    node.port.onmessage = ({ data }) => (data ? onSound(data) : flushed());
    stream.getAudioTracks()[0].onended = onLost;
    // the last tenth of a second is still in the audio thread
    const flush = () => Promise.race([new Promise(ok => { flushed = ok; node.port.postMessage(0); }), new Promise(ok => setTimeout(ok, 1000))]);
    return { close, flush };
  } catch (e) { close(); throw e; }
}

async function listMics() {
  const found = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput" && d.deviceId && d.label && d.deviceId !== "default"), chosen = $("mic").value;
  $("mic").replaceChildren(new Option("Predefinido", ""), ...found.map(d => new Option(d.label, d.deviceId)));
  $("mic").value = found.some(d => d.deviceId === chosen) ? chosen : "";
}

function level(x) {
  let peak = 0;
  for (const v of x) peak = Math.max(peak, Math.abs(v));
  $("level").value = Math.max(0, 1 + Math.log10(peak + 1e-9) / 3); // -60 dB to full scale
  if (peak >= 0.99) say("O som está demasiado alto. Afaste-se um pouco do microfone.");
  return peak;
}

async function startMic() {
  begin("live", true);
  $("go").disabled = true;
  let peak = 0, seconds = 0;
  try {
    mic = await openMic($("mic").value, x => {
      if (state !== "live" && state !== "ending") return;
      peak = Math.max(peak, level(x));
      seconds += x.length / 16000;
      if (peak < 0.001 && seconds > 3) say("Não chega som deste microfone.", true);
      worker.postMessage({ type: "audio", x, sent: Date.now() }, [x.buffer]);
    }, stopMic);
    say("A ouvir…");
    show();
    listMics();
  } catch (e) {
    worker.postMessage({ type: "stop" });
    const text = { NotAllowedError: "O navegador não tem autorização para usar o microfone.", NotFoundError: "Não foi encontrado nenhum microfone.", OverconstrainedError: "Esse microfone já não está ligado." }[e.name];
    trouble = text ?? `Não foi possível abrir o microfone: ${e.message}`;
    show("ending");
  }
}

async function stopMic() {
  if (state !== "live" || !mic) return;
  const m = mic;
  mic = null;
  show("ending");
  say();
  await m.flush();
  m.close();
  $("level").value = 0;
  worker.postMessage({ type: "stop" });
}

// ---- file
async function openFile(file) {
  if (state !== "ready" || !file) return;
  show("file");
  say("A abrir o ficheiro…");
  let sound;
  try {
    sound = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(await file.arrayBuffer());
  } catch {
    say("Não foi possível ler este ficheiro de áudio.", true);
    return show("ready");
  }
  begin("file", false);
  const channels = Array.from({ length: sound.numberOfChannels }, (_, i) => sound.getChannelData(i));
  for (let i = 0; i < sound.length; i += 80000) {
    const x = channels[0].slice(i, i + 80000);
    if (channels.length > 1) for (let k = 0; k < x.length; k++) x[k] = channels.reduce((s, c) => s + c[i + k], 0) / channels.length;
    worker.postMessage({ type: "audio", x }, [x.buffer]);
  }
  worker.postMessage({ type: "stop" });
}

$("go").onclick = () => (state === "live" ? stopMic() : startMic());
$("pick").onclick = () => $("file").click();
$("file").onchange = e => { openFile(e.target.files[0]); e.target.value = ""; };
$("clear").onclick = () => { $("final").textContent = ""; say(); show(); };
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("final").textContent); const n = $("final").querySelectorAll("mark").length; say(n ? `Texto copiado, com ${n} ${n === 1 ? "palavra" : "palavras"} por confirmar.` : "Texto copiado."); } catch { say("O navegador não deixou copiar.", true); }
};
let over = 0;
addEventListener("dragover", e => e.preventDefault());
addEventListener("dragenter", () => { over++; $("drop").classList.add("over"); });
addEventListener("dragleave", () => { if (--over <= 0) { over = 0; $("drop").classList.remove("over"); } });
addEventListener("drop", e => { e.preventDefault(); over = 0; $("drop").classList.remove("over"); openFile(e.dataTransfer.files[0]); });
navigator.mediaDevices?.addEventListener("devicechange", () => { if (state === "ready") listMics(); });

show();
worker.postMessage({ type: "load", model });
