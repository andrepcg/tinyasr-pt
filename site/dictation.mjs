// Dictation in European Portuguese for a web page. Everything runs in the visitor's browser: the sound is never sent anywhere.
//
//   const d = await Dictation.open({ onProgress, onSentence, onPreview, onStats, onLevel, onLost, onError });   fetches the model, once
//   await d.start();     asks for the microphone        await d.stop();     waits for the last sentence
//   await d.file(blob);  transcribes an audio file      d.close();          frees the memory
//
// onSentence gets a finished sentence in parts, [{ text, doubt }]. doubt: true is a name or number to confirm; a wrong number can also come without it.
// Needs HTTPS (or localhost), and beside this file: worker.mjs, mic.mjs, preview.mjs and runtime/safe/. They may all come from another website.
// The model is fetched from modelUrl, or from models/ beside this file if there is none.
export const MODEL = "win-seven-k88"; // models/NAME.tzf.gz. Written by paper/make_numbers.py together with results.json.
// Set by tools/build_release.py for the package: where the model is, and its SHA-256, which is checked after the download.
export const MODEL_URL = "";
export const MODEL_SHA256 = "";

const here = name => new URL(name, import.meta.url);

/** A browser starts no worker straight from another website, but one from here may import it. */
function background(url) {
  if (url.origin === location.origin) return new Worker(url, { type: "module" });
  const own = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: "text/javascript" })), worker = new Worker(own, { type: "module" });
  worker.addEventListener("message", () => URL.revokeObjectURL(own), { once: true });
  return worker;
}

export class Dictation {
  static supported() {
    return !!(globalThis.WebAssembly && globalThis.Worker && globalThis.DecompressionStream && globalThis.AudioWorkletNode);
  }

  static open({ model = MODEL, modelUrl = MODEL_URL, signal, ...on } = {}) {
    const d = new Dictation();
    d.on = on;
    d.worker = background(here("worker.mjs"));
    return new Promise((ok, fail) => {
      const stop = e => { d.close(); fail(e); };
      signal?.addEventListener("abort", () => { if (!d.ready) stop(signal.reason); }, { once: true });
      d.worker.onerror = e => { const error = new Error(e.message || "the worker did not start"); d.ready ? d.broke(error) : stop(error); };
      d.worker.onmessage = ({ data }) => {
        if (data.type === "loading") on.onProgress?.(data);
        else if (data.type === "ready") { d.ready = true; ok(d); }
        else if (data.type === "sentence") { on.onPreview?.(""); if (data.parts.length) on.onSentence?.(data.parts); }
        else if (data.type === "preview") on.onPreview?.(data.text);
        else if (data.type === "stats") on.onStats?.(data);
        else if (data.type === "done") { on.onPreview?.(""); d.ended?.(); }
        else if (data.type === "error") { const error = new Error(data.text); d.ready ? d.broke(error) : stop(error); }
      };
      const url = modelUrl && new URL(modelUrl, location.href).href;
      d.worker.postMessage({ type: "load", model, url, sha256: url && url === MODEL_URL ? MODEL_SHA256 : "" });
    });
  }

  /** Opens the microphone and starts. Throws what getUserMedia throws, such as NotAllowedError. */
  async start(deviceId) {
    if (!navigator.mediaDevices) throw new DOMException("the microphone needs HTTPS", "SecurityError");
    // raw sound: the browser's own cleaning was not part of the training
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { ...(deviceId ? { deviceId: { exact: deviceId } } : {}), echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    let context;
    const close = () => { stream.getTracks().forEach(t => t.stop()); context?.close(); };
    try {
      context = new AudioContext();
      await context.audioWorklet.addModule(here("mic.mjs"));
      const node = new AudioWorkletNode(context, "mic");
      let flushed;
      node.port.onmessage = ({ data: x }) => {
        if (!x) return flushed?.();
        let peak = 0;
        for (const v of x) peak = Math.max(peak, Math.abs(v));
        this.on.onLevel?.(peak, x.length / 16000);
        this.worker.postMessage({ type: "audio", x, sent: Date.now() }, [x.buffer]);
      };
      // the last tenth of a second is still in the audio thread
      const flush = () => Promise.race([new Promise(done => { flushed = done; node.port.postMessage(0); }), new Promise(done => setTimeout(done, 1000))]);
      if (context.state === "suspended") await context.resume();
      this.begin(true);
      this.mic = { close, flush };
      stream.getAudioTracks()[0].onended = () => { this.on.onLost?.(); this.stop(); };
      context.createMediaStreamSource(stream).connect(node);
    } catch (e) {
      close();
      throw e;
    }
  }

  async stop() {
    const mic = this.mic;
    if (!mic) return this.done;
    this.mic = null;
    await mic.flush();
    mic.close();
    return this.finish();
  }

  /** Transcribes a sound or video file. Throws if the browser cannot read it. */
  async file(blob) {
    const sound = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(await blob.arrayBuffer());
    const channels = Array.from({ length: sound.numberOfChannels }, (_, i) => sound.getChannelData(i));
    this.begin(false);
    for (let i = 0; i < sound.length; i += 80000) {
      const x = channels[0].slice(i, i + 80000);
      if (channels.length > 1) for (let k = 0; k < x.length; k++) x[k] = channels.reduce((s, c) => s + c[i + k], 0) / channels.length;
      this.worker.postMessage({ type: "audio", x }, [x.buffer]);
    }
    return this.finish();
  }

  close() {
    this.mic?.close();
    this.mic = null;
    this.worker.terminate();
    this.ended?.();
  }

  begin(live) {
    this.done = new Promise(ok => { this.ended = () => { this.done = null; ok(); }; });
    this.worker.postMessage({ type: "start", safe: true, live });
  }
  finish() {
    const done = this.done;
    this.worker.postMessage({ type: "stop" });
    return done;
  }
  broke(error) {
    this.close();
    this.on.onError?.(error);
  }
}
