// Drives the dictation page in a real, headless Chrome or Edge whose microphone is a WAV file. No real microphone is opened.
//   node page_check.mjs --url http://127.0.0.1:PORT/ --wav CLIP.wav --seconds 9 [--throttle 4] [--model NAME] [--raw 1] [--phone 1] [--deny 1] [--pick ANY_AUDIO_FILE] [--browser EXE] [--shot FILE.png]
// Prints one JSON line: live text, the text of the very same sound given as a whole file, every preview shown, speed, delay, memory and requests.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

export const BROWSERS = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"];
const o = { throttle: "1", browser: BROWSERS.find(existsSync) };
for (let i = 2; i < process.argv.length; i += 2) o[process.argv[i].slice(2)] = process.argv[i + 1];
// DevTools slows a page but not its workers, and the engine runs in one. So every engine call there is followed by a wait, as long as a slower processor would need.
const SLOW = `{ const real = WebAssembly.instantiate.bind(WebAssembly), k = ${+o.throttle - 1};
  const slow = f => (...a) => { const t = performance.now(), r = f(...a); const u = performance.now(), end = u + k * (u - t); while (performance.now() < end); return r; };
  WebAssembly.instantiate = async (...a) => { const m = await real(...a); return { instance: { exports: Object.fromEntries(Object.entries(m.instance.exports).map(([n, f]) => [n, typeof f === "function" ? slow(f) : f])) } }; }; }`;
const sleep = ms => new Promise(ok => setTimeout(ok, ms)), profile = mkdtempSync(join(tmpdir(), "page-check-"));
const chrome = spawn(o.browser, ["--headless=new", "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--autoplay-policy=no-user-gesture-required",
  "--use-fake-device-for-media-stream", ...(o.deny ? [] : ["--use-fake-ui-for-media-stream"]), `--use-file-for-fake-audio-capture=${resolve(o.wav)}%noloop`, "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
let ws, out = {}, code = 0;
try {
  const address = await new Promise((ok, no) => { let t = ""; chrome.stderr.on("data", d => { const m = (t += d).match(/ws:\/\/\S+/); if (m) ok(m[0]); }); chrome.on("exit", () => no(new Error("the browser stopped"))); setTimeout(() => no(new Error("the browser did not start")), 20000).unref(); });
  ws = new WebSocket(address);
  await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
  let id = 0;
  const wait = new Map(), requests = new Set(), errors = [];
  // no answer in time is a failure, not a wait for ever: the browser must be closed whatever happens
  const call = (method, params = {}, sessionId) => new Promise((ok, no) => { const n = ++id; setTimeout(() => wait.delete(n) && no(new Error(`${method}: no answer`)), 60000).unref(); wait.set(n, { ok, no, method }); ws.send(JSON.stringify({ id, method, params, sessionId })); });
  const throttled = [];
  ws.onmessage = async ({ data }) => {
    const m = JSON.parse(data);
    if (m.id) { const w = wait.get(m.id); wait.delete(m.id); if (!w) return; m.error ? w.no(new Error(`${w.method}: ${m.error.message}`)) : w.ok(m.result); return; }
    if (m.method === "Network.requestWillBeSent") requests.add(m.params.request.url);
    if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
    if (m.method === "Log.entryAdded" && m.params.entry.level === "error") errors.push(m.params.entry.text);
    if (m.method === "Target.attachedToTarget") { // the page's worker: same slowdown
      const s = m.params.sessionId;
      await call("Network.enable", {}, s).catch(() => {});
      if (+o.throttle > 1 && m.params.targetInfo.type === "worker") {
        const e = (await call("Runtime.evaluate", { expression: SLOW }, s)).exceptionDetails;
        e ? errors.push(`not slowed: ${e.exception?.description ?? e.text}`) : throttled.push("worker");
      }
      await call("Runtime.runIfWaitingForDebugger", {}, s).catch(() => {});
    }
  };
  const { targetId } = await call("Target.createTarget", { url: "about:blank" }), { sessionId: s } = await call("Target.attachToTarget", { targetId, flatten: true });
  for (const d of ["Page", "Runtime", "Network", "Log"]) await call(`${d}.enable`, {}, s);
  await call("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, s);
  if (+o.throttle > 1) await call("Emulation.setCPUThrottlingRate", { rate: +o.throttle }, s);
  if (o.phone) await call("Emulation.setDeviceMetricsOverride", { width: 360, height: 740, deviceScaleFactor: 2, mobile: true }, s);
  // the page itself keeps no sound: this listener copies what it sends to its worker, and everything it shows
  await call("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.__sound = []; window.__stats = []; window.__shown = [];
    const post = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, t) { if (m.type === "audio" && m.sent) __sound.push(m.x.slice()); return post.call(this, m, t); };
    const real = Worker; window.Worker = class extends real { constructor(...a) { super(...a); this.addEventListener("message", e => { if (e.data.type === "stats") __stats.push({ ...e.data, t: performance.now() }); }); } };
    addEventListener("DOMContentLoaded", () => { const p = document.getElementById("preview"); new MutationObserver(() => p.textContent && __shown.push(p.textContent)).observe(p, { childList: true, characterData: true, subtree: true }); });` }, s);
  const run = async (expression, awaitPromise = true) => { const r = await call("Runtime.evaluate", { expression, awaitPromise, returnByValue: true, userGesture: true }, s); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  const until = async (test, what, limit = 60) => { for (let i = 0; i < limit * 10; i++) { if (await run(test)) return; if (errors.length && what !== "error") throw new Error(errors.join("; ")); await sleep(100); } throw new Error(`waited too long for ${what}: ${await run("document.body.innerText")}`); };
  const t0 = Date.now(), ready = "document.getElementById('go')?.textContent === 'Começar a ditar' && !document.getElementById('go').disabled";
  await call("Page.navigate", { url: o.url + (o.model ? `?model=${o.model}` : "") }, s);
  await until(ready, "the model");
  out.ready_seconds = (Date.now() - t0) / 1000;
  if (o.raw) await run("document.getElementById('safe').click()");
  if (o.pick) { // a file through the file button
    const { root } = await call("DOM.getDocument", {}, s), { nodeId } = await call("DOM.querySelector", { nodeId: root.nodeId, selector: "#file" }, s);
    await call("DOM.setFileInputFiles", { nodeId, files: [resolve(o.pick)] }, s);
    await sleep(300);
    await until(ready, "the file");
    out.picked = await run("document.getElementById('final').textContent");
    await run("document.getElementById('clear').click()");
  }
  if (o.deny) { // the microphone refused: the page must say so and be ready again
    await call("Browser.setPermission", { permission: { name: "microphone" }, setting: "denied", origin: new URL(o.url).origin });
    await run("document.getElementById('go').click()");
    await sleep(500);
    await until(ready, "the refusal");
    out.refused = await run("document.getElementById('msg').textContent");
    await call("Browser.setPermission", { permission: { name: "microphone" }, setting: "granted", origin: new URL(o.url).origin });
  }
  await run("document.getElementById('go').click()");
  await until("window.__sound.length > 0", "sound");
  await sleep(1000 * +o.seconds);
  if (o.shot) writeFileSync(o.shot, Buffer.from((await call("Page.captureScreenshot", { captureBeyondViewport: true }, s)).data, "base64"));
  const t1 = Date.now();
  await run("document.getElementById('go').click()");
  await until(ready, "the end of the dictation");
  out.stop_seconds = (Date.now() - t1) / 1000;
  const live = await run("({ text: document.getElementById('final').textContent, stats: __stats.at(-1), late: Math.max(...__stats.map(s => s.late)), delays: __stats.map(s => [s.heard, s.late]), info: document.getElementById('info').textContent, marks: [...document.querySelectorAll('#final mark')].map(m => m.textContent), previews: __shown, wide: document.documentElement.scrollWidth <= innerWidth })");
  Object.assign(out, { live: live.text, previews: live.previews, info: live.info, marks: live.marks, live_speed: live.stats.heard / live.stats.busy, late: live.late, late_median: live.delays.map(d => d[1]).sort((a, b) => a - b)[live.delays.length >> 1], late_after_20_s: Math.max(0, ...live.delays.filter(d => d[0] > 20).map(d => d[1])), memory_mib: live.stats.memory / 2 ** 20, fits: live.wide });
  // the same samples again, as a file: 16-bit would round them, so the WAV holds 32-bit floats
  await run(`(() => { const n = __sound.reduce((s, x) => s + x.length, 0), b = new ArrayBuffer(44 + 4 * n), d = new DataView(b), x = new Float32Array(b, 44); let at = 0;
    for (const c of __sound) { x.set(c, at); at += c.length; }
    [0x52494646, 0, 0x57415645, 0x666d7420].forEach((v, i) => d.setUint32(4 * i, v)); d.setUint32(4, 36 + 4 * n, true); d.setUint32(16, 16, true); d.setUint16(20, 3, true); d.setUint16(22, 1, true);
    d.setUint32(24, 16000, true); d.setUint32(28, 64000, true); d.setUint16(32, 4, true); d.setUint16(34, 32, true); d.setUint32(36, 0x64617461); d.setUint32(40, 4 * n, true);
    window.__peak = x.reduce((m, v) => Math.max(m, Math.abs(v)), 0); window.__seconds = n / 16000; __stats.length = 0; document.getElementById("clear").click();
    const t = new DataTransfer(); t.items.add(new File([b], "x.wav")); dispatchEvent(new DragEvent("drop", { dataTransfer: t, cancelable: true })); })()`);
  await sleep(200);
  await until(ready, "the file");
  Object.assign(out, await run("({ whole: document.getElementById('final').textContent, file_speed: __stats.at(-1).heard / __stats.at(-1).busy, seconds: __seconds, peak: __peak, saved: localStorage.length + sessionStorage.length + document.cookie.length + (await indexedDB.databases()).length + (await caches.keys()).length })".replace(/^\(/, "(async () => (").replace(/\)$/, "))()")));
  const heap = await call("Runtime.getHeapUsage", {}, s);
  Object.assign(out, { page_heap_mib: heap.usedSize / 2 ** 20, throttled, errors, outside: [...requests].filter(u => !u.startsWith(new URL(o.url).origin + "/") && !/^(about|data|blob):/.test(u)) });
} catch (e) { out.failed = e.message; code = 1; } finally {
  await new Promise(ok => { chrome.on("exit", ok); try { ws.send(JSON.stringify({ id: 1e6, method: "Browser.close" })); } catch { chrome.kill(); } setTimeout(() => { chrome.kill(); ok(); }, 5000); });
  for (let i = 0; i < 20; i++) try { rmSync(profile, { recursive: true, force: true }); break; } catch { await sleep(250); }
}
console.log(JSON.stringify(out));
process.exit(code);
