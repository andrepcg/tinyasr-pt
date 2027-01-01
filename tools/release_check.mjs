// Uses the built release as a stranger would: the example of the npm readme, word for word, on a page at localhost, in a real headless browser.
//   node tools/release_check.mjs CLIP.wav SECONDS
// Nothing is fetched from the internet: cdn.jsdelivr.net and huggingface.co lead to a server here, with a certificate made on the spot and the headers those two really send.
// It checks the download with the documented Content-Security-Policy, the second visit (model kept), a damaged model, and the zip's own example.
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { createServer as createSecure } from "node:https";
import { tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";

const root = resolve(import.meta.dirname, "../exp/release"), [, , wav, seconds = "9"] = process.argv;
const version = JSON.parse(readFileSync(join(root, "npm/package.json"), "utf8")).version, readme = readFileSync(join(root, "npm/README.md"), "utf8");
const example = readme.match(/```html\n([\s\S]*?)```/)[1], csp = readme.match(/needs `(script-src[^`]*)`/)[1].replace("script-src", "script-src 'unsafe-inline'");
const TYPES = { ".mjs": "text/javascript", ".wasm": "application/wasm", ".html": "text/html; charset=utf-8" }, sleep = ms => new Promise(ok => setTimeout(ok, ms));
const dir = mkdtempSync(join(tmpdir(), "release-check-")), zip = join(dir, "zip");
let damaged = false, log = [];
const model = readFileSync(join(root, "huggingface/tinyasr-pt.tzf.gz"));

execFileSync("openssl", ["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "2", "-subj", "/CN=test", "-keyout", join(dir, "k.pem"), "-out", join(dir, "c.pem")], { stdio: "ignore", env: { ...process.env, MSYS_NO_PATHCONV: "1" } });
execFileSync("python", ["-I", "-c", "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])", join(root, `tinyasr-pt-${version}.zip`), zip]);

const far = createSecure({ key: readFileSync(join(dir, "k.pem")), cert: readFileSync(join(dir, "c.pem")) }, (q, r) => {
  const host = q.headers.host.split(":")[0], path = decodeURIComponent(q.url), any = { "Access-Control-Allow-Origin": "*" };
  log.push(`${host}${path}`);
  const base = `/npm/tinyasr-pt@${version}/`;
  if (host === "cdn.jsdelivr.net" && path.startsWith(base) && !path.includes("..")) {
    const f = join(root, "npm", path.slice(base.length));
    if (existsSync(f)) return r.writeHead(200, { ...any, "Content-Type": TYPES[extname(f)] ?? "application/octet-stream", "Cache-Control": "public, max-age=31536000, immutable" }).end(readFileSync(f));
  }
  if (host === "huggingface.co" && path === `/andrepcg/tinyasr-pt/resolve/v${version}/tinyasr-pt.tzf.gz`)
    return r.writeHead(302, { "Access-Control-Allow-Origin": q.headers.origin ?? "*", "Cache-Control": "no-store", Location: "https://us.aws.cdn.hf.co/model" }).end();
  if (host === "us.aws.cdn.hf.co") {
    const b = damaged ? Buffer.from(model) : model;
    if (damaged) b[1e6] ^= 1;
    return r.writeHead(200, { ...any, "Content-Length": b.length }).end(b);
  }
  r.writeHead(404, any).end();
}).listen(0, "127.0.0.1");
const near = createServer((q, r) => {
  if (q.url === "/") return r.writeHead(200, { "Content-Type": TYPES[".html"], "Content-Security-Policy": csp }).end(`<!doctype html><meta charset="utf-8">${example}`);
  if (q.url === "/favicon.ico") return r.writeHead(204).end();
  const f = join(zip, q.url.slice(1));
  q.url.startsWith("/tinyasr-pt/") && !q.url.includes("..") && existsSync(f) ? r.writeHead(200, { "Content-Type": TYPES[extname(f)] ?? "application/octet-stream" }).end(readFileSync(f)) : r.writeHead(404).end();
}).listen(0, "127.0.0.1");
await sleep(200);

const exe = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"].find(existsSync);
async function visit(path, profile) {
  const chrome = spawn(exe, ["--headless=new", "--no-first-run", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--autoplay-policy=no-user-gesture-required", "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream", `--use-file-for-fake-audio-capture=${resolve(wav)}%noloop`, "--ignore-certificate-errors", `--host-resolver-rules=MAP * 127.0.0.1:${far.address().port}, EXCLUDE localhost`,
    "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const errors = [], out = {};
  let ws;
  log = [];
  try {
    const address = await new Promise((ok, no) => { let t = ""; chrome.stderr.on("data", d => { const m = (t += d).match(/ws:\/\/\S+/); if (m) ok(m[0]); }); setTimeout(() => no(new Error("the browser did not start")), 20000).unref(); });
    ws = new WebSocket(address);
    await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
    let id = 0;
    const wait = new Map(), call = (method, params = {}, sessionId) => new Promise((ok, no) => { const n = ++id; setTimeout(() => wait.delete(n) && no(new Error(`${method}: no answer`)), 60000).unref(); wait.set(n, { ok, no }); ws.send(JSON.stringify({ id: n, method, params, sessionId })); });
    ws.onmessage = ({ data }) => {
      const m = JSON.parse(data);
      if (m.id) { const w = wait.get(m.id); wait.delete(m.id); m.error ? w?.no(new Error(m.error.message)) : w?.ok(m.result); }
      if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
      if (m.method === "Log.entryAdded" && m.params.entry.level === "error") errors.push(`${m.params.entry.text} ${m.params.entry.url ?? ""}`);
    };
    const { targetId } = await call("Target.createTarget", { url: "about:blank" }), { sessionId: s } = await call("Target.attachToTarget", { targetId, flatten: true });
    for (const d of ["Page", "Runtime", "Log"]) await call(`${d}.enable`, {}, s);
    const run = async expression => { const r = await call("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true, userGesture: true }, s); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
    const button = async want => { for (let i = 0; i < 600; i++) { if (await run(`go.textContent === ${JSON.stringify(want)} && !go.disabled`)) return; if (errors.length) throw new Error(errors.join("; ")); await sleep(100); } throw new Error(`the button never said ${want}: ${await run("go.textContent")}`); };
    await call("Page.navigate", { url: `http://localhost:${near.address().port}${path}` }, s);
    await sleep(1000);
    const t = Date.now();
    await run("go.click()");
    await button("Parar");
    out.ready = (Date.now() - t) / 1000;
    await sleep(1000 * +seconds);
    await run("go.click()");
    await button("Ditar");
    out.text = (await run("document.getElementById('text').textContent")).trim();
  } catch (e) { out.failed = e.message; } finally {
    await new Promise(ok => { chrome.on("exit", ok); try { ws.send(JSON.stringify({ id: 1e6, method: "Browser.close" })); } catch { chrome.kill(); } setTimeout(() => { chrome.kill(); ok(); }, 5000); });
  }
  return { ...out, errors, model_fetched: log.some(u => u.startsWith("us.aws")), outside: log.filter(u => /^(cdn.jsdelivr.net|huggingface.co|us.aws)/.test(u)).length };
}

const a = join(dir, "a"), b = join(dir, "b"), c = join(dir, "c"), all = {};
all.first = await visit("/", a);
all.second = await visit("/", a);
damaged = true;
all.damaged = await visit("/", b);
damaged = false;
all.zip = await visit("/tinyasr-pt/example.html", c);
const ok = !!all.first.text && !all.first.errors.length && all.first.model_fetched && all.second.text && !all.second.model_fetched && /not the expected file/.test(all.damaged.failed ?? "") && !!all.zip.text && !all.zip.errors.length && !all.zip.outside;
console.log(JSON.stringify(all, null, 1));
console.log(ok ? "all four as expected" : "NOT as expected");
far.close(); near.close();
for (let i = 0; i < 20; i++) try { rmSync(dir, { recursive: true, force: true }); break; } catch { await sleep(250); }
process.exit(ok ? 0 : 1);
