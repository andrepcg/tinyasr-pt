// The brake, the correction and the choice of engine file (runtime/safe). Run by tests/test_safe.py: node --test tests/safe.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Safe, SHAKY, besideDoubt, shaky, toWords, toText, sound, dist, isOrdinary, thousands, unsure } from "../runtime/safe/safe.mjs";
import { Engine, SETTINGS, hasRelaxedSimd, loadEngine, unzip } from "../runtime/safe/engine.mjs";

const at = new URL("../runtime/safe/", import.meta.url), read = name => readFile(new URL(name, at));
const data = JSON.parse(new TextDecoder().decode(await unzip(await read("names.json.gz"))));
const safe = new Safe(data);
const brake = (plain, hinted) => toText(safe.brake(toWords(plain), toWords(hinted)).words);
const correct = text => toText(safe.correct(toWords(text)).words);

test("brake: a name that sounds like what was heard stays", () => {
  assert.equal(brake("Tome paraceta mol à noite.", "Tome paracetamol à noite."), "Tome paracetamol à noite.");
  assert.equal(brake("Tome paracetamol à noite.", "Tome paracetamol à noite."), "Tome paracetamol à noite.");
});

test("brake: a name nobody said is refused, and the rest of the sentence is kept", () => {
  assert.equal(brake("Bom dia, como está hoje?", "Bom dia, omeprazol hoje?"), "Bom dia, como está hoje?");
  const { log } = safe.brake(toWords("vou à praia amanhã"), toWords("vou à metformina amanhã"));
  assert.deepEqual(log.map(l => [l.name, l.kept]), [["metformina", false]]);
});

test("brake: a drug heard without hints is never turned into another", () => {
  assert.equal(brake("Tome omeprazol em jejum", "Tome pantoprazol em jejum"), "Tome omeprazol em jejum");
});

test("brake: other changes made by the beam are kept", () => {
  assert.equal(brake("Tome dois comprimido", "Tome dois comprimidos"), "Tome dois comprimidos");
  assert.equal(brake("", "Tome paracetamol"), "");
  assert.equal(brake("Tome água", ""), "");
});

test("correction: near misses only", () => {
  assert.equal(correct("Tome levitiracetam, em jejum."), "Tome levetiracetam, em jejum.");
  assert.equal(correct("a espironolacton 25 mg"), "a espironolactona 25 mg");
  for (const same of ["O pilar da casa é o líder.", "Vai compensando e depois voltarei.", "Tome prednisona de manhã.", "Tomou o comprimido às 8 horas.", "Bom dia, sente-se por favor.",
    "Tome patoprazol.", "Tome clonazepama.", "Tome levonorgestrelina.", "Tome portioxetina.", "ciclovir"]) // too far, too close to a second drug, or another first sound
    assert.equal(correct(same), same);
});

test("correction: keeps times and punctuation, and does not cross a comma", () => {
  const { words, log } = safe.correct([{ text: "espirono", start: 1, end: 1.4 }, { text: "lactone.", start: 1.5, end: 2 }]);
  assert.deepEqual(words, [{ text: "espironolactona.", start: 1, end: 2 }]);
  assert.equal(log[0].heard, "espirono lactone");
  assert.equal(correct("espirono, lactone"), "espirono, lactone");
});

test("mark: a word that sounds a little like a drug is marked and never changed", () => {
  const marked = text => { const w = safe.mark(toWords(text)); assert.equal(toText(w), text); return w.filter(x => x.doubt).map(x => x.text); };
  assert.deepEqual(marked("Tome clonazepama, levonorgestrelina e cetocornazol."), ["clonazepama,", "levonorgestrelina", "cetocornazol."]);
  assert.deepEqual(marked("Tome prednisona de manhã e sente-se, por favor. Emprestei-lhe 500 mg."), []);
});

test("each rule can be loosened or tightened", () => {
  const strict = new Safe(data, { fix: 0, keep: 0 });
  assert.equal(toText(strict.correct(toWords("Tome patoprazol")).words), "Tome patoprazol");
  assert.equal(toText(strict.brake(toWords("Tome paracetamal"), toWords("Tome paracetamol")).words), "Tome paracetamal");
});

test("sound code and distance", () => {
  assert.equal(sound("Quilhotina"), sound("kiLotina".toLowerCase().replace("l", "lh")));
  assert.equal(dist("abc", "abc"), 0);
  assert.equal(dist("torvastatina", "atorvastatina"), 0.5);
  const list = new Set(["tomar", "comprimido", "ficar", "pagar", "coracao"]);
  for (const w of ["tomou", "tomassem", "comprimidos", "fiquei", "paguei", "coracoes"]) assert.ok(isOrdinary(w, list), w);
  for (const w of ["omeprazol", "tomilho", "xyz", ""]) assert.ok(!isOrdinary(w, list), w);
});

test("settings: the recommended ones are on", () => {
  assert.deepEqual(SETTINGS, { lang: "pt", beam: 8, hintScore: 2, hints: true, brake: true, correct: false, mark: true, loudness: true, quick: false });
});

test("engine file: relaxed SIMD where it works, else plain", async () => {
  const asked = [], open = missing => async name => { asked.push(name); if (name === missing) throw new Error("404"); return read(name); };
  assert.equal((await loadEngine(open(), "plain")).simd, "plain");
  assert.equal((await loadEngine(open("tinyasr-relaxed.wasm"))).simd, "plain"); // file missing or refused: falls back
  if (!hasRelaxedSimd()) return;
  assert.equal((await loadEngine(open())).simd, "relaxed");
  await assert.rejects(loadEngine(open("tinyasr-relaxed.wasm"), "relaxed"));
  const real = WebAssembly.validate;
  WebAssembly.validate = () => false; // an older browser
  try {
    asked.length = 0;
    assert.equal((await loadEngine(open())).simd, "plain");
    assert.deepEqual(asked, ["tinyasr.wasm"]);
  } finally { WebAssembly.validate = real; }
});

test("a damaged model is refused", async () => {
  await assert.rejects(Engine.open({ read, model: new Uint8Array(100), data }));
});

test("thousands: a dose of mil is shown in digits, and nothing else changes", () => {
  const show = text => toText(thousands(toWords(text)));
  for (const [a, b] of [["Toma mil mg ao almoço.", "Toma 1000 mg ao almoço."], ["Mil mg de manhã", "1000 mg de manhã"], ["vitamina B12 mil mcg por dia", "vitamina B12 1000 mcg por dia"],
    ["vitamina B12, mil mcg, por dia", "vitamina B12, 1000 mcg, por dia"], ["D3 mil UI.", "D3 1000 UI."]]) assert.equal(show(a), b);
  for (const same of ["Toma 2 mil mg.", "às 8 mil mg", "às 8, mil mg", "mil euros", "mil", "É mil mesmo.", "100 mg", "mil gotas", "mil mga"]) assert.equal(show(same), same);
  assert.deepEqual(thousands([{ text: "mil", start: 1, end: 2 }, { text: "mg", start: 2, end: 3 }])[0], { text: "1000", start: 1, end: 2 });
});

test("besideDoubt: a dose near a word that was not understood is marked with it", () => {
  const marked = (text, ...doubt) => { const w = besideDoubt(toWords(text).map(x => (doubt.includes(x.text) ? { ...x, doubt: true } : x))); assert.equal(toText(w), text); return w.filter(x => x.doubt).map(x => x.text); };
  assert.deepEqual(marked("Tome clortalidoma 15 mg, de manhã.", "clortalidoma"), ["clortalidoma", "15", "mg,"]);
  assert.deepEqual(marked("São 15 mg de clortalidoma.", "clortalidoma."), ["15", "mg", "clortalidoma."]);
  assert.deepEqual(marked("Tome clortalidona 15 mg."), []); // nothing in doubt
  assert.deepEqual(marked("O clortalidoma é de manhã e o ramipril 5 mg à noite.", "clortalidoma"), ["clortalidoma"]); // too far away
  assert.deepEqual(marked("Volte daqui a 15 dias com o clortalidoma.", "clortalidoma."), ["clortalidoma."]); // no dose
});

test("unsure: a number or unit the two passes heard differently is marked, and the text stays", () => {
  const marked = (a, b) => { const w = unsure(toWords(a), toWords(b)); assert.equal(toText(w), b); return w.filter(x => x.doubt).map(x => x.text); };
  assert.deepEqual(marked("Tome 20 mg à noite.", "Tome 100 mg à noite."), ["100"]);
  assert.deepEqual(marked("Tome 100 mcg, por dia.", "Tome 100 mg, por dia."), ["mg,"]);
  assert.deepEqual(marked("Tome por dia", "Tome 5 ml por dia"), ["5", "ml"]);
  assert.deepEqual(marked("Tome mil mg por dia", "Tome 1000 mg por dia"), []); // the same number
  assert.deepEqual(marked("Tome paracetamal 500 mg.", "Tome paracetamol 500 mg"), []);
  assert.deepEqual(marked("Tome 5 ml por dia", "Tome por dia"), []); // nothing left to mark
  assert.deepEqual(marked("", "20 mg"), ["20", "mg"]);
  assert.deepEqual(marked("20 mg", ""), []);
});

test("shaky: a number or unit the model was unsure of is marked beside a sure name, and the text stays", () => {
  const marked = (text, sure, ...rest) => { const w = shaky(toWords(text).map(x => ({ ...x, sure: sure[x.text] ?? -0.0005 })), ...rest); assert.equal(toText(w), text); return w.filter(x => x.doubt).map(x => x.text); };
  const text = "Tome ramipril 20 mg, de manhã.";
  assert.deepEqual(marked(text, {}), []); // all sure
  assert.deepEqual(marked(text, { 20: -0.7 }), ["20"]);
  assert.deepEqual(marked(text, { "mg,": -0.7 }), ["mg,"]);
  assert.deepEqual(marked(text, { ramipril: -3, "manhã.": -3 }), []); // only figures; the name has its own rule
  assert.deepEqual(marked(text, { 20: -0.7 }, 0), []); // the limit can be moved
  const lost = { Tome: -0.5, ramipril: -0.5, de: -0.5, "manhã.": -0.5, "mg,": -0.00001 }; // the sentence was not understood: less doubt is enough
  assert.deepEqual(marked(text, { 20: -0.004 }), []);
  assert.deepEqual(marked(text, { ...lost, 20: -0.004 }), ["20"]);
});

test("shaky: words without a score, earlier marks and empty sentences", () => {
  assert.deepEqual(shaky([]), []);
  assert.ok(shaky(toWords("Tome 20 mg")).every(w => !w.doubt)); // "sure" is left out when there was no doubt
  const w = shaky([{ text: "clortalidoma", sure: 0, doubt: true }, { text: "mil", start: 1, end: 2, sure: -1 }, { text: "mg", sure: 0 }]);
  assert.deepEqual(w.map(x => !!x.doubt), [true, true, false]);
  assert.deepEqual(w[1], { text: "mil", start: 1, end: 2, sure: -1, doubt: true });
  assert.ok(SHAKY < 0 && SHAKY > -10); // -10 would mark every figure
});

test("the engine files give every uncertain word its score", async () => {
  for (const simd of ["plain", "relaxed"]) {
    if (simd === "relaxed" && !hasRelaxedSimd()) continue;
    assert.ok(Buffer.from(await unzip(await read(simd === "plain" ? "tinyasr.wasm" : "tinyasr-relaxed.wasm"))).includes('"sure":-'), simd); // an older engine file would mark nothing, silently
  }
});

test("besideUnheard: a dose said with confidence beside a name that was not understood is marked with that name", () => {
  const marked = (text, sure, s = safe) => { const w = s.besideUnheard(toWords(text).map(x => ({ ...x, ...(x.text in sure ? { sure: sure[x.text] } : {}) }))); assert.equal(toText(w), text); return w.filter(x => x.doubt).map(x => x.text); };
  const far = { anonodernina: -1.16432, 100: -0.00165, "mg.": -0.0002 }; // too far from every drug for `mark`, too sure a dose for `shaky`
  assert.ok(!safe.mark(toWords("anonodernina"))[0].doubt);
  assert.deepEqual(marked("E acrescentamos anonodernina 100 mg.", far), ["anonodernina", "100", "mg."]);
  assert.deepEqual(marked("São 100 mg de anonodernina", far), ["100", "mg", "anonodernina"]);
  assert.deepEqual(marked("E acrescentamos anonodernina 100 mg.", { anonodernina: -0.05 }), []); // heard clearly: perhaps a new name
  assert.deepEqual(marked("E acrescentamos anonodernina 100 mg.", {}), []); // no score, no doubt
  assert.deepEqual(marked("Tome amlodipina 100 mg.", { amlodipina: -2 }), []); // a known drug
  assert.deepEqual(marked("Ele acrescentou 100 mg.", { acrescentou: -2, Ele: -2 }), []); // ordinary words
  assert.deepEqual(marked("O anonodernina é de manhã e o ramipril 5 mg à noite.", far), []); // too far away
  assert.deepEqual(marked("Volte daqui a 15 dias com anonodernina", far), []); // no dose
  assert.deepEqual(marked("E acrescentamos anonodernina 100 mg.", far, new Safe(data, { unheard: 2 })), []);
  assert.deepEqual(safe.besideUnheard([]), []);
});
