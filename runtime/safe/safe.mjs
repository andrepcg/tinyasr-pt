// The brake on drug-name hints and the correction of near-miss names. Plain JavaScript, the same in the browser and in Node.
//
// Brake: every piece is decoded twice from the same sound, with and without hints. A hinted name stays only if the words
// heard there without hints sound like it, and more like it than like any other drug. Else the unhinted words stay.
// Correction: a run of 1 to 3 words that is no ordinary word and sounds almost like one name, and clearly less like any
// other drug, becomes that name. Anything in doubt stays as it was heard: a visible misspelling is safer than a wrong drug.
// Mark: a word that is no ordinary word and no known drug, but sounds a little like one, gets doubt: true. Its text stays.
//
// Same rules as the prototype, research/engine/{correct,guard,ordinary}.py. The limits of the correction are stricter now.

export const DEFAULTS = {
  keep: 0.4, keepBrand: 0.2, keepMargin: 0.05,   // brake: largest distance per letter; brands; lead over any rival drug
  fix: 0.1, fixBrand: 0.06, fixMargin: 0.15,     // correction: the same three
  fixFirst: true,                                 // and the first sound must be the same
  shortest: 5,                                    // names with fewer sounds are never written by the correction
  doubt: 0.3,                                     // mark: largest distance per letter to any drug, ours or another
  unheard: 0.1,                                   // besideUnheard: smallest doubt (-sure) of a word; 0.1 is a token the model gave 90%
};

const EDGE = /^[^\p{L}\p{N}_]+|[^\p{L}\p{N}_]+$/gu, TAIL = /[^\p{L}\p{N}_]*$/u;
export const fold = w => w.normalize("NFD").replace(/\p{Mn}/gu, "").normalize("NFC");
const core = w => w.replace(EDGE, "");
const bare = w => fold(core(w.toLowerCase()));

// A rough Portuguese sound code. Capitals stand for sounds: S ss/ç, X ch/x, L lh, N nh, R rr.
const RULES = [["ph", "f"], ["th", "t"], ["lh", "L"], ["nh", "N"], ["ch", "X"], ["sh", "X"], ["rr", "R"], ["ss", "S"], ["qu", "k"], ["gu(?=[ei])", "g"],
  ["c(?=[eiy])", "S"], ["c", "k"], ["q", "k"], ["y", "i"], ["w", "v"], ["([aeiou])s(?=[aeiou])", "$1z"], ["^s", "S"], ["s", "S"], ["^h", ""], ["h", ""],
  ["g(?=[ei])", "j"], ["x$", "kS"], ["(.)\\1", "$1"], ["n(?=[pb])", "m"], ["m$", "n"]].map(([a, b]) => [new RegExp(a, "g"), b]);
export function sound(w) {
  let s = fold(w.toLowerCase()).replace(/[^a-z0-9]/g, "");
  for (const [a, b] of RULES) s = s.replace(a, b);
  return s;
}

const isVowel = c => c === "a" || c === "e" || c === "i" || c === "o" || c === "u";
const NEAR = new Set(["ei", "ou", "ao", "ae", "Sz", "SX", "Xj", "zj", "bv", "pb", "td", "kg", "fv", "mn", "lr", "rR", "lL", "nN", "Sk"].flatMap(p => [p, p[1] + p[0]]));
const swap = (a, b) => (a === b ? 0 : NEAR.has(a + b) ? 0.5 : isVowel(a) && isVowel(b) ? 0.7 : 1);
/** a: heard, b: a name. A vowel missing at the start ("a atorvastatina" heard as "a torvastatina") costs less. */
export function dist(a, b) {
  let prev = [0];
  for (let j = 0; j < b.length; j++) prev.push(prev[j] + (j === 0 && isVowel(b[j]) ? 0.5 : isVowel(b[j]) ? 0.7 : 1));
  for (const x of a) {
    const more = isVowel(x) ? 0.7 : 1, row = [prev[0] + more];
    for (let j = 1; j <= b.length; j++) {
      const y = b[j - 1];
      row.push(Math.min(prev[j - 1] + swap(x, y), prev[j] + more, row[j - 1] + (isVowel(y) ? 0.7 : 1)));
    }
    prev = row;
  }
  return prev[prev.length - 1];
}

/** Fewest-edits alignment of two lists: pairs [index in a or -1, index in b or -1]. */
function align(a, b) {
  const d = [Array.from({ length: b.length + 1 }, (_, j) => j)];
  for (let i = 1; i <= a.length; i++) {
    const row = [i], prev = d[i - 1];
    for (let j = 1; j <= b.length; j++) row.push(Math.min(prev[j - 1] + (a[i - 1] !== b[j - 1]), prev[j] + 1, row[j - 1] + 1));
    d.push(row);
  }
  const out = [];
  for (let i = a.length, j = b.length; i || j;) {
    if (i && j && d[i][j] === d[i - 1][j - 1] + (a[i - 1] !== b[j - 1])) out.push([--i, --j]);
    else if (i && d[i][j] === d[i - 1][j] + 1) out.push([--i, -1]);
    else out.push([-1, --j]);
  }
  return out.reverse();
}

const SMALL = new Set("a o e as os um uma de da do das dos em no na nos nas ao aos que se com por para mg ml g mcg nao sim ou eu".split(" "));

// Ordinary words: the dictionary has "tomar" but not "tomou", so plural, feminine and verb endings come off too.
const FORMS = [["oes", "ao"], ["aes", "ao"], ["ais", "al"], ["eis", "el", "il"], ["ois", "ol"], ["uis", "ul"], ["ns", "m"], ["res", "r"], ["zes", "z"], ["ses", "s"],
  ["as", "a", "o", ""], ["os", "o"], ["a", "o", ""], ["s", ""], ["mente", "", "o"]];
const VERB = new Map();
for (const [inf, ends] of Object.entries({
  ar: "o as a amos ais am ei aste ou astes aram ava avas avamos aveis avam ara aras aramos arei aremos areis arao aria arias ariamos ariam e es emos em asse asses assemos assem ar ares armos arem ando ado ada ados adas",
  er: "o es e emos eis em i este eu estes eram ia ias iamos iam era eras eramos erei eremos erao eria erias eriamos eriam a as amos am esse esses essemos essem er eres ermos erem endo ido ida idos idas",
  ir: "o es e imos is em i iste iu istes iram ia ias iamos iam ira iras iramos irei iremos irao iria irias iriamos iriam a as amos am isse isses issemos issem ir ires irmos irem indo ido ida idos idas" }))
  for (const e of ends.split(" ")) VERB.set(e, [...(VERB.get(e) ?? []), inf]);
const SOFT = [["qu", "c"], ["gu", "g"], ["c", "c"], ["j", "g"]]; // fiquei: ficar, paguei: pagar
export function isOrdinary(w, list) {
  if (list.has(w)) return true;
  for (const [e, ...to] of FORMS) if (w.length - e.length >= 3 && w.endsWith(e) && to.some(t => list.has(w.slice(0, w.length - e.length) + t))) return true;
  for (let n = 1; n < Math.min(8, w.length - 2); n++) {
    const stem = w.slice(0, -n);
    for (const inf of VERB.get(w.slice(-n)) ?? []) {
      if (list.has(stem + inf)) return true;
      for (const [a, b] of SOFT) if (stem.endsWith(a) && list.has(stem.slice(0, -a.length) + b + inf)) return true;
    }
  }
  return false;
}

const less = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

export class Safe {
  /** data: names.json. names: [name, substance, 1 for a brand][]; rivals: [other drug, substance][] (never written); words: ordinary words. */
  constructor(data, options = {}) {
    const o = (this.o = { ...DEFAULTS, ...options });
    this.list = new Set(data.words);
    this.all = data.names.map(([name, substance, brand]) => ({ name, substance, brand: !!brand, sound: sound(name), parts: name.split(" ").map(bare) }));
    this.names = this.all.filter(n => n.sound.length >= o.shortest);
    this.rivals = data.rivals.map(([name, substance]) => ({ substance, sound: sound(name) })).filter(r => r.sound);
    this.own = new Set(this.all.flatMap(n => fold(n.name.toLowerCase()).split(" "))); // never "ordinary"
    const single = new Set(this.all.map(n => fold(n.name.toLowerCase())));
    this.known = new Set([...this.all.map(n => n.name), ...data.rivals.map(r => r[0])].flatMap(n => fold(n.toLowerCase()).split(" ")).filter(w => !SMALL.has(w)));
    this.single = single;
    this.first = new Map(); // names by first word, longest first
    for (const n of [...this.all].sort((a, b) => b.parts.length - a.parts.length)) this.first.set(n.parts[0], [...(this.first.get(n.parts[0]) ?? []), n]);
    this.memo = new Map();
    this.memoRival = new Map();
    this.memoWord = new Map();
    this.memoDoubt = new Map();
  }

  ordinary(w) {
    let v = this.memoWord.get(w);
    if (v === undefined) this.memoWord.set(w, (v = !this.single.has(w) && isOrdinary(w, this.list)));
    return v;
  }

  // ---- brake
  find(w) {
    const out = [];
    for (let i = 0; i < w.length;) {
      const n = this.first.get(w[i])?.find(n => n.parts.every((p, k) => w[i + k] === p));
      if (n) out.push({ from: i, to: i + n.parts.length, n, key: n.parts.join(" ") });
      i += n ? n.parts.length : 1;
    }
    return out;
  }
  near(n, heard) {
    const t = sound(n.parts.join(""));
    let d = 9, what = "";
    for (let a = 0; a < heard.length; a++) for (let b = a + 1; b <= Math.min(heard.length, a + 5); b++) {
      const h = sound(heard.slice(a, b).join("")), e = dist(h, t) / Math.max(h.length, t.length), text = heard.slice(a, b).join(" ");
      if (e < d || (e === d && text < what)) [d, what] = [e, text];
    }
    return [d, what];
  }
  /** How much closer the heard words are to this name than to any drug of another substance. */
  lead(n, heard) {
    const key = n.parts.join("") + "|" + heard.join(" ");
    if (this.memoRival.has(key)) return this.memoRival.get(key);
    const [d, what] = this.near(n, heard), near = sound(what.replaceAll(" ", "")).length || 1, runs = new Set();
    for (let a = 0; a < heard.length; a++) for (let b = a + 1; b <= Math.min(heard.length, a + 3); b++) runs.add(sound(heard.slice(a, b).join("")));
    const close = [...runs].filter(h => h.length >= 5 && Math.abs(h.length - near) <= 3);
    const me = this.names.find(x => x.parts.join("") === n.parts.join(""))?.substance;
    let best = 9;
    for (const r of [...this.names, ...this.rivals])
      if (r.substance !== me && Math.abs(r.sound.length - near) <= 4) for (const h of close) best = Math.min(best, dist(h, r.sound) / Math.max(h.length, r.sound.length));
    this.memoRival.set(key, best - d);
    return best - d;
  }
  /** plain, hinted: the words ({ text, ... }) of one piece without and with hints. Returns the words to show and what was decided. */
  brake(plain, hinted) {
    const pb = plain.map(w => bare(w.text)), hb = hinted.map(w => bare(w.text)), blocks = [], log = [], out = [];
    let cur = null, i = 0, j = 0;
    for (const [a, b] of align(pb, hb)) {
      if (a >= 0 && b >= 0 && pb[a] === hb[b]) {
        if (cur) blocks.push(cur);
        cur = null; i = a + 1; j = b + 1;
      } else {
        cur ??= [i, i, j, j];
        if (a >= 0) cur[1] = i = a + 1;
        if (b >= 0) cur[3] = j = b + 1;
      }
    }
    if (cur) blocks.push(cur);
    const names = this.find(hb), o = this.o;
    let at = 0;
    for (const [p0, p1, h0, h1] of blocks) {
      out.push(...hinted.slice(at, h0));
      at = h1;
      const fresh = names.filter(n => n.from < h1 && n.to > h0);
      let ok = true;
      for (const { from, to, n, key } of fresh) {
        // words the name shares with the unhinted text ("insulina" lispro) lie outside the block
        const heard = pb.slice(Math.max(0, p0 - Math.max(0, h0 - from)), p1 + Math.max(0, to - h1));
        const [d, what] = this.near(n, heard);
        const other = this.find(heard).some(f => f.key !== key && !fresh.some(m => m.key === f.key));
        const good = d <= (n.brand ? o.keepBrand : o.keep) && !other && !(d > 0 && this.lead(n, heard) < o.keepMargin);
        ok &&= good;
        log.push({ rule: "brake", name: n.name, heard: what || heard.join(" "), distance: d, kept: good });
      }
      out.push(...(ok ? hinted.slice(h0, h1) : plain.slice(p0, p1)));
    }
    out.push(...hinted.slice(at));
    return { words: out, log };
  }

  // ---- correction
  best(words) {
    const h = sound(words.join(""));
    if (!this.memo.has(h)) this.memo.set(h, this.look(h));
    return this.memo.get(h);
  }
  look(h) {
    if (h.length < 5) return null;
    const o = this.o, close = s => Math.abs(s.length - h.length) <= 3, d = s => dist(h, s) / Math.max(s.length, h.length);
    const c = this.names.filter(n => close(n.sound)).map(n => ({ n, d: d(n.sound) })).sort((a, b) => a.d - b.d || less(a.n.name, b.n.name));
    if (!c.length || c[0].d > (c[0].n.brand ? o.fixBrand : o.fix) || (o.fixFirst && c[0].n.sound[0] !== h[0])) return null;
    const me = c[0].n;
    let rival = c.find(x => x.n.substance !== me.substance)?.d ?? 9;
    for (const r of this.rivals) if (r.substance !== me.substance && close(r.sound)) rival = Math.min(rival, d(r.sound));
    return { name: me.name, d: c[0].d, lead: rival - c[0].d };
  }
  /** Sounds a little like a drug, but is neither a drug we know nor an ordinary word. */
  doubtful(word) {
    const w = bare(word);
    if (this.memoDoubt.has(w)) return this.memoDoubt.get(w);
    const h = sound(w), near = r => Math.abs(r.sound.length - h.length) <= 4 && dist(h, r.sound) / Math.max(h.length, r.sound.length) <= this.o.doubt;
    const v = h.length >= 4 && !/\p{Nd}/u.test(w) && !this.known.has(w) && !w.split("-").every(p => SMALL.has(p) || this.ordinary(p)) && (this.names.some(near) || this.rivals.some(near));
    this.memoDoubt.set(w, v);
    return v;
  }
  /** The same words, the doubtful ones with doubt: true. */
  mark(words) {
    return words.map(w => (this.doubtful(w.text) ? { ...w, doubt: true } : w));
  }
  /** A dose near a word that was not understood gets doubt: true, the number and its unit, and so does the word: the model can write a dose
   *  with confidence beside a name it did not catch. Such a word is no ordinary word and no known drug, and the model was unsure of it; unlike
   *  for `mark` it need not sound like a drug. "Near" as in besideDoubt. The text stays. */
  besideUnheard(words) {
    const out = [...words], unheard = words.map(({ text, sure }) => {
      const w = bare(text);
      return -(sure ?? 0) >= this.o.unheard && !!w && !/\p{Nd}/u.test(w) && !this.known.has(w) && !w.split("-").every(p => SMALL.has(p) || this.ordinary(p));
    });
    words.forEach((_, i) => {
      if (!isDose(words, i)) return;
      const near = words.map((_, j) => j).filter(j => unheard[j] && j !== i + 1 && Math.abs(j - i) <= 3);
      if (near.length) for (const j of [i, i + 1, ...near]) out[j] = { ...words[j], doubt: true };
    });
    return out;
  }
  correct(words) {
    const toks = words.map(w => core(w.text)), out = [], log = [];
    for (let i = 0; i < words.length;) {
      let found = null;
      for (let n = 1; n <= 3; n++) {
        const ws = toks.slice(i, i + n);
        if (ws.length < n || !ws.every(Boolean) || ws.some(w => /\p{Nd}/u.test(w))) break;
        if (words.slice(i, i + n - 1).some(w => /[^\p{L}\p{N}_]$/u.test(w.text))) break; // not across a comma
        const f = ws.map(w => fold(w.toLowerCase()));
        if (f.some(w => this.known.has(w))) continue; // already a drug name: never touched
        if (f.every(w => this.ordinary(w))) continue;
        if (n > 1 && (SMALL.has(f[0]) || SMALL.has(f[n - 1]))) continue;
        const b = this.best(f);
        if (b && b.lead >= this.o.fixMargin && (!found || b.d < found.b.d)) found = { n, b };
      }
      if (!found) { out.push(words[i++]); continue; }
      const { n, b } = found, last = words[i + n - 1];
      out.push({ ...words[i], text: b.name + last.text.match(TAIL)[0], ...(last.end === undefined ? {} : { end: last.end }) });
      log.push({ rule: "correction", heard: toks.slice(i, i + n).join(" "), name: b.name, distance: b.d, lead: b.lead });
      i += n;
    }
    return { words: out, log };
  }
}

export const toWords = text => text.split(/\s+/).filter(Boolean).map(text => ({ text }));
export const toText = words => words.map((w, i) => (i && !w.join && w.text.trim() ? " " : "") + w.text).join("").replace(/\s+/g, " ").trim();

const DOSE = /^(mg|mcg|ml|g|UI)(?![\p{L}\p{N}])/u;
/** A number at i with its unit after it. */
const isDose = (words, i) => /^\P{L}*\p{Nd}/u.test(words[i].text) && DOSE.test(words[i + 1]?.text ?? "");
/** "mil mg" becomes "1000 mg". The models write thousands with the word, because they cannot count zeros. "2 mil mg" stays: it is clear, and
 *  joining the two would turn "às 8 mil mg" into 8000 mg. */
export const thousands = words => words.map((w, i) =>
  /^mil$/iu.test(w.text) && DOSE.test(words[i + 1]?.text ?? "") && !/\p{N}[^\p{L}\p{N}]*$/u.test(words[i - 1]?.text.replace(/^\p{L}+\d+/u, "") ?? "") ? { ...w, text: "1000" } : w);

const FIGURE = /\p{Nd}|^(mil|mg|mcg|µg|ml|g|ui|grama|gramas|miligramas|microgramas|mililitros|unidades)$/u;
/** Every piece is decoded twice. Where the two disagree about a number or a unit, the one shown gets doubt: true; its text stays.
 *  plain: the words without hints, shown: the words to show. A wrong number that both wrote is not found. */
export function unsure(plain, shown) {
  const a = thousands(plain).map(w => bare(w.text)), b = thousands(shown).map(w => bare(w.text)), out = [...shown];
  let left = [], right = [];
  const close = () => {
    for (const j of right) if (FIGURE.test(b[j]) && !left.includes(b[j])) out[j] = { ...shown[j], doubt: true };
    left = []; right = [];
  };
  for (const [i, j] of align(a, b)) {
    if (i >= 0 && j >= 0 && a[i] === b[j]) close();
    else {
      if (i >= 0) left.push(a[i]);
      if (j >= 0) right.push(j);
    }
  }
  close();
  return out;
}

/** Above this, `shaky` marks a figure. Higher: fewer marks. Chosen on computer voices in noise. */
export const SHAKY = -4.6;
/** Numbers and units the model itself was unsure of get doubt: true, whatever stands beside them; their text stays.
 *  The engine gives each word `sure`, the log-probability of its least sure token (left out when it is 0: no doubt at all).
 *  A figure's score is log10 of its own doubt plus the mean log10 doubt of the sentence: a model that did not hear the sentence
 *  writes a wrong number in it with confidence. */
export function shaky(words, limit = SHAKY) {
  const doubt = words.map(w => Math.log10(Math.max(-(w.sure ?? 0), 1e-5))), mean = doubt.reduce((a, b) => a + b, 0) / words.length;
  return words.map((w, i) => (FIGURE.test(bare(w.text)) && doubt[i] + mean >= limit ? { ...w, doubt: true } : w));
}

/** A dose near a doubtful word gets doubt: true as well, the number and its unit: where a name was not understood, the number beside it often
 *  was not either. "Near" is up to three words from the number, as in "25 mg de clortalidoma". The text stays. */
export function besideDoubt(words) {
  const out = [...words];
  words.forEach((w, i) => {
    if (!isDose(words, i)) return;
    if (words.some((x, j) => x.doubt && j !== i && j !== i + 1 && Math.abs(j - i) <= 3)) for (const j of [i, i + 1]) out[j] = { ...words[j], doubt: true };
  });
  return out;
}
