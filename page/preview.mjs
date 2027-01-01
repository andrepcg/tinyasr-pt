// The unfinished sentence, shown in grey. It has not been through the brake, so no drug name may appear in it: every known drug, and every word
// that sounds a little like one, is held back as "…" until the sentence is finished.
import { fold, toText } from "../runtime/safe/safe.mjs";

export const HELD = "…";

export function holdBack(words, safe) {
  const bare = w => fold(w.toLowerCase()).replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
  const drug = w => safe.known.has(w) || w.split(/[^\p{L}\p{N}]+/u).some(p => safe.known.has(p));
  const cut = w => w.length > 3 && !safe.ordinary(w) && [...safe.known].some(k => k.startsWith(w)); // a name still being said
  const out = [];
  words.forEach((w, i) => {
    if (!safe.doubtful(w.text) && !drug(bare(w.text)) && !(i === words.length - 1 && cut(bare(w.text)))) out.push(w.text);
    else if (out.at(-1) !== HELD) out.push(HELD);
  });
  return out.join(" ");
}

/** A finished sentence in parts, [{ text, doubt }], for underlining. Joined they are the plain text. */
export function parts(words) {
  const out = [];
  let done = "";
  words.forEach((w, i) => {
    const all = toText(words.slice(0, i + 1)), text = all.slice(done.length), space = w.doubt ? text.match(/^\s*/)[0] : "";
    done = all;
    if (space) out.push({ text: space, doubt: false });
    if (text) out.push({ text: text.slice(space.length), doubt: !!w.doubt });
  });
  return out;
}
