import { Dictation } from "./dictation.mjs";

const button = document.querySelector("button");
const text = document.querySelector("p");

const dictation = await Dictation.open({
  onSentence(parts) {
    for (const { text: words, doubt } of parts) {
      const el = document.createElement(doubt ? "mark" : "span"); // mark: a confirmar
      el.textContent = words;
      text.append(el);
    }
    text.append(" ");
  },
});

let on = false;
button.disabled = false;
button.onclick = async () => {
  await (on ? dictation.stop() : dictation.start());
  on = !on;
  button.textContent = on ? "Parar" : "Ditar";
};
