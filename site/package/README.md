# tinyasr-pt

Dictation in European Portuguese for web pages. The 46 MB model runs in the visitor's browser: the sound and the text are never sent anywhere.

[Try it](https://tinyasr-pt.andrepcg.ovh/en) · [Model and results](https://huggingface.co/@REPO@) · [Source](https://github.com/andrepcg/tinyasr-pt)

## Use it from a CDN

```html
<button id="go">Ditar</button>
<p id="text"></p>
<script type="module">
  import { Dictation } from "https://cdn.jsdelivr.net/npm/tinyasr-pt@@VERSION@/index.mjs";

  const go = document.getElementById("go"), text = document.getElementById("text");
  let d, on = false;
  go.onclick = async () => {
    go.disabled = true;
    d ??= await Dictation.open({
      onProgress: p => { go.textContent = `${Math.round(p.bytes / 1e6)} MB`; },
      onSentence: parts => { text.append(" ", ...parts.map(p => (p.doubt ? Object.assign(document.createElement("mark"), { textContent: p.text }) : p.text))); },
    });
    on ? await d.stop() : await d.start();
    on = !on;
    go.textContent = on ? "Parar" : "Ditar";
    go.disabled = false;
  };
</script>
```

The page must be on HTTPS or localhost, or the browser gives no microphone. The model comes from Hugging Face the first time and is then kept in the browser.

`onSentence` gets a finished sentence in parts, `[{ text, doubt }]`. Show the parts with `doubt: true` differently: they are medicine names, numbers or units to confirm.
Mistakes can also come without a mark. `d.file(blob)` transcribes a sound file, `onPreview` gives the sentence still being said, and `index.d.ts` lists the rest.

## Host it yourself

`npm install tinyasr-pt`, copy the whole `node_modules/tinyasr-pt` folder to your site as it is, and import its `index.mjs` from there. Bundlers do not find the worker and
the WebAssembly files by themselves, so keep the folder out of the bundle. To host the model too, download
[`@FILE@`](https://huggingface.co/@REPO@/resolve/v@VERSION@/@FILE@) and pass its address: `Dictation.open({ modelUrl: "/models/@FILE@" })`.

With a Content-Security-Policy, the CDN version needs `script-src https://cdn.jsdelivr.net 'wasm-unsafe-eval' blob:; worker-src https://cdn.jsdelivr.net blob:; connect-src https://cdn.jsdelivr.net https://huggingface.co https://*.hf.co`.

## Limits

- It makes mistakes, in medicine names and doses too. Someone has to read and confirm the text. It does not check doses or interactions, and is not meant for deciding a diagnosis or a treatment.
- Spontaneous conversation is much harder for it than dictation.
- It has not been measured on real phones. It needs about 140 MB of memory and a browser with WebAssembly SIMD.

## Licences

The code is under Apache-2.0. **The model is not part of this package and has its own licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): free to use and adapt with credit, not for commercial use.**
It builds on [TinyASR](https://github.com/dkaraush/tinyasr) (Apache-2.0) and [Silero VAD](https://github.com/snakers4/silero-vad) (MIT); see `licenses.txt`.
