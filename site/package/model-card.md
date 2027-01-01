---
license: cc-by-4.0
language:
- pt
pipeline_tag: automatic-speech-recognition
base_model: TelegramMessenger/TinyASR
datasets:
- inesc-id/FalAR
- freds0/TAGARELA
tags:
- european-portuguese
- pt-PT
- webassembly
- medical
---

# TinyASR-PT

Speech to text for **European Portuguese**, including medicine names and doses. @MB@ MB, small enough to run inside a web page, on the visitor's own device.

- [Try it in your browser](https://tinyasr-pt.andrepcg.ovh/en)
- [Code](https://github.com/andrepcg/tinyasr-pt) and [npm package](https://www.npmjs.com/package/tinyasr-pt)
- [Blog post](https://andrepcg.ovh/posts/tinyasr-pt/)

## Use it

In a web page:

```html
<script type="module">
  import { Dictation } from "https://cdn.jsdelivr.net/npm/tinyasr-pt@@VERSION@/index.mjs";
  const d = await Dictation.open({ onSentence: parts => console.log(parts.map(p => p.text).join("")) });
  document.onclick = () => d.start(); // asks for the microphone
</script>
```

`@FILE@` is in TinyASR's own format, so it also loads in [TinyASR's engine](https://github.com/dkaraush/tinyasr), with the language `pt`. The list of medicine names and the
marks on doubtful words are in the npm package, not in this file. SHA-256: `@SHA@`

## Results

Wrong words in every hundred, on the same clips. Lower is better.

@TABLE@

- **Interviews:** 798 clips of spontaneous talk, 150 people, mostly recordings from the 1970s ([CAMÕES](https://huggingface.co/datasets/inesc-id/camoes_SI)). **Parliament:** 314 clips of speeches from FalAR's development set. **Videos:** 24 minutes from ten videos of people the model never heard.
- **These numbers are a bit flattering.** The tests were used many times to choose between versions, the interviews most of all, and the training included other parliament speeches.
- The reference text of the videos comes from passages where Whisper and another model agreed, which favours Whisper.
- **Medicines:** in 102 sentences read by one person, @NAMES@ of 118 names and @DOSES@ of 63 doses were right, with the built-in list of names, which includes those of the test. With noise added, @NOISY@ names.

## Training

Fine-tuned from [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0) with about 250 hours of speech in European Portuguese: personally collected data and two public collections,
[FalAR](https://huggingface.co/datasets/inesc-id/FalAR) by INESC-ID (CC BY 4.0) and the European part of [TAGARELA](https://huggingface.co/datasets/freds0/TAGARELA) (CC BY-NC-SA 4.0).
The clips were cut, and noise, echo and the sound of poor microphones were added to copies of them. Apart from the parliament's, the transcripts were written by other speech models and compared with each other.
The model is the average of several training runs mixed with a little of the original, at 6 bits a weight.

## Limits

- It writes wrong words, and sometimes wrong doses, above all in noise. Someone has to read and confirm the text. It does not check doses or interactions, and is not meant for deciding a diagnosis or a treatment.
- In spontaneous conversation it gets more than one word in three wrong.
- Medicine names and doses were tested with one speaker only.
- Not measured on real phones.

## Licence

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): free to use, adapt and share, in business too, as long as you credit TinyASR-PT, link to the licence and say what you changed. Version 1.0.0 is the same model, and this licence covers it too. The parts that come from TinyASR remain under Apache-2.0.
