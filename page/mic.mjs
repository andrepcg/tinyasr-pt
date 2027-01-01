// Microphone sound to 16 kHz, in the browser's audio thread. A proper low-pass filter, so that sound above 8 kHz does not fold back into speech.
const OUT = 16000, HALF = 24, CUT = 0.94; // kernel half-width in output samples; pass band as a share of 8 kHz

/** Windowed-sinc resampler for any whole input rate, fed in pieces of any size: the same output however it is cut. */
export class Resampler {
  constructor(rate) {
    const gcd = (a, b) => (b ? gcd(b, a % b) : a), g = gcd(rate, OUT);
    this.up = OUT / g;     // output k lies at input position k * down / up
    this.down = rate / g;
    const scale = Math.min(1, OUT / rate) * CUT;
    this.half = Math.ceil(HALF * Math.max(1, rate / OUT));
    const n = 2 * this.half;
    this.taps = Array.from({ length: this.up }, (_, p) => {
      const h = new Float32Array(n);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const x = i - this.half + 1 - p / this.up, w = Math.abs(x) < this.half ? 0.5 + 0.5 * Math.cos((Math.PI * x) / this.half) : 0;
        h[i] = (x === 0 ? 1 : Math.sin(Math.PI * scale * x) / (Math.PI * scale * x)) * w;
        sum += h[i];
      }
      return h.map(v => v / sum);
    });
    this.buf = new Float32Array(this.half - 1); // silence before the first sample
    this.at = 0;    // input index (in buf) of the next output's kernel start
    this.phase = 0;
  }
  push(x) {
    const b = new Float32Array(this.buf.length + x.length), n = 2 * this.half, out = [];
    b.set(this.buf);
    b.set(x, this.buf.length);
    while (this.at + n <= b.length) {
      const h = this.taps[this.phase];
      let s = 0;
      for (let i = 0; i < n; i++) s += h[i] * b[this.at + i];
      out.push(s);
      this.phase += this.down;
      this.at += Math.floor(this.phase / this.up);
      this.phase %= this.up;
    }
    const used = Math.min(this.at, b.length);
    this.buf = b.slice(used);
    this.at -= used;
    return out;
  }
  /** The last samples, still waiting for sound after them. */
  end() {
    return this.push(new Float32Array(this.half));
  }
}

if (globalThis.registerProcessor) {
  registerProcessor("mic", class extends AudioWorkletProcessor {
    constructor() {
      super();
      this.r = new Resampler(sampleRate);
      this.out = [];
      this.port.onmessage = () => { this.out.push(...this.r.end()); this.send(); this.port.postMessage(null); this.over = true; };
    }
    send() {
      const x = Float32Array.from(this.out);
      this.out = [];
      if (x.length) this.port.postMessage(x, [x.buffer]);
    }
    process([input]) {
      if (this.over) return false;
      if (input.length) {
        const x = input.length === 1 ? input[0] : input[0].map((_, i) => input.reduce((s, c) => s + c[i], 0) / input.length);
        for (const v of this.r.push(x)) this.out.push(v);
        if (this.out.length >= 1600) this.send(); // 0.1 s
      }
      return true;
    }
  });
}
