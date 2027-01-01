# Speech engine changes

`pt-hints.patch` changes the TinyASR engine (github.com/dkaraush/tinyasr, Apache-2.0) at version
`c2e03f26442ab2e4b9e14c3919a85eede2f86d84`:

- **Hints work for Portuguese.** The engine spelled hinted names with the fewest pieces of any language, mostly English ones.
  The model writes Portuguese with its own pieces, so the hints never applied. Names are now spelled as the training tokenizer
  spells them (760 of 760 checked). The upstream project has an open fix for the same bug, PR 83; this one is written separately.
- **Lists of any length.** The limits of 32 and 64 phrases are gone. A name that does not fit in the table is left out whole.
- **New functions** `tinyasr_file_set_hints` and `tinyasr_session_set_hints` take one name per line.
- `examples/transcribe.rs`: transcribes many files natively, for measurements.

Use beam 8 and hint score 2. Hints do nothing with beam 1, which is what the demo page uses.

`tinyasr.wasm` is the browser build (one thread, SIMD), sha256 `c30cb55c…bb85c`. Without hints it gives the same text as the
published engine on all 102 test recordings. To rebuild it (Git Bash; needs `rustup target add wasm32-unknown-unknown`):

```bash
git clone -c core.autocrlf=false https://github.com/dkaraush/tinyasr && cd tinyasr
git checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84 && git apply ../pt-hints.patch
cargo test --release --features c-api
cd web/wasm && RUSTFLAGS="-C target-feature=+simd128 --remap-path-prefix=$(cygpath -w "$HOME")=/home" \
  cargo build --release --target wasm32-unknown-unknown
```

The path option keeps your user name out of the file. The multi-threaded and relaxed-SIMD builds of the demo page are not made.
