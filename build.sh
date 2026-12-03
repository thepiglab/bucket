#!/bin/sh
# Build the Rust core to WebAssembly and generate the JS bindings in web/pkg.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
(cd crate && cargo build --release)
wasm-bindgen crate/target/wasm32-unknown-unknown/release/ctview.wasm \
  --target web --no-typescript --out-dir web/pkg
if command -v wasm-opt >/dev/null; then
  wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    web/pkg/ctview_bg.wasm -o web/pkg/ctview_bg.wasm
fi
ls -l web/pkg
