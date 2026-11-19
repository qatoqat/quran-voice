#!/usr/bin/env bash
# Builds the in-browser engines into extension/engine/ (not committed: model weights and
# QF-derived reference data). RUN selects the model run. The content script itself
# is Rust too (crates/qv-ext, in engine/ext); extension/content.js only loads it.
set -euo pipefail
cd "$(dirname "$0")/.."
# Defaults to the personal model (adapted to the user's voice) when there is one, else v5.
RUN=${RUN:-$([ -f runs/personal/model.bpk ] && echo runs/personal || echo runs/v5)}
out=extension/engine
mkdir -p $out/qv $out/ext $out/tilawa/models/spliced-clean/1-int8 $out/tilawa/reference $out/ort

CARGO_PROFILE_RELEASE_DEBUG=0 RUSTFLAGS="-C target-feature=+simd128" \
  cargo build -p qv-web --release --target wasm32-unknown-unknown ${JOBS:+-j $JOBS}
wasm-bindgen --target web --no-typescript --out-dir $out/qv target/wasm32-unknown-unknown/release/qv_web.wasm
CARGO_PROFILE_RELEASE_DEBUG=0 RUSTFLAGS="-C target-feature=+simd128" \
  cargo build -p qv-ext --release --target wasm32-unknown-unknown ${JOBS:+-j $JOBS}
wasm-bindgen --target web --no-typescript --out-dir $out/ext target/wasm32-unknown-unknown/release/qv_ext.wasm
ln -f $RUN/model.bpk $out/qv/model.bpk
cp $RUN/config.json $RUN/norm.json $out/qv/
ln -f data/ref.json $out/qv/ref.json

(cd web && bun install --frozen-lockfile >/dev/null && bun build tilawa-entry.js --target browser --format esm --outfile ../$out/tilawa/tilawa.js)
cp web/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.{wasm,mjs,jsep.wasm,jsep.mjs} $out/ort/
ln -f data/compare/tilawa/cache/spliced-clean@1-int8/model.onnx $out/tilawa/models/spliced-clean/1-int8/model.onnx
cp web/node_modules/@tilawa/core/assets/ref-v2.json $out/tilawa/reference/
du -sh $out
