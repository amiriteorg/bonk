#!/usr/bin/env bash
# Build the playground into web/: the WASM host (web/pkg) and the default
# scene (web/scenes/desk.bonk) from the committed fixture. Local only.
set -euo pipefail
cd "$(dirname "$0")/.."

need() { command -v "$1" >/dev/null || { echo "missing: $1 ($2)" >&2; exit 1; }; }
need cargo "https://rustup.rs"
need wasm-bindgen "cargo install wasm-bindgen-cli --version 0.2.130 --locked"
rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown \
  || rustup target add wasm32-unknown-unknown

cargo build -p bonk-web --target wasm32-unknown-unknown --profile wasm
wasm-bindgen --target web --no-typescript --out-dir web/pkg \
  target/wasm32-unknown-unknown/wasm/bonk_web.wasm

cargo build --release -p bonk-cli
mkdir -p web/scenes
./target/release/bonk import fixtures/desk.spz \
  --gravity fixtures/desk.gravity.json \
  --objects fixtures/desk.objects.json \
  -o web/scenes/desk.bonk

# The messy room: a synthetic LiDAR walk-around (.bonkcap, for "Replay phone
# scan") and the twin fused + segmented from it (room.bonk).
./target/release/bonk scan-fixture --clutter --frames 48 -o web/scenes/room.bonkcap
./target/release/bonk fuse web/scenes/room.bonkcap -o web/scenes/room.bonk

# A run of kitchen cupboards, with doors and drawers that open.
./target/release/bonk scan-fixture --kitchen --frames 48 -o target/kitchen.bonkcap
./target/release/bonk fuse target/kitchen.bonkcap -o web/scenes/kitchen.bonk

# A living room to rearrange.
./target/release/bonk scan-fixture --lounge --frames 60 -o target/lounge.bonkcap
./target/release/bonk fuse target/lounge.bonkcap -o web/scenes/lounge.bonk

echo "built. serve with: ./target/release/bonk serve web   (http://127.0.0.1:8787)"
