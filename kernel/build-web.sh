#!/bin/sh
# Build the kernel for the browser: src/peslite/gui/web/kernel/peslite-kernel.wasm (no Cranelift, no WASI, no imports).
# `cargo rustc --crate-type cdylib` makes the library a WebAssembly module without changing Cargo.toml;
# the two linker arguments export the function table and let the host grow it.
set -e
here=$(cd "$(dirname "$0")" && pwd)
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$here/target-wasm}"
cd "$here"
# simd128 lets the compiler vectorize the integrator's loops (about 8% of a run); every browser has had it
# since 2023. PESK_WASM_FEATURES= (empty) builds without.
features="${PESK_WASM_FEATURES-+simd128}"
# The `web` profile (kernel/Cargo.toml): the package kernel/prep for size, the rest for speed.
cargo rustc --lib --profile web --target wasm32-unknown-unknown --no-default-features --crate-type cdylib -- \
    -C link-arg=--export-table -C link-arg=--growable-table ${features:+-C target-feature=$features}
out="$here/../src/peslite/gui/web/kernel/peslite-kernel.wasm"
cp "$CARGO_TARGET_DIR/wasm32-unknown-unknown/web/peslite_kernel.wasm" "$out"
ls -l "$out"
