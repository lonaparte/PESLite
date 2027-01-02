// Most of the kernel (`prep.rs`) is part of this crate; in the browser's kernel it is a package of
// its own (`prep/`), built for size, and what is named here is built for speed.
#[cfg(target_arch = "wasm32")]
use peslite_kernel_prep as prep;
#[cfg(not(target_arch = "wasm32"))]
mod prep;
pub use prep::*;
pub mod interp;
#[cfg(feature = "jit")]
pub mod jit;
#[cfg(feature = "jit")]
pub mod keep;
// The kernel as a native library for a host in the same process (the browser's is `capi`).
#[cfg(all(feature = "jit", not(target_arch = "wasm32")))]
pub mod native;
#[cfg(target_arch = "wasm32")]
pub mod tiered;
#[cfg(target_arch = "wasm32")]
pub mod capi;
// The periodic steady state and its tools are for the desktop: nothing of them is in the browser's kernel.
#[cfg(not(target_arch = "wasm32"))]
pub mod shoot;
#[cfg(not(target_arch = "wasm32"))]
pub mod tangent;
// A model printed as a C++ program is a desktop tool: not in the browser's kernel either.
#[cfg(not(target_arch = "wasm32"))]
pub mod cgen;
// a test that reads the sources (no math function left to the platform)
#[cfg(test)]
mod scan;
