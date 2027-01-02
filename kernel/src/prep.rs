//! Everything of the kernel but the interpreter, the executors and what a host calls: a model's
//! data and loading, the passes, the derivatives, what is compiled when and how it is written as
//! WebAssembly, the simulation loop, the stiffness engine and the kernel's routines (predictive controllers, switch schedules).
//!
//! The browser's kernel has this as a package built for size (`prep/Cargo.toml`). On a first
//! visit a browser runs every function in a slow form until it has optimized it, which takes
//! longer the larger the function is, and most of this runs once for a model: built for speed it
//! made a first visit a fifth slower and no later one faster. What runs at every step is generic
//! over what executes the model's functions (`sim::Exec`), so it is compiled where that is known,
//! in the kernel itself, for speed. Everywhere else these are modules of the kernel like the others.
#[path = "ad.rs"] pub mod ad;
#[path = "dense.rs"] pub mod dense;
#[path = "expo.rs"] pub mod expo;
#[path = "fold.rs"] pub mod fold;
#[path = "host.rs"] pub mod host;
#[path = "model.rs"] pub mod model;
#[path = "ops.rs"] pub mod ops;
#[path = "opt.rs"] pub mod opt;
#[path = "par.rs"] pub mod par;
#[path = "network.rs"] pub mod network;
#[path = "predict.rs"] pub mod predict;
#[path = "rk.rs"] pub mod rk;
#[path = "schedule.rs"] pub mod schedule;
#[path = "sim.rs"] pub mod sim;
#[path = "tier.rs"] pub mod tier;
#[path = "twin.rs"] pub mod twin;
#[path = "vec.rs"] pub mod vec;
#[path = "wasmgen.rs"] pub mod wasmgen;
