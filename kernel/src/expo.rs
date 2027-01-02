//! Stiffness detection and an exponential stepper for the intervals where Runge–Kutta is not stable.
//!
//! Attach an [`Engine`] to the simulation's `Work` (`work.expo = Some(Box::new(engine))`, the engine
//! from [`attach`]) and `sim::integrate` asks it, at every interval between events, whether the
//! fixed Runge–Kutta step is stable. Without an engine nothing changes.
//!
//! **Detection.** The exact Jacobian `J` of `evaluate` comes from the one-pass function derived by
//! `ad`, with its outputs for the derivative itself removed and what then contributes to nothing
//! deleted, so it costs less than one derivative. It is run again only when a slot it reads has
//! changed (at every interval when an entry depends on the state or the time). The spectral radius
//! is bounded from above, never estimated:
//!
//! * `ρ(J) ≤ ‖D⁻¹JD‖∞` for the diagonal `D` of a balancing (Parlett and Reinsch, powers of two).
//!   First for every Jacobian at once that the slots' ranges allow: the function's instructions
//!   are run on magnitudes (`|a ± b| ≤ |a| + |b|`, `|a b| ≤ |a| |b|`, ...) with each slot it reads
//!   replaced by a limit on its magnitude, which bounds every entry. While that proves the step
//!   stable and the slots stay within their limits, an interval costs one comparison per slot and
//!   no Jacobian at all (the limits are widened when a slot leaves them).
//! * Otherwise for the Jacobian itself: only the values that can depend on a changed slot are
//!   looked at, and the row sums follow by differences.
//! * when that does not prove the step stable, `ρ(J) ≤ ‖Bᵏ‖∞^(1/k)` for `B = D⁻¹JD` and
//!   `k = 1..32`, which closes on `ρ` as `k` grows. The norms of the powers of one reference
//!   matrix `B₀` (a *certificate*) are kept, and a later `J = J₀ + E` is bounded from them without
//!   a matrix product: with `c_j = ‖B₀ʲ‖`, `ε = ‖D⁻¹ED‖` and `g_0 = 1`,
//!   `g_j = c_j + ε Σ_{i<j} c_i g_{j-1-i}` bounds `‖Bʲ‖` (split each word in `B₀`, `E` at its
//!   first `E`), so `ρ(J) ≤ g_j^(1/j)`. Certificates are rationed, so a Jacobian that keeps
//!   moving at the edge of stability cannot make them the main cost.
//!
//! Runge–Kutta is used when `h ρ ≤ 2.6` for a bound `ρ` (the half disc of that radius lies inside
//! the stability region of the classical method; the exported C++ uses the same number), and its
//! results are then what they were without an engine, bit for bit. A bound that is too coarse can
//! only send a stable interval to the exponential stepper, which is also correct there. Once an
//! interval of the usual length has needed the exponential stepper, shorter ones (cut by an
//! output time, say) go to Runge–Kutta only when their step is far inside the limit: stable is
//! not accurate for the fast modes.
//!
//! **The exponential stepper.** With `A` an *anchor* Jacobian, `N(t, y) = f(t, y) − A y` and
//! `F₀ = f(t, y)`, one step of length `h` is Krogstad's fourth-order scheme (ETD4RK):
//!
//! ```text
//! a  = y + (h/2) φ₁(hA/2) F₀                          Dₐ  = N(t + h/2, a) − N(t, y)
//! b  = a + h φ₂(hA/2) Dₐ                              D_b = N(t + h/2, b) − N(t, y)
//! c  = y + h φ₁(hA) F₀ + 2h φ₂(hA) D_b                D_c = N(t + h, c) − N(t, y)
//! y₁ = y + h φ₁(hA) F₀ + h (2φ₂ − 4φ₃)(hA) (Dₐ + D_b) + h (4φ₃ − φ₂)(hA) D_c
//! ```
//!
//! * For a derivative that is linear in the state and does not depend on the time, with `A` its
//!   Jacobian, every `D` is zero and `y₁ = y + h φ₁(hA) F₀` is the exact solution whatever the
//!   stiffness and the step: an interval between events is one step.
//! * A source term that depends on the time is integrated by the exponential Simpson rule the
//!   weights amount to (exact for a parabola in time, fourth order); no time derivative is formed.
//!   Its samples at `t + h/2` and `t + h` are the derivative there with the state held. Two more,
//!   at the quarter points, give the error estimate for it: what the parabola misses there,
//!   carried over the step (through `h φ₁(hA)` when the plain bound would reject).
//! * When the anchor is not the current Jacobian (`E = J − A ≠ 0`: a few entries move at every
//!   controller sample with the held duty ratios) the scheme is still fourth order: `E y` is part
//!   of `N`. When `ad` shows the derivative to be linear in the state, `N`'s change with the
//!   state is `E` times the stage's displacement, a sparse product, and no derivative is
//!   evaluated at a stage. Its error estimate is that of the embedded third-order solution that
//!   takes `N(t + h, y₁)` for `N(t + h, c)`: `h (4φ₃ − φ₂)(hA) (N(y₁) − N(c))`.
//! * A rejected step is halved. The anchor is replaced by the current Jacobian when `h‖D⁻¹ED‖∞`
//!   passes a limit (a change of structure: treated as part of `N` it would be neither accurate
//!   nor, in the end, stable), or when `E` is what the estimate rejects and the anchor has
//!   served long enough to have paid for a new one.
//!
//! **The φ functions** are dense matrices: a Taylor polynomial of `φ₃` (degree 15, Paterson–
//! Stockmeyer) of the balanced matrix scaled to norm ≤ 1, the recurrence `φ_k = z φ_{k+1} + 1/k!`
//! downwards, and squaring (`φ₁(2z) = ½(eᶻ+1)φ₁(z)` and so on) back up. Every squaring is the
//! matrix set of a step twice as long, so the levels on the way are kept (a *ladder*): a halved
//! step needs no new matrix, and an interval of some other length is covered with the steps of
//! a ladder there is already, down to a remainder for Runge–Kutta. Ladders are cached by anchor
//! and interval length. A step then costs five derivatives and three dense matrix–vector
//! products (seven, and some sparse ones, when `E ≠ 0`), whatever the stiffness. Dense matrices
//! were chosen over a Krylov or a scaled Taylor evaluation because the systems here have tens of
//! states and intervals that repeat: those evaluate `φ(hJ) v` in a number of products that grows
//! with `h‖J‖` (with its square root at best), every step. See [`Ladder`] for when this loses.
//!
//! What must survive a snapshot is in [`Memory`] (a field of `sim::State`); the caches and
//! buffers are in the [`Engine`] and are a function of the memory only, so a copied state
//! continues identically with another engine.

use crate::ad;
use crate::model::{Ins, Model, Stiff, link};
use crate::ops::*;
use crate::sim::{Exec, State};

/// `h ρ(J)` up to which the classical Runge–Kutta step is taken.
pub const RK_LIMIT: f64 = 2.6;
/// Powers of the reference matrix whose norms a certificate keeps.
const POWERS: usize = 32;
/// Entries of the φ cache.
const CACHE: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    /// Runge–Kutta where it is stable, the exponential stepper elsewhere
    Auto,
    /// always the exponential stepper
    Exponential,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub method: Method,
    /// tolerance on the error estimate of a step, relative to the largest value each state has had
    pub rtol: f64,
    /// how many times an interval may be halved
    pub max_level: usize,
    /// how many times every interval is halved at least (for convergence checks)
    pub min_level: usize,
    /// keep an anchor while the Jacobian stays near it; false: the anchor is always the current
    /// Jacobian (the linear part is then exact, at the price of new matrices at every change)
    pub keep_anchor: bool,
    /// replace the anchor when `h ‖D⁻¹(J − A)D‖∞` exceeds this
    pub drift_limit: f64,
}

impl Default for Config {
    fn default() -> Config { Config { method: Method::Auto, rtol: 1e-6, max_level: 12, min_level: 0, keep_anchor: true, drift_limit: 0.1 } }
}

#[derive(Clone, Default, Debug)]
pub struct Stats {
    /// Jacobian evaluations
    pub n_jac: u64,
    /// evaluations in which an entry changed
    pub n_jac_changed: u64,
    /// certificates built (norms of the powers of a reference matrix)
    pub n_certificates: u64,
    pub rk_intervals: u64,
    pub expo_intervals: u64,
    /// accepted and rejected exponential steps
    pub steps: u64,
    pub rejected: u64,
    /// steps taken at the smallest step although the estimate was above the tolerance
    pub forced: u64,
    /// times the anchor was replaced by the current Jacobian
    pub anchors: u64,
    /// derivatives evaluated by the exponential stepper (also counted in `State::n_rhs`)
    pub expo_rhs: u64,
    /// the largest `h ρ` bound met (h the Runge–Kutta step)
    pub worst_h_rho: f64,
    /// the largest accepted error estimate over the tolerance
    pub worst_error: f64,
}

/// Norms of the powers of a reference matrix, from which nearby matrices are bounded.
#[derive(Clone, Default)]
struct Certificate {
    valid: bool,
    /// the reference Jacobian's values
    j0: Vec<f64>,
    /// `‖B₀‖∞`; the norms below are of powers of `B₀ / scale`
    scale: f64,
    c: Vec<f64>,
    /// the reference's own bound on its spectral radius
    rho0: f64,
    /// scaled row sums of `|J − J₀|`, what rounding can have added to each, their largest, and
    /// the least the largest is certain to be below
    diff: Vec<f64>,
    slack: Vec<f64>,
    eps: f64,
    over: f64,
}

/// The part of the stepper's state that belongs to the simulation: a field of `sim::State`.
#[derive(Clone, Default)]
pub struct Memory {
    ready: bool,
    watched: Vec<f64>,
    /// the Jacobian's values, in pattern order
    pub jac: Vec<f64>,
    /// the balancing diagonal, and per entry `d[col] / d[row]`
    pub d: Vec<f64>,
    w: Vec<f64>,
    rows: Vec<f64>,
    /// per row: what rounding can have added to its sum, which is kept by differences
    slack: Vec<f64>,
    /// `‖D⁻¹JD‖∞` as the sums have it, and the least it is certain to be below
    pub norm: f64,
    over: f64,
    cert: Certificate,
    /// certificates built lately, and Jacobian changes counted towards forgetting one
    cert_recent: u32,
    cert_credit: u32,
    /// the bound on the spectral radius of `jac`
    pub rho: f64,
    /// limits on the magnitudes of the watched slots, and a bound on the spectral radius that
    /// holds for every Jacobian within them (infinite when there is none); stale after a rebalancing
    limits: Vec<f64>,
    box_rho: f64,
    box_stale: bool,
    anchor: Vec<f64>,
    anchored: bool,
    /// intervals the anchor has served
    age: u64,
    /// a hash of the anchor's values
    anchor_key: u64,
    /// `‖D⁻¹(J − A)D‖∞`, current when `drift_known`
    drift: f64,
    drift_known: bool,
    /// the entries of `E = J − A` that are not zero: (row, column, value)
    e: Vec<(u32, u32, f64)>,
    /// interval lengths with matrices of their own, and lengths met that have none (with how often)
    spans: Vec<f64>,
    candidates: Vec<(f64, u32)>,
    peak: Vec<f64>,
    level: usize,
    /// an interval of the usual length was not stable for Runge–Kutta, and none has been since
    stiff: bool,
    pub stats: Stats,
}

/// One step length's matrices, in the original coordinates, stored by columns.
struct Level {
    /// `H φ₁(HA)`
    mb: Vec<f64>,
    /// `H φ₂(HA)`
    p2: Vec<f64>,
    /// `H (2φ₂ − 4φ₃)(HA)`
    p: Vec<f64>,
    /// `H (4φ₃ − φ₂)(HA)`
    q: Vec<f64>,
}

/// The matrices of an anchor for one interval length `h` and its halvings `h / 2^level`.
///
/// Building one costs `(9 + 4 log₂(h‖A‖)) n³` operations, and a step `3 n²` to `7 n²`: this
/// choice is for systems of tens to a few hundred states whose Jacobian stays near an anchor
/// between changes of structure. It loses to a matrix-free evaluation (Krylov, or Taylor with
/// scaling, whose cost grows with `h‖A‖` but never with `n³`) when the Jacobian keeps changing by
/// more than the anchor limit or the error estimate tolerates, and for large systems.
struct Ladder {
    h: f64,
    key: u64,
    anchor: Vec<f64>,
    levels: Vec<Level>,
    /// `H φ₁(HA)` and `H φ₂(HA)` one level below the last, for that level's stages at half a step
    below: [Vec<f64>; 2],
    /// how many squarings building it took
    squarings: usize,
    used: u64,
}

pub struct Engine {
    pub config: Config,
    n: usize,
    nnz: usize,
    row_start: Vec<usize>,
    col: Vec<usize>,
    row_of: Vec<usize>,
    /// the function that writes the Jacobian's values after `n` unused outputs
    jac_fid: usize,
    /// without a one-pass function: the Jacobian by column groups
    fallback: Option<ad::Jacobian>,
    /// slots the Jacobian reads
    watch: Vec<usize>,
    /// per bit `k % 64` of a watched slot `watch[k]`: the values that can depend on it (when known)
    by_bit: Option<Vec<Vec<u32>>>,
    /// an entry depends on the state or the time: evaluate at every interval
    always: bool,
    /// the Jacobian function's instructions when it was derived, and buffers for bounding its values
    code: Vec<Ins>,
    code_nf: usize,
    code_time: bool,
    slot_bound: Vec<f64>,
    entry_bound: Vec<f64>,
    cache: Vec<Ladder>,
    /// the cache entry used last
    last: Option<usize>,
    clock: u64,
    /// ladders built, and the time that took
    pub builds: u64,
    pub build_seconds: f64,
    /// When set (to the unit matrix, row-major): the product of the transition matrices of the
    /// steps taken since, the engine's own and the Runge-Kutta steps it leaves to the loop, the
    /// latest on the left. With no event that moves the state in between, that is the derivative
    /// of the state at the end with respect to the state at the start. A step whose transition
    /// matrix is not at hand (the anchor is not the Jacobian, or the Jacobian varies with the
    /// state) puts `None` back.
    pub product: Option<Vec<f64>>,
    /// whether the wider vector instructions are there for the dense products
    wide: bool,
    out: Vec<f64>,
    point: Vec<f64>,
    // step buffers
    f0: Vec<f64>,
    fb: Vec<f64>,
    ua: Vec<f64>,
    ub: Vec<f64>,
    dua: Vec<f64>,
    dub: Vec<f64>,
    da: Vec<f64>,
    db: Vec<f64>,
    v: Vec<f64>,
    v2: Vec<f64>,
    m1: Vec<f64>,
    m2: Vec<f64>,
    fq: Vec<f64>,
    fr: Vec<f64>,
    bh: Vec<f64>,
    b1: Vec<f64>,
    duc: Vec<f64>,
    dc: Vec<f64>,
    y1: Vec<f64>,
    scale: Vec<f64>,
}

// ------------------------------------------------------------------------------------------------
// the Jacobian-only function

/// Whether the two analyses below know every instruction of `code`: they follow f64 and bool
/// registers only.
fn scalar(code: &[Ins]) -> bool {
    code.iter().all(|i| (i.op as usize) < ROLES.len() && i.reads().iter().chain(i.writes()).all(|&(_, kind)| kind < 2))
}

/// Remove the stores to the first `n_out` outputs and every instruction that then contributes to
/// nothing. A register is needed when any live instruction reads it, wherever that is, so the
/// result is right for any control flow. Returns false (and leaves the code alone) when it meets
/// an instruction it does not know.
fn jacobian_only(code: &mut Vec<Ins>, nf: usize, nb: usize, ret: Option<(bool, usize)>, n_out: usize) -> bool {
    if !scalar(code) { return false; }
    let dropped = |i: &Ins| i.op as i64 == STORE && i.a == 2 && (i.b as usize) < n_out;
    // per kind of register (f64, bool)
    let mut need = [vec![false; nf], vec![false; nb]];
    if let Some((is_bool, register)) = ret { need[is_bool as usize][register] = true; }
    let mut live = vec![false; code.len()];
    loop {
        let mut changed = false;
        for (index, i) in code.iter().enumerate() {
            if live[index] || dropped(i) || i.op as i64 == NOP { continue; }
            let values = i.operands();
            if !i.writes().is_empty() && !i.writes().iter().any(|&(k, kind)| need[kind as usize][values[k as usize] as usize]) { continue; }
            live[index] = true;
            changed = true;
            for &(k, kind) in i.reads() { need[kind as usize][values[k as usize] as usize] = true; }
        }
        if !changed { break; }
    }
    let mut index = 0;
    code.retain(|_| { index += 1; live[index - 1] });
    true
}

/// Which watched slots each Jacobian value can depend on, as bits (slot `watch[k]` is bit `k % 64`),
/// for the function that stores the values after `n_out` other outputs. Every way a slot can reach
/// a value counts: through arithmetic, through a condition, and through a slot the function itself
/// writes. `None` when the function is not of a shape this understands.
fn slot_dependence(code: &[Ins], nf: usize, nb: usize, watch: &[usize], n_slot: usize, n_out: usize, nnz: usize) -> Option<Vec<u64>> {
    if !scalar(code) { return None; }
    let mut bit_of = vec![0u64; n_slot];
    for (k, &slot) in watch.iter().enumerate() { bit_of[slot] |= 1u64 << (k % 64); }
    // per kind of register (f64, bool): the bits each can depend on
    let mut of = [vec![0u64; nf], vec![0u64; nb]];
    let mut written = vec![0u64; n_slot];
    let mut entry = vec![0u64; nnz];
    let mut under = vec![0u64; code.len()];
    // per construct (by the index of its opening instruction): the conditions of the branches that leave it
    let mut exit = vec![0u64; code.len()];
    let mut everywhere = 0u64;
    loop {
        let mut changed = false;
        // what each instruction's execution depends on: enclosing conditions, and branches out of enclosing constructs
        loop {
            let mut grew = false;
            let mut stack: Vec<(usize, u64)> = Vec::new();
            let mut current = everywhere;
            for (index, i) in code.iter().enumerate() {
                match i.op as i64 {
                    IF => { stack.push((index, current)); current |= of[1][i.a as usize] | exit[index]; }
                    BLOCK | LOOP => { stack.push((index, current)); current |= exit[index]; }
                    END => {
                        under[index] = current;
                        current = stack.pop()?.1;
                        continue;
                    }
                    op @ (BR | BRIF) => {
                        let mask = current | if op == BRIF { of[1][i.b as usize] } else { 0 };
                        let depth = i.a as usize;
                        if depth >= stack.len() { return None; }
                        for k in 0..=depth {
                            let start = stack[stack.len() - 1 - k].0;
                            if exit[start] | mask != exit[start] { exit[start] |= mask; grew = true; }
                        }
                    }
                    RET => { if everywhere | current != everywhere { everywhere |= current; grew = true; } }
                    _ => {}
                }
                under[index] = current;
            }
            if !stack.is_empty() { return None; }
            if !grew { break; }
        }
        for (index, i) in code.iter().enumerate() {
            let values = i.operands();
            let mut mask = under[index];
            for &(k, kind) in i.reads() { mask |= of[kind as usize][values[k as usize] as usize]; }
            let mut grow = |target: &mut u64, mask: u64| { if *target | mask != *target { *target |= mask; changed = true; } };
            match i.op as i64 {
                LOAD if i.b == 0 => mask |= bit_of[i.c as usize] | written[i.c as usize],
                LOADX if i.b == 0 => { for slot in i.c as usize..(i.c + i.d) as usize { mask |= bit_of[slot] | written[slot]; } }
                STORE if i.a == 0 => grow(&mut written[i.b as usize], mask),
                STOREX if i.a == 0 => { for slot in i.b as usize..(i.b + i.c) as usize { grow(&mut written[slot], mask); } }
                STORE if i.a == 2 && i.b as usize >= n_out => {
                    let p = i.b as usize - n_out;
                    if p >= nnz { return None; }
                    grow(&mut entry[p], mask);
                }
                STOREX if i.a == 2 => return None,
                _ => {}
            }
            for &(k, kind) in i.writes() { grow(&mut of[kind as usize][values[k as usize] as usize], mask); }
        }
        if !changed { break; }
    }
    Some(entry)
}

/// Upper bounds on the magnitudes of the values `code` stores to outputs `n_out..` (into `entry`),
/// given upper bounds on the magnitudes of the slots it reads (`slot`, which its own stores to
/// slots update). One pass in program order: an assignment that always happens replaces a
/// register's bound, one inside a conditional construct can only raise it, so the bound holds on
/// every path. False when the function is not of a shape this understands (a loop, a store
/// through a computed index, an unknown instruction).
fn magnitude_bounds(code: &[Ins], pool: &[f64], nf: usize, has_time: bool, slot: &mut [f64], n_out: usize, entry: &mut [f64]) -> bool {
    const INF: f64 = f64::INFINITY;
    let mut up = vec![0.0f64; nf];
    // a lower bound on the magnitude, known only for constants: what a division needs
    let mut low = vec![0.0f64; nf];
    if has_time && nf > 0 { up[0] = INF; }
    let mut depth = 0usize;
    let mut returned = false;
    entry.fill(0.0);
    let times = |a: f64, b: f64| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
    for (index, i) in code.iter().enumerate() {
        let weak = depth > 0 || returned;
        let (a, b, c, d, e) = (i.a as usize, i.b as usize, i.c as usize, i.d as usize, i.e as usize);
        // the bounds of the f64 register an instruction writes: (register, upper, lower)
        let mut write: [Option<(usize, f64, f64)>; 2] = [None, None];
        match i.op as i64 {
            CONST => { let v = pool[b].abs(); write[0] = Some((a, if v.is_nan() { INF } else { v }, if v.is_nan() { 0.0 } else { v })); }
            MOV | NEG | ABS => write[0] = Some((a, up[b], low[b])),
            LOAD => write[0] = Some((a, if i.b == 0 { slot[c] } else { INF }, 0.0)),
            LOADX => write[0] = Some((a, if i.b == 0 { slot[c..c + d].iter().fold(0.0, |m: f64, v| m.max(*v)) } else { INF }, 0.0)),
            STORE => match i.a {
                0 => slot[b] = if weak { slot[b].max(up[c]) } else { up[c] },
                2 => { if b >= n_out { if b - n_out >= entry.len() { return false; } entry[b - n_out] = entry[b - n_out].max(up[c]); } }
                _ => return false,
            },
            STOREX => {
                if i.a != 0 { return false; }
                for bound in &mut slot[b..b + c] { *bound = bound.max(up[e]); }
            }
            ADD | SUB => write[0] = Some((a, up[b] + up[c], 0.0)),
            MUL => write[0] = Some((a, times(up[b], up[c]), low[b] * low[c])),
            DIV => write[0] = Some((a, if low[c] > 0.0 { up[b] / low[c] } else { INF }, 0.0)),
            MIN | MAX => write[0] = Some((a, up[b].max(up[c]), 0.0)),
            SQRT => write[0] = Some((a, up[b].sqrt(), low[b].sqrt())),
            FLOOR | CEIL | TRUNC => write[0] = Some((a, up[b] + 1.0, 0.0)),
            SIN | TANH => write[0] = Some((a, up[b].min(1.0), 0.0)),
            // a cosine is as large as 1 however small its argument
            COS => write[0] = Some((a, 1.0, 0.0)),
            ATAN | ASIN | ACOS => write[0] = Some((a, std::f64::consts::PI, 0.0)),
            ATAN2 => write[0] = Some((a, std::f64::consts::PI, 0.0)),
            // (here and below) the same math library on every platform, as everywhere else in the kernel
            // (|exp(x) - 1| is below exp(|x|) too)
            EXP | EXPM1 | COSH => write[0] = Some((a, libm::exp(up[b]), 0.0)),
            SINH => write[0] = Some((a, libm::sinh(up[b]), 0.0)),
            HYPOT => write[0] = Some((a, libm::hypot(up[b], up[c]), 0.0)),
            FMOD | REMAINDER => write[0] = Some((a, up[b], 0.0)),
            TAN | LOG | LOG10 | POW => write[0] = Some((a, INF, 0.0)),
            SINCOS => { write[0] = Some((a, up[c].min(1.0), 0.0)); write[1] = Some((b, 1.0, 0.0)); } // the cosine, as above
            B2F => write[0] = Some((a, 1.0, 0.0)),
            SELECT => write[0] = Some((a, up[c].max(up[d]), low[c].min(low[d]))),
            IF | BLOCK => depth += 1,
            END => { if depth == 0 { return false; } depth -= 1; }
            LOOP => return false,
            RET => { if index + 1 != code.len() { returned = true; } }
            ELSE | BR | BRIF | NOP | TRAP => {}
            BCONST | BMOV | EQ | NE | LT | GT | LE | GE | AND | OR | NOT | BEQ | BNE | F2B | ISFINITE | SIGNBIT | BSELECT => {}
            _ => return false,
        }
        for (register, upper, lower) in write.into_iter().flatten() {
            let upper = if upper.is_nan() { INF } else { upper };
            if weak { up[register] = up[register].max(upper); low[register] = low[register].min(lower); } else { up[register] = upper; low[register] = lower; }
        }
    }
    true
}

/// Derive what the engine needs from `evaluate` and append it to the model. Call it after the
/// optimizer, before vector pairing and before the executors are made.
pub fn attach(model: &mut Model, config: Config) -> Result<Engine, String> {
    let n = model.n_state;
    // The Jacobian in one pass, where it can be had; the product function and the colouring that
    // assemble it otherwise are derived only then.
    let one_pass = ad::Jacobian::in_one_pass(model)?;
    let always;
    let (pattern, jac_fid, fallback, source) = match one_pass {
        Some((fid, smooth, entry_varies)) => {
            always = entry_varies.iter().any(|v| *v != ad::Varies::Never);
            let function = &mut model.functions[fid];
            let ret = match function.ret_kind { 1 => Some((false, function.ret)), 2 => Some((true, function.ret)), _ => None };
            if jacobian_only(&mut function.code, function.nf, function.nb, ret, n) {
                link(&function.name, &mut function.code)?;
                function.name = format!("{}.only", function.name);
            }
            (smooth, fid, None, fid)
        }
        None => {
            let jac = ad::Jacobian::new(model, model.entry.evaluate, n, n)?;
            // the jvp function also computes the derivative, so anything may matter: evaluate every interval
            always = true;
            let source = jac.jvp_fid;
            (jac.pattern.clone(), usize::MAX, Some(jac), source)
        }
    };
    let mut watch: Vec<usize> = Vec::new();
    for i in &model.functions[source].code {
        if let Some((1, 0, first, count)) = i.site() { watch.extend(first as usize..(first + count) as usize); }
    }
    watch.sort_unstable();
    watch.dedup();
    let nnz = pattern.nonzeros();
    // per bit: the values that can depend on a slot of that bit
    let by_bit = fallback.is_none().then(|| &model.functions[jac_fid]).and_then(|function| {
        let masks = slot_dependence(&function.code, function.nf, function.nb, &watch, model.n_slot, n, nnz)?;
        let mut lists = vec![Vec::new(); 64];
        for (p, mask) in masks.iter().enumerate() {
            for (bit, list) in lists.iter_mut().enumerate() { if mask >> bit & 1 == 1 { list.push(p as u32); } }
        }
        Some(lists)
    });
    let kept = Stiff { jacobian: jac_fid, row_start: pattern.row_start, col: pattern.col, watch, by_bit, always, idle: Vec::new() };
    // With a one-pass function everything else follows from what is kept with a prepared copy of
    // the model, and the engine is made from that, as it is when such a copy is loaded.
    Ok(if fallback.is_none() { Engine::restore(model, &kept, config) } else { Engine::new(config, n, model.n_slot, kept, fallback, (Vec::new(), 0, false)) })
}

impl Engine {
    /// The engine from what `attach` derived of the derivative (`model::Stiff`) and the model
    /// that has the Jacobian's function: how `attach` ends, and how a model loaded from a prepared
    /// copy that kept the derivation comes by its engine without deriving anything.
    pub fn restore(model: &Model, kept: &Stiff, config: Config) -> Engine {
        // the function's instructions (scalar: nothing pairs this function before the engine is made), for
        // bounding the values over ranges of the slots
        let function = &model.functions[kept.jacobian];
        Engine::new(config, model.n_state, model.n_slot, kept.clone(), None, (function.code.clone(), function.nf, !function.params.is_empty()))
    }

    /// An engine that has computed nothing yet, from what was derived of the derivative: `kept`
    /// and, without a one-pass Jacobian, `fallback`; and of the Jacobian's function, if there is
    /// one, its instructions, how many f64 registers it has and whether it takes the time.
    fn new(config: Config, n: usize, n_slot: usize, kept: Stiff, fallback: Option<ad::Jacobian>, (code, code_nf, code_time): (Vec<Ins>, usize, bool)) -> Engine {
        let nnz = kept.col.len();
        let mut row_of = vec![0; nnz];
        for i in 0..n { for p in kept.row_start[i]..kept.row_start[i + 1] { row_of[p] = i; } }
        let zeros = || vec![0.0; n];
        Engine {
            config, n, nnz, row_start: kept.row_start, col: kept.col, row_of, jac_fid: kept.jacobian, fallback, watch: kept.watch, by_bit: kept.by_bit, always: kept.always,
            code, code_nf, code_time, slot_bound: vec![0.0; n_slot], entry_bound: vec![0.0; nnz],
            cache: Vec::new(), last: None, clock: 0, builds: 0, build_seconds: 0.0, product: None,
            wide: crate::rk::wide(), out: vec![0.0; n + nnz], point: zeros(),
            f0: zeros(), fb: zeros(), ua: zeros(), ub: zeros(), dua: zeros(), dub: zeros(), da: zeros(), db: zeros(),
            v: zeros(), v2: zeros(), m1: zeros(), m2: zeros(), fq: zeros(), fr: zeros(), bh: zeros(), b1: zeros(), duc: zeros(), dc: zeros(), y1: zeros(), scale: zeros(),
        }
    }

    /// What `restore` makes this engine of; None for an engine without a one-pass Jacobian.
    pub fn kept(&self) -> Option<Stiff> {
        self.fallback.is_none().then(|| Stiff {
            jacobian: self.jac_fid, row_start: self.row_start.clone(), col: self.col.clone(), watch: self.watch.clone(),
            by_bit: self.by_bit.clone(), always: self.always, idle: Vec::new(),
        })
    }
}

// ------------------------------------------------------------------------------------------------
// small dense kernels (row-major, n × n)

/// `c = a b`.
fn matmul(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    c[..n * n].fill(0.0);
    for i in 0..n {
        let (row_a, row_c) = (&a[i * n..(i + 1) * n], &mut c[i * n..(i + 1) * n]);
        for (k, &x) in row_a.iter().enumerate() {
            if x == 0.0 { continue; }
            let row_b = &b[k * n..(k + 1) * n];
            for (out, &value) in row_c.iter_mut().zip(row_b) { *out += x * value; }
        }
    }
}

/// `y = m x` for `m` stored by columns. Every element is the same sum in the same order whatever
/// the vector width, so the result is the same on every machine.
#[inline(always)]
fn matvec_plain(n: usize, m: &[f64], x: &[f64], y: &mut [f64]) {
    let (m, x, y) = (&m[..n * n], &x[..n], &mut y[..n]);
    y.fill(0.0);
    let mut columns = m.chunks_exact(4 * n);
    let mut values = x.chunks_exact(4);
    for (block, v) in (&mut columns).zip(&mut values) {
        let (c0, rest) = block.split_at(n);
        let (c1, rest) = rest.split_at(n);
        let (c2, c3) = rest.split_at(n);
        let (v0, v1, v2, v3) = (v[0], v[1], v[2], v[3]);
        for i in 0..n { y[i] = (((y[i] + v0 * c0[i]) + v1 * c1[i]) + v2 * c2[i]) + v3 * c3[i]; }
    }
    for (column, v) in columns.remainder().chunks_exact(n).zip(values.remainder()) {
        for i in 0..n { y[i] += v * column[i]; }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_wide(n: usize, m: &[f64], x: &[f64], y: &mut [f64]) { matvec_plain(n, m, x, y) }

#[inline]
fn matvec(wide: bool, n: usize, m: &[f64], x: &[f64], y: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if wide { return unsafe { matvec_wide(n, m, x, y) }; }
    let _ = wide;
    matvec_plain(n, m, x, y)
}

/// What rounding can make of the length of an interval between two times: each end is a rounded
/// number, off by up to half the spacing of the numbers of its size, and so is each end of
/// another interval it is compared with. Lengths that differ by no more are one length.
fn rounding_of_span(from: f64, to: f64) -> f64 { crate::dense::spacing(from) + crate::dense::spacing(to) }

fn norm_inf(n: usize, a: &[f64]) -> f64 {
    (0..n).map(|i| a[i * n..(i + 1) * n].iter().map(|v| v.abs()).sum::<f64>()).fold(0.0, f64::max)
}

use crate::dense::balance;

/// The bound on `ρ(B₀ + E) / scale` from the norms `c` of the powers of `B₀ / scale` and `ε = ‖E‖ / scale`.
fn perturbed(c: &[f64], eps: f64) -> f64 {
    let mut g = [0.0f64; POWERS + 1];
    g[0] = 1.0;
    let mut best = f64::INFINITY;
    for j in 1..c.len() {
        let mut sum = 0.0;
        for i in 0..j { sum += c[i] * g[j - 1 - i]; }
        g[j] = c[j] + eps * sum;
        best = best.min(libm::pow(g[j], 1.0 / j as f64));
    }
    best
}

/// `φ₀..φ₃` of `z` with `‖z‖∞ ≤ 1`: the Taylor polynomial of `φ₃` to degree 15 and the recurrence down.
fn phi_small(n: usize, z: &[f64]) -> [Vec<f64>; 4] {
    let size = n * n;
    let mut coefficient = [0.0f64; 16];
    let mut factorial = 6.0;
    for (k, value) in coefficient.iter_mut().enumerate() {
        *value = 1.0 / factorial;
        factorial *= (k + 4) as f64;
    }
    let (mut z2, mut z3, mut z4) = (vec![0.0; size], vec![0.0; size], vec![0.0; size]);
    matmul(n, z, z, &mut z2);
    matmul(n, &z2, z, &mut z3);
    matmul(n, &z2, &z2, &mut z4);
    let block = |j: usize| -> Vec<f64> {
        let a = &coefficient[4 * j..4 * j + 4];
        let mut m: Vec<f64> = (0..size).map(|p| a[1] * z[p] + a[2] * z2[p] + a[3] * z3[p]).collect();
        for i in 0..n { m[i * n + i] += a[0]; }
        m
    };
    let mut p = block(3);
    let mut next = vec![0.0; size];
    for j in (0..3).rev() {
        matmul(n, &p, &z4, &mut next);
        let c = block(j);
        for (out, add) in next.iter_mut().zip(&c) { *out += add; }
        std::mem::swap(&mut p, &mut next);
    }
    let phi3 = p;
    let down = |higher: &[f64], constant: f64| -> Vec<f64> {
        let mut m = vec![0.0; size];
        matmul(n, z, higher, &mut m);
        for i in 0..n { m[i * n + i] += constant; }
        m
    };
    let phi2 = down(&phi3, 0.5);
    let phi1 = down(&phi2, 1.0);
    let phi0 = down(&phi1, 1.0);
    [phi0, phi1, phi2, phi3]
}

/// From `φ₀..φ₃(z)` to `φ₀..φ₃(2z)`.
fn phi_double(n: usize, phi: &mut [Vec<f64>; 4], scratch: &mut [Vec<f64>; 3], last: bool) {
    let size = n * n;
    let [p0, p1, p2, p3] = phi;
    let [s12, s11, s01] = scratch;
    matmul(n, p1, p2, s12);
    matmul(n, p1, p1, s11);
    matmul(n, p0, p1, s01);
    for k in 0..size { p3[k] = 0.125 * (s12[k] + 2.0 * p3[k] + p2[k]); }
    for k in 0..size { p2[k] = 0.25 * (s11[k] + 2.0 * p2[k]); }
    for k in 0..size { p1[k] = 0.5 * (s01[k] + p1[k]); }
    if !last {
        matmul(n, p0, p0, s12);
        p0.copy_from_slice(s12);
    }
}

impl Ladder {
    /// The matrices of `a` (dense, original coordinates) for `h` and at least `depth` halvings.
    fn build(n: usize, a: &[f64], d: &[f64], h: f64, depth: usize, limit: usize) -> (Vec<Level>, [Vec<f64>; 2], usize) {
        let size = n * n;
        // balanced and scaled by h
        let mut z: Vec<f64> = vec![0.0; size];
        for i in 0..n { for j in 0..n { z[i * n + j] = h * a[i * n + j] * d[j] / d[i]; } }
        let norm = norm_inf(n, &z);
        let needed = if norm > 1.0 { libm::log2(norm).ceil() as usize } else { 0 };
        // levels 0..=last are kept, and φ₁ of level last + 1
        let last = needed.saturating_sub(1).max(depth).min(limit);
        let squarings = needed.max(last + 1);
        let factor = libm::scalbn(1.0, -(squarings as i32)); // the same power of two, exactly
        for value in z.iter_mut() { *value *= factor; }
        let mut phi = phi_small(n, &z);
        let mut scratch = [vec![0.0; size], vec![0.0; size], vec![0.0; size]];
        let back = |weights: [f64; 4], phi: &[Vec<f64>; 4]| -> Vec<f64> {
            let mut out = vec![0.0; size];
            for i in 0..n { for j in 0..n {
                let p = i * n + j;
                out[j * n + i] = (weights[0] * phi[0][p] + weights[1] * phi[1][p] + weights[2] * phi[2][p] + weights[3] * phi[3][p]) * d[i] / d[j];
            } }
            out
        };
        let mut levels: Vec<Level> = Vec::new();
        let mut below = [Vec::new(), Vec::new()];
        let mut level = squarings;
        loop {
            let step = h * libm::scalbn(1.0, -(level as i32));
            if level == last + 1 { below = [back([0.0, step, 0.0, 0.0], &phi), back([0.0, 0.0, step, 0.0], &phi)]; }
            if level <= last {
                levels.push(Level {
                    mb: back([0.0, step, 0.0, 0.0], &phi),
                    p2: back([0.0, 0.0, step, 0.0], &phi),
                    p: back([0.0, 0.0, 2.0 * step, -4.0 * step], &phi),
                    q: back([0.0, 0.0, -step, 4.0 * step], &phi),
                });
            }
            if level == 0 { break; }
            phi_double(n, &mut phi, &mut scratch, level == 1);
            level -= 1;
        }
        levels.reverse();
        (levels, below, squarings)
    }

    /// `H φ₁(HA)` and `H φ₂(HA)` for the step half as long as `level`'s.
    fn half_mb(&self, level: usize) -> &[f64] {
        if level + 1 < self.levels.len() { &self.levels[level + 1].mb } else { &self.below[0] }
    }
    fn half_p2(&self, level: usize) -> &[f64] {
        if level + 1 < self.levels.len() { &self.levels[level + 1].p2 } else { &self.below[1] }
    }
}

fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PESK_EXPO_CHECK").is_ok())
}

fn hash(values: &[f64]) -> u64 {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for v in values {
        state = (state ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
        state ^= state >> 29;
    }
    state
}

// ------------------------------------------------------------------------------------------------

/// The derivative at `(time, y)`, counted as the engine's own.
#[inline]
fn derivative<E: Exec>(model: &Model, exec: &mut E, s: &mut State, time: f64, y: &mut [f64], out: &mut [f64]) {
    exec.call(model, model.entry.evaluate, time, &mut s.slots, y, out);
    s.n_rhs += 1;
    s.expo.stats.expo_rhs += 1;
}

impl Engine {
    /// Another engine for the same model, for another `Work` (another thread): what was derived
    /// is copied, the caches start empty. `None` for a model without a one-pass Jacobian function.
    pub fn duplicate(&self) -> Option<Engine> {
        Some(Engine::new(self.config.clone(), self.n, self.slot_bound.len(), self.kept()?, None, (self.code.clone(), self.code_nf, self.code_time)))
    }
    /// Forget the cached matrices and their counts (they are rebuilt on demand).
    pub fn clear(&mut self) { self.cache.clear(); self.last = None; self.builds = 0; self.build_seconds = 0.0; }
    pub fn nonzeros(&self) -> usize { self.nnz }
    /// How often a ladder was asked for so far; those not built (`builds`) were there already.
    pub fn asked(&self) -> u64 { self.clock }
    pub fn watched_slots(&self) -> usize { self.watch.len() }
    pub fn every_interval(&self) -> bool { self.always }
    pub fn jacobian_function(&self) -> Option<usize> { if self.fallback.is_none() { Some(self.jac_fid) } else { None } }

    fn dense(&self, values: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut a = vec![0.0; n * n];
        for p in 0..self.nnz { a[self.row_of[p] * n + self.col[p]] = values[p]; }
        a
    }

    /// Bring `s.expo.jac` and the bound `s.expo.rho` up to date with the slots (and the state and time).
    pub fn refresh<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &mut State) {
        // which watched slots have changed, as the bits the values' dependence is recorded in
        let mut bits = 0u64;
        if s.expo.ready {
            let watched = &s.expo.watched;
            for (k, &slot) in self.watch.iter().enumerate() {
                if s.slots[slot].to_bits() != watched[k].to_bits() { bits |= 1u64 << (k % 64); }
            }
            if bits == 0 && !self.always { return; }
        }
        let (n, nnz) = (self.n, self.nnz);
        self.point.copy_from_slice(&s.y[..n]);
        if let Some(jac) = self.fallback.as_mut() {
            let values = jac.compressed(model, exec, s.t, &mut s.slots, &self.point);
            self.out[n..].copy_from_slice(values);
        } else {
            exec.call(model, self.jac_fid, s.t, &mut s.slots, &mut self.point, &mut self.out);
        }
        let mem = &mut s.expo;
        mem.stats.n_jac += 1;
        mem.watched.clear();
        mem.watched.extend(self.watch.iter().map(|&slot| s.slots[slot]));
        let values = &self.out[n..];
        if !mem.ready {
            mem.ready = true;
            mem.jac = values.to_vec();
            mem.stats.n_jac_changed += 1;
            mem.peak = vec![0.0; n];
            self.rebalance(mem);
            return;
        }
        // only the values that can depend on a changed slot are looked at; the row sums follow by differences
        let mut any = false;
        let mut update = |p: usize, mem: &mut Memory| {
            let (new, old) = (values[p], mem.jac[p]);
            if new.to_bits() == old.to_bits() { return; }
            any = true;
            mem.jac[p] = new;
            // (each of the difference, its product and the sum it joins is rounded: by no more than one rounding unit of the larger term and of the sum)
            let (row, w) = (self.row_of[p], mem.w[p]);
            mem.rows[row] += (new.abs() - old.abs()) * w;
            mem.slack[row] += f64::EPSILON * (new.abs().max(old.abs()) * w + mem.rows[row].abs());
            if mem.cert.valid {
                let reference = mem.cert.j0[p];
                let (now, before) = ((new - reference).abs(), (old - reference).abs());
                mem.cert.diff[row] += (now - before) * w;
                mem.cert.slack[row] += f64::EPSILON * (now.max(before) * w + mem.cert.diff[row].abs());
            }
        };
        match &self.by_bit {
            Some(lists) if !self.always => {
                let mut rest = bits;
                while rest != 0 {
                    let bit = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    for &p in &lists[bit] { update(p as usize, mem); }
                }
                if check() {
                    for p in 0..nnz { assert!(values[p].to_bits() == mem.jac[p].to_bits(), "Jacobian value {p} changed without a slot it was found to depend on"); }
                }
            }
            _ => { for p in 0..nnz { update(p, mem); } }
        }
        if !any { return; }
        mem.stats.n_jac_changed += 1;
        mem.drift_known = false;
        // sums kept by differences drift by rounding, by no more than `slack`: they are formed
        // again when one is not a number, and when a verdict hangs on the slack (`stable`)
        Engine::largest(mem);
        if !mem.norm.is_finite() { self.sums(mem); }
        // certificates are rationed: one more may be built for every 64 changes of the Jacobian
        mem.cert_credit += 1;
        if mem.cert_credit >= 64 { mem.cert_credit = 0; mem.cert_recent = mem.cert_recent.saturating_sub(1); }
        Engine::bound(mem);
    }

    /// The largest row sums, as they are and with what rounding can have added.
    fn largest(mem: &mut Memory) {
        use crate::dense::largest;
        mem.norm = largest(mem.rows.iter().copied());
        mem.over = largest(mem.rows.iter().zip(&mem.slack).map(|(sum, slack)| sum + slack));
        if mem.cert.valid {
            mem.cert.eps = largest(mem.cert.diff.iter().copied());
            mem.cert.over = largest(mem.cert.diff.iter().zip(&mem.cert.slack).map(|(sum, slack)| sum + slack));
        }
    }

    /// The scaled row sums of `|J|` and of `|J − J₀|`, from the values. A sum of `k` terms formed
    /// afresh is off by no more than `k` rounding units of itself.
    fn sums(&self, mem: &mut Memory) {
        for row in 0..self.n {
            let (mut sum, mut diff) = (0.0, 0.0);
            for p in self.row_start[row]..self.row_start[row + 1] {
                sum += mem.jac[p].abs() * mem.w[p];
                if mem.cert.valid { diff += (mem.jac[p] - mem.cert.j0[p]).abs() * mem.w[p]; }
            }
            let terms = (self.row_start[row + 1] - self.row_start[row]) as f64;
            mem.rows[row] = sum;
            mem.slack[row] = terms * f64::EPSILON * sum;
            if mem.cert.valid { mem.cert.diff[row] = diff; mem.cert.slack[row] = terms * f64::EPSILON * diff; }
        }
        Engine::largest(mem);
    }

    /// The balancing of the current Jacobian and, when it is not the one there was, everything
    /// that hangs on it (the certificate is then dropped).
    fn rebalance(&self, mem: &mut Memory) {
        let n = self.n;
        let a = self.dense(&mem.jac);
        let d = balance(n, &a);
        if d == mem.d { return; }
        mem.d = d;
        mem.w = (0..self.nnz).map(|p| mem.d[self.col[p]] / mem.d[self.row_of[p]]).collect();
        mem.cert.valid = false;
        mem.rows = vec![0.0; n];
        mem.slack = vec![0.0; n];
        self.sums(mem);
        mem.drift_known = false;
        mem.box_stale = true;
        Engine::bound(mem);
    }

    fn bound(mem: &mut Memory) {
        mem.rho = mem.over;
        if mem.cert.valid {
            let through = mem.cert.scale * perturbed(&mem.cert.c, mem.cert.over.max(0.0) / mem.cert.scale);
            if through < mem.rho { mem.rho = through; }
        }
        if mem.rho.is_nan() { mem.rho = f64::INFINITY; }
    }

    /// Norms of the powers of the current (balanced) Jacobian, as far as needed to settle step `h`.
    fn certify(&self, mem: &mut Memory, h: f64) {
        let n = self.n;
        self.rebalance(mem);
        mem.stats.n_certificates += 1;
        let a = self.dense(&mem.jac);
        let scale = mem.norm;
        let mut c = vec![1.0, 1.0];
        if scale > 0.0 && scale.is_finite() {
            let b: Vec<f64> = (0..n * n).map(|p| { let (i, j) = (p / n, p % n); a[p] * mem.d[j] / mem.d[i] / scale }).collect();
            let mut power = b.clone();
            let mut next = vec![0.0; n * n];
            let mut best = 1.0f64;
            for j in 2..=POWERS {
                matmul(n, &power, &b, &mut next);
                std::mem::swap(&mut power, &mut next);
                let value = norm_inf(n, &power);
                c.push(value);
                best = best.min(libm::pow(value, 1.0 / j as f64));
                // settled with room for the entries to move, or clearly out of reach
                if h * scale * best <= 0.8 * RK_LIMIT || (j >= 4 && h * scale * best > 4.0 * RK_LIMIT) { break; }
            }
        }
        let rho0 = scale * perturbed(&c, 0.0);
        mem.cert = Certificate { valid: true, j0: mem.jac.clone(), scale: if scale > 0.0 && scale.is_finite() { scale } else { 1.0 }, c, rho0, diff: vec![0.0; n], slack: vec![0.0; n], eps: 0.0, over: 0.0 };
        mem.cert_recent += 1;
        Engine::bound(mem);
    }

    /// Whether a Runge–Kutta step `h` is proven stable for the current Jacobian.
    fn stable(&self, mem: &mut Memory, h: f64) -> bool {
        // a verdict that hangs on what rounding may have added to the sums is given on sums formed afresh
        if h * mem.rho > RK_LIMIT && mem.norm.is_finite() && h * (mem.rho - (mem.over - mem.norm)) <= RK_LIMIT { self.sums(mem); Engine::bound(mem); }
        if h * mem.rho <= RK_LIMIT { return true; }
        if !mem.norm.is_finite() { return false; }
        // a better bound is worth its matrix products when there is none for a matrix near this
        // one: none at all, or the reference has moved enough to change the verdict it gave
        let build = if !mem.cert.valid { true } else {
            let c = &mem.cert;
            let was_stable = h * c.rho0 <= RK_LIMIT;
            let moved = if was_stable { c.eps > 0.0 } else { c.eps > (if h * c.rho0 <= 1.5 * RK_LIMIT { 0.02 } else { 0.2 }) * c.rho0 };
            moved && mem.cert_recent < 4
        };
        if build {
            self.certify(mem, h);
            return h * mem.rho <= RK_LIMIT;
        }
        false
    }

    /// Whether every watched slot is within the box the stability bound `box_rho` was proven for.
    #[inline]
    fn in_box(&self, s: &State) -> bool {
        let limits = &s.expo.limits;
        self.watch.iter().zip(limits).all(|(&slot, limit)| s.slots[slot].abs() <= *limit)
    }

    /// Bound the spectral radius for every value of the watched slots within limits on their
    /// magnitudes that include the present values: `‖D⁻¹JD‖∞` with every entry at the largest
    /// magnitude it can take. While the slots stay inside, no Jacobian is needed to know that
    /// Runge–Kutta is stable. The limits only grow.
    fn enclose(&mut self, model: &Model, s: &mut State, h: f64) {
        let mem = &mut s.expo;
        mem.box_stale = false;
        mem.box_rho = f64::INFINITY;
        if self.always || self.code.is_empty() { return; }
        let first = mem.limits.is_empty();
        if first { mem.limits = vec![0.0; self.watch.len()]; }
        // generous limits first (a value below one is given room up to one); if those do not prove
        // the step stable, limits close to the values
        for generous in [true, false] {
            if !generous && !first { break; }
            for (k, &slot) in self.watch.iter().enumerate() {
                let value = s.slots[slot].abs();
                let wanted = if value.is_nan() { f64::INFINITY } else if generous { (2.0 * value).max(1.0) } else { 2.0 * value };
                mem.limits[k] = if first { wanted } else { mem.limits[k].max(wanted) };
            }
            self.slot_bound.fill(0.0);
            for (k, &slot) in self.watch.iter().enumerate() { self.slot_bound[slot] = mem.limits[k]; }
            if !magnitude_bounds(&self.code, &model.pool, self.code_nf, self.code_time, &mut self.slot_bound, self.n, &mut self.entry_bound) { return; }
            let mut worst = 0.0f64;
            for i in 0..self.n {
                let mut sum = 0.0;
                for p in self.row_start[i]..self.row_start[i + 1] { sum += self.entry_bound[p] * mem.w[p]; }
                if sum > worst || sum.is_nan() { worst = sum; }
            }
            mem.box_rho = if worst.is_nan() { f64::INFINITY } else { worst * (1.0 + 1e-12) };
            if h * mem.box_rho <= RK_LIMIT { break; }
        }
        if check() && mem.box_rho.is_finite() {
            for p in 0..self.nnz { assert!(mem.jac[p].abs() <= self.entry_bound[p] || !self.in_box_values(mem, &s.slots), "Jacobian value {p} = {} is outside its bound {}", mem.jac[p], self.entry_bound[p]); }
        }
    }

    fn in_box_values(&self, mem: &Memory, slots: &[f64]) -> bool {
        self.watch.iter().zip(&mem.watched).all(|(&slot, seen)| slots[slot].to_bits() == seen.to_bits())
    }

    /// Called by `sim::integrate` for the interval from `s.t` to `target`. True when the
    /// exponential stepper has advanced the state to `target` (the caller sets the time); false
    /// when Runge–Kutta is to cover what is left from `s.t`: all of it when its step is stable,
    /// or the short remainder the exponential stepper left.
    pub fn integrate<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &mut State, target: f64) -> bool {
        let done = self.choose(model, exec, s, target);
        if !done && self.product.is_some() { self.multiply_steps(model, exec, s, target); }
        done
    }

    /// Take the Runge-Kutta steps `sim::integrate` is about to take from `s.t` to `target` into
    /// `product`: for a derivative that is affine in the state, a step's transition matrix is the
    /// method's polynomial `1 + z + z²/2 + z³/6 + z⁴/24` of `h J`.
    fn multiply_steps<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &mut State, target: f64) {
        let span = target - s.t;
        if span <= 0.0 || self.n == 0 { return; }
        self.refresh(model, exec, s);
        let Some(mut product) = self.product.take() else { return };
        if self.always { return; }
        let n = self.n;
        let (count, h) = crate::sim::steps(model, span);
        let z: Vec<f64> = self.dense(&s.expo.jac).iter().map(|v| h * v).collect();
        // Horner: 1 + z (1 + z/2 (1 + z/3 (1 + z/4)))
        let mut step = crate::dense::unit_less(n, &[]);
        let mut next = vec![0.0; n * n];
        for divisor in [4.0, 3.0, 2.0, 1.0] {
            matmul(n, &z, &step, &mut next);
            for (k, value) in next.iter_mut().enumerate() { *value = *value / divisor + if k / n == k % n { 1.0 } else { 0.0 }; }
            std::mem::swap(&mut step, &mut next);
        }
        for _ in 0..count {
            matmul(n, &step, &product, &mut next);
            std::mem::swap(&mut product, &mut next);
        }
        self.product = Some(product);
    }

    fn choose<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &mut State, target: f64) -> bool {
        if self.n == 0 { return false; }
        // the step Runge–Kutta would take
        let span = target - s.t;
        let (_, h_rk) = crate::sim::steps(model, span);
        // the cheapest answer: stable for every Jacobian the slots' present ranges allow
        if self.config.method == Method::Auto && !s.expo.stiff && h_rk * s.expo.box_rho <= RK_LIMIT && !s.expo.box_stale && s.expo.ready {
            if !self.in_box(s) { self.enclose(model, s, h_rk); }
            if h_rk * s.expo.box_rho <= RK_LIMIT {
                if check() { self.refresh(model, exec, s); assert!(s.expo.norm <= s.expo.box_rho, "the norm {} is above the bound {} for the slots' ranges", s.expo.norm, s.expo.box_rho); }
                let product = h_rk * s.expo.box_rho;
                if product > s.expo.stats.worst_h_rho { s.expo.stats.worst_h_rho = product; }
                s.expo.stats.rk_intervals += 1;
                return false;
            }
        }
        self.refresh(model, exec, s);
        if s.expo.box_stale { self.enclose(model, s, h_rk); }
        let stable = self.stable(&mut s.expo, h_rk);
        let product = h_rk * s.expo.rho.min(s.expo.box_rho);
        if product > s.expo.stats.worst_h_rho { s.expo.stats.worst_h_rho = product; }
        if self.config.method == Method::Auto {
            if !stable {
                s.expo.stiff = true;
            } else {
                // Stable is not accurate: near the limit Runge–Kutta gets the fast modes wrong. Where
                // intervals of the usual length are stiff, a shorter one is left to Runge–Kutta
                // only when its step is far inside the limit.
                let usual = s.expo.spans.first().is_none_or(|c| span + rounding_of_span(s.t, target) >= *c);
                if !s.expo.stiff || usual || product <= RK_LIMIT / 8.0 {
                    if usual { s.expo.stiff = false; }
                    s.expo.stats.rk_intervals += 1;
                    return false;
                }
            }
        }
        s.expo.stats.expo_intervals += 1;
        self.advance(model, exec, s, target)
    }

    /// The ladder of the current anchor for interval length `h` with at least `depth` halvings.
    fn ladder(&mut self, mem: &Memory, h: f64, depth: usize) -> usize {
        self.clock += 1;
        let key = mem.anchor_key;
        // the one used last, when it is still the one (its anchor was compared when it was found)
        if let Some(index) = self.last {
            let l = &self.cache[index];
            if l.key == key && l.h.to_bits() == h.to_bits() && l.levels.len() > depth { self.cache[index].used = self.clock; return index; }
        }
        let found = self.cache.iter().position(|l| l.key == key && l.h.to_bits() == h.to_bits() && l.anchor.iter().zip(&mem.anchor).all(|(a, b)| a.to_bits() == b.to_bits()));
        if let Some(index) = found {
            if self.cache[index].levels.len() > depth { self.cache[index].used = self.clock; self.last = Some(index); return index; }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let started = std::time::Instant::now();
        let a = self.dense(&mem.anchor);
        let (levels, below, squarings) = Ladder::build(self.n, &a, &mem.d, h, depth + 2, self.config.max_level);
        self.builds += 1;
        #[cfg(not(target_arch = "wasm32"))]
        { self.build_seconds += started.elapsed().as_secs_f64(); }
        let ladder = Ladder { h, key, anchor: mem.anchor.clone(), levels, below, squarings, used: self.clock };
        let index = match found {
            Some(index) => { self.cache[index] = ladder; index }
            None => {
                if self.cache.len() < CACHE { self.cache.push(ladder); self.cache.len() - 1 } else {
                    let oldest = (0..self.cache.len()).min_by_key(|&k| self.cache[k].used).unwrap();
                    self.cache[oldest] = ladder;
                    oldest
                }
            }
        };
        self.last = Some(index);
        index
    }

    /// `out = (values) x` for values in pattern order.
    #[inline]
    fn sparse(row_start: &[usize], col: &[usize], values: &[f64], x: &[f64], out: &mut [f64]) {
        for (i, o) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for p in row_start[i]..row_start[i + 1] { sum += values[p] * x[col[p]]; }
            *o = sum;
        }
    }

    /// One over the tolerance of every state for a step from `y` that ends at `y1 = y + m1 + w`
    /// (`m1` is the engine's own, `w` what the step added besides). The tolerance is relative
    /// to the largest value the state has had. Where that asks for less than the rounding of
    /// the three terms the new state is the sum of, that rounding is the tolerance: a state
    /// that is the difference of large terms is not known better.
    fn scales(&mut self, mem: &Memory, y: &[f64], y1: &[f64], w: &[f64]) {
        for i in 0..self.n {
            let size = mem.peak[i].max(y1[i].abs());
            let formed = y[i].abs() + self.m1[i].abs() + w[i].abs();
            self.scale[i] = 1.0 / (self.config.rtol * size).max(f64::EPSILON * formed);
        }
    }

    /// One trial step from `(t, s.y)`: leaves the new state in `self.y1` and returns the error
    /// estimate over the tolerance, and the part of it that the state dependence of `N` accounts for.
    fn attempt<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &mut State, index: usize, level: usize, t: f64, step: f64) -> (f64, f64) {
        let n = self.n;
        let stale = self.drift(&mut s.expo) > 0.0;
        // the derivative at the start, and at four later times with the state held: the source term's samples
        self.ua.copy_from_slice(&s.y[..n]);
        derivative(model, exec, s, t, &mut self.ua, &mut self.f0);
        derivative(model, exec, s, t + 0.25 * step, &mut self.ua, &mut self.fq);
        derivative(model, exec, s, t + 0.5 * step, &mut self.ua, &mut self.bh);
        derivative(model, exec, s, t + 0.75 * step, &mut self.ua, &mut self.fr);
        derivative(model, exec, s, t + step, &mut self.ua, &mut self.b1);
        for i in 0..n { self.bh[i] -= self.f0[i]; self.b1[i] -= self.f0[i]; }
        matvec(self.wide, n, &self.cache[index].levels[level].mb, &self.f0, &mut self.m1);
        let mut state_part = 0.0f64;
        if !stale && !self.always {
            // N does not depend on the state: the exponential Simpson rule is all there is
            for i in 0..n { self.da[i] = 2.0 * self.bh[i]; }
            let ladder = &self.cache[index];
            matvec(self.wide, n, &ladder.levels[level].p, &self.da, &mut self.v);
            matvec(self.wide, n, &ladder.levels[level].q, &self.b1, &mut self.v2);
            for i in 0..n { self.v[i] += self.v2[i]; self.y1[i] = s.y[i] + self.m1[i] + self.v[i]; }
            let (y1, w) = (std::mem::take(&mut self.y1), std::mem::take(&mut self.v));
            self.scales(&s.expo, &s.y, &y1, &w);
            (self.y1, self.v) = (y1, w);
        } else {
            // N(stage) − N(start): from the derivative at the stage, or, when that is known to be
            // linear in the state, the source sample plus E times the stage's displacement
            macro_rules! difference { ($time:expr, $du:ident, $sample:ident, $out:ident) => {{
                if self.always {
                    for i in 0..n { self.ub[i] = s.y[i] + self.$du[i]; }
                    derivative(model, exec, s, $time, &mut self.ub, &mut self.fb);
                    Engine::sparse(&self.row_start, &self.col, &s.expo.anchor, &self.$du, &mut self.v);
                    for i in 0..n { self.$out[i] = self.fb[i] - self.f0[i] - self.v[i]; }
                } else {
                    self.$out.copy_from_slice(&self.$sample);
                    for &(row, col, value) in &s.expo.e { self.$out[row as usize] += value * self.$du[col as usize]; }
                }
            }}; }
            // a: half a step with N held
            matvec(self.wide, n, self.cache[index].half_mb(level), &self.f0, &mut self.dua);
            difference!(t + 0.5 * step, dua, bh, da);
            // b: half a step with N a line through its start and a
            matvec(self.wide, n, self.cache[index].half_p2(level), &self.da, &mut self.v2);
            for i in 0..n { self.dub[i] = self.dua[i] + 2.0 * self.v2[i]; }
            difference!(t + 0.5 * step, dub, bh, db);
            // c: a whole step with N a line through its start and b
            matvec(self.wide, n, &self.cache[index].levels[level].p2, &self.db, &mut self.m2);
            for i in 0..n { self.duc[i] = self.m1[i] + 2.0 * self.m2[i]; }
            difference!(t + step, duc, b1, dc);
            for i in 0..n { self.da[i] += self.db[i]; }
            {
                let ladder = &self.cache[index];
                matvec(self.wide, n, &ladder.levels[level].p, &self.da, &mut self.v);
                matvec(self.wide, n, &ladder.levels[level].q, &self.dc, &mut self.v2);
            }
            // w = y1 − y − m1; the third-order companion replaces N(c) by N(y1): their difference is the estimate
            for i in 0..n { self.v[i] += self.v2[i]; self.y1[i] = s.y[i] + self.m1[i] + self.v[i]; self.dua[i] = self.m1[i] + self.v[i]; }
            let (y1, w) = (std::mem::take(&mut self.y1), std::mem::take(&mut self.v));
            self.scales(&s.expo, &s.y, &y1, &w);
            (self.y1, self.v) = (y1, w);
            difference!(t + step, dua, b1, db);
            for i in 0..n { self.db[i] -= self.dc[i]; }
            matvec(self.wide, n, &self.cache[index].levels[level].q, &self.db, &mut self.v);
            for i in 0..n {
                let ratio = if self.v[i] == 0.0 { 0.0 } else { self.v[i].abs() * self.scale[i] };
                if ratio > state_part || ratio.is_nan() { state_part = if ratio.is_nan() { f64::INFINITY } else { ratio }; }
            }
        }
        if !stale && !self.always { self.v.fill(0.0); }
        // The source term: what the parabola through its samples at the stage times misses at the
        // quarter points, r. A source error of that size over the whole step moves the state by
        // at most `step · r`; when that alone fails the test, by `step φ₁(step A) r`, which is
        // what is left of it in the stiff directions.
        let mut error = 0.0f64;
        for i in 0..n {
            let quarter = (self.fq[i] - self.f0[i]) - (0.75 * self.bh[i] - 0.125 * self.b1[i]);
            let three = (self.fr[i] - self.f0[i]) - (0.75 * self.bh[i] + 0.375 * self.b1[i]);
            self.fq[i] = if three.abs() > quarter.abs() { three } else { quarter };
            let size = self.v[i].abs() + step * self.fq[i].abs();
            let ratio = if size == 0.0 { 0.0 } else { size * self.scale[i] };
            if ratio > error || ratio.is_nan() { error = if ratio.is_nan() { f64::INFINITY } else { ratio }; }
        }
        if error > 1.0 && error.is_finite() && state_part <= 1.0 {
            matvec(self.wide, n, &self.cache[index].levels[level].mb, &self.fq, &mut self.m2);
            error = 0.0;
            for i in 0..n {
                let size = self.v[i].abs() + self.m2[i].abs().min(step * self.fq[i].abs());
                let ratio = if size == 0.0 { 0.0 } else { size * self.scale[i] };
                if ratio > error || ratio.is_nan() { error = if ratio.is_nan() { f64::INFINITY } else { ratio }; }
            }
        }
        if !self.y1.iter().all(|v| v.is_finite()) { error = f64::INFINITY; }
        (error, state_part)
    }

    /// Take the step just accepted into `product`: its transition matrix is `I + H φ₁(HA) A`.
    fn multiply(&mut self, mem: &Memory, index: usize, level: usize) {
        let Some(product) = self.product.take() else { return };
        if self.always || !mem.drift_known || mem.drift != 0.0 { return; }
        let n = self.n;
        let mb = &self.cache[index].levels[level].mb;
        let mut step = vec![0.0; n * n];
        for i in 0..n { step[i * n + i] = 1.0; }
        for p in 0..self.nnz {
            let (row, col, value) = (self.row_of[p], self.col[p], mem.anchor[p]);
            for i in 0..n { step[i * n + col] += mb[row * n + i] * value; }
        }
        let mut next = vec![0.0; n * n];
        matmul(n, &step, &product, &mut next);
        self.product = Some(next);
    }

    fn drift(&self, mem: &mut Memory) -> f64 {
        if !mem.drift_known {
            let mut worst = 0.0f64;
            mem.e.clear();
            for i in 0..self.n {
                let mut sum = 0.0;
                for p in self.row_start[i]..self.row_start[i + 1] {
                    if mem.jac[p].to_bits() != mem.anchor[p].to_bits() {
                        let value = mem.jac[p] - mem.anchor[p];
                        mem.e.push((i as u32, self.col[p] as u32, value));
                        sum += value.abs() * mem.w[p];
                    }
                }
                if sum > worst || sum.is_nan() { worst = sum; }
            }
            mem.drift = worst;
            mem.drift_known = true;
        }
        mem.drift
    }

    fn reanchor(&mut self, mem: &mut Memory) {
        // a new anchor is where the structure may have changed: the scaling follows it
        self.rebalance(mem);
        mem.anchor.clear();
        mem.anchor.extend_from_slice(&mem.jac);
        mem.anchored = true;
        mem.anchor_key = hash(&mem.anchor);
        mem.age = 0;
        mem.e.clear();
        mem.drift = 0.0;
        mem.drift_known = true;
        mem.stats.anchors += 1;
    }

    /// The exponential stepper from `s.t` towards `target`. Returns true when it got there; false
    /// when it stopped short by less than the smallest step of a cached ladder, having advanced
    /// `s.t`: the rest is a Runge–Kutta step that is stable.
    pub fn advance<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &mut State, target: f64) -> bool {
        let n = self.n;
        let t0 = s.t;
        let span = target - t0;
        let deepest = self.config.max_level;
        // Interval lengths that differ only by the rounding of the event times are one length, and
        // the lengths that recur get matrices of their own. Any other length is covered with the
        // steps h / 2^level of a ladder there is already, down to a remainder for Runge–Kutta.
        let tolerance = rounding_of_span(t0, target);
        let mut whole = true;
        let h = match s.expo.spans.iter().find(|c| (span - **c).abs() <= tolerance) {
            Some(c) => *c,
            None => {
                let mem = &mut s.expo;
                let seen = match mem.candidates.iter_mut().find(|c| (span - c.0).abs() <= tolerance) {
                    Some(c) => { c.1 += 1; c.1 }
                    None => {
                        if mem.candidates.len() >= 16 { mem.candidates.remove(0); }
                        mem.candidates.push((span, 1));
                        1
                    }
                };
                let remainder = if mem.spans.is_empty() { f64::INFINITY } else {
                    let fine = mem.spans[0] / (1u64 << deepest) as f64;
                    span - (span / fine).floor() * fine
                };
                if (seen >= 3 && mem.spans.len() < 4) || !(remainder * mem.rho <= RK_LIMIT) {
                    mem.candidates.retain(|c| (span - c.0).abs() > tolerance);
                    if mem.spans.len() >= 8 { mem.spans.remove(1); }
                    mem.spans.push(span);
                    span
                } else {
                    whole = false;
                    mem.spans[0]
                }
            }
        };
        let fine = h / (1u64 << deepest) as f64;
        let total = if whole { 1u64 << deepest } else { (span / fine).floor() as u64 };
        if total == 0 { return false; }
        {
            let mem = &mut s.expo;
            for i in 0..n { let a = s.y[i].abs(); if a > mem.peak[i] { mem.peak[i] = a; } }
        }
        if !s.expo.anchored {
            self.reanchor(&mut s.expo);
        } else if self.drift(&mut s.expo) > 0.0 && (!self.config.keep_anchor || h * s.expo.drift > self.config.drift_limit) {
            // (treated explicitly, a difference this large would be neither accurate nor, in the end, stable)
            self.reanchor(&mut s.expo);
        }
        // steps of h / 2^level; the position counts steps of the smallest size
        let lowest = self.config.min_level.min(deepest);
        let mut wanted = s.expo.level.min(deepest).max(lowest);
        let mut position = 0u64;
        while position < total {
            // the level the error asks for, or the longest step that still fits
            let mut level = wanted;
            while (1u64 << (deepest - level)) > total - position { level += 1; }
            let size = 1u64 << (deepest - level);
            let step = h / (1u64 << level) as f64;
            let t = t0 + position as f64 * fine;
            let index = self.ladder(&s.expo, h, level);
            let (error, state_part) = self.attempt(model, exec, s, index, level, t, step);
            if error <= 1.0 || level >= deepest {
                self.multiply(&s.expo, index, level);
                s.y[..n].copy_from_slice(&self.y1);
                let mem = &mut s.expo;
                for i in 0..n { let a = self.y1[i].abs(); if a > mem.peak[i] { mem.peak[i] = a; } }
                mem.stats.steps += 1;
                if error > 1.0 { mem.stats.forced += 1; }
                if error > mem.stats.worst_error { mem.stats.worst_error = error; }
                position += size;
                // a step twice as long has about sixteen times the estimate
                if level == wanted && error <= 1.0 / 32.0 && wanted > lowest && position % (2 * size) == 0 { wanted -= 1; }
                continue;
            }
            s.expo.stats.rejected += 1;
            // When E = J − A is what the estimate sees, a new anchor removes it, but only until the
            // Jacobian moves again, and costs as much as many steps: it is taken when the anchor
            // has served long enough to have paid for one. Otherwise the step is halved.
            let ladder = &self.cache[index];
            let worth = 4 * ((9 + 4 * ladder.squarings) * n / 7) as u64;
            if s.expo.drift > 0.0 && !(state_part < 0.5 * error) && s.expo.age >= worth {
                self.reanchor(&mut s.expo);
            } else {
                wanted = level + 1;
            }
        }
        s.expo.level = wanted;
        s.expo.age += 1;
        if whole { return true; }
        s.t = t0 + total as f64 * fine;
        s.t >= target
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phi_scalar(z: f64) -> [f64; 4] {
        // by the series, summed far enough for |z| ≤ 40 (used on small arguments here)
        let mut out = [0.0; 4];
        for (k, value) in out.iter_mut().enumerate() {
            let mut term = 1.0;
            for i in 1..=k { term /= i as f64; }
            let mut sum = 0.0;
            for i in 0..200 { sum += term; term *= z / (k + i + 1) as f64; }
            *value = sum;
        }
        out
    }

    #[test]
    fn half_disc_is_inside_the_stability_region() {
        let mut worst = 0.0f64;
        for a in 0..=2000 {
            let angle = std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * a as f64 / 2000.0;
            for r in 0..=260 {
                // (up to the limit the engine uses, whatever it is)
                let radius = RK_LIMIT * r as f64 / 260.0;
                let (x, y) = (radius * angle.cos(), radius * angle.sin());
                // 1 + z + z²/2 + z³/6 + z⁴/24
                let (mut re, mut im) = (1.0, 0.0);
                let (mut pr, mut pi) = (1.0, 0.0);
                for k in 1..=4 {
                    let (nr, ni) = (pr * x - pi * y, pr * y + pi * x);
                    pr = nr / k as f64;
                    pi = ni / k as f64;
                    re += pr;
                    im += pi;
                }
                worst = worst.max((re * re + im * im).sqrt());
            }
        }
        assert!(worst <= 1.0 + 1e-12, "largest |R| on the half disc: {worst}");
    }

    #[test]
    fn ladder_matches_scalars() {
        // a diagonal matrix with eigenvalues from slow to very stiff, and a rotation block
        let n = 5;
        let lambda = [-1.0, -3.0e3, -2.0e6, -5.0e8];
        let mut a = vec![0.0; n * n];
        for (i, l) in lambda.iter().enumerate() { a[i * n + i] = *l; }
        a[4 * n + 4] = -40.0;
        let d = vec![1.0; n];
        let h = 5e-5;
        let (levels, below, _) = Ladder::build(n, &a, &d, h, 3, 12);
        assert!(levels.len() >= 4);
        for (level, matrices) in levels.iter().enumerate() {
            let step = h * 0.5f64.powi(level as i32);
            for (i, l) in lambda.iter().enumerate() {
                let z = step * l;
                let exact = |k: usize| -> f64 {
                    // closed forms, stable for these arguments
                    let e = z.exp();
                    match k { 1 => if z.abs() < 0.5 { phi_scalar(z)[1] } else { (e - 1.0) / z },
                              2 => if z.abs() < 0.5 { phi_scalar(z)[2] } else { (e - 1.0 - z) / (z * z) },
                              _ => if z.abs() < 0.5 { phi_scalar(z)[3] } else { (e - 1.0 - z - 0.5 * z * z) / (z * z * z) } }
                };
                let (p1, p2, p3) = (exact(1), exact(2), exact(3));
                let close = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs().max(step * 1e-3);
                assert!(close(matrices.mb[i * n + i], step * p1), "mb level {level} lambda {l}: {} vs {}", matrices.mb[i * n + i], step * p1);
                assert!(close(matrices.p[i * n + i], step * (2.0 * p2 - 4.0 * p3)), "p level {level} lambda {l}");
                assert!(close(matrices.p2[i * n + i], step * p2), "p2 level {level} lambda {l}");
                assert!(close(matrices.q[i * n + i], step * (4.0 * p3 - p2)), "q level {level} lambda {l}: {} vs {}", matrices.q[i * n + i], step * (4.0 * p3 - p2));
            }
        }
        let step = h * 0.5f64.powi(levels.len() as i32);
        let z = step * lambda[1];
        assert!((below[0][n + 1] - step * phi_scalar(z)[1]).abs() <= 1e-12 * step);
        assert!((below[1][n + 1] - step * phi_scalar(z)[2]).abs() <= 1e-12 * step);
    }

    #[test]
    fn perturbed_bound_holds() {
        // a rotation with damping: eigenvalues -1 ± 100i, radius ~100.005; the row-sum norm is 101
        let n = 2;
        let b0 = [-1.0, 100.0, -100.0, -1.0];
        let scale = norm_inf(n, &b0);
        let b: Vec<f64> = b0.iter().map(|v| v / scale).collect();
        let mut c = vec![1.0, 1.0];
        let mut power = b.clone();
        let mut next = vec![0.0; 4];
        for _ in 2..=POWERS { matmul(n, &power, &b, &mut next); std::mem::swap(&mut power, &mut next); c.push(norm_inf(n, &power)); }
        let rho0 = scale * perturbed(&c, 0.0);
        let radius = (1.0f64 + 100.0 * 100.0).sqrt();
        assert!(rho0 >= radius * (1.0 - 1e-12) && rho0 <= radius * 1.05, "{rho0} vs {radius}");
        // with a perturbation of norm 3 the radius is at most 103 and the bound must stay above the truth
        let e = [0.0, 3.0, 0.0, 0.0];
        let moved = [b0[0] + e[0], b0[1] + e[1], b0[2] + e[2], b0[3] + e[3]];
        let truth = (1.0f64 + 103.0 * 100.0).sqrt(); // eigenvalues -1 ± i sqrt(103·100)
        let through = scale * perturbed(&c, norm_inf(n, &e) / scale);
        assert!(through >= truth, "{through} < {truth}");
        assert!(through <= truth * 1.1, "{through} too far above {truth}");
        let _ = moved;
    }

    #[test]
    fn balance_finds_the_resonance() {
        // an LC pair in volts and amperes: 1/C = 1e6, 1/L = 1e2; the radius is 1e4
        let a = [0.0, 1.0e6, -1.0e2, 0.0];
        let d = balance(2, &a);
        let scaled = [0.0, a[1] * d[1] / d[0], a[2] * d[0] / d[1], 0.0];
        let norm = norm_inf(2, &scaled);
        assert!(norm >= 1.0e4 && norm <= 2.0e4, "{norm}");
    }

    /// A three-state linear circuit as a model: an LC pair (ω = 1e5 rad/s, lightly damped), a
    /// fast decay (rate `k`) driven by it, and a source `u0 + amp sin(w t)`.
    fn circuit(k: f64, amp: f64, dt: f64) -> Model { circuit_with(k, amp, dt, 0.0) }

    /// The same with a resistance that grows with the current squared (`cubic` its coefficient).
    fn circuit_with(k: f64, amp: f64, dt: f64, cubic: f64) -> Model {
        let pool = [format!("{}", 314.0), format!("{amp}"), "1.0".to_string(), "0.02".to_string(), "1e6".to_string(), "0.5".to_string(), "1e4".to_string(), format!("{k}"), "0.25".to_string(), format!("{cubic}")];
        let pool_text: Vec<String> = pool.iter().map(|c| format!("\"{c}\"")).collect();
        // registers: 0 the time, 1..3 the states
        let evaluate: Vec<[i64; 6]> = vec![
            [LOAD, 1, 1, 0, 0, 0], [LOAD, 2, 1, 1, 0, 0], [LOAD, 3, 1, 2, 0, 0],
            [CONST, 4, 0, 0, 0, 0], [MUL, 5, 0, 4, 0, 0], [SIN, 6, 5, 0, 0, 0], [CONST, 7, 1, 0, 0, 0], [MUL, 8, 6, 7, 0, 0], [CONST, 9, 2, 0, 0, 0], [ADD, 8, 8, 9, 0, 0],
            // dv = (u − i − g v) / C
            [CONST, 10, 3, 0, 0, 0], [MUL, 11, 10, 1, 0, 0], [SUB, 12, 8, 2, 0, 0], [SUB, 12, 12, 11, 0, 0], [CONST, 13, 4, 0, 0, 0], [MUL, 14, 12, 13, 0, 0], [STORE, 2, 0, 14, 0, 0],
            // di = (v − R i) / L
            [CONST, 15, 5, 0, 0, 0], [MUL, 16, 15, 2, 0, 0], [SUB, 17, 1, 16, 0, 0],
            [MUL, 23, 2, 2, 0, 0], [MUL, 24, 23, 2, 0, 0], [CONST, 25, 9, 0, 0, 0], [MUL, 26, 24, 25, 0, 0], [SUB, 17, 17, 26, 0, 0],
            [CONST, 18, 6, 0, 0, 0], [MUL, 19, 17, 18, 0, 0], [STORE, 2, 1, 19, 0, 0],
            // dx = v − k x
            [CONST, 20, 7, 0, 0, 0], [MUL, 21, 20, 3, 0, 0], [SUB, 22, 1, 21, 0, 0], [STORE, 2, 2, 22, 0, 0],
        ];
        let init: Vec<[i64; 6]> = vec![[CONST, 0, 2, 0, 0, 0], [STORE, 1, 0, 0, 0, 0], [CONST, 1, 8, 0, 0, 0], [STORE, 1, 2, 1, 0, 0]];
        let record: Vec<[i64; 6]> = vec![[STORE, 2, 0, 0, 0, 0], [LOAD, 1, 1, 0, 0, 0], [STORE, 2, 1, 1, 0, 0], [LOAD, 2, 1, 1, 0, 0], [STORE, 2, 2, 2, 0, 0], [LOAD, 3, 1, 2, 0, 0], [STORE, 2, 3, 3, 0, 0]];
        let code = |c: &[[i64; 6]]| c.iter().flat_map(|i| i.iter().map(|v| v.to_string())).collect::<Vec<_>>().join(",");
        let text = format!(r#"{{"n_state": 3, "n_slot": 1, "pool": [{}], "functions": [
            {{"name": "init", "params": "", "nf": 2, "nb": 1, "ret": ["", 0], "code": [{}]}},
            {{"name": "evaluate", "params": "f", "nf": 27, "nb": 1, "ret": ["", 0], "code": [{}]}},
            {{"name": "sync", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
            {{"name": "record", "params": "f", "nf": 4, "nb": 1, "ret": ["", 0], "code": [{}]}}],
            "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": -1, "units": [], "actions": []}},
            "run": {{"end": 0.002, "output_period": 5e-5, "dt": {dt}, "time_eps": 1e-10, "action_times": [], "stop_on_trip": false}},
            "records": [{{"name": "states", "columns": ["t", "v", "i", "x"], "width": 4, "fid": 3}}], "slot_names": [null]}}"#,
            pool_text.join(","), code(&init), code(&evaluate), code(&record));
        Model::parse(&text).expect("the test model")
    }

    /// Run the circuit; the rows and the final state.
    fn simulate(k: f64, amp: f64, dt: f64, method: Option<Method>) -> (Vec<f64>, State) { simulate_with(k, amp, dt, method, 1e-6) }

    fn simulate_with(k: f64, amp: f64, dt: f64, method: Option<Method>, rtol: f64) -> (Vec<f64>, State) {
        let mut model = circuit(k, amp, dt);
        let engine = method.map(|m| attach(&mut model, Config { method: m, rtol, ..Config::default() }).expect("a Jacobian"));
        let mut exec = crate::interp::Interp::new(&model);
        let mut work = crate::sim::Work::new(&model);
        work.expo = engine.map(Box::new);
        let mut state = crate::sim::initial(&model, &mut exec, &mut work);
        let mut results = crate::sim::Results { tables: vec![Vec::new()] };
        crate::sim::advance(&model, &mut exec, &mut work, &mut state, f64::INFINITY, &mut results);
        (results.tables.remove(0), state)
    }

    fn simulate_cubic(dt: f64, method: Option<Method>, rtol: f64) -> (Vec<f64>, State, bool) {
        let mut model = circuit_with(2.0e6, 3.0, dt, 4.0e4);
        let engine = method.map(|m| attach(&mut model, Config { method: m, rtol, ..Config::default() }).expect("a Jacobian"));
        let every = engine.as_ref().is_some_and(|e| e.every_interval());
        let mut exec = crate::interp::Interp::new(&model);
        let mut work = crate::sim::Work::new(&model);
        work.expo = engine.map(Box::new);
        let mut state = crate::sim::initial(&model, &mut exec, &mut work);
        let mut results = crate::sim::Results { tables: vec![Vec::new()] };
        crate::sim::advance(&model, &mut exec, &mut work, &mut state, f64::INFINITY, &mut results);
        (results.tables.remove(0), state, every)
    }

    #[test]
    fn derivative_that_is_not_linear_in_the_state() {
        let (reference, _, _) = simulate_cubic(1e-8, None, 0.0);
        let (rows, state, every) = simulate_cubic(2.5e-5, Some(Method::Auto), 1e-6);
        assert!(every, "an entry of the Jacobian depends on the state");
        assert_eq!(state.expo.stats.rk_intervals, 0);
        assert_eq!(state.expo.stats.n_jac, 40, "the Jacobian is formed at every interval");
        let loose = worst(&rows, &reference);
        assert!(loose < 4e-5, "difference {loose}");
        let steps = state.expo.stats.steps;
        let (rows, state, _) = simulate_cubic(2.5e-5, Some(Method::Auto), 1e-9);
        let tight = worst(&rows, &reference);
        eprintln!("not linear in the state: difference {loose:.3e} in {steps} steps at 1e-6, {tight:.3e} in {} steps at 1e-9", state.expo.stats.steps);
        assert!(tight < 1e-7 && tight < loose, "difference {tight} at the tighter tolerance (was {loose})");
    }

    fn worst(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn linear_autonomous_is_exact_in_one_step() {
        // k dt = 50 and ω dt = 2.5 at dt = 25 µs: far outside the Runge–Kutta limit
        let (reference, _) = simulate(2.0e6, 0.0, 1e-8, None);
        let (rows, state) = simulate(2.0e6, 0.0, 2.5e-5, Some(Method::Auto));
        let stats = &state.expo.stats;
        assert_eq!(stats.rk_intervals, 0);
        assert_eq!(stats.expo_intervals, 40);
        assert_eq!(stats.steps, 40, "one step per interval");
        assert_eq!(stats.rejected, 0);
        eprintln!("linear, constant source: difference {:.3e} in {} steps", worst(&rows, &reference), stats.steps);
        assert!(worst(&rows, &reference) < 2e-9, "difference {}", worst(&rows, &reference));
        // Runge–Kutta at the same step does not survive
        let (rk, _) = simulate(2.0e6, 0.0, 2.5e-5, None);
        assert!(rk.iter().any(|v| !v.is_finite() || v.abs() > 1e6));
    }

    #[test]
    fn source_that_varies_in_time() {
        let (reference, _) = simulate(2.0e6, 3.0, 1e-8, None);
        let (rows, state) = simulate(2.0e6, 3.0, 2.5e-5, Some(Method::Exponential));
        assert_eq!(state.expo.stats.steps, 40, "a 50 Hz source does not shorten a 50 µs step");
        // the states reach 4; the tolerance is 1e-6 of that
        eprintln!("linear, 50 Hz source: difference {:.3e} in {} steps", worst(&rows, &reference), state.expo.stats.steps);
        assert!(worst(&rows, &reference) < 4e-6, "difference {}", worst(&rows, &reference));
        // a tighter tolerance shortens the steps and the error follows
        let (rows, state) = simulate_with(2.0e6, 3.0, 2.5e-5, Some(Method::Exponential), 1e-9);
        assert!(state.expo.stats.steps > 40);
        eprintln!("linear, 50 Hz source, rtol 1e-9: difference {:.3e} in {} steps", worst(&rows, &reference), state.expo.stats.steps);
        assert!(worst(&rows, &reference) < 4e-8, "difference {} at the tighter tolerance", worst(&rows, &reference));
    }

    #[test]
    fn stable_runge_kutta_is_left_alone() {
        // at dt = 1 µs: ω dt = 0.1, k dt = 0.2
        let (plain, _) = simulate(2.0e5, 3.0, 1e-6, None);
        let (rows, state) = simulate(2.0e5, 3.0, 1e-6, Some(Method::Auto));
        assert_eq!(state.expo.stats.expo_intervals, 0);
        assert!(state.expo.stats.worst_h_rho <= RK_LIMIT);
        assert!(plain.iter().zip(&rows).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// The circuit with two of its coefficients read from slots (the decay rate and a conductance),
    /// and an action in the middle of the run that makes the decay a hundred times faster.
    fn circuit_that_turns_stiff(dt: f64) -> Model { circuit_that_turns_stiff_with(dt, false) }

    /// `indexed`: the decay rate is read through an index (which is 0) instead of from its slot by name.
    fn circuit_that_turns_stiff_with(dt: f64, indexed: bool) -> Model {
        let mut model = circuit(2.0e5, 3.0, dt);
        let ins = |op: i64, a: i32, b: i32, c: i32| Ins { op: op as u8, a, b, c, d: 0, e: 0, target: 0 };
        let evaluate = model.entry.evaluate;
        for i in model.functions[evaluate].code.iter_mut() {
            if i.op as i64 == CONST && i.a == 20 { *i = if indexed { Ins { d: 1, e: 25, ..ins(LOADX, 20, 0, 0) } } else { ins(LOAD, 20, 0, 0) }; }
            if i.op as i64 == CONST && i.a == 10 { *i = ins(LOAD, 10, 0, 1); }
            // (register 25 holds the constant 0, the cubic term's coefficient: kept as the index)
        }
        // without the term in the current cubed (its coefficient is zero, but with it the Jacobian depends on the state)
        model.functions[evaluate].code.retain(|i| !(i.op as i64 == MUL && (23..=26).contains(&i.a)) && !(i.op as i64 == SUB && i.c == 26));
        // the constant 0 before anything reads it
        let zero = model.functions[evaluate].code.iter().position(|i| i.op as i64 == CONST && i.a == 25).unwrap();
        let constant = model.functions[evaluate].code.remove(zero);
        model.functions[evaluate].code.insert(0, constant);
        model.n_slot = 2;
        let init = model.entry.init;
        model.functions[init].code.extend([ins(CONST, 0, 7, 0), ins(STORE, 0, 0, 0), ins(CONST, 1, 3, 0), ins(STORE, 0, 1, 1)]);
        model.pool.push(2.0e7);
        let fast = model.pool.len() as i32 - 1;
        model.functions.push(crate::model::Function { name: "faster".into(), params: vec![b'f'], nf: 2, nb: 1, nv: 0, ret_kind: 0, ret: 0, code: vec![ins(CONST, 1, fast, 0), ins(STORE, 0, 0, 1)], made: false });
        model.entry.actions = vec![model.functions.len() - 1];
        model.run.action_times = vec![0.001];
        crate::model::Model::load(&model.save()).map(|_| ()).expect("the test model");
        model
    }

    fn run(mut model: Model, method: Option<Method>, rtol: f64) -> (Vec<f64>, State) {
        let engine = method.map(|m| attach(&mut model, Config { method: m, rtol, ..Config::default() }).expect("a Jacobian"));
        let mut exec = crate::interp::Interp::new(&model);
        let mut work = crate::sim::Work::new(&model);
        work.expo = engine.map(Box::new);
        let mut state = crate::sim::initial(&model, &mut exec, &mut work);
        let mut results = crate::sim::Results { tables: vec![Vec::new()] };
        crate::sim::advance(&model, &mut exec, &mut work, &mut state, f64::INFINITY, &mut results);
        (results.tables.remove(0), state)
    }

    /// While the slots the Jacobian reads stay inside the ranges a bound was proven for, the
    /// engine asks nothing more. One of them leaving its range (the others staying) must be
    /// seen: here the step is stable before (k dt = 0.2) and far from it after (k dt = 20), where
    /// Runge-Kutta without an engine leaves the numbers altogether.
    #[test]
    fn a_slot_that_leaves_the_range_its_bound_was_proven_for() {
        let (plain, _) = run(circuit_that_turns_stiff(1e-6), None, 0.0);
        assert!(plain.iter().any(|v| !v.is_finite()), "the case is one where the plain step fails");
        let (reference, _) = run(circuit_that_turns_stiff(1e-8), None, 0.0);
        // the same when the slot is read through an index: it is watched all the same
        let (by_index, state) = run(circuit_that_turns_stiff_with(1e-6, true), Some(Method::Auto), 1e-6);
        assert_eq!((state.expo.stats.rk_intervals, state.expo.stats.expo_intervals), (20, 20), "the slot read through an index");
        let (rows, state) = run(circuit_that_turns_stiff(1e-6), Some(Method::Auto), 1e-6);
        assert!(by_index.iter().zip(&rows).all(|(a, b)| a.to_bits() == b.to_bits()), "read by name or through an index: the same run");
        let stats = &state.expo.stats;
        // forty intervals between rows: the twenty before the action are left to Runge-Kutta without
        // a Jacobian (one, at the start), the twenty after it are not
        assert_eq!((stats.rk_intervals, stats.expo_intervals), (20, 20));
        // one Jacobian at the start and one when the slot has changed: none for the intervals in between
        assert_eq!(stats.n_jac, 2);
        assert!(rows.iter().all(|v| v.is_finite()));
        // before the action, the rows are those of the plain run, to the bit (21 rows of 4)
        assert!(plain[..84].iter().zip(&rows[..84]).all(|(a, b)| a.to_bits() == b.to_bits()));
        let loose = worst(&rows, &reference);
        let (rows, _) = run(circuit_that_turns_stiff(1e-6), Some(Method::Auto), 1e-9);
        let tight = worst(&rows, &reference);
        eprintln!("a slot leaves its range: difference {loose:.3e} at 1e-6, {tight:.3e} at 1e-9");
        // (what is left is the Runge-Kutta half of the run; the exponential half is exact for this circuit up to its source term)
        assert!(tight <= loose, "difference {loose} at 1e-6, {tight} at 1e-9");
    }

    /// The bound on a value's magnitude, for every instruction it is formed by: with the slots
    /// anywhere inside their limits (the corners above all), no value is larger than its bound.
    /// Also under a condition (an assignment that may not happen cannot lower a bound) and for
    /// values stored to slots and read back.
    #[test]
    fn magnitude_bounds_hold() {
        // f1, f2, f3: slots 0, 1, 2; f4 = 0.5, f5 = 3 (constants); b0: whether slot 2 is not zero
        let start: Vec<[i64; 6]> = vec![[LOAD, 1, 0, 0, 0, 0], [LOAD, 2, 0, 1, 0, 0], [LOAD, 3, 0, 2, 0, 0], [CONST, 4, 0, 0, 0, 0], [CONST, 5, 1, 0, 0, 0], [F2B, 0, 3, 0, 0, 0]];
        let mut body: Vec<[i64; 6]> = Vec::new();
        let mut entries = 0;
        let mut entry = |code: &[[i64; 6]], result: i64| { body.extend_from_slice(code); body.push([STORE, 2, entries, result, 0, 0]); entries += 1; };
        for op in [ADD, SUB, MUL, MIN, MAX, HYPOT, FMOD, REMAINDER] { entry(&[[op, 6, 1, 2, 0, 0]], 6); entry(&[[op, 6, 2, 1, 0, 0]], 6); entry(&[[op, 6, 1, 1, 0, 0]], 6); }
        for op in [NEG, ABS, SQRT, FLOOR, CEIL, TRUNC, SIN, COS, TANH, ATAN, EXP, COSH, SINH, MOV] { entry(&[[op, 6, 1, 0, 0, 0]], 6); }
        // by a constant, of a constant, of sums and products
        entry(&[[DIV, 6, 1, 4, 0, 0]], 6);
        entry(&[[DIV, 6, 1, 5, 0, 0]], 6);
        entry(&[[MUL, 7, 4, 5, 0, 0], [DIV, 6, 2, 7, 0, 0]], 6);
        entry(&[[SUB, 6, 1, 2, 0, 0], [SUB, 6, 6, 3, 0, 0], [MUL, 6, 6, 6, 0, 0]], 6);
        entry(&[[SUB, 6, 4, 1, 0, 0], [SUB, 6, 6, 5, 0, 0]], 6);
        entry(&[[SELECT, 6, 0, 1, 2, 0]], 6);
        entry(&[[B2F, 6, 0, 0, 0, 0], [MUL, 6, 6, 2, 0, 0]], 6);
        entry(&[[ATAN2, 6, 1, 2, 0, 0]], 6);
        entry(&[[SINCOS, 6, 7, 1, 0, 0]], 6);
        entry(&[[SINCOS, 6, 7, 1, 0, 0]], 7);
        entry(&[[MUL, 7, 1, 4, 0, 0], [COS, 6, 7, 0, 0, 0], [MUL, 6, 6, 2, 0, 0]], 6);
        // under a condition: the register keeps the larger of what it had and what it may be given
        entry(&[[MUL, 8, 1, 2, 0, 0], [IF, 0, 0, 0, 0, 0], [MOV, 8, 4, 0, 0, 0], [END, 0, 0, 0, 0, 0]], 8);
        entry(&[[MOV, 8, 4, 0, 0, 0], [IF, 0, 0, 0, 0, 0], [MUL, 8, 1, 2, 0, 0], [ELSE, 0, 0, 0, 0, 0], [SUB, 8, 1, 2, 0, 0], [END, 0, 0, 0, 0, 0]], 8);
        // through a slot: stored always, stored under a condition
        entry(&[[SUB, 6, 1, 2, 0, 0], [STORE, 0, 3, 6, 0, 0], [LOAD, 7, 0, 3, 0, 0], [ADD, 7, 7, 7, 0, 0]], 7);
        entry(&[[STORE, 0, 4, 4, 0, 0], [IF, 0, 0, 0, 0, 0], [STORE, 0, 4, 1, 0, 0], [END, 0, 0, 0, 0, 0], [LOAD, 7, 0, 4, 0, 0]], 7);
        let code: Vec<[i64; 6]> = start.iter().chain(&body).copied().collect();
        let text = format!(
            r#"{{"n_state": 1, "n_slot": 5, "pool": ["0.5", "3.0"], "functions": [
                {{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
                {{"name": "entries", "params": "f", "nf": 9, "nb": 1, "ret": ["", 0], "code": [{}]}}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [], "stop_on_trip": false}},
                "records": [{{"name": "r", "columns": [], "width": {entries}, "fid": 1}}], "slot_names": []}}"#,
            code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        let model = Model::parse(&text).expect("the test model");
        let function = &model.functions[1];
        let entries = entries as usize;
        for limits in [[2.0, 0.75, 1.0], [0.25, 40.0, 0.0], [1e3, 1e-3, 5.0], [0.0, 0.0, 0.0]] {
            let mut slot = vec![limits[0], limits[1], limits[2], 0.0, 0.0];
            let mut bound = vec![0.0; entries];
            assert!(magnitude_bounds(&function.code, &model.pool, function.nf, true, &mut slot, 0, &mut bound));
            let mut interp = crate::interp::Interp::new(&model);
            let fractions = [-1.0, -0.5, -0.0, 0.0, 1.0 / 3.0, 1.0];
            for &a in &fractions { for &b in &fractions { for &c in &fractions {
                let (mut slots, mut y, mut out) = (vec![a * limits[0], b * limits[1], c * limits[2], 0.0, 0.0], vec![0.0], vec![0.0; entries]);
                interp.call(&model, 1, 0.0, &mut slots, &mut y, &mut out);
                for (k, value) in out.iter().enumerate() {
                    // (a value that is not a number, such as the root of a negative one, has no magnitude to bound)
                    assert!(value.is_nan() || value.abs() <= bound[k], "entry {k} is {value} with slots {:?} inside {limits:?}: its bound is {}", &slots[..3], bound[k]);
                }
            } } }
        }
    }

    #[test]
    fn a_duplicate_engine_gives_the_same_result() {
        let mut model = circuit(2.0e6, 3.0, 2.5e-5);
        let engine = attach(&mut model, Config::default()).unwrap();
        let copy = engine.duplicate().unwrap();
        let mut ends = Vec::new();
        for engine in [engine, copy] {
            let mut exec = crate::interp::Interp::new(&model);
            let mut work = crate::sim::Work::new(&model);
            work.expo = Some(Box::new(engine));
            let mut state = crate::sim::initial(&model, &mut exec, &mut work);
            let mut results = crate::sim::Results { tables: vec![Vec::new()] };
            crate::sim::advance(&model, &mut exec, &mut work, &mut state, f64::INFINITY, &mut results);
            ends.push(state.y.clone());
        }
        assert!(ends[0].iter().zip(&ends[1]).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn the_product_of_transition_matrices_is_the_derivative() {
        // The switched converter of `tangent`'s tests between two events (the switch stays
        // closed): the state at the end against the state at the start, by the engine's matrices
        // and by differences of two runs (the map is affine, so the differences have no
        // curvature in them).
        let mut model = crate::tangent::example::model();
        let engine = attach(&mut model, Config { method: Method::Exponential, keep_anchor: false, ..Config::default() }).unwrap();
        assert!(!engine.every_interval());
        let period = crate::tangent::example::SAMPLE;
        let n = 2;
        let mut exec = crate::interp::Interp::new(&model);
        let mut work = crate::sim::Work::new(&model);
        work.expo = Some(Box::new(engine));
        let mut start = crate::sim::initial(&model, &mut exec, &mut work);
        let mut rows = crate::sim::Results { tables: vec![Vec::new()] };
        crate::sim::advance(&model, &mut exec, &mut work, &mut start, 3.1 * period, &mut rows);
        let mut run = |product: bool, shift: (usize, f64)| {
            let mut s = start.clone();
            s.y[shift.0] += shift.1;
            work.expo.as_mut().unwrap().product = product.then(|| vec![1.0, 0.0, 0.0, 1.0]);
            crate::sim::advance(&model, &mut exec, &mut work, &mut s, 3.3 * period, &mut rows);
            (s.y, work.expo.as_mut().unwrap().product.take())
        };
        let product = run(true, (0, 0.0)).1.expect("every step was exact");
        for j in 0..n {
            let (up, down) = (run(false, (j, 1e-3)).0, run(false, (j, -1e-3)).0);
            for i in 0..n {
                let difference = (up[i] - down[i]) / 2e-3;
                assert!((product[i * n + j] - difference).abs() < 1e-10 * (1.0 + difference.abs()), "d y{i} / d y{j}: {} against {difference}", product[i * n + j]);
            }
        }
        // a Jacobian that can vary with the state has no such matrix in the ladder
        let mut model = circuit(2.0e6, 3.0, 2.5e-5);
        let mut engine = attach(&mut model, Config { method: Method::Exponential, keep_anchor: false, ..Config::default() }).unwrap();
        engine.product = Some(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let mut exec = crate::interp::Interp::new(&model);
        let mut work = crate::sim::Work::new(&model);
        work.expo = Some(Box::new(engine));
        let mut s = crate::sim::initial(&model, &mut exec, &mut work);
        crate::sim::advance(&model, &mut exec, &mut work, &mut s, 1e-4, &mut crate::sim::Results { tables: vec![Vec::new()] });
        assert!(work.expo.as_ref().unwrap().product.is_none());
    }

    #[test]
    fn interval_lengths_that_differ_by_rounding_are_one() {
        // 50 µs intervals late in a run: the ends are multiples of the period, each rounded
        for k in [1u64, 3, 1000, 20001, 1 << 40] {
            let (a, b, c) = (k as f64 * 5e-5, (k + 1) as f64 * 5e-5, (k + 2) as f64 * 5e-5);
            assert!(((b - a) - (c - b)).abs() <= rounding_of_span(b, c), "at {a}: {} against {}", ((b - a) - (c - b)).abs(), rounding_of_span(b, c));
            // and an interval one part in a million longer is another
            assert!(((b - a) * (1.0 + 1e-6) - (c - b)).abs() > rounding_of_span(b, c) || k > 1 << 30);
        }
    }

    #[test]
    fn a_snapshot_continues_identically() {
        let mut model = circuit(2.0e6, 3.0, 2.5e-5);
        let engine = attach(&mut model, Config::default()).unwrap();
        let mut exec = crate::interp::Interp::new(&model);
        let mut work = crate::sim::Work::new(&model);
        work.expo = Some(Box::new(engine));
        let mut state = crate::sim::initial(&model, &mut exec, &mut work);
        let mut results = crate::sim::Results { tables: vec![Vec::new()] };
        crate::sim::advance(&model, &mut exec, &mut work, &mut state, 0.001, &mut results);
        let mut copy = state.clone();
        crate::sim::advance(&model, &mut exec, &mut work, &mut state, f64::INFINITY, &mut results);
        // the copy continues with empty caches
        work.expo.as_mut().unwrap().clear();
        let mut other = crate::sim::Results { tables: vec![Vec::new()] };
        crate::sim::advance(&model, &mut exec, &mut work, &mut copy, f64::INFINITY, &mut other);
        assert!(state.y.iter().zip(&copy.y).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
