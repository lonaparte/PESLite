//! The kernel as a WebAssembly module: a C ABI for a host such as a browser. No WASI and no imports.
//!
//! A host
//!   1. copies a model's bytes into a buffer from `pesk_alloc` and calls `pesk_load`; `pesk_optimize`
//!      and then `pesk_vectorize`, both optional, prepare it;
//!   2. sets aside `pesk_function_count` entries of the exported function table, once per model;
//!   3. runs in pieces: `pesk_advance` or `pesk_advance_rows` with engine 1 returns at the end of a row
//!      whenever functions wait to be decided on (`pesk_waiting`), and at the time asked for;
//!   4. then calls `pesk_generate` with the first of its table entries and the times it knows. If that
//!      returns bytes (a WebAssembly module, see `wasmgen`), it compiles them, instantiates the module
//!      with this instance's memory and the `pesk_<name>` math exports as `k.<name>`, puts each function
//!      the module exports into the table entry its name gives, and calls `pesk_bind`. Then step 3;
//!   5. reads the tables with `pesk_table_ptr` / `pesk_table_len` at any pause.
//! A host that never generates gets every function interpreted, as with engine 0.
//!
//! Functions that can fail return 0 or null and leave a message for `pesk_message_ptr` / `_len`; a panic
//! (a model TRAP, an index outside its table) leaves its message there too before the instance traps.

use crate::model::Model;
use crate::sim;
use crate::wasmgen::{Generated, Tiered};
use std::sync::Once;

pub struct Session {
    model: Model,
    /// Runs the model's functions: interpreted, or generated where that has become worth it.
    tiered: Tiered,
    /// The module the host is instantiating, or instantiated last.
    generated: Option<Generated>,
    work: sim::Work,
    state: Option<sim::State>,
    results: sim::Results,
    columns: Vec<Vec<u8>>,
    report: Vec<u8>,
    saved: Vec<u8>,
    /// Memory for `pesk_call`: slots, state, output.
    spaces: [Vec<f64>; 3],
}

static mut MESSAGE: Vec<u8> = Vec::new();

fn set_message(text: &str) {
    unsafe {
        let message = &mut *(&raw mut MESSAGE);
        message.clear();
        message.extend_from_slice(text.as_bytes());
    }
}

fn install_hook() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| std::panic::set_hook(Box::new(|info| set_message(&info.to_string()))));
}

#[unsafe(no_mangle)]
pub extern "C" fn pesk_message_ptr() -> *const u8 { unsafe { (&*(&raw const MESSAGE)).as_ptr() } }
#[unsafe(no_mangle)]
pub extern "C" fn pesk_message_len() -> usize { unsafe { (&*(&raw const MESSAGE)).len() } }

/// A buffer of `len` bytes for the host to fill.
#[unsafe(no_mangle)]
pub extern "C" fn pesk_alloc(len: usize) -> *mut u8 {
    let mut buffer = Vec::<u8>::with_capacity(len.max(1));
    let pointer = buffer.as_mut_ptr();
    std::mem::forget(buffer);
    pointer
}

/// # Safety
/// `pointer` and `len` are those of one `pesk_alloc` call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_free(pointer: *mut u8, len: usize) {
    drop(unsafe { Vec::from_raw_parts(pointer, 0, len.max(1)) });
}

/// Load a model from its JSON text. Null on failure.
///
/// # Safety
/// `pointer` addresses `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_load(pointer: *const u8, len: usize) -> *mut Session {
    install_hook();
    let bytes = unsafe { std::slice::from_raw_parts(pointer, len) };
    // the binary model format, or JSON
    let model = match Model::load(bytes) {
        Ok(model) => model,
        Err(error) => { set_message(&error); return std::ptr::null_mut(); }
    };
    let columns = model.records.iter().map(|r| serde_json::to_vec(&r.columns).unwrap()).collect();
    let session = Session {
        tiered: Tiered::new(&model),
        generated: None,
        work: sim::Work::new(&model),
        state: None,
        results: sim::Results::default(),
        columns,
        report: Vec::new(),
        saved: Vec::new(),
        spaces: [vec![0.0; model.n_slot.max(1)], vec![0.0; model.n_state.max(1)],
                 vec![0.0; model.records.iter().map(|r| r.width).max().unwrap_or(0).max(model.n_state).max(1)]],
        model,
    };
    Box::into_raw(Box::new(session))
}

/// # Safety
/// `session` comes from `pesk_load` and is not used afterwards. (This and every function below.)
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_close(session: *mut Session) {
    drop(unsafe { Box::from_raw(session) });
}

/// The mark of this kernel build, as text in the message buffer. A model saved by `pesk_save` is
/// only accepted by a kernel with the same mark.
#[unsafe(no_mangle)]
pub extern "C" fn pesk_build() { set_message(crate::model::BUILD); }

/// The largest model, in bytes, worth keeping prepared between runs.
#[unsafe(no_mangle)]
pub extern "C" fn pesk_largest_kept() -> usize { crate::model::LARGEST_KEPT }

/// Whether the session's model is ready to run as it is (it was loaded prepared, or `pesk_optimize` ran).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_prepared(session: *const Session) -> i32 { unsafe { (&*session).model.prepared as i32 } }

/// The session's model in the binary format, as it is now: after `pesk_optimize` (and `pesk_vectorize`)
/// this is the prepared model, which `pesk_load` takes back without preparing it again. The bytes
/// are at `pesk_saved_ptr`, valid until the next call of this function or `pesk_close`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_save(session: *mut Session) -> usize {
    let session = unsafe { &mut *session };
    session.saved = session.model.save();
    session.saved.len()
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_saved_ptr(session: *const Session) -> *const u8 { unsafe { (&*session).saved.as_ptr() } }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_function_count(session: *const Session) -> usize { unsafe { (&*session).model.functions.len() } }

/// Run the shared optimizer (`opt`) over the model's functions, before any run. Returns the number of
/// instructions left in the whole model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_optimize(session: *mut Session) -> usize {
    let session = unsafe { &mut *session };
    crate::opt::prepare(&mut session.model, false);
    changed(session);
    session.model.functions.iter().map(|f| f.code.len()).sum()
}

/// Pair scalar instructions into two-lane vector instructions (`vec`): optional, after `pesk_optimize`
/// and before any run (the optimizer does not know vector instructions). Returns the number of
/// scalar instructions that were replaced.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_vectorize(session: *mut Session) -> usize {
    let session = unsafe { &mut *session };
    let paired = crate::opt::pair(&mut session.model);
    changed(session);
    paired
}

/// The model's functions are no longer what ran or was generated.
fn changed(session: &mut Session) {
    session.tiered = Tiered::new(&session.model);
    session.generated = None;
    session.state = None;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_instruction_count(session: *const Session) -> usize {
    unsafe { (&*session).model.functions.iter().map(|f| f.code.len()).sum() }
}

/// How many functions wait to be decided on: a reason to call `pesk_generate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_waiting(session: *const Session) -> usize { unsafe { (&*session).tiered.waiting() } }

/// Have a function generated at the next `pesk_generate` whatever the run shows, for tools and tests:
/// all of it, or (`parts` not 0) what the interpreter has reached of it after its first call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_want(session: *mut Session, function: usize, parts: i32) {
    unsafe { (&mut *session).tiered.want(function, parts != 0) }
}

/// Test the exits of generated code (`Tiered::stress`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_stress(session: *mut Session, seed: f64) {
    unsafe { (&mut *session).tiered.stress(seed as u64) }
}

/// Damage the cut-down functions generated from now on, for a test to show that it would notice:
/// 1 to 3 are the ways of `tier::Fault`, in order; 0 stops it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_fault(session: *mut Session, way: u32) {
    use crate::tier::Fault;
    unsafe { (&mut *session).tiered.fault = [Fault::None, Fault::NotPutBack, Fault::Exchanged, Fault::NotLeft][way as usize % 4]; }
}

/// Decide on the functions that wait and generate a module of those found worth it: its bytes
/// (valid until the next call or `pesk_close`), `pesk_module_len` long; null if none was.
/// `first` is the function table index set aside for the model's function 0: the module exports
/// function `f` as `first + f`, in decimal. `packed` 0: one local per register; otherwise registers
/// share locals and the operand stack. The times, in nanoseconds (`tier::Rates`): `pace`, what the
/// interpreter takes for an instruction (`pesk_interpreted` before and after a piece of a run
/// without generated code tells); `price`, what generating, compiling, instantiating and binding
/// have taken per instruction generated (the `instructions` of `pesk_module_report`), not a
/// number or negative while nothing has been; `elapsed`, how long the model has been worked on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_generate(session: *mut Session, first: u32, packed: i32, pace: f64, price: f64, elapsed: f64) -> *const u8 {
    let session = unsafe { &mut *session };
    let rates = crate::tier::Rates { pace, price: (price >= 0.0).then_some(price), elapsed };
    session.generated = session.tiered.generate(&session.model, first, packed != 0, &rates);
    let Some(generated) = &session.generated else { return std::ptr::null() };
    let rows: Vec<String> = generated.report.iter().map(|(name, v)| format!(
        "{{\"name\":{},\"instructions\":{},\"registers\":{},\"locals\":{},\"constant\":{},\"on_stack\":{},\"unread\":{},\"alone\":{},\"bytes\":{},\"exits\":{}}}",
        serde_json::to_string(name).unwrap(), v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8])).collect();
    session.report = format!("[{}]", rows.join(",")).into_bytes();
    generated.bytes.as_ptr()
}

/// What the last `pesk_generate` generated, per function, as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_module_report_ptr(session: *const Session) -> *const u8 { unsafe { (&*session).report.as_ptr() } }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_module_report_len(session: *const Session) -> usize { unsafe { (&*session).report.len() } }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_module_len(session: *const Session) -> usize {
    unsafe { (&*session).generated.as_ref().map_or(0, |g| g.bytes.len()) }
}

/// Tell the kernel that the generated module is instantiated and its functions are in the table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_bind(session: *mut Session) {
    unsafe { (&mut *session).tiered.bind() }
}

/// How many instructions the interpreter has run for this model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_interpreted(session: *const Session) -> f64 { unsafe { (&*session).tiered.interp.ran as f64 } }

/// What became of the functions that were generated (`Tiered::report`), as JSON: its length; the
/// text is at `pesk_module_report_ptr` until the next `pesk_generate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_tiers(session: *mut Session) -> usize {
    let session = unsafe { &mut *session };
    session.report = session.tiered.report(&session.model).into_bytes();
    session.report.len()
}

fn advance(session: &mut Session, engine: i32, restart: bool, until: f64) -> i32 {
    fn go<E: sim::Exec>(model: &Model, exec: &mut E, work: &mut sim::Work, state: &mut Option<sim::State>,
                        results: &mut sim::Results, restart: bool, until: f64) {
        if restart || state.is_none() {
            *state = Some(sim::initial(model, exec, work));
            *results = sim::Results { tables: vec![Vec::new(); model.records.len()] };
        }
        sim::advance(model, exec, work, state.as_mut().unwrap(), until, results);
    }
    let Session { model, tiered, work, state, results, .. } = session;
    match engine {
        0 => go(model, &mut tiered.interp, work, state, results, restart, until),
        1 => go(model, tiered, work, state, results, restart, until),
        _ => { set_message("unknown engine"); return 0; }
    }
    1
}

/// Forget the run in progress: the next `pesk_advance` or `pesk_advance_rows` starts from the beginning.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_reset(session: *mut Session) {
    unsafe { (&mut *session).state = None; }
}

/// Continue until `rows` more rows are recorded, or the model's end, or (engine 1) the end of a row
/// with functions waiting to be decided on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_advance_rows(session: *mut Session, engine: i32, rows: usize) -> i32 {
    let session = unsafe { &mut *session };
    if rows == 0 { return 1; }
    let recorded = session.state.as_ref().map_or(0, |s| s.output_index);
    let until = (recorded + rows as i64 - 1) as f64 * session.model.run.output_period;
    advance(session, engine, false, until)
}

/// Run from the start until `until`, or the model's end, or (engine 1) the end of a row with functions
/// waiting to be decided on. Engine 0: the interpreter alone; 1: generated code for what has been generated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_run(session: *mut Session, engine: i32, until: f64) -> i32 {
    advance(unsafe { &mut *session }, engine, true, until)
}

/// Continue an earlier `pesk_run` or `pesk_advance` until `until` (or as `pesk_run` says); rows are
/// appended to the tables.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_advance(session: *mut Session, engine: i32, until: f64) -> i32 {
    advance(unsafe { &mut *session }, engine, false, until)
}

/// Call one model function once, on the session's own three memory spaces (not a simulation's: see
/// `pesk_space_ptr`). For tests and tools. NaN, with a message, if the call cannot be made.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_call(session: *mut Session, engine: i32, function: usize, t: f64) -> f64 {
    use sim::Exec;
    let Session { model, tiered, spaces, .. } = unsafe { &mut *session };
    let [slots, y, out] = spaces;
    if function >= model.functions.len() { set_message("pesk_call: no such function"); return f64::NAN; }
    match engine {
        0 => tiered.interp.call(model, function, t, slots, y, out),
        1 => tiered.call(model, function, t, slots, y, out),
        _ => { set_message("unknown engine"); f64::NAN }
    }
}

/// The memory `pesk_call` runs on: space 0 slots, 1 state, 2 output; `pesk_space_len` f64 values each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_space_ptr(session: *mut Session, space: usize) -> *mut f64 {
    unsafe { (&mut *session).spaces.get_mut(space).map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_space_len(session: *const Session, space: usize) -> usize {
    unsafe { (&*session).spaces.get(space).map_or(0, |s| s.len()) }
}

/// How many rows the run has recorded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_rows(session: *const Session) -> usize { unsafe { (&*session).state.as_ref().map_or(0, |s| s.output_index as usize) } }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_time(session: *const Session) -> f64 { unsafe { (&*session).state.as_ref().map_or(0.0, |s| s.t) } }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_finished(session: *const Session) -> i32 { unsafe { (&*session).state.as_ref().is_some_and(|s| s.finished) as i32 } }
/// How many times the right-hand side was evaluated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_rhs_count(session: *const Session) -> f64 { unsafe { (&*session).state.as_ref().map_or(0.0, |s| s.n_rhs as f64) } }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_record_count(session: *const Session) -> usize { unsafe { (&*session).model.records.len() } }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_record_name_ptr(session: *const Session, record: usize) -> *const u8 { unsafe { (&*session).model.records[record].name.as_ptr() } }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_record_name_len(session: *const Session, record: usize) -> usize { unsafe { (&*session).model.records[record].name.len() } }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_record_width(session: *const Session, record: usize) -> usize { unsafe { (&*session).model.records[record].width } }
/// The record's column names as a JSON array of strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_record_columns_ptr(session: *const Session, record: usize) -> *const u8 { unsafe { (&*session).columns[record].as_ptr() } }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_record_columns_len(session: *const Session, record: usize) -> usize { unsafe { (&*session).columns[record].len() } }

/// The record's rows so far: `pesk_table_len` f64 values, row-major, valid until the next run or advance.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_table_ptr(session: *const Session, record: usize) -> *const f64 {
    unsafe { (&*session).results.tables.get(record).map_or(std::ptr::null(), |t| t.as_ptr()) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_table_len(session: *const Session, record: usize) -> usize {
    unsafe { (&*session).results.tables.get(record).map_or(0, |t| t.len()) }
}

// The math of generated code: the same functions the interpreter calls.
macro_rules! math1 { ($($name:ident => $f:path),*) => { $(#[unsafe(no_mangle)] pub extern "C" fn $name(x: f64) -> f64 { $f(x) })* }; }
macro_rules! math2 { ($($name:ident => $f:path),*) => { $(#[unsafe(no_mangle)] pub extern "C" fn $name(x: f64, y: f64) -> f64 { $f(x, y) })* }; }
math1!(pesk_sin => libm::sin, pesk_cos => libm::cos, pesk_tan => libm::tan, pesk_exp => libm::exp, pesk_log => libm::log,
       pesk_atan => libm::atan, pesk_asin => libm::asin, pesk_acos => libm::acos, pesk_sinh => libm::sinh,
       pesk_cosh => libm::cosh, pesk_tanh => libm::tanh, pesk_log10 => libm::log10);
math2!(pesk_atan2 => libm::atan2, pesk_pow => libm::pow, pesk_hypot => hypot, pesk_fmod => libm::fmod,
       pesk_remainder => libm::remainder, pesk_libm_hypot => libm::hypot);

/// `libm::hypot` with the machine's square root.
///
/// On wasm32, libm 0.2.16 takes square roots in software (its f64.sqrt path needs an unstable feature),
/// which made `hypot` a fifth of a run. This is libm's `hypot` (src/math/hypot.rs, MIT licence) line for
/// line, except for the last call. Both square roots are correctly rounded and the argument is always
/// finite and not negative, so the results are bit for bit the same; `pesk_libm_hypot` is exported so a
/// host can check that (`web/run.mjs --check-math`).
fn hypot(mut x: f64, mut y: f64) -> f64 {
    const SPLIT: f64 = 134217728. + 1.; // 0x1p27 + 1
    fn sq(x: f64) -> (f64, f64) {
        let xc = x * SPLIT;
        let xh = x - xc + xc;
        let xl = x - xh;
        let hi = x * x;
        let lo = xh * xh - hi + 2. * xh * xl + xl * xl;
        (hi, lo)
    }
    let x1p700 = f64::from_bits(0x6bb0000000000000); // 0x1p700
    let x1p_700 = f64::from_bits(0x1430000000000000); // 0x1p-700
    let mut uxi = x.to_bits();
    let mut uyi = y.to_bits();
    // arrange |x| >= |y|
    uxi &= -1i64 as u64 >> 1;
    uyi &= -1i64 as u64 >> 1;
    if uxi < uyi { std::mem::swap(&mut uxi, &mut uyi); }
    // special cases
    let ex = (uxi >> 52) as i64;
    let ey = (uyi >> 52) as i64;
    x = f64::from_bits(uxi);
    y = f64::from_bits(uyi);
    // note: hypot(inf, nan) == inf
    if ey == 0x7ff { return y; }
    if ex == 0x7ff || uyi == 0 { return x; }
    // note: hypot(x, y) ~= x + y*y/x/2 with inexact for small y/x
    if ex - ey > 64 { return x + y; }
    // precise sqrt argument in nearest rounding mode without overflow:
    // xh*xh must not overflow and xl*xl must not underflow in sq
    let mut z = 1.;
    if ex > 0x3ff + 510 {
        z = x1p700;
        x *= x1p_700;
        y *= x1p_700;
    } else if ey < 0x3ff - 450 {
        z = x1p_700;
        x *= x1p700;
        y *= x1p700;
    }
    let (hx, lx) = sq(x);
    let (hy, ly) = sq(y);
    z * (ly + lx + hy + hx).sqrt()
}

/// The sine of `x`; its cosine is stored at `cosine`.
///
/// # Safety
/// `cosine` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_sincos(x: f64, cosine: *mut f64) -> f64 {
    let (sin, cos) = libm::sincos(x);
    unsafe { *cosine = cos; }
    sin
}

/// What a model's TRAP instruction calls from generated code.
#[unsafe(no_mangle)]
pub extern "C" fn pesk_trap(code: i32) {
    panic!("the model stopped (code {code})");
}
