//! The kernel as a native library: a C ABI for a host in the same process, such as Python through
//! ctypes, in the shape of the browser's (`capi`). Built with
//! `cargo rustc --lib --release --crate-type cdylib`, which leaves Cargo.toml as it is.
//!
//! A host
//!   1. gives its function for the model's calls of the host (`pesk_external`, see `host`), if the
//!      model has any;
//!   2. loads a model from its bytes (`pesk_load`), which prepares it as `pesk run` does; to run
//!      it with other values of its open parameters, from the bytes `pesk_with` gives (that is
//!      what setting a parameter is: the model as made with the value, prepared again);
//!   3. runs it (`pesk_run`, engine 0 the interpreter, 1 compiled code as it pays) and writes the
//!      tables as `pesk run --out` does (`pesk_write`), or reads them (`pesk_table_ptr`, `_len`);
//!   4. closes it (`pesk_close`).
//! A function that can fail returns 0 or null and leaves a message (`pesk_message_ptr`, `_len`); after
//! a run the message is what the run did, as JSON.

use crate::host;
use crate::interp::Interp;
use crate::jit::Jit;
use crate::model::Model;
use crate::sim;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

pub struct Session {
    model: Arc<Model>,
    stiff: Option<Box<crate::expo::Engine>>,
    results: sim::Results,
    /// When work on the model began (its loading), until its first run: what the compiler measures
    /// compiling ahead against, as `pesk run` does (`jit::Jit::new`).
    loaded: Option<Instant>,
}

thread_local! { static MESSAGE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }

fn set_message(text: &str) { MESSAGE.with(|message| { let mut message = message.borrow_mut(); message.clear(); message.extend_from_slice(text.as_bytes()); }); }

#[unsafe(no_mangle)]
pub extern "C" fn pesk_message_ptr() -> *const u8 { MESSAGE.with(|message| message.borrow().as_ptr()) }
#[unsafe(no_mangle)]
pub extern "C" fn pesk_message_len() -> usize { MESSAGE.with(|message| message.borrow().len()) }

/// The host's function for every call of the host a model makes (`host::set`); null for none.
#[unsafe(no_mangle)]
pub extern "C" fn pesk_external(function: Option<host::Function>, user: *mut c_void) { host::set(function, user); }

/// Load a model from its bytes (the binary format or JSON) and prepare it as `pesk run` does, with
/// the stiffness engine where the model has a use for one. Null on failure.
///
/// # Safety
/// `pointer` addresses `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_load(pointer: *const u8, len: usize) -> *mut Session {
    let loaded = Instant::now();
    let bytes = unsafe { std::slice::from_raw_parts(pointer, len) };
    let mut model = match Model::load(bytes).and_then(|mut model| crate::fold::settle(&mut model, &mut crate::interp::run).map(|_| model)) {
        Ok(model) => model,
        Err(error) => { set_message(&error); return std::ptr::null_mut(); }
    };
    crate::fold::prepare_late(&mut model, true, &mut crate::interp::run);
    let stiff = crate::opt::stiff(&mut model).map(Box::new);
    Box::into_raw(Box::new(Session { model: Arc::new(model), stiff, results: sim::Results::default(), loaded: Some(loaded) }))
}

/// The bytes of a model (`len` at `pointer`) with the values of its open parameters that `text_len`
/// bytes at `text` give, one NAME=VALUE to a line (`Model::with_values`): the model as if it had
/// been made with them, for `pesk_load`, which prepares it with them. Their length, with the bytes
/// at `pesk_with_ptr`, valid until the next call on this thread; 0 with a message if a name or a
/// value is refused.
///
/// # Safety
/// `pointer` addresses `len` readable bytes, `text` `text_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_with(pointer: *const u8, len: usize, text: *const u8, text_len: usize) -> usize {
    let bytes = unsafe { std::slice::from_raw_parts(pointer, len) };
    let text = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(text, text_len) }).into_owned();
    match Model::assignments([text.as_str()]).and_then(|values| Model::with_values(bytes, &values)) {
        Ok(with) => WITH.with(|kept| { *kept.borrow_mut() = with; kept.borrow().len() }),
        Err(error) => { set_message(&error); 0 }
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn pesk_with_ptr() -> *const u8 { WITH.with(|kept| kept.borrow().as_ptr()) }

thread_local! { static WITH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }

/// # Safety
/// `session` comes from `pesk_load` and is not used afterwards. (This and every function below.)
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_close(session: *mut Session) { drop(unsafe { Box::from_raw(session) }); }

/// Run the model from its start to `until` (or its end) with engine 0, the interpreter, or 1,
/// compiled code where it pays (`jit`). The message is then what the run did: its time in
/// milliseconds, the derivative's evaluations and the rows, and for compiled code what was compiled.
/// 0 if a call of the host's function failed (the run ends at that instant; the message says how).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_run(session: *mut Session, engine: i32, until: f64) -> i32 {
    let session = unsafe { &mut *session };
    let model = &session.model;
    let started = Instant::now();
    let (work, state, results, tiering) = if engine == 0 {
        let mut interp = Interp::new(model);
        let (work, state, results) = sim::run(model, &mut interp, session.stiff.take(), until);
        (work, state, results, format!("{{\"interpreted\": {}}}", interp.ran))
    } else {
        let mut jit = Jit::new(model, session.loaded.take().unwrap_or(started));
        let (work, state, results) = sim::run(model, &mut jit, session.stiff.take(), until);
        let tier = jit.stats();
        (work, state, results, format!("{{\"functions\": {}, \"compilations\": {}, \"instructions\": {}, \"exits\": {}, \"compile_ms\": {:.2}, \"interpreted\": {}}}",
                                       tier.functions, tier.compilations, tier.instructions, tier.exits, tier.compile_ms, tier.interpreted))
    };
    let run_ms = started.elapsed().as_secs_f64() * 1e3;
    session.stiff = work.expo;
    if let Some(failure) = host::take() { set_message(&failure); return 0; }
    let rows: Vec<usize> = model.records.iter().zip(&results.tables).map(|(r, t)| t.len() / r.width.max(1)).collect();
    set_message(&format!("{{\"run_ms\": {run_ms:.3}, \"n_rhs\": {}, \"rows\": {rows:?}, \"tiering\": {tiering}}}", state.n_rhs));
    session.results = results;
    1
}

/// Write the tables of the last run into the directory named by `len` bytes at `pointer`, as `pesk run --out`.
///
/// # Safety
/// `pointer` addresses `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_write(session: *const Session, pointer: *const u8, len: usize) -> i32 {
    let session = unsafe { &*session };
    let directory = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(pointer, len) }).into_owned();
    match session.results.write(&session.model, &directory) {
        Ok(()) => 1,
        Err(error) => { set_message(&error.to_string()); 0 }
    }
}
