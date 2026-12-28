//! Compile model functions to machine code, as the run shows which of them, and which parts of
//! them, are worth it.
//!
//! Every function starts in the interpreter, which records where control goes and counts the
//! instructions it runs. `tier::decide` says from that what to compile and when: a function whole
//! when that is cheap or has paid, else the parts that go on running (`tier::cut`). No size
//! decides anything, and one function is singled out for what it is: the derivative is compiled
//! first, because its code tells what compiling costs (`Queue::first`).
//!
//! Other threads do the compiling while the run goes on in the interpreter; code is used from the
//! first call after it is there. The running thread compiles a function itself only when it is
//! about to interpret, functions wait and every compiling thread is busy: interpreting is many
//! times slower than the code that is waited for, so the thread is of more use compiling.
//!
//! Where control would enter a part that was left out, the code says so and returns, and the
//! interpreter runs the call again; what it reaches is in the next look at the function.
//!
//! Nothing is measured where speed matters: a call of compiled code is a read of the function's
//! present code, the call, and a look at one byte. The interpreter counts its instructions
//! anyway; one call of a function is timed, which gives the interpreter's time per instruction;
//! compiling is timed where it is done.

use crate::interp::Interp;
use crate::model::{Function, Model};
use crate::ops::*;
use crate::tier::{self, Code, Rates};
use cranelift::codegen::control::ControlPlane;
use cranelift::codegen::ir::{AliasRegionData, BlockArg, ExtFuncData, ExternalName, FuncRef, MemFlagsData, UserExternalName};
use cranelift::codegen::isa::OwnedTargetIsa;
use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, ModuleReloc, default_libcall_names};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Instant;

/// Compiled code: the three memory spaces, the time, and where to say (with a 1) that the call
/// came to a part the code does not have and is to be run again.
type Compiled = unsafe extern "C" fn(*mut f64, *mut f64, *mut f64, f64, *mut u8) -> f64;

macro_rules! host1 { ($($name:ident => $f:expr),*) => { $(extern "C" fn $name(x: f64) -> f64 { $f(x) })* }; }
macro_rules! host2 { ($($name:ident => $f:expr),*) => { $(extern "C" fn $name(x: f64, y: f64) -> f64 { $f(x, y) })* }; }
host1!(h_sin => libm::sin, h_cos => libm::cos, h_tan => libm::tan, h_exp => libm::exp, h_log => libm::log,
       h_atan => libm::atan, h_asin => libm::asin, h_acos => libm::acos, h_sinh => libm::sinh,
       h_cosh => libm::cosh, h_tanh => libm::tanh, h_log10 => libm::log10,
       h_floor => f64::floor, h_ceil => f64::ceil, h_trunc => f64::trunc);
host2!(h_atan2 => libm::atan2, h_pow => libm::pow, h_hypot => libm::hypot, h_fmod => libm::fmod,
       h_remainder => libm::remainder);
unsafe extern "C" fn h_sincos(x: f64, cosine: *mut f64) -> f64 {
    let (s, c) = libm::sincos(x);
    unsafe { *cosine = c; }
    s
}
extern "C" fn h_trap(code: f64) -> f64 {
    eprintln!("the model stopped (code {code})");
    std::process::abort();
}

const HOST1: [(&str, i64, extern "C" fn(f64) -> f64); 15] = [
    ("sin", SIN, h_sin), ("cos", COS, h_cos), ("tan", TAN, h_tan), ("exp", EXP, h_exp), ("log", LOG, h_log),
    ("atan", ATAN, h_atan), ("asin", ASIN, h_asin), ("acos", ACOS, h_acos), ("sinh", SINH, h_sinh),
    ("cosh", COSH, h_cosh), ("tanh", TANH, h_tanh), ("log10", LOG10, h_log10),
    ("floor", FLOOR, h_floor), ("ceil", CEIL, h_ceil), ("trunc", TRUNC, h_trunc),
];
const HOST2: [(&str, i64, extern "C" fn(f64, f64) -> f64); 5] = [
    ("atan2", ATAN2, h_atan2), ("pow", POW, h_pow), ("hypot", HYPOT, h_hypot), ("fmod", FMOD, h_fmod),
    ("remainder", REMAINDER, h_remainder),
];

/// Where a function stands with the compiling threads.
const IDLE: u8 = 0;
/// asked for, and nobody has taken it yet
const WAITING: u8 = 1;
/// someone is deciding what to compile of it, or compiling
const TAKEN: u8 = 2;
/// its code is the whole function, or is to stay as it is: it is not asked for again
const SETTLED: u8 = 3;

/// What one function has come to, for every thread running the model.
#[derive(Default)]
struct Tier {
    state: AtomicU8,
    /// Instructions interpreted for the function since its present code was decided on (ever, if
    /// it has none), and in all; its first call, which is often not like the others, is in neither.
    lost: AtomicU64,
    total: AtomicU64,
    /// The function is asked for when `lost` reaches this.
    next: AtomicU64,
    /// calls of it that were interpreted, the first not counted
    calls: AtomicU64,
    /// It has been looked at with the compiler's speed known (`tier::decide`).
    looked: AtomicBool,
    /// What the interpreters of the running threads have reached since each last asked: for
    /// whoever takes the function. And the parts its present code has.
    windows: Mutex<Vec<Vec<u8>>>,
    kept: Mutex<Vec<u8>>,
    /// calls that left the function's code and were run again by the interpreter
    exits: AtomicU64,
}

/// The functions asked for, for the compiling threads.
struct Queue {
    model: Arc<Model>,
    tiers: Arc<[Tier]>,
    waiting: Mutex<Waiting>,
    more: Condvar,
    /// how many compiling threads there are, and how many of them have work
    threads: usize,
    busy: AtomicUsize,
}

struct Waiting {
    /// the functions, in the order they were asked for
    functions: Vec<usize>,
    /// that is all there will be
    closed: bool,
    /// While nothing has been compiled, nothing is known of the compiler's speed, and what is
    /// compiled is compiled without asking what it costs (`tier::decide`): whether one function
    /// is being worked on so. None once code has been made.
    unpriced: Option<bool>,
}

impl Queue {
    /// Ask for function `fid`, unless it is asked for already or settled.
    fn ask(&self, fid: usize) {
        if self.tiers[fid].state.compare_exchange(IDLE, WAITING, Ordering::AcqRel, Ordering::Relaxed).is_err() { return; }
        self.waiting.lock().unwrap().functions.push(fid);
        self.more.notify_one();
    }

    /// Of the functions waiting, the one the interpreter has worked most for in all: that changes
    /// while they wait, and a function the run is busy with overtakes those it only touches. Of
    /// equals (those called once, above all) the shortest, which is the least to compile in vain;
    /// of those, the one asked for first.
    ///
    /// Before the compiler's speed is known it is one function only, and the others are decided
    /// on when its code has told the speed. A model with states spends its time in the
    /// derivative, which every step calls several times: that one it is, and what its calls have
    /// run (which is what gets compiled, unasked) is a fair sample of the model's code. A model
    /// without states has no such function: there it is the one called most often.
    fn first(&self, waiting: &mut Waiting) -> Option<usize> {
        let total = |at: &usize| self.tiers[waiting.functions[*at]].total.load(Ordering::Relaxed);
        let places = (0..waiting.functions.len()).rev();
        let at = match waiting.unpriced {
            None => places.max_by_key(|at| (total(at), std::cmp::Reverse(self.model.functions[waiting.functions[*at]].code.len())))?,
            Some(false) if self.model.n_state > 0 => {
                let derivative = self.model.entry.stage.map_or(self.model.entry.evaluate, |stage| stage.state);
                waiting.functions.iter().position(|&fid| fid == derivative)?
            }
            Some(false) => places.max_by_key(|at| self.tiers[waiting.functions[*at]].calls.load(Ordering::Relaxed))?,
            Some(true) => return None,
        };
        if waiting.unpriced.is_some() { waiting.unpriced = Some(true); }
        let fid = waiting.functions.remove(at);
        self.tiers[fid].state.store(TAKEN, Ordering::Release);
        Some(fid)
    }

    /// Wait for a function to work on; None when there is none and will be none.
    fn take(&self) -> Option<usize> {
        let mut waiting = self.waiting.lock().unwrap();
        loop {
            if let Some(fid) = self.first(&mut waiting) { self.busy.fetch_add(1, Ordering::AcqRel); return Some(fid); }
            if waiting.closed { return None; }
            waiting = self.more.wait(waiting).unwrap();
        }
    }

    /// A function for a running thread to work on, if one waits and every compiling thread is busy.
    fn overflow(&self) -> Option<usize> {
        if self.busy.load(Ordering::Relaxed) < self.threads { return None; }
        self.first(&mut self.waiting.lock().unwrap())
    }

    /// A function that was taken has been dealt with; `priced`: there is code now, from this or before.
    fn done(&self, priced: bool) {
        let mut waiting = self.waiting.lock().unwrap();
        if waiting.unpriced.is_some() {
            waiting.unpriced = if priced { None } else { Some(false) };
            self.more.notify_all();
        }
    }

    fn close(&self) {
        self.waiting.lock().unwrap().closed = true;
        self.more.notify_all();
    }
}

/// What a thread compiles in, kept from one function to the next.
type Scratch = (codegen::Context, FunctionBuilderContext);
fn scratch() -> Scratch { (codegen::Context::new(), FunctionBuilderContext::new()) }

/// What has been compiled so far.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// functions that have machine code
    pub functions: usize,
    /// compilations, the repeated ones included, and the instructions they were given
    pub compilations: u64,
    pub instructions: u64,
    /// calls that left their code and were run again by the interpreter
    pub exits: u64,
    /// time spent making code, on all threads together
    pub compile_ms: f64,
}

/// The compiled code of one model and what makes more of it, shared by the threads that run the
/// model and those that compile.
struct Shared {
    /// The model: the compiling threads read its functions, and the code its constants, where they are.
    model: Arc<Model>,
    isa: OwnedTargetIsa,
    /// per opcode: the host function it calls
    host: Vec<Option<(FuncId, Signature)>>,
    signature: Signature,
    /// Owns the machine code. None once it has been given back.
    module: Mutex<Option<JITModule>>,
    /// Per function: its present code, null while there is none. Replaced code stays in memory,
    /// another thread may be in it.
    code: Box<[AtomicPtr<u8>]>,
    tiers: Arc<[Tier]>,
    queue: Arc<Queue>,
    /// when work on the model began
    since: Instant,
    /// The interpreter's speed: nanoseconds and instructions of the calls that were timed.
    interpret_nanos: AtomicU64,
    interpreted: AtomicU64,
    /// The compiler's speed: nanoseconds and instructions of all code made so far. Also for `Stats`.
    compile_nanos: AtomicU64,
    compiled: AtomicU64,
    /// Functions called once while nothing had been compiled, and so nothing was known of the
    /// compiler's speed: they are asked for when the first code is there. None from then on.
    held: Mutex<Option<Vec<usize>>>,
    // for `Stats`
    compilations: AtomicU64,
    /// PESK_TIER_TEST=seed, a test of the exits: every function is looked at after every
    /// interpreted call and compiled with parts left out at random, so that calls leave their
    /// code all the time and at all places.
    test: Option<u64>,
    at_use: bool,
    // for looking at the compiler's work: say each function's size and time, show one function's
    // machine code, and (a timing experiment) let math calls return their argument
    sizes: bool,
    asm: Option<String>,
    fake: bool,
}

impl Shared {
    /// Make a host function callable in `func`: what `Module::declare_func_in_func` does, without
    /// the module, which only one thread may use at a time.
    fn import(&self, op: usize, func: &mut codegen::ir::Function) -> FuncRef {
        let (id, signature) = self.host[op].as_ref().expect("an instruction that calls the host");
        let signature = func.import_signature(signature.clone());
        let name = func.declare_imported_user_function(UserExternalName { namespace: 0, index: id.as_u32() });
        func.import_function(ExtFuncData { name: ExternalName::user(name), signature, colocated: false, patchable: false })
    }

    fn rates(&self) -> Rates {
        let per = |nanos: &AtomicU64, count: &AtomicU64| nanos.load(Ordering::Relaxed) as f64 / count.load(Ordering::Relaxed).max(1) as f64;
        Rates {
            pace: per(&self.interpret_nanos, &self.interpreted),
            price: (self.compiled.load(Ordering::Relaxed) > 0).then(|| per(&self.compile_nanos, &self.compiled)),
            elapsed: self.since.elapsed().as_nanos() as f64,
        }
    }

    /// Function `fid` has been called for the first time: it is asked for, in case all of it is
    /// cheap enough to compile on the strength of that (`tier::decide`).
    fn used(&self, fid: usize) {
        if let Some(held) = &mut *self.held.lock().unwrap() { return held.push(fid); }
        self.queue.ask(fid);
    }

    /// `ran` instructions were interpreted for function `fid`, by `interp`, for want of code.
    /// When that has come to enough, the function is asked for, with what `interp` has reached.
    fn interpreted(&self, fid: usize, ran: u64, interp: &mut Interp) {
        let tier = &self.tiers[fid];
        let lost = tier.lost.fetch_add(ran, Ordering::Relaxed) + ran;
        tier.total.fetch_add(ran, Ordering::Relaxed);
        tier.calls.fetch_add(1, Ordering::Relaxed);
        if lost < tier.next.load(Ordering::Relaxed) || tier.state.load(Ordering::Relaxed) != IDLE { return; }
        tier.windows.lock().unwrap().push(interp.take(fid));
        self.queue.ask(fid);
    }

    /// Answer a request for function `fid`, which the caller has taken from the queue: compile
    /// what `tier::decide` says, if anything, and make that the function's code.
    fn build(&self, fid: usize, scratch: &mut Scratch) {
        self.decide(fid, scratch);
        self.queue.done(self.compiled.load(Ordering::Relaxed) > 0);
    }

    fn decide(&self, fid: usize, scratch: &mut Scratch) {
        let started = Instant::now();
        let (function, tier) = (&self.model.functions[fid], &self.tiers[fid]);
        let windows = std::mem::take(&mut *tier.windows.lock().unwrap());
        let lost = tier.lost.load(Ordering::Relaxed);
        let rates = self.rates();
        let code = {
            let mut kept = tier.kept.lock().unwrap();
            match self.test {
                None => {
                    let first = rates.price.is_some() && !tier.looked.swap(true, Ordering::Relaxed);
                    tier::decide(function, &mut kept, &windows, lost, tier.total.load(Ordering::Relaxed), &rates, first)
                }
                Some(seed) => {
                    tier::join(&mut kept, &windows);
                    (!kept.is_empty()).then(|| Code::Parts(tier::cut(function, &tier::forget(&kept, seed ^ (self.compilations.load(Ordering::Relaxed) << 32) ^ fid as u64))))
                }
            }
        };
        let state = match code {
            // asked again when the interpreter has done as much again (in the test, at once)
            None => { tier.next.store(if self.test.is_some() { 0 } else { 2 * lost }, Ordering::Relaxed); IDLE }
            Some(Code::Whole) => { self.install(fid, function, started, scratch); SETTLED }
            Some(Code::Parts(short)) => {
                tier.lost.store(0, Ordering::Relaxed);
                tier.next.store(0, Ordering::Relaxed);
                self.install(fid, &short, started, scratch);
                if short.code.iter().any(|i| i.op as i64 == EXIT) { IDLE } else { SETTLED }
            }
        };
        tier.state.store(state, Ordering::Release);
        // what was compiled before the price was known gets its first look now that it is
        if rates.price.is_none() && self.test.is_none() { self.queue.ask(fid); }
    }

    /// Compile `function` and make the result the present code of the model's function `fid`.
    /// `started`: when the work on it began.
    fn install(&self, fid: usize, function: &Function, started: Instant, (context, function_context): &mut Scratch) {
        let name = &function.name;
        context.clear();
        context.func.signature = self.signature.clone();
        if self.asm.as_ref() == Some(name) { context.set_disasm(true); }
        lower(self, function, &mut context.func, function_context);
        if let Err(error) = context.compile(&*self.isa, &mut ControlPlane::default()) { panic!("{name}: {:?}", error.inner); }
        let compiled = context.compiled_code().expect("compiled");
        let bytes = compiled.code_buffer();
        let code = {
            let mut module = self.module.lock().unwrap();
            let module = module.as_mut().expect("the module, for as long as code is made");
            let id = module.declare_anonymous_function(&self.signature).unwrap();
            let relocations: Vec<ModuleReloc> = compiled.buffer.relocs().iter().map(|reloc| ModuleReloc::from_mach_reloc(reloc, &context.func, id)).collect();
            module.define_function_bytes(id, compiled.buffer.min_alignment as u64, bytes, &relocations).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            module.finalize_definitions().unwrap();
            module.get_finalized_function(id)
        };
        let cost = started.elapsed().as_nanos() as u64;
        if self.sizes {
            // the sum tells whether two compilations made the same code
            let sum = bytes.iter().fold(0xcbf29ce484222325u64, |sum, &byte| (sum ^ byte as u64).wrapping_mul(0x100000001b3));
            eprintln!("{:8.1} ms {name:28} {:6} of {:6} instructions -> {:6} bytes of machine code ({sum:016x}) in {:.1} ms; {} instructions interpreted meanwhile",
                      self.since.elapsed().as_secs_f64() * 1e3, function.code.len(), self.model.functions[fid].code.len(), bytes.len(), cost as f64 / 1e6,
                      self.tiers[fid].lost.load(Ordering::Relaxed));
        }
        if let Some(text) = &compiled.vcode { eprintln!("{text}"); }
        self.code[fid].store(code as *mut u8, Ordering::Release);
        self.compilations.fetch_add(1, Ordering::Relaxed);
        self.compile_nanos.fetch_add(cost, Ordering::Relaxed);
        // the compiler's speed is known from here on: now the functions that waited for that
        if self.compiled.fetch_add(function.code.len() as u64, Ordering::Relaxed) == 0 {
            let held = self.held.lock().unwrap().take();
            for fid in held.into_iter().flatten() { self.queue.ask(fid); }
        }
    }

    /// Make `function` the code of the model's function `fid` now, on this thread, and keep it
    /// whatever the run shows.
    fn fix(&self, fid: usize, function: &Function, scratch: &mut Scratch) {
        self.tiers[fid].state.store(SETTLED, Ordering::Release);
        self.install(fid, function, Instant::now(), scratch);
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if self.sizes {
            for (function, tier) in self.model.functions.iter().zip(self.tiers.iter()) {
                let (total, exits) = (tier.total.load(Ordering::Relaxed), tier.exits.load(Ordering::Relaxed));
                if total > 0 { eprintln!("{:28} {total:9} instructions interpreted after its first call, {exits:6} calls left its code", function.name); }
            }
        }
        self.queue.close();
        // the last view of the code is gone, so nothing is running it or will
        if let Some(module) = self.module.get_mut().unwrap().take() { unsafe { module.free_memory(); } }
    }
}

/// A compiling thread: takes requests for as long as anything can make them. It holds the shared
/// part only while it works, so that part goes when its users do.
fn compiling(queue: Arc<Queue>, shared: Weak<Shared>) {
    let mut scratch = scratch();
    while let (Some(fid), Some(shared)) = (queue.take(), shared.upgrade()) {
        shared.build(fid, &mut scratch);
        queue.busy.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A model's compiled code with one thread's view of it (see `Handle`).
pub struct Jit {
    shared: Arc<Shared>,
    own: Handle,
    /// what making this took: with `new` next to nothing, with `whole` the compiling
    pub compile_ms: f64,
}

// a `&Jit` only makes handles and reads counts, from the shared part
unsafe impl Sync for Jit {}

impl Jit {
    /// Nothing is compiled yet: the run says what will be. The model is shared with the compiling
    /// threads, and so cannot change while this is in use. `since`: when work on the model began
    /// (reading it, say), which is what compiling ahead is measured against.
    pub fn new(model: &Arc<Model>, since: Instant) -> Jit {
        let started = Instant::now();
        let mut flags = settings::builder();
        flags.set("use_colocated_libcalls", "false").unwrap();
        flags.set("is_pic", "false").unwrap();
        flags.set("opt_level", &std::env::var("PESK_OPT").unwrap_or("speed".into())).unwrap();
        flags.set("enable_verifier", "false").unwrap();
        flags.set("unwind_info", "false").unwrap();
        // values are read from memory where they are used (see `Source`); the compiler's own
        // merging of repeated reads would undo that
        let at_use = std::env::var("PESK_AT_USE").is_ok();   // measured: faster derivative, no faster run; off unless asked for
        if at_use { flags.set("enable_alias_analysis", "false").unwrap(); }
        let isa = cranelift_native::builder().expect("host").finish(settings::Flags::new(flags)).unwrap();
        let mut builder = JITBuilder::with_isa(isa.clone(), default_libcall_names());
        for (name, _, f) in HOST1 { builder.symbol(format!("pesk_{name}"), f as *const u8); }
        for (name, _, f) in HOST2 { builder.symbol(format!("pesk_{name}"), f as *const u8); }
        builder.symbol("pesk_trap", h_trap as *const u8);
        builder.symbol("pesk_sincos", h_sincos as *const u8);
        let mut module = JITModule::new(builder);
        let mut sig1 = module.make_signature();
        sig1.params.push(AbiParam::new(types::F64));
        sig1.returns.push(AbiParam::new(types::F64));
        let mut sig2 = sig1.clone();
        sig2.params.push(AbiParam::new(types::F64));
        let mut sig_pair = sig1.clone();
        sig_pair.params.push(AbiParam::new(isa.pointer_type()));
        let mut host: Vec<Option<(FuncId, Signature)>> = vec![None; NAMES.len()];
        let mut declare = |op: i64, name: &str, signature: &Signature| {
            host[op as usize] = Some((module.declare_function(&format!("pesk_{name}"), Linkage::Import, signature).unwrap(), signature.clone()));
        };
        for (name, op, _) in HOST1 { declare(op, name, &sig1); }
        for (name, op, _) in HOST2 { declare(op, name, &sig2); }
        declare(TRAP, "trap", &sig1);
        declare(SINCOS, "sincos", &sig_pair);
        let mut signature = module.make_signature();
        for _ in 0..3 { signature.params.push(AbiParam::new(isa.pointer_type())); }
        signature.params.push(AbiParam::new(types::F64));
        signature.params.push(AbiParam::new(isa.pointer_type()));
        signature.returns.push(AbiParam::new(types::F64));
        let count = model.functions.len();
        let tiers: Arc<[Tier]> = (0..count).map(|_| Tier::default()).collect();
        // Of the threads this may use, one runs the model; the others compile. There is one of
        // those even if only one thread is allowed: it works while the run would stand still.
        let threads = (crate::par::threads() - 1).max(1);
        let queue = Arc::new(Queue { model: model.clone(), tiers: tiers.clone(), waiting: Mutex::new(Waiting { functions: Vec::new(), closed: false, unpriced: Some(false) }), more: Condvar::new(), threads, busy: AtomicUsize::new(0) });
        let shared = Arc::new(Shared {
            model: model.clone(), isa, host, signature, module: Mutex::new(Some(module)),
            code: (0..count).map(|_| AtomicPtr::default()).collect(), tiers, queue, since,
            interpret_nanos: AtomicU64::new(0), interpreted: AtomicU64::new(0), compile_nanos: AtomicU64::new(0), compiled: AtomicU64::new(0),
            held: Mutex::new(Some(Vec::new())), compilations: AtomicU64::new(0),
            test: std::env::var("PESK_TIER_TEST").ok().map(|seed| seed.parse().expect("PESK_TIER_TEST: a number")), at_use,
            sizes: std::env::var("PESK_SIZES").is_ok(), asm: std::env::var("PESK_ASM").ok(), fake: std::env::var("PESK_FAKE").is_ok(),
        });
        for _ in 0..threads {
            let (queue, shared) = (shared.queue.clone(), Arc::downgrade(&shared));
            std::thread::spawn(move || compiling(queue, shared));
        }
        let own = Handle::new(&shared);
        Jit { shared, own, compile_ms: started.elapsed().as_secs_f64() * 1e3 }
    }

    /// As `new`, with the given functions compiled whole before anything runs, and kept so: for
    /// tools that measure or test the compiled code of particular functions.
    pub fn whole(model: &Arc<Model>, functions: &[usize]) -> Jit {
        let started = Instant::now();
        let mut jit = Jit::new(model, started);
        let shared = &jit.shared;
        crate::par::map(functions.iter(), scratch, |scratch, &fid| shared.fix(fid, &model.functions[fid], scratch));
        jit.compile_ms = started.elapsed().as_secs_f64() * 1e3;
        jit
    }

    /// Make `function` (the model's function `fid` cut down, see `tier::cut`) that function's code
    /// and keep it: for tests of exits.
    pub fn fix(&self, fid: usize, function: &Function) { self.shared.fix(fid, function, &mut scratch()); }

    /// Another thread's view of the same code.
    pub fn handle(&self) -> Handle { Handle::new(&self.shared) }

    pub fn stats(&self) -> Stats {
        let shared = &self.shared;
        Stats {
            functions: shared.code.iter().filter(|code| !code.load(Ordering::Relaxed).is_null()).count(),
            compilations: shared.compilations.load(Ordering::Relaxed), instructions: shared.compiled.load(Ordering::Relaxed),
            exits: shared.tiers.iter().map(|tier| tier.exits.load(Ordering::Relaxed)).sum(), compile_ms: shared.compile_nanos.load(Ordering::Relaxed) as f64 / 1e6,
        }
    }
}

/// One thread's view of a model's code: the code and what is known about the functions are
/// shared, the interpreter (for what is not compiled) is the thread's own.
pub struct Handle {
    shared: Arc<Shared>,
    interp: Interp,
    /// per function: whether this thread has called it
    called: Vec<bool>,
    /// set by compiled code that came to a part it does not have
    left: u8,
    /// for compiling on this thread, once that happens
    scratch: Option<Box<Scratch>>,
}

impl Handle {
    fn new(shared: &Arc<Shared>) -> Handle {
        Handle { shared: shared.clone(), interp: Interp::new(&shared.model), called: vec![false; shared.model.functions.len()], left: 0, scratch: None }
    }

    /// A call of a function that has no code for it: none at all, or none for where the call went.
    #[inline(never)]
    fn interpret(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        let Handle { shared, interp, called, left, scratch: own } = self;
        let (tier, queue) = (&shared.tiers[fid], &shared.queue);
        // Functions wait and every compiling thread is busy: do the work for one of them here,
        // rather than interpret what waits for it, and use what comes of it if it is for this one.
        if let Some(other) = queue.overflow() {
            shared.build(other, own.get_or_insert_with(|| Box::new(scratch())));
            let code = shared.code[fid].load(Ordering::Acquire);
            if !code.is_null() {
                let value = unsafe { std::mem::transmute::<*mut u8, Compiled>(code)(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t, left) };
                if std::mem::take(left) == 0 { return value; }
                tier.exits.fetch_add(1, Ordering::Relaxed);
            }
        }
        let first = !std::mem::replace(&mut called[fid], true);
        // One call is timed: the first that counts, when nothing has been counted for the function yet.
        let timed = (!first && tier.total.load(Ordering::Relaxed) == 0).then(Instant::now);
        let before = interp.ran;
        let value = interp.call(model, fid, t, slots, y, out);
        let ran = interp.ran - before;
        if let Some(started) = timed {
            shared.interpret_nanos.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            shared.interpreted.fetch_add(ran, Ordering::Relaxed);
        }
        // a first call is often not like the others (it sets things up): what it reached is no guide
        if first { interp.take(fid); shared.used(fid); } else { shared.interpreted(fid, ran, interp); }
        value
    }
}

impl crate::sim::Exec for Handle {
    #[inline]
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        debug_assert!(std::ptr::eq(model, &*self.shared.model), "the model the code is of");
        let code = self.shared.code[fid].load(Ordering::Acquire);
        if code.is_null() { return self.interpret(model, fid, t, slots, y, out); }
        let value = unsafe { std::mem::transmute::<*mut u8, Compiled>(code)(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t, &mut self.left) };
        if self.left == 0 { return value; }
        self.left = 0;
        self.shared.tiers[fid].exits.fetch_add(1, Ordering::Relaxed);
        self.interpret(model, fid, t, slots, y, out)
    }
}

impl crate::sim::Exec for Jit {
    #[inline]
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        self.own.call(model, fid, t, slots, y, out)
    }
}

/// An open IF, BLOCK or LOOP while a function is built.
struct Construct {
    is_loop: bool,
    header: Block,
    other: Option<Block>, // the else block of an IF until ELSE is seen
    end: Block,
}

/// Where a use of an f64 register takes its value from.
#[derive(Clone, Copy)]
enum Source {
    /// the register's variable
    Variable,
    /// memory that the function never writes: read again at each use, so the read can become the
    /// memory operand of the instruction using it and the value never occupies a register
    Memory(usize, i32),
    /// a constant: read from the constants at each use, for the same reason
    Constant(i32),
}

/// Where a register's value is while a function is built: in a variable or, for a register that
/// is one value wherever it is read (see `single`), that value itself.
#[derive(Clone, Copy)]
enum Place {
    Value(Value),
    Variable(Variable),
}

impl Place {
    fn get(self, b: &mut FunctionBuilder) -> Value {
        match self { Place::Value(value) => value, Place::Variable(variable) => b.use_var(variable) }
    }
    fn set(&mut self, b: &mut FunctionBuilder, value: Value) {
        match self { Place::Value(old) => *old = value, Place::Variable(variable) => b.def_var(*variable, value) }
    }
}

/// Per register of each kind (f64, bool, vector): is it one value wherever it is read. That is so
/// when it is never assigned, or assigned once with every read after the assignment and in the
/// same arm of a construct or deeper: whenever control is at such a read, the assignment has run
/// since the arm was entered. Most registers are like that, and a variable costs the builder far
/// more than a value: it looks for the assignments that reach each read, through every block
/// between. What it would find for these registers is the value they are given here.
fn single(function: &Function) -> [Vec<bool>; 3] {
    const NONE: u32 = u32::MAX;
    let sizes = [function.nf, function.nb, function.nv];
    let mut single = sizes.map(|size| vec![true; size]);
    // per register: the arm its assignment is in, and whether it was read before that
    let mut assigned = sizes.map(|size| vec![NONE; size]);
    let mut read_first = sizes.map(|size| vec![false; size]);
    // arms are numbered as they open, the function's own level first; `open` says which still are
    let mut open = vec![true];
    let mut arms = vec![0u32];
    // the time arrives in the first f64 register, and the result is read wherever the function ends
    if !function.params.is_empty() { assigned[0][0] = 0; }
    if function.ret_kind > 0 { single[function.ret_kind as usize - 1][function.ret] = false; }
    let file = |role: u8| match role { b'f' | b'F' => Some(0), b'b' | b'B' => Some(1), b'v' | b'V' => Some(2), _ => None };
    for i in &function.code {
        let (op, values) = (i.op as i64, [i.a, i.b, i.c, i.d, i.e]);
        if op == ELSE || op == END { open[arms.pop().unwrap() as usize] = false; }
        let arm = *arms.last().unwrap();
        let roles = ROLES[i.op as usize].as_bytes();
        let mut read = |file: usize, r: usize| {
            if assigned[file][r] == NONE { read_first[file][r] = true; } else if !open[assigned[file][r] as usize] { single[file][r] = false; }
        };
        // an instruction reads before it assigns, and an IF reads its condition outside its arms
        for (k, &role) in roles.iter().enumerate() {
            if let (Some(file), true) = (file(role), role.is_ascii_lowercase()) { read(file, values[k] as usize); }
        }
        for (k, &role) in roles.iter().enumerate() {
            let (Some(file), true) = (file(role), role.is_ascii_uppercase()) else { continue };
            let r = values[k] as usize;
            if assigned[file][r] != NONE || read_first[file][r] { single[file][r] = false; }
            assigned[file][r] = arm;
        }
        if matches!(op, IF | ELSE | BLOCK | LOOP) {
            arms.push(open.len() as u32);
            open.push(true);
        }
    }
    single
}

fn lower(shared: &Shared, function: &Function, func: &mut codegen::ir::Function, function_context: &mut FunctionBuilderContext) {
    let (pool, at_use, fake) = (&shared.model.pool, shared.at_use, shared.fake);
    let pointer = shared.isa.pointer_type();
    let mut b = FunctionBuilder::new(func, function_context);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let bases = [b.block_params(entry)[0], b.block_params(entry)[1], b.block_params(entry)[2]];
    let (t, left) = (b.block_params(entry)[3], b.block_params(entry)[4]);
    // the three memory spaces never overlap: tell the optimizer so
    let space_flags: Vec<MemFlagsData> = ["slots", "state", "output"].iter().enumerate().map(|(k, name)| {
        let region = b.func.dfg.alias_regions.insert(AliasRegionData { user_id: k as u32, description: (*name).into() });
        MemFlagsData::trusted().with_alias_region(Some(region))
    }).collect();
    let flags = |space: usize| space_flags[space].clone();
    // every register starts as zero; one that is not a single value gets a variable
    let [single_f, single_b, single_v] = single(function);
    let place = |b: &mut FunctionBuilder, single: bool, start: Value| {
        if single { return Place::Value(start); }
        let variable = b.declare_var(b.func.dfg.value_type(start));
        b.def_var(variable, start);
        Place::Variable(variable)
    };
    let zero = b.ins().f64const(0.0);
    let off = b.ins().iconst(types::I8, 0);
    let mut fv: Vec<Place> = single_f.iter().map(|&single| place(&mut b, single, zero)).collect();
    let mut bv: Vec<Place> = single_b.iter().map(|&single| place(&mut b, single, off)).collect();
    if !function.params.is_empty() { fv[0].set(&mut b, t); }
    // two-lane vector registers (after `vec::pair`): F64X2 values, zero until assigned like the others
    let mut vv: Vec<Place> = Vec::new();
    if function.nv > 0 {
        let zeros = b.func.dfg.constants.insert(codegen::ir::ConstantData::from(&[0u8; 16][..]));
        let zero = b.ins().vconst(types::F64X2, zeros);
        vv = single_v.iter().map(|&single| place(&mut b, single, zero)).collect();
    }
    // two f64 side by side need not be aligned to sixteen bytes
    let vector_flags = |space: usize| space_flags[space].clone().with_aligned(false);
    let exit = b.create_block();
    let mut frames: Vec<Construct> = Vec::new();
    let mut refs: Vec<Option<FuncRef>> = vec![None; shared.host.len()];
    let mut sincos_slot = None;
    let none: [BlockArg; 0] = [];
    // registers assigned once, by a read of memory this function never writes or by a constant
    let mut source = vec![Source::Variable; function.nf];
    if at_use {
        let mut assigned = vec![0u32; function.nf];
        let mut written = std::collections::HashSet::new();
        let mut written_space = [false; 3];
        for i in &function.code {
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                if role == b'F' { assigned[[i.a, i.b, i.c, i.d, i.e][k] as usize] += 1; }
            }
            if i.op as i64 == STORE { written.insert((i.a, i.b)); }
            if i.op as i64 == STOREX { written_space[i.a as usize] = true; }
        }
        for i in &function.code {
            let op = i.op as i64;
            if op == LOAD && assigned[i.a as usize] == 1 && !written_space[i.b as usize] && !written.contains(&(i.b, i.c)) {
                source[i.a as usize] = Source::Memory(i.b as usize, i.c);
            }
            if op == CONST && assigned[i.a as usize] == 1 { source[i.a as usize] = Source::Constant(i.b); }
        }
        if !function.params.is_empty() { source[0] = Source::Variable; }
    }
    let pool_address = b.ins().iconst(types::I64, pool.as_ptr() as i64);
    macro_rules! f { ($i:expr) => { match source[$i as usize] {
        Source::Variable => fv[$i as usize].get(&mut b),
        Source::Memory(space, index) => b.ins().load(types::F64, MemFlagsData::trusted(), bases[space], index * 8),
        Source::Constant(index) => b.ins().load(types::F64, MemFlagsData::trusted(), pool_address, index * 8),
    } }; }
    macro_rules! g { ($i:expr) => { bv[$i as usize].get(&mut b) }; }
    macro_rules! setf { ($i:expr, $v:expr) => {{ let value = $v; fv[$i as usize].set(&mut b, value); }}; }
    macro_rules! setb { ($i:expr, $v:expr) => {{ let value = $v; bv[$i as usize].set(&mut b, value); }}; }
    macro_rules! w { ($i:expr) => { vv[$i as usize].get(&mut b) }; }
    macro_rules! setv { ($i:expr, $v:expr) => {{ let value = $v; vv[$i as usize].set(&mut b, value); }}; }
    macro_rules! hostcall { ($op:expr, $args:expr) => {{
        let slot = $op as usize;
        let callee = *refs[slot].get_or_insert_with(|| shared.import(slot, b.func));
        let call = b.ins().call(callee, $args);
        b.inst_results(call)
    }}; }
    macro_rules! fresh { () => {{ let block = b.create_block(); b.switch_to_block(block); }}; }
    for i in &function.code {
        match i.op as i64 {
            CONST => if let Source::Variable = source[i.a as usize] { setf!(i.a, b.ins().f64const(pool[i.b as usize])) },
            BCONST => setb!(i.a, b.ins().iconst(types::I8, i.b as i64)),
            MOV => setf!(i.a, f!(i.b)),
            BMOV => setb!(i.a, g!(i.b)),
            LOAD => if let Source::Variable = source[i.a as usize] { setf!(i.a, b.ins().load(types::F64, flags(i.b as usize), bases[i.b as usize], i.c * 8)) },
            STORE => { let value = f!(i.c); b.ins().store(flags(i.a as usize), value, bases[i.a as usize], i.b * 8); }
            LOADX | STOREX => {
                let (space, base, length, index_register) = if i.op as i64 == LOADX { (i.b, i.c, i.d, i.e) } else { (i.a, i.b, i.c, i.d) };
                let index_value = f!(index_register);
                let index = b.ins().fcvt_to_sint_sat(types::I64, index_value);
                let outside = b.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, index, length as i64);
                b.ins().trapnz(outside, TrapCode::unwrap_user(1));
                let scaled = b.ins().ishl_imm_u(index, 3);
                let scaled = if pointer == types::I64 { scaled } else { b.ins().ireduce(pointer, scaled) };
                let address = b.ins().iadd(bases[space as usize], scaled);
                if i.op as i64 == LOADX {
                    setf!(i.a, b.ins().load(types::F64, flags(space as usize), address, base * 8));
                } else {
                    let value = f!(i.e);
                    b.ins().store(flags(space as usize), value, address, base * 8);
                }
            }
            ADD => setf!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); b.ins().fadd(x, y) }),
            SUB => setf!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); b.ins().fsub(x, y) }),
            MUL => setf!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); b.ins().fmul(x, y) }),
            DIV => setf!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); b.ins().fdiv(x, y) }),
            MIN => setf!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); let c = b.ins().fcmp(FloatCC::LessThan, y, x); b.ins().select(c, y, x) }),
            MAX => setf!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); let c = b.ins().fcmp(FloatCC::LessThan, x, y); b.ins().select(c, y, x) }),
            NEG => setf!(i.a, { let x = f!(i.b); b.ins().fneg(x) }),
            ABS => setf!(i.a, { let x = f!(i.b); b.ins().fabs(x) }),
            SQRT => setf!(i.a, { let x = f!(i.b); b.ins().sqrt(x) }),
            FLOOR => setf!(i.a, { let x = f!(i.b); b.ins().floor(x) }),
            CEIL => setf!(i.a, { let x = f!(i.b); b.ins().ceil(x) }),
            TRUNC => setf!(i.a, { let x = f!(i.b); b.ins().trunc(x) }),
            SIN | COS | TAN | EXP | LOG | ATAN | ASIN | ACOS | SINH | COSH | TANH | LOG10 => setf!(i.a, { let x = f!(i.b); if fake { x } else { hostcall!(i.op, &[x])[0] } }),
            ATAN2 | POW | HYPOT | FMOD | REMAINDER => setf!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); hostcall!(i.op, &[x, y])[0] }),
            EQ | NE | LT | GT | LE | GE => {
                let condition = match i.op as i64 { EQ => FloatCC::Equal, NE => FloatCC::NotEqual, LT => FloatCC::LessThan,
                                                    GT => FloatCC::GreaterThan, LE => FloatCC::LessThanOrEqual, _ => FloatCC::GreaterThanOrEqual };
                setb!(i.a, { let (x, y) = (f!(i.b), f!(i.c)); b.ins().fcmp(condition, x, y) })
            }
            AND => setb!(i.a, { let (x, y) = (g!(i.b), g!(i.c)); b.ins().band(x, y) }),
            OR => setb!(i.a, { let (x, y) = (g!(i.b), g!(i.c)); b.ins().bor(x, y) }),
            NOT => setb!(i.a, { let x = g!(i.b); b.ins().bxor_imm_u(x, 1) }),
            BEQ => setb!(i.a, { let (x, y) = (g!(i.b), g!(i.c)); b.ins().icmp(IntCC::Equal, x, y) }),
            BNE => setb!(i.a, { let (x, y) = (g!(i.b), g!(i.c)); b.ins().icmp(IntCC::NotEqual, x, y) }),
            B2F => setf!(i.a, { let x = g!(i.b); let wide = b.ins().uextend(types::I32, x); b.ins().fcvt_from_sint(types::F64, wide) }),
            F2B => setb!(i.a, { let x = f!(i.b); let z = b.ins().f64const(0.0); b.ins().fcmp(FloatCC::NotEqual, x, z) }),
            ISFINITE => setb!(i.a, { let x = f!(i.b); let m = b.ins().fabs(x); let inf = b.ins().f64const(f64::INFINITY); b.ins().fcmp(FloatCC::LessThan, m, inf) }),
            SIGNBIT => setb!(i.a, { let x = f!(i.b); let bits = b.ins().bitcast(types::I64, MemFlagsData::new(), x); b.ins().icmp_imm_s(IntCC::SignedLessThan, bits, 0) }),
            SELECT => setf!(i.a, { let (c, x, y) = (g!(i.b), f!(i.c), f!(i.d)); b.ins().select(c, x, y) }),
            BSELECT => setb!(i.a, { let (c, x, y) = (g!(i.b), g!(i.c), g!(i.d)); b.ins().select(c, x, y) }),
            IF => {
                let (then_block, else_block, end) = (b.create_block(), b.create_block(), b.create_block());
                let condition = g!(i.a);
                b.ins().brif(condition, then_block, &none, else_block, &none);
                b.switch_to_block(then_block);
                frames.push(Construct { is_loop: false, header: then_block, other: Some(else_block), end });
            }
            ELSE => {
                let frame = frames.last_mut().unwrap();
                let (else_block, end) = (frame.other.take().unwrap(), frame.end);
                b.ins().jump(end, &none);
                b.switch_to_block(else_block);
            }
            BLOCK => { let end = b.create_block(); frames.push(Construct { is_loop: false, header: end, other: None, end }); }
            LOOP => {
                let (header, end) = (b.create_block(), b.create_block());
                b.ins().jump(header, &none);
                b.switch_to_block(header);
                frames.push(Construct { is_loop: true, header, other: None, end });
            }
            END => {
                let frame = frames.pop().unwrap();
                b.ins().jump(frame.end, &none);
                if let Some(else_block) = frame.other {
                    b.switch_to_block(else_block);
                    b.ins().jump(frame.end, &none);
                }
                b.switch_to_block(frame.end);
            }
            BR => {
                let frame = &frames[frames.len() - 1 - i.a as usize];
                let target = if frame.is_loop { frame.header } else { frame.end };
                b.ins().jump(target, &none);
                fresh!();
            }
            BRIF => {
                let frame = &frames[frames.len() - 1 - i.a as usize];
                let target = if frame.is_loop { frame.header } else { frame.end };
                let next = b.create_block();
                let condition = g!(i.b);
                b.ins().brif(condition, target, &none, next, &none);
                b.switch_to_block(next);
            }
            RET => { b.ins().jump(exit, &none); fresh!(); }
            EXIT => {
                // the call is to be run again by something that has the whole function: say so and return
                let yes = b.ins().iconst(types::I8, 1);
                b.ins().store(MemFlagsData::trusted(), yes, left, 0);
                let nothing = b.ins().f64const(0.0);
                b.ins().return_(&[nothing]);
                fresh!();
            }
            TRAP => { let code = b.ins().f64const(i.a as f64); hostcall!(TRAP, &[code]); }
            SINCOS => {
                let x = f!(i.c);
                let slot = *sincos_slot.get_or_insert_with(|| b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3)));
                let cos_ptr = b.ins().stack_addr(pointer, slot, 0);
                let sin = hostcall!(SINCOS, &[x, cos_ptr])[0];
                let cos = b.ins().stack_load(pointer, types::F64, slot, 0);
                fv[i.a as usize].set(&mut b, sin);
                fv[i.b as usize].set(&mut b, cos);
            }
            NOP => {}
            VLOAD => setv!(i.a, b.ins().load(types::F64X2, vector_flags(i.b as usize), bases[i.b as usize], i.c * 8)),
            VSTORE => { let value = w!(i.c); b.ins().store(vector_flags(i.a as usize), value, bases[i.a as usize], i.b * 8); }
            VCONST => {
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&pool[i.b as usize].to_le_bytes());
                bytes[8..].copy_from_slice(&pool[i.c as usize].to_le_bytes());
                let constant = b.func.dfg.constants.insert(codegen::ir::ConstantData::from(&bytes[..]));
                setv!(i.a, b.ins().vconst(types::F64X2, constant))
            }
            VPACK => setv!(i.a, {
                let x = f!(i.b);
                if i.b == i.c { b.ins().splat(types::F64X2, x) } else {
                    let y = f!(i.c);
                    let low = b.ins().scalar_to_vector(types::F64X2, x);
                    b.ins().insertlane(low, y, 1)
                }
            }),
            VEXTRACT => setf!(i.a, { let x = w!(i.b); b.ins().extractlane(x, (i.c & 1) as u8) }),
            VSWAP => setv!(i.a, {
                let x = w!(i.b);
                let mask: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7];
                let mask = b.func.dfg.immediates.push(codegen::ir::ConstantData::from(&mask[..]));
                // a shuffle is of sixteen bytes
                let little = MemFlagsData::new().with_endianness(codegen::ir::Endianness::Little);
                let bytes = b.ins().bitcast(types::I8X16, little.clone(), x);
                let swapped = b.ins().shuffle(bytes, bytes, mask);
                b.ins().bitcast(types::F64X2, little, swapped)
            }),
            VADD => setv!(i.a, { let (x, y) = (w!(i.b), w!(i.c)); b.ins().fadd(x, y) }),
            VSUB => setv!(i.a, { let (x, y) = (w!(i.b), w!(i.c)); b.ins().fsub(x, y) }),
            VMUL => setv!(i.a, { let (x, y) = (w!(i.b), w!(i.c)); b.ins().fmul(x, y) }),
            VDIV => setv!(i.a, { let (x, y) = (w!(i.b), w!(i.c)); b.ins().fdiv(x, y) }),
            // per lane y < x ? y : x and x < y ? y : x, as MIN and MAX
            VMIN | VMAX => setv!(i.a, {
                let (x, y) = (w!(i.b), w!(i.c));
                let less = if i.op as i64 == VMIN { b.ins().fcmp(FloatCC::LessThan, y, x) } else { b.ins().fcmp(FloatCC::LessThan, x, y) };
                let mask = b.ins().bitcast(types::F64X2, MemFlagsData::new().with_endianness(codegen::ir::Endianness::Little), less);
                b.ins().bitselect(mask, y, x)
            }),
            VNEG => setv!(i.a, { let x = w!(i.b); b.ins().fneg(x) }),
            VABS => setv!(i.a, { let x = w!(i.b); b.ins().fabs(x) }),
            VSQRT => setv!(i.a, { let x = w!(i.b); b.ins().sqrt(x) }),
            VSELECT => setv!(i.a, { let (c, x, y) = (g!(i.b), w!(i.c), w!(i.d)); b.ins().select(c, x, y) }),
            other => panic!("unknown instruction {other}"),
        }
    }
    b.ins().jump(exit, &none);
    b.switch_to_block(exit);
    let result = match function.ret_kind {
        1 => f!(function.ret),
        2 => { let x = g!(function.ret); let wide = b.ins().uextend(types::I32, x); b.ins().fcvt_from_sint(types::F64, wide) }
        _ => b.ins().f64const(0.0),
    };
    b.ins().return_(&[result]);
    b.seal_all_blocks();
    b.finalize(shared.isa.frontend_config());
}
