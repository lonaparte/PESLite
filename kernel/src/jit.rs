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
use crate::keep::{self, Kept, Piece};
use crate::model::{Function, Model};
use crate::ops::*;
use crate::tier::{self, Code, Rates};
use crate::twin::{self, Twins};
use cranelift::codegen::control::ControlPlane;
use cranelift::codegen::ir::{AliasRegionData, BlockArg, ExtFuncData, ExternalName, FuncRef, MemFlagsData, UserExternalName};
use cranelift::codegen::isa::OwnedTargetIsa;
use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, ModuleReloc, ModuleRelocTarget, default_libcall_names};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Instant;

/// Compiled code: the three memory spaces, the time, where to say (with a 1) that the call came
/// to a part the code does not have and is to be run again, and what the function called gives
/// the code it shares with its class (`Twins::cells`).
type Compiled = unsafe extern "C" fn(*mut f64, *mut f64, *mut f64, f64, *mut u8, *const u64) -> f64;

// The math compiled code calls: per function its name, the instruction, and the function as the
// code calls it. (The interpreter names the same functions in its own dispatch, and the browser's
// kernel exports them by name, `capi`: each list is in the form its user needs, a function, an
// arm, an exported symbol, and so there are three.)
macro_rules! host1 { ($($name:ident $op:ident $f:path),*) => { [$({ extern "C" fn call(x: f64) -> f64 { $f(x) } (stringify!($name), $op, call as extern "C" fn(f64) -> f64) }),*] }; }
macro_rules! host2 { ($($name:ident $op:ident $f:path),*) => { [$({ extern "C" fn call(x: f64, y: f64) -> f64 { $f(x, y) } (stringify!($name), $op, call as extern "C" fn(f64, f64) -> f64) }),*] }; }
const HOST1: [(&str, i64, extern "C" fn(f64) -> f64); 13] = host1!(sin SIN libm::sin, cos COS libm::cos, tan TAN libm::tan, exp EXP libm::exp, expm1 EXPM1 libm::expm1, log LOG libm::log,
    atan ATAN libm::atan, asin ASIN libm::asin, acos ACOS libm::acos, sinh SINH libm::sinh, cosh COSH libm::cosh, tanh TANH libm::tanh, log10 LOG10 libm::log10);
const HOST2: [(&str, i64, extern "C" fn(f64, f64) -> f64); 5] = host2!(atan2 ATAN2 libm::atan2, pow POW libm::pow, hypot HYPOT libm::hypot, fmod FMOD libm::fmod,
    remainder REMAINDER libm::remainder);
// (the cosine through a pointer: how two numbers are returned differs between platforms)
unsafe extern "C" fn h_sincos(x: f64, cosine: *mut f64) -> f64 {
    let (s, c) = libm::sincos(x);
    unsafe { *cosine = c; }
    s
}
/// A TRAP: the code says where it stopped in what it was handed (`Leave`) and returns at once; the
/// caller, who knows the function, ends the run with what the model says there (`Handle::stopped`).
extern "C" fn h_trap(code: f64, leave: *mut Leave) -> f64 {
    unsafe { *leave = Leave { left: STOPPED, stop: Stop::Trap(code as i32) }; }
    0.0
}

/// An index outside its table (`length` long; `index` the register): as a TRAP.
extern "C" fn h_outside(index: f64, length: f64, leave: *mut Leave) -> f64 {
    unsafe { *leave = Leave { left: STOPPED, stop: Stop::Outside(index, length as i32) }; }
    0.0
}

/// What compiled code is handed besides its memory: a byte it sets where it comes to a part it does
/// not have (1, an exit) or stops (`STOPPED`), and where it stopped.
#[repr(C)]
struct Leave { left: u8, stop: Stop }

/// Where compiled code stopped the model.
#[derive(Clone, Copy)]
enum Stop { Trap(i32), Outside(f64, i32) }

/// `Leave::left` where the code stopped the model.
const STOPPED: u8 = 2;

/// Where the predictive routine is among the functions compiled code calls, after the instructions', and the
/// switch-schedule routine after it.
const PREDICTIVE: usize = NAMES.len();
const SCHEDULE: usize = NAMES.len() + 1;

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
    /// Its code was given by a tool (`Shared::fix`) and stays, whatever its class comes to.
    fixed: AtomicBool,
    /// Its present code as the compiler made it, for the next run (`Jit::keep`), where code is kept.
    piece: Mutex<Option<Piece>>,
}

/// The functions asked for, for the compiling threads.
struct Queue {
    model: Arc<Model>,
    /// The derivative (see `first`), or the lead of its class: only the lead of a class is asked
    /// for, and stands for all of it.
    derivative: usize,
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
    /// Before the compiler's speed is known it is one function only (`tier::unpriced`), and the
    /// others are decided on when its code has told the speed.
    fn first(&self, waiting: &mut Waiting) -> Option<usize> {
        let total = |at: &usize| self.tiers[waiting.functions[*at]].total.load(Ordering::Relaxed);
        let places = (0..waiting.functions.len()).rev();
        let at = match waiting.unpriced {
            None => places.max_by_key(|at| (total(at), std::cmp::Reverse(self.model.functions[waiting.functions[*at]].code.len())))?,
            Some(false) => {
                let first = tier::unpriced(self.model.n_state > 0, self.derivative, waiting.functions.iter().map(|&fid| (fid, self.tiers[fid].calls.load(Ordering::Relaxed))))?;
                waiting.functions.iter().position(|&fid| fid == first)?
            }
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

/// What a call of a function reads: where its code is, and the cells it gives the code it
/// shares with its class (`Twins::cells`). Side by side, so that a call reads one place.
struct Entry {
    code: AtomicPtr<u8>,
    cells: *const u64,
}

// the cells are those of `Shared::twins`, which nothing changes while the code lives
unsafe impl Send for Entry {}
unsafe impl Sync for Entry {}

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
    /// instructions the interpreter of the thread that asks has run, for want of code
    pub interpreted: u64,
}

/// The compiled code of one model and what makes more of it, shared by the threads that run the
/// model and those that compile.
struct Shared {
    /// The model: the compiling threads read its functions, and the code its constants, where they are.
    model: Arc<Model>,
    isa: OwnedTargetIsa,
    /// per opcode: the host function it calls; then the kernel's routines (`PREDICTIVE`, `SCHEDULE`)
    host: Vec<Option<(FuncId, Signature)>>,
    signature: Signature,
    /// Which functions share their code (`twin`). The tier, the queue and the decisions are those
    /// of a class's lead; every member has the code, and is interpreted as itself.
    twins: Twins,
    /// Owns the machine code. None once it has been given back.
    module: Mutex<Option<JITModule>>,
    /// Per function: its present code, null while there is none, and what a call gives it.
    /// Replaced code stays in memory, another thread may be in it.
    code: Box<[Entry]>,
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
    /// The longest function compiled so far, in instructions given: as far as the speed is known to hold.
    longest: AtomicU64,
    /// The same of the runs that made the code this one began with (`Kept::price`): code that is
    /// there has been paid for, and what it cost is what compiling costs.
    earlier: [u64; 2],
    /// Code is kept for the next run: with this sum of what it depends on besides the function
    /// it is made from (`context`). None: nothing is kept.
    keeps: Option<[u64; 2]>,
    /// Functions called once while nothing had been compiled, and so nothing was known of the
    /// compiler's speed: they are asked for when the first code is there. None from then on.
    held: Mutex<Option<Vec<usize>>>,
    /// The functions the optimizer's passes were run on whole, as they left them: what a
    /// prepared copy of the model keeps in place of its own (`Jit::kept`).
    made: Mutex<Vec<(usize, Function)>>,
    /// and the sum of each as it was given (`Model::origins`)
    origins: Mutex<Vec<(usize, [u64; 2])>>,
    // for `Stats`
    compilations: AtomicU64,
    /// PESK_TIER_TEST=seed, a test of the exits: every function is looked at after every
    /// interpreted call and compiled with parts left out at random, so that calls leave their
    /// code all the time and at all places.
    test: Option<u64>,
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

    fn rates(&self, own: bool) -> Rates {
        let per = |nanos: &AtomicU64, count: &AtomicU64| nanos.load(Ordering::Relaxed) as f64 / count.load(Ordering::Relaxed).max(1) as f64;
        let [nanos, compiled] = self.price();
        Rates {
            pace: per(&self.interpret_nanos, &self.interpreted),
            price: (compiled > 0).then(|| nanos as f64 / compiled as f64),
            elapsed: self.since.elapsed().as_nanos() as f64,
            longest: self.longest.load(Ordering::Relaxed) as usize,
            own,
        }
    }

    /// What compiling has cost: nanoseconds, and the instructions given; in this run and those
    /// whose code it began with.
    fn price(&self) -> [u64; 2] {
        [self.earlier[0] + self.compile_nanos.load(Ordering::Relaxed), self.earlier[1] + self.compiled.load(Ordering::Relaxed)]
    }

    /// Function `fid` has been called for the first time: it is asked for, in case all of it is
    /// cheap enough to compile on the strength of that (`tier::decide`).
    fn used(&self, fid: usize) {
        let fid = self.twins.lead(fid);
        if let Some(held) = &mut *self.held.lock().unwrap() { return held.push(fid); }
        self.queue.ask(fid);
    }

    /// `ran` instructions were interpreted for function `fid`, by `interp`, for want of code.
    /// When that has come to enough, the function is asked for, with what `interp` has reached.
    fn interpreted(&self, fid: usize, ran: u64, interp: &mut Interp) {
        let fid = self.twins.lead(fid);
        let tier = &self.tiers[fid];
        let lost = tier.lost.fetch_add(ran, Ordering::Relaxed) + ran;
        tier.total.fetch_add(ran, Ordering::Relaxed);
        tier.calls.fetch_add(1, Ordering::Relaxed);
        if lost < tier.next.load(Ordering::Relaxed) || tier.state.load(Ordering::Relaxed) != IDLE { return; }
        // what `interp` has reached of every member of the class: their instructions are the form's, one for one
        tier.windows.lock().unwrap().extend(self.twins.members(fid).iter().map(|&member| interp.take(member)).filter(|window| !window.is_empty()));
        self.queue.ask(fid);
    }

    /// Answer a request for function `fid`, which the caller has taken from the queue: compile
    /// what `tier::decide` says, if anything, and make that the function's code. `own`: the caller
    /// is a thread that runs the model, and does this instead.
    fn build(&self, fid: usize, own: bool, scratch: &mut Scratch) {
        self.decide(fid, own, scratch);
        self.queue.done(self.price()[1] > 0);
    }

    fn decide(&self, fid: usize, own: bool, scratch: &mut Scratch) {
        let started = Instant::now();
        // (of a class, its form)
        let (function, tier) = (self.twins.function(&self.model, fid), &self.tiers[fid]);
        let windows = std::mem::take(&mut *tier.windows.lock().unwrap());
        let lost = tier.lost.load(Ordering::Relaxed);
        let rates = self.rates(own);
        // (and, where code is kept, the parts it is cut down to)
        let (code, parts) = {
            let mut kept = tier.kept.lock().unwrap();
            let stress = self.test.map(|seed| seed ^ (self.compilations.load(Ordering::Relaxed) << 32) ^ fid as u64);
            let (code, reached) = tier::look(function, fid == self.model.entry.init, &mut kept, &windows, [lost, tier.total.load(Ordering::Relaxed)], &rates, || tier.looked.swap(true, Ordering::Relaxed), stress);
            let parts = (self.keeps.is_some() && (stress.is_some() || matches!(code, Some(Code::Parts(_))))).then(|| keep::marks(reached.as_ref().unwrap_or(&kept)));
            (code, parts)
        };
        let (settled, again, next) = tier::after(code.as_ref(), lost, self.test.is_some());
        if again { tier.lost.store(0, Ordering::Relaxed); }
        if !settled { tier.next.store(next, Ordering::Relaxed); }
        match &code {
            None => {}
            Some(Code::Whole) => self.install(fid, function, true, started, scratch, Some(None)),
            Some(Code::Parts(short)) => self.install(fid, short, true, started, scratch, Some(parts)),
        }
        tier.state.store(if settled { SETTLED } else { IDLE }, Ordering::Release);
        // what was compiled before the price was known gets its first look now that it is
        if rates.price.is_none() && self.test.is_none() { self.queue.ask(fid); }
    }

    /// The sum under which code made from `function` for the model's function `fid` is kept. Of a
    /// function that a prepared copy has made in place of the model's own, it is the sum of that
    /// own function (`Model::origins`): the run that made it kept its code under that, and the
    /// code of the two is the same.
    fn given(&self, fid: usize, function: &Function, bases: &[u8]) -> [u64; 2] {
        if function.made && std::ptr::eq(function, &self.model.functions[fid]) {
            if let Some((_, origin)) = self.model.origins.iter().find(|origin| origin.0 == fid) { return *origin; }
        }
        keep::given(function, bases)
    }

    /// Compile `function` and make the result the present code of the model's function `fid`; with
    /// `shared`, of every function of `fid`'s class, whose form `function` is (of). `started`: when
    /// the work on it began. `parts`: for keeping the code, the parts of the function or form that
    /// `function` is cut down to, None inside if it is all of it; None: this code is not for keeping.
    fn install(&self, fid: usize, function: &Function, shared: bool, started: Instant, (context, function_context): &mut Scratch, parts: Option<Option<Vec<u32>>>) {
        let (bases, members) = if shared { (self.twins.bases(fid), self.twins.members(fid)) } else { (&[][..], std::slice::from_ref(&fid)) };
        // what the code is made from, before anything is done to it: a later run asks for the same
        let sum = parts.as_ref().filter(|_| self.keeps.is_some()).map(|_| self.given(fid, function, bases));
        // the passes that were left for now run on what is compiled, as part of compiling it
        let given = function.code.len();
        // (the model's own function, whole and for itself: what the passes make of it is worth keeping)
        let own = std::ptr::eq(function, &self.model.functions[fid]);
        let origin = (own && !function.made).then(|| sum.unwrap_or_else(|| keep::given(function, bases)));
        let ready = crate::opt::ready(&self.model, function);
        let function = &*ready;
        let name = &function.name;
        context.clear();
        context.func.signature = self.signature.clone();
        lower(self, function, bases, &mut context.func, function_context);
        if let Err(error) = context.compile(&*self.isa, &mut ControlPlane::default()) { panic!("{name}: {:?}", error.inner); }
        let compiled = context.compiled_code().expect("compiled");
        let bytes = compiled.code_buffer();
        let (code, relocations) = {
            let mut module = self.module.lock().unwrap();
            let module = module.as_mut().expect("the module, for as long as code is made");
            let id = module.declare_anonymous_function(&self.signature).unwrap();
            let relocations: Vec<ModuleReloc> = compiled.buffer.relocs().iter().map(|reloc| ModuleReloc::from_mach_reloc(reloc, &context.func, id)).collect();
            module.define_function_bytes(id, compiled.buffer.min_alignment as u64, bytes, &relocations).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            module.finalize_definitions().unwrap();
            (module.get_finalized_function(id), relocations)
        };
        if let (Some(sum), Some(parts)) = (sum, parts) {
            // Kept if every address the code needs is one this knows how to say again: that of a
            // host function, all eight bytes of it. Other code is made again by every run.
            let calls: Option<Vec<(u32, u32)>> = relocations.iter().map(|reloc| match (reloc.kind, &reloc.name, reloc.addend) {
                (codegen::binemit::Reloc::Abs8, &ModuleRelocTarget::User { namespace: 0, index }, 0) => {
                    self.host.iter().position(|host| host.as_ref().is_some_and(|(id, _)| id.as_u32() == index)).map(|op| (reloc.offset, op as u32))
                }
                _ => None,
            }).collect();
            *self.tiers[fid].piece.lock().unwrap() = calls.map(|calls| Piece { fid: fid as u32, sum, parts, alignment: compiled.buffer.min_alignment, bytes: bytes.to_vec(), calls });
        }
        let cost = started.elapsed().as_nanos() as u64;
        if let (true, std::borrow::Cow::Owned(made)) = (own, &ready) {
            self.made.lock().unwrap().push((fid, made.clone()));
            if let Some(origin) = origin { self.origins.lock().unwrap().push((fid, origin)); }
        }
        // for every member, unless a tool gave it code of its own
        for &member in members {
            if !shared || !self.tiers[member].fixed.load(Ordering::Relaxed) { self.code[member].code.store(code as *mut u8, Ordering::Release); }
        }
        self.compilations.fetch_add(1, Ordering::Relaxed);
        self.compile_nanos.fetch_add(cost, Ordering::Relaxed);
        // the compiler's speed is known from here on: now the functions that waited for that
        self.longest.fetch_max(given as u64, Ordering::Relaxed);
        if self.compiled.fetch_add(given as u64, Ordering::Relaxed) == 0 {
            let held = self.held.lock().unwrap().take();
            for fid in held.into_iter().flatten() { self.queue.ask(fid); }
        }
    }

    /// Begin with the code an earlier run kept: put every piece in place as the present code of
    /// its function or class, with the parts it has as what the run has reached of it, so that
    /// this run goes on where that one stopped. A piece for a function or parts that are not there
    /// means the file is of something else, and none of it is used. A piece made from another form
    /// of its function than this run would compile is left out, and that function compiled as
    /// usual: the run that kept it compiled parts of the function before its passes, and the
    /// prepared copy this run began with holds the function after them. How many pieces are used.
    fn begin(&mut self, kept: Kept) -> Result<usize, &'static str> {
        let model = self.model.clone();
        // what each piece was made from, as this run would make it
        let mut given = Vec::new();
        let mut seen = vec![false; model.functions.len()];
        for piece in &kept.pieces {
            let fid = piece.fid as usize;
            if fid >= seen.len() || self.twins.lead(fid) != fid || std::mem::replace(&mut seen[fid], true) { return Err("kept code for a function that is not there"); }
            let form = self.twins.function(&model, fid);
            let (function, reached) = match &piece.parts {
                None => (std::borrow::Cow::Borrowed(form), Vec::new()),
                Some(marks) => {
                    // (a record has a place for every instruction and one for the function's end)
                    let reached = keep::record(marks, form.code.len() + 1).ok_or("kept code for parts that are not the function's")?;
                    (std::borrow::Cow::Owned(tier::cut(form, &reached)), reached)
                }
            };
            if piece.calls.iter().any(|&(_, op)| self.host.get(op as usize).is_none_or(|host| host.is_none())) { return Err("kept code that calls what is not there"); }
            let same = self.given(fid, &function, self.twins.bases(fid)) == piece.sum;
            given.push(same.then_some((fid, function, reached)));
        }
        let had = kept.pieces.len();
        let (pieces, given): (Vec<Piece>, Vec<_>) = kept.pieces.into_iter().zip(given).filter_map(|(piece, given)| Some((piece, given?))).unzip();
        if pieces.is_empty() && had > 0 { return Err("kept code for another function"); }
        // PESK_KEEP_TEST, a test of what the file's name and sums stand for: every piece is
        // compiled as well, and must be the kept one byte for byte.
        if std::env::var("PESK_KEEP_TEST").is_ok() {
            let mut scratch = scratch();
            for (piece, (fid, function, _)) in pieces.iter().zip(&given) {
                self.install(*fid, function, true, Instant::now(), &mut scratch, Some(piece.parts.clone()));
                let made = self.tiers[*fid].piece.lock().unwrap().take();
                assert!(made.as_ref() == Some(piece), "{}: the kept code is not what compiling gives now", function.name);
            }
            (self.compilations, self.compile_nanos, self.compiled) = Default::default();
        }
        let module = self.module.get_mut().unwrap().as_mut().expect("the module");
        let ids: Vec<FuncId> = pieces.iter().map(|piece| {
            let id = module.declare_anonymous_function(&self.signature).unwrap();
            let relocations: Vec<ModuleReloc> = piece.calls.iter().map(|&(offset, op)| {
                let (host, _) = self.host[op as usize].as_ref().expect("checked");
                ModuleReloc { offset, kind: codegen::binemit::Reloc::Abs8, name: ModuleRelocTarget::User { namespace: 0, index: host.as_u32() }, addend: 0 }
            }).collect();
            module.define_function_bytes(id, piece.alignment as u64, &piece.bytes, &relocations).expect("kept code put in place");
            id
        }).collect();
        module.finalize_definitions().unwrap();
        let count = pieces.len();
        for ((piece, id), (fid, function, reached)) in pieces.into_iter().zip(ids).zip(given) {
            let code = module.get_finalized_function(id);
            for &member in self.twins.members(fid) { self.code[member].code.store(code as *mut u8, Ordering::Release); }
            let tier = &self.tiers[fid];
            // as `decide` leaves a function it has made this code for
            tier.state.store(if function.code.iter().any(|i| i.op as i64 == EXIT) { IDLE } else { SETTLED }, Ordering::Release);
            tier.looked.store(true, Ordering::Relaxed);
            *tier.kept.lock().unwrap() = reached;
            *tier.piece.lock().unwrap() = Some(piece);
        }
        // The price of that code is known: nothing waits for a first compilation to tell it.
        if kept.price[1] > 0 {
            self.earlier = kept.price;
            *self.held.get_mut().unwrap() = None;
            self.queue.waiting.lock().unwrap().unpriced = None;
        }
        Ok(count)
    }

    /// Make `function` the code of the model's function `fid` now, on this thread, and keep it
    /// whatever the run shows. With `shared`, for all of `fid`'s class, whose lead `fid` is and
    /// whose form `function` is (of); else a function in a class is taken out of what its class
    /// is given, and the class goes on for the others.
    fn fix(&self, fid: usize, function: &Function, shared: bool, scratch: &mut Scratch) {
        if shared || self.twins.class(fid).is_none() { self.tiers[fid].state.store(SETTLED, Ordering::Release); } else { self.tiers[fid].fixed.store(true, Ordering::Release); }
        self.install(fid, function, shared, Instant::now(), scratch, None);
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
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
        shared.build(fid, false, &mut scratch);
        queue.busy.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A model's compiled code with one thread's view of it (see `Handle`).
pub struct Jit {
    shared: Arc<Shared>,
    own: Handle,
    /// what making this took: with `new` next to nothing, with `whole` the compiling
    pub compile_ms: f64,
    /// With how many pieces of kept code the run began (`with`), or why with none.
    pub began: Result<usize, &'static str>,
}

// a `&Jit` only makes handles and reads counts, from the shared part
unsafe impl Sync for Jit {}

/// The compiler for this machine as every `Jit` sets it up.
fn host() -> &'static OwnedTargetIsa {
    static HOST: std::sync::OnceLock<OwnedTargetIsa> = std::sync::OnceLock::new();
    HOST.get_or_init(|| {
        let mut flags = settings::builder();
        flags.set("use_colocated_libcalls", "false").unwrap();
        flags.set("is_pic", "false").unwrap();
        flags.set("opt_level", "speed").unwrap();
        flags.set("enable_verifier", "false").unwrap();
        flags.set("unwind_info", "false").unwrap();
        cranelift_native::builder().expect("host").finish(settings::Flags::new(flags)).unwrap()
    })
}

/// What machine code made here is made by and for, as a name: the compiler's version, the kind of
/// processor and every setting of the compiler, among them the features it found this processor
/// to have. Code is only good where all of that is the same.
pub fn target() -> String {
    use std::hash::Hash;
    let isa = host();
    let mut sum = keep::Sum::new();
    sum.bytes(codegen::VERSION.as_bytes());
    sum.bytes(isa.triple().to_string().as_bytes());
    isa.flags().hash(&mut sum);
    isa.isa_flags_hash_key().hash(&mut sum);
    let [a, b] = sum.done();
    format!("{a:016x}{b:016x}")
}

/// The sum of what code made for `model` depends on besides the function it is made from: the
/// kernel build that makes it, what it is made for (`target`), the constants and the sizes of the
/// predictive problems, which the code has in it, and what the passes that run before the
/// compiler go by.
fn context(model: &Model) -> [u64; 2] {
    let mut sum = keep::Sum::new();
    sum.bytes(crate::model::BUILD.as_bytes());
    sum.bytes(target().as_bytes());
    for constant in &model.pool { sum.word(constant.to_bits()); }
    for external in &model.externals { sum.bytes(format!("{:?} {:?}", external.predictive, external.schedule).as_bytes()); }
    sum.bytes(format!("{} {:?}", model.pool.len(), model.entry.late).as_bytes());
    sum.done()
}

impl Jit {
    /// Nothing is compiled yet: the run says what will be. The model is shared with the compiling
    /// threads, and so cannot change while this is in use. `since`: when work on the model began
    /// (reading it, say), which is what compiling ahead is measured against.
    pub fn new(model: &Arc<Model>, since: Instant) -> Jit { Jit::with(model, since, None) }

    /// As `new`, in a run that keeps its code for the next (`keep`) and begins with the code that
    /// an earlier run of this model kept, `kept` being that file's bytes (none if there is no
    /// file). A file that fails any check is not used: the run then makes its code as if there
    /// had been none, and `began` says why.
    pub fn with(model: &Arc<Model>, since: Instant, kept: Option<&[u8]>) -> Jit {
        let started = Instant::now();
        let isa = host().clone();
        let keeps = kept.map(|_| context(model));
        let mut builder = JITBuilder::with_isa(isa.clone(), default_libcall_names());
        for (name, _, f) in HOST1 { builder.symbol(format!("pesk_{name}"), f as *const u8); }
        for (name, _, f) in HOST2 { builder.symbol(format!("pesk_{name}"), f as *const u8); }
        builder.symbol("pesk_trap", h_trap as *const u8);
        builder.symbol("pesk_outside", h_outside as *const u8);
        builder.symbol("pesk_sincos", h_sincos as *const u8);
        builder.symbol("pesk_call", crate::host::call as *const u8);
        builder.symbol("pesk_predictive", crate::predict::call as *const u8);
        builder.symbol("pesk_schedule", crate::schedule::call as *const u8);
        let mut module = JITModule::new(builder);
        let mut sig1 = module.make_signature();
        sig1.params.push(AbiParam::new(types::F64));
        sig1.returns.push(AbiParam::new(types::F64));
        let mut sig2 = sig1.clone();
        sig2.params.push(AbiParam::new(types::F64));
        let mut sig_pair = sig1.clone();
        sig_pair.params.push(AbiParam::new(isa.pointer_type()));
        // (a TRAP's code and what the function was handed: `h_trap`)
        let sig_trap = sig_pair.clone();
        // (an index, its table's length and what the function was handed: `h_outside`)
        let mut sig_outside = sig2.clone();
        sig_outside.params.push(AbiParam::new(isa.pointer_type()));
        // the host's function: which, the time, the first place and how many (`host::call`)
        let mut sig_call = module.make_signature();
        sig_call.params.extend([AbiParam::new(types::I64), AbiParam::new(types::F64), AbiParam::new(isa.pointer_type()), AbiParam::new(types::I64)]);
        // the kernel's predictive routine: the problem's sizes and the first place (`predict::call`)
        let mut sig_predictive = module.make_signature();
        sig_predictive.params.extend([AbiParam::new(isa.pointer_type()); 7]);
        // the kernel's switch-schedule routine: the schedule's sizes and the first place (`schedule::call`)
        let mut sig_schedule = module.make_signature();
        sig_schedule.params.extend([AbiParam::new(isa.pointer_type()); 5]);
        let mut host: Vec<Option<(FuncId, Signature)>> = vec![None; SCHEDULE + 1];
        let mut declare = |op: i64, name: &str, signature: &Signature| {
            host[op as usize] = Some((module.declare_function(&format!("pesk_{name}"), Linkage::Import, signature).unwrap(), signature.clone()));
        };
        for (name, op, _) in HOST1 { declare(op, name, &sig1); }
        for (name, op, _) in HOST2 { declare(op, name, &sig2); }
        declare(TRAP, "trap", &sig_trap);
        declare(LOADX, "outside", &sig_outside);
        declare(SINCOS, "sincos", &sig_pair);
        declare(CALL, "call", &sig_call);
        declare(PREDICTIVE as i64, "predictive", &sig_predictive);
        declare(SCHEDULE as i64, "schedule", &sig_schedule);
        let mut signature = module.make_signature();
        for _ in 0..3 { signature.params.push(AbiParam::new(isa.pointer_type())); }
        signature.params.push(AbiParam::new(types::F64));
        signature.params.push(AbiParam::new(isa.pointer_type()));
        signature.params.push(AbiParam::new(isa.pointer_type()));
        signature.returns.push(AbiParam::new(types::F64));
        let count = model.functions.len();
        // (PESK_TWINS=0: every function for itself, to measure against)
        let twins = if std::env::var("PESK_TWINS").is_ok_and(|v| v == "0") { Twins::none(model) } else { twin::find(model) };
        let derivative = twins.lead(model.entry.evaluate);
        let tiers: Arc<[Tier]> = (0..count).map(|_| Tier::default()).collect();
        // Of the threads this may use, one runs the model; the others compile. There is one of
        // those even if only one thread is allowed: it works while the run would stand still.
        let threads = (crate::par::threads() - 1).max(1);
        let queue = Arc::new(Queue { model: model.clone(), derivative, tiers: tiers.clone(), waiting: Mutex::new(Waiting { functions: Vec::new(), closed: false, unpriced: Some(false) }), more: Condvar::new(), threads, busy: AtomicUsize::new(0) });
        let code = (0..count).map(|fid| Entry { code: AtomicPtr::default(), cells: twins.cells(fid) }).collect();
        let mut shared = Shared {
            model: model.clone(), isa, host, signature, twins, module: Mutex::new(Some(module)),
            code, tiers, queue, since,
            interpret_nanos: AtomicU64::new(0), interpreted: AtomicU64::new(0), compile_nanos: AtomicU64::new(0), compiled: AtomicU64::new(0), longest: AtomicU64::new(0),
            earlier: [0; 2], keeps,
            held: Mutex::new(Some(Vec::new())), made: Mutex::new(Vec::new()), origins: Mutex::new(Vec::new()), compilations: AtomicU64::new(0),
            test: std::env::var("PESK_TIER_TEST").ok().map(|seed| seed.parse().expect("PESK_TIER_TEST: a number")),
        };
        let began = match (kept, shared.keeps) {
            (Some(bytes), Some(context)) if !bytes.is_empty() => Kept::read(bytes, context).and_then(|kept| shared.begin(kept)),
            _ => Err("there is no code from an earlier run"),
        };
        let shared = Arc::new(shared);
        for _ in 0..threads {
            let (queue, shared) = (shared.queue.clone(), Arc::downgrade(&shared));
            std::thread::spawn(move || compiling(queue, shared));
        }
        let own = Handle::new(&shared);
        Jit { shared, own, compile_ms: started.elapsed().as_secs_f64() * 1e3, began }
    }

    /// The code to keep for the next run of this model, as a file's bytes for `with`: every
    /// function's present code. None if there is nothing the file this run began with does not
    /// have, or if this run keeps no code.
    pub fn keep(&self) -> Option<Vec<u8>> {
        let shared = &self.shared;
        let context = shared.keeps.filter(|_| shared.compilations.load(Ordering::Relaxed) > 0)?;
        let pieces = shared.tiers.iter().filter_map(|tier| tier.piece.lock().unwrap().clone()).collect();
        Some(Kept { price: shared.price(), pieces }.write(context))
    }

    /// As `new`, with the given functions compiled whole before anything runs, and kept so: for
    /// tools that measure or test the compiled code of particular functions.
    pub fn whole(model: &Arc<Model>, functions: &[usize]) -> Jit {
        let started = Instant::now();
        let mut jit = Jit::new(model, started);
        let shared = &jit.shared;
        crate::par::map(functions.iter(), scratch, |scratch, &fid| shared.fix(fid, &model.functions[fid], false, scratch));
        jit.compile_ms = started.elapsed().as_secs_f64() * 1e3;
        jit
    }

    /// Make `function` (the model's function `fid` cut down, see `tier::cut`) that function's code
    /// and keep it: for tests of exits.
    pub fn fix(&self, fid: usize, function: &Function) { self.shared.fix(fid, function, false, &mut scratch()); }

    /// Make `function` (the form of the class `fid` is in, or that form cut down; see
    /// `twin::Twins::function`) the code of every function of the class and keep it: for tests of
    /// shared code.
    pub fn share(&self, fid: usize, function: &Function) { self.shared.fix(self.shared.twins.lead(fid), function, true, &mut scratch()); }

    /// Another thread's view of the same code.
    pub fn handle(&self) -> Handle { Handle::new(&self.shared) }

    /// What this run adds to the model for a prepared copy of it: the functions the passes were
    /// run on whole.
    pub fn kept(&self) -> crate::model::Kept {
        crate::model::Kept { made: self.shared.made.lock().unwrap().clone(), origins: self.shared.origins.lock().unwrap().clone(), functions: None }
    }

    pub fn stats(&self) -> Stats {
        let shared = &self.shared;
        Stats {
            functions: shared.code.iter().filter(|entry| !entry.code.load(Ordering::Relaxed).is_null()).count(),
            compilations: shared.compilations.load(Ordering::Relaxed), instructions: shared.compiled.load(Ordering::Relaxed),
            exits: shared.tiers.iter().map(|tier| tier.exits.load(Ordering::Relaxed)).sum(), compile_ms: shared.compile_nanos.load(Ordering::Relaxed) as f64 / 1e6,
            interpreted: self.own.interp.ran,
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
    left: Leave,
    /// for compiling on this thread, once that happens
    scratch: Option<Box<Scratch>>,
}

impl Handle {
    fn new(shared: &Arc<Shared>) -> Handle {
        let left = Leave { left: 0, stop: Stop::Trap(0) };
        Handle { shared: shared.clone(), interp: Interp::new(&shared.model), called: vec![false; shared.model.functions.len()], left, scratch: None }
    }

    /// A call of a function that has no code for it: none at all, or none for where the call went.
    #[inline(never)]
    fn interpret(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        let Handle { shared, interp, called, left, scratch: own } = self;
        let (tier, queue) = (&shared.tiers[shared.twins.lead(fid)], &shared.queue);
        // Functions wait and every compiling thread is busy: do the work for one of them here,
        // rather than interpret what waits for it, and use what comes of it if it is for this one.
        if let Some(other) = queue.overflow() {
            shared.build(other, true, own.get_or_insert_with(|| Box::new(scratch())));
            let entry = &shared.code[fid];
            let code = entry.code.load(Ordering::Acquire);
            if !code.is_null() {
                let value = unsafe { std::mem::transmute::<*mut u8, Compiled>(code)(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t, &mut left.left, entry.cells) };
                match std::mem::take(&mut left.left) {
                    0 => return value,
                    STOPPED => return stopped(model, fid, left.stop),
                    _ => { tier.exits.fetch_add(1, Ordering::Relaxed); }
                }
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


impl Handle {
    /// A call that left its code by an exit: counted, and run again by the interpreter; or that stopped the model.
    #[cold]
    #[inline(never)]
    fn again(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        if std::mem::take(&mut self.left.left) == STOPPED { return stopped(model, fid, self.left.stop); }
        self.shared.tiers[self.shared.twins.lead(fid)].exits.fetch_add(1, Ordering::Relaxed);
        self.interpret(model, fid, t, slots, y, out)
    }
}

/// The run ends where compiled code of function `fid` stopped the model, with what the interpreter
/// says there.
#[cold]
fn stopped(model: &Model, fid: usize, stop: Stop) -> f64 {
    let name = &model.functions[fid].name;
    match stop {
        Stop::Trap(code) => { let (place, what) = model.stop(name, code); crate::host::fail(format!("{place}: {what}")) }
        Stop::Outside(index, length) => crate::host::outside(name, index, length),
    }
    0.0
}

impl crate::sim::Exec for Handle {
    // Always in line: this is the read of the function's present code, the call and the look at
    // one byte that the loop pays for every call of a model function. Left to the compiler's
    // own judgement it was a call of its own once it had the cells to pass, at some thirty
    // instructions a call.
    #[inline(always)]
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        debug_assert!(std::ptr::eq(model, &*self.shared.model), "the model the code is of");
        let entry = &self.shared.code[fid];
        let code = entry.code.load(Ordering::Acquire);
        if code.is_null() { return self.interpret(model, fid, t, slots, y, out); }
        let value = unsafe { std::mem::transmute::<*mut u8, Compiled>(code)(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t, &mut self.left.left, entry.cells) };
        if self.left.left == 0 { return value; }
        self.again(model, fid, t, slots, y, out)
    }
}

impl crate::sim::Exec for Jit {
    #[inline(always)]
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
    for i in &function.code {
        let (op, values) = (i.op as i64, i.operands());
        if op == ELSE || op == END { open[arms.pop().unwrap() as usize] = false; }
        let arm = *arms.last().unwrap();
        // an instruction reads before it assigns, and an IF reads its condition outside its arms
        for &(k, file) in i.reads() {
            let (file, r) = (file as usize, values[k as usize] as usize);
            if assigned[file][r] == NONE { read_first[file][r] = true; } else if !open[assigned[file][r] as usize] { single[file][r] = false; }
        }
        for &(k, file) in i.writes() {
            let (file, r) = (file as usize, values[k as usize] as usize);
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

/// Build `function` for the compiler. `relocated`: the bases it names beyond the three spaces, if
/// it is (of) the form of a class (`twin::Class::bases`).
fn lower(shared: &Shared, function: &Function, relocated: &[u8], func: &mut codegen::ir::Function, function_context: &mut FunctionBuilderContext) {
    let pool = &shared.model.pool;
    let pointer = shared.isa.pointer_type();
    let mut b = FunctionBuilder::new(func, function_context);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let mut bases = vec![b.block_params(entry)[0], b.block_params(entry)[1], b.block_params(entry)[2]];
    let (t, left) = (b.block_params(entry)[3], b.block_params(entry)[4]);
    // the three memory spaces never overlap: tell the optimizer so
    let mut space_flags: Vec<MemFlagsData> = ["slots", "state", "output"].iter().enumerate().map(|(k, name)| {
        let region = b.func.dfg.alias_regions.insert(AliasRegionData { user_id: k as u32, description: (*name).into() });
        MemFlagsData::trusted().with_alias_region(Some(region))
    }).collect();
    // a base beyond the three is a space's start moved by what the call's cells say, and lies in
    // that space; or it is the cells, which nothing writes
    let cells = b.block_params(entry)[5];
    for (k, &space) in relocated.iter().enumerate() {
        if space == twin::CELLS {
            bases.push(cells);
            space_flags.push(MemFlagsData::trusted().with_readonly(true));
        } else {
            let distance = b.ins().load(pointer, MemFlagsData::trusted().with_readonly(true), cells, k as i32 * 8);
            let base = b.ins().iadd(bases[space as usize], distance);
            bases.push(base);
            space_flags.push(space_flags[space as usize].clone());
        }
    }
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
    macro_rules! f { ($i:expr) => { fv[$i as usize].get(&mut b) }; }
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
            CONST => setf!(i.a, b.ins().f64const(pool[i.b as usize])),
            BCONST => setb!(i.a, b.ins().iconst(types::I8, i.b as i64)),
            MOV => setf!(i.a, f!(i.b)),
            BMOV => setb!(i.a, g!(i.b)),
            LOAD => setf!(i.a, b.ins().load(types::F64, flags(i.b as usize), bases[i.b as usize], i.c * 8)),
            STORE => { let value = f!(i.c); b.ins().store(flags(i.a as usize), value, bases[i.a as usize], i.b * 8); }
            LOADX | STOREX => {
                let (space, base, length, index_register) = if i.op as i64 == LOADX { (i.b, i.c, i.d, i.e) } else { (i.a, i.b, i.c, i.d) };
                let index_value = f!(index_register);
                let index = b.ins().fcvt_to_sint_sat(types::I64, index_value);
                let outside = b.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, index, length as i64);
                // outside: a block apart says so and leaves (`h_outside`), as a TRAP does
                let (stop, inside) = (b.create_block(), b.create_block());
                b.set_cold_block(stop);
                b.ins().brif(outside, stop, &none, inside, &none);
                b.switch_to_block(stop);
                let length_value = b.ins().f64const(length as f64);
                hostcall!(LOADX, &[index_value, length_value, left]);
                b.ins().jump(exit, &none);
                b.switch_to_block(inside);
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
            SIN | COS | TAN | EXP | EXPM1 | LOG | ATAN | ASIN | ACOS | SINH | COSH | TANH | LOG10 => setf!(i.a, { let x = f!(i.b); hostcall!(i.op, &[x])[0] }),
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
            TRAP => { let code = b.ins().f64const(i.a as f64); hostcall!(TRAP, &[code, left]); b.ins().jump(exit, &none); fresh!(); }
            // (a call: the compiler takes the memory as changed after it)
            CALL => {
                let places = b.ins().iadd_imm_s(bases[i.b as usize], i.c as i64 * 8);
                let external = &shared.model.externals[i.a as usize];
                match (external.predictive, external.schedule) {
                    (Some(p), _) => {
                        let mut arguments: Vec<Value> = [p.states, p.inputs, p.outputs, p.horizon, p.moves, p.actions].iter().map(|&size| b.ins().iconst(pointer, size as i64)).collect();
                        arguments.push(places);
                        hostcall!(PREDICTIVE, &arguments);
                    }
                    (_, Some(s)) => {
                        let mut arguments: Vec<Value> = [s.modes, s.pulses, s.words, s.groups].iter().map(|&size| b.ins().iconst(pointer, size as i64)).collect();
                        arguments.push(places);
                        hostcall!(SCHEDULE, &arguments);
                    }
                    _ => {
                        let index = b.ins().iconst(types::I64, i.a as i64);
                        let count = b.ins().iconst(types::I64, i.d as i64);
                        hostcall!(CALL, &[index, t, places, count]);
                    }
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Exec;

    /// One call of function 0 from the given slots; everything it leaves behind, as bits.
    fn outcome(exec: &mut dyn Exec, model: &Model, slots: &[f64]) -> Vec<u64> {
        let (mut slots, mut y, mut out) = (slots.to_vec(), vec![0.75, -1.5], vec![9.0; 3]);
        let result = exec.call(model, 0, 0.25, &mut slots, &mut y, &mut out);
        std::iter::once(result).chain(slots).chain(y).chain(out).map(f64::to_bits).collect()
    }

    const INPUTS: [[f64; 4]; 6] = [[1.0, 2.0, 0.0, 3.0], [-3.0, 2.0, 0.0, 0.0], [2.0, 1.0, 0.0, 2.0], [2.0, 1.0, 1.0, 5.0], [0.5, 0.5, 0.0, 1.0], [1.0, 2.0, 0.0, 0.0]];

    fn sample() -> Model {
        let mut model = tier::tests::sample();
        // (the function with the parts as the one that is compiled first)
        model.entry.evaluate = 0;
        model
    }

    /// What a run keeps that has made code for the parts of the sample that `inputs` reach.
    fn kept(model: &Arc<Model>, inputs: &[[f64; 4]]) -> Vec<u8> {
        let jit = Jit::with(model, Instant::now(), Some(&[]));
        assert!(jit.began.is_err() && jit.keep().is_none());
        let mut recorder = Interp::new(model);
        for slots in inputs { outcome(&mut recorder, model, slots); }
        let reached = recorder.record(0);
        jit.shared.install(0, &tier::cut(&model.functions[0], reached), true, Instant::now(), &mut scratch(), Some(Some(keep::marks(reached))));
        jit.keep().expect("code to keep")
    }

    /// Every input gives what the interpreter gives, whatever code the run began with.
    fn right(model: &Arc<Model>, jit: &mut Jit) {
        for _ in 0..3 {
            for slots in &INPUTS { assert_eq!(outcome(jit, model, slots), outcome(&mut Interp::new(model), model, slots), "slots {slots:?}"); }
        }
    }

    /// A run begins with the code another kept, cut down as it was: calls that stay in the parts
    /// it has never see the interpreter, calls to other parts leave it and are right all the same.
    #[test]
    fn a_run_begins_with_kept_code() {
        let model = Arc::new(sample());
        // (two inputs that take the same way: the other arms are not in the code)
        let bytes = kept(&model, &[INPUTS[0], INPUTS[5]]);
        let mut jit = Jit::with(&model, Instant::now(), Some(&bytes));
        assert_eq!(jit.began, Ok(1));
        for slots in [INPUTS[0], INPUTS[5]] { assert_eq!(outcome(&mut jit, &model, &slots), outcome(&mut Interp::new(&model), &model, &slots)); }
        assert_eq!((jit.stats().compilations, jit.stats().exits, jit.own.interp.ran), (0, 0, 0), "nothing was compiled or interpreted");
        assert!(jit.keep().is_none(), "nothing new to keep");
        right(&model, &mut jit);
        assert!(jit.stats().exits > 0, "calls to parts the code does not have left it");
        // and the price of the code came with it: nothing waits for a first compilation
        assert!(jit.shared.rates(false).price.is_some() && jit.shared.held.lock().unwrap().is_none());
    }

    /// Kept code that is not for this model, this function or these parts, or is damaged, is not
    /// used; the run then makes its own.
    #[test]
    fn stale_or_damaged_code_is_refused() {
        let model = Arc::new(sample());
        let bytes = kept(&model, &INPUTS);
        let refused = |model: &Arc<Model>, bytes: &[u8], why: &str| {
            let mut jit = Jit::with(model, Instant::now(), Some(bytes));
            assert_eq!(jit.began, Err(why));
            assert!(jit.stats().functions == 0, "no code is in place");
            right(model, &mut jit);
        };
        // another constant: the code has constants in it
        let mut other = sample();
        other.pool[1] = 2.0;
        refused(&Arc::new(other), &bytes, "the code is for another kernel, processor or model");
        // another instruction in the function
        let mut other = sample();
        other.functions[0].code[7].op = SUB as u8;
        refused(&Arc::new(other), &bytes, "kept code for another function");
        // a bit changed anywhere, the file cut short
        for at in [0, 9, 30, 50, 64, 100, bytes.len() - 1] {
            let mut damaged = bytes.clone();
            damaged[at] ^= 4;
            refused(&model, &damaged, if at < 8 { "not a file of kept code" } else { "the file is damaged" });
        }
        refused(&model, &bytes[..bytes.len() - 8], "the file is damaged");
        // A file with the right sums and the wrong contents (made to deceive, or by a kernel with
        // a fault) is caught only where it does not fit the model:
        let context = context(&model);
        let good = Kept::read(&bytes, context).unwrap();
        let with = |change: &dyn Fn(&mut Piece)| { let mut kept = good.clone(); change(&mut kept.pieces[0]); kept.write(context) };
        refused(&model, &with(&|piece| piece.fid = 1), "kept code for parts that are not the function's");
        refused(&model, &with(&|piece| { piece.fid = 1; piece.parts = None }), "kept code for another function");
        refused(&model, &with(&|piece| piece.fid = 7), "kept code for a function that is not there");
        refused(&model, &with(&|piece| piece.parts = Some(vec![0, 1000])), "kept code for parts that are not the function's");
        refused(&model, &with(&|piece| piece.parts = Some(vec![0])), "kept code for another function");
        refused(&model, &with(&|piece| piece.calls.push((0, ADD as u32))), "kept code that calls what is not there");
        refused(&model, &with(&|piece| piece.calls.push((0, 1 << 20))), "kept code that calls what is not there");
        // a piece made from another form of its function is left out; the others are used
        let mut jit = Jit::with(&model, Instant::now(), Some(&with(&|piece| piece.sum[0] ^= 1)));
        assert_eq!(jit.began, if good.pieces.len() > 1 { Ok(good.pieces.len() - 1) } else { Err("kept code for another function") });
        right(&model, &mut jit);
        let twice = { let mut kept = good.clone(); kept.pieces.push(kept.pieces[0].clone()); kept.write(context) };
        refused(&model, &twice, "kept code for a function that is not there");
        // where it does fit, nothing can tell: other bytes under the same sums would be run
        assert_eq!(Jit::with(&model, Instant::now(), Some(&good.write(context))).began, Ok(1));
    }
}
