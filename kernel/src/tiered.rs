//! The browser's executor: the interpreter, and generated WebAssembly (`wasmgen`) as it pays.

use crate::model::{Function, Model};
use crate::wasmgen::{Cells, Generated, Part, generate};

/// Runs a model's functions in the interpreter and, as the run shows which of them and which parts
/// of them are worth it (`tier::decide`), as generated code: what `jit` does with threads, done
/// with a host that compiles when the run pauses.
///
/// Every function starts in the interpreter, which records where control goes and counts the
/// instructions it runs. A function is asked for when it is first called (all of it may be cheap
/// enough to generate on the strength of that) and whenever the interpreter has done enough for
/// it since; the run then pauses at the next row it records, and the host has every function that
/// waits decided on (`generate`), compiles the module of what was found worth it, and says when
/// that is in place (`bind`). Where a call comes to a part its code does not have, the code says
/// so and the interpreter runs the call again; what it reaches is in the next look at the function.
///
/// Nothing is measured where speed matters: a call of generated code is a read of the function's
/// present code, the call, and for a function that has exits a look at one byte. The interpreter
/// counts its instructions anyway; the host has the clock and gives the times (`tier::Rates`).
pub struct Tiered {
    /// Per function: how it runs at present.
    code: Vec<Code>,
    /// Runs what has no code, and the calls that left their code. Also the plain interpreter for a
    /// host that asks for it.
    pub interp: crate::interp::Interp,
    tiers: Vec<Tier>,
    /// The functions asked for, in the order they were.
    waiting: Vec<usize>,
    /// The functions of the module the host is putting in place, and whether each has exits.
    pending: Vec<(usize, bool)>,
    /// The table index of function 0; function `fid` is at `first + fid`.
    first: u32,
    /// How many functions have been generated, the repeated ones included.
    made: u64,
    /// A test of the exits (`stress`): its seed.
    stress: Option<u64>,
    /// A test of that test: see `tier::Fault`.
    pub fault: crate::tier::Fault,
    /// The functions the optimizer's passes were run on whole, as they left them: what a prepared
    /// copy of the model keeps in place of its own (`kept`).
    prepared: Vec<(usize, Function)>,
    /// Which functions share their code (`twin`). What a function has come to (`Tier`) is kept
    /// with the lead of its class, but for whether it has been called; every member has the code.
    twins: crate::twin::Twins,
}

/// How a function runs.
#[derive(Clone, Copy)]
enum Code {
    /// In the interpreter.
    None,
    /// As generated code without exits: a call stays in it, and nothing is asked after it.
    All(Compiled),
    /// As generated code with exits: a call may leave it.
    Parts(Compiled),
}

type Compiled = unsafe extern "C" fn(*mut f64, *mut f64, *mut f64, f64) -> f64;

/// Where a function stands.
#[derive(Clone, Copy, PartialEq, Default)]
enum State {
    #[default]
    Idle,
    /// asked for: decided on when the host next generates
    Waiting,
    /// its code is the whole function, or is to stay as it is: it is not asked for again
    Settled,
}

/// What one function has come to. (Nothing here is touched by a call that stays in generated code.)
#[derive(Clone, Default)]
struct Tier {
    state: State,
    /// It has been called.
    called: bool,
    /// Instructions interpreted for the function since its present code was decided on (ever, if
    /// it has none), and in all; its first call, which is often not like the others, is in neither.
    lost: u64,
    total: u64,
    /// The function is asked for when `lost` reaches this.
    next: u64,
    /// calls of it that were interpreted, the first not counted
    calls: u64,
    /// It has been looked at with the price known (`tier::decide`).
    looked: bool,
    /// What the interpreter has reached since the function was last decided on, in the pieces it
    /// was taken in; and the parts its present code has.
    windows: Vec<Vec<u8>>,
    kept: Vec<u8>,
    /// A tool asked for it (`want`): all of it, or what has run of it.
    wanted: Option<bool>,
    /// For reports: how often it was generated, the calls that left its code, and the instructions
    /// the interpreter ran for those.
    generated: u32,
    exits: u64,
    again: u64,
}

/// Where generated code leaves the cosine of SINCOS, and where it says (with a 1) that a call came
/// to a part the code does not have.
static mut SCRATCH: f64 = 0.0;
static mut LEFT: u8 = 0;
/// The cells of the function being called, for code that a class shares.
static mut TWIN: *const u64 = std::ptr::null();
/// The function generated code runs for, for what it says where it stops the model (`capi::pesk_trap`).
pub static mut CALLED: usize = 0;

impl Tiered {
    pub fn new(model: &Model) -> Tiered {
        let count = model.functions.len();
        Tiered { code: vec![Code::None; count], interp: crate::interp::Interp::new(model), tiers: vec![Tier::default(); count],
                 waiting: Vec::new(), pending: Vec::new(), first: 0, made: 0, stress: None, fault: Default::default(),
                 prepared: Vec::new(), twins: crate::twin::find(model) }
    }

    /// How many functions wait to be decided on.
    pub fn waiting(&self) -> usize { self.waiting.len() }

    /// Ask for function `fid`, unless it is asked for already or settled.
    fn ask(&mut self, fid: usize) {
        if self.tiers[fid].state != State::Idle { return; }
        self.tiers[fid].state = State::Waiting;
        self.waiting.push(fid);
    }

    /// Have function `fid` generated when the host next generates, whatever the run shows: all of
    /// it, or (`parts`) what the interpreter has reached of it after its first call. For tools
    /// and tests.
    pub fn want(&mut self, fid: usize, parts: bool) {
        let fid = self.twins.lead(fid);
        self.tiers[fid].wanted = Some(parts);
        // (a settled function too)
        if self.tiers[fid].state == State::Settled { self.tiers[fid].state = State::Idle; }
        self.ask(fid);
    }

    /// Test the exits: every function is looked at after every interpreted call and generated
    /// with parts left out at random, so that calls leave their code all the time and at all places.
    /// Code there is already is given up: every function starts again in the interpreter.
    pub fn stress(&mut self, seed: u64) {
        self.stress = Some(seed);
        self.code.fill(Code::None);
        self.waiting.clear();
        for tier in &mut self.tiers { (tier.state, tier.next) = (State::Idle, 0); }
    }

    /// Decide on the functions that wait, and make one module of what is found worth generating,
    /// for the host to instantiate on this instance's memory; None if nothing is. `first` is the
    /// table index the host set aside for the model's function 0; `rates`, the times as it knows them.
    ///
    /// While nothing is known of the price, one function is decided on and the others wait until
    /// its module has told the price: as in `jit`, the derivative in a model with states, else
    /// the function called most often.
    pub fn generate(&mut self, model: &Model, first: u32, packed: bool, rates: &crate::tier::Rates) -> Option<Generated> {
        use crate::tier::{self, Code::{Parts, Whole}};
        self.first = first;
        let priced = rates.price.is_some() || self.stress.is_some();
        let asked = |tier: &Tier| priced || tier.wanted.is_some();
        let mut chosen: Vec<usize> = self.waiting.iter().copied().filter(|&fid| asked(&self.tiers[fid])).collect();
        if !priced {
            let derivative = self.twins.lead(model.entry.evaluate);
            let ran = |fid: &usize| !asked(&self.tiers[*fid]) && self.tiers[*fid].calls > 0;
            chosen.extend(tier::unpriced(model.n_state > 0, derivative, self.waiting.iter().copied().filter(ran).map(|fid| (fid, self.tiers[fid].calls))));
        }
        self.waiting.retain(|fid| !chosen.contains(fid));
        // the functions to generate: None for all of one, or what it was cut down to
        let mut found: Vec<(usize, Option<Function>)> = Vec::new();
        for fid in chosen {
            // (of a class, its form)
            let (function, tier) = (self.twins.function(model, fid), &mut self.tiers[fid]);
            // what the interpreter has reached since the function was asked for belongs to the look at
            // it: of every member of its class (their instructions are the form's, one for one)
            if tier.total > 0 { tier.windows.extend(self.twins.members(fid).iter().map(|&member| self.interp.take(member)).filter(|window| !window.is_empty())); }
            let windows = std::mem::take(&mut tier.windows);
            let mut code = match tier.wanted.take() {
                Some(false) => Some(Whole),
                Some(true) => { tier::join(&mut tier.kept, &windows); Some(Parts(tier::cut(function, &tier.kept))) }
                None => {
                    let looked = &mut tier.looked;
                    tier::look(function, fid == model.entry.init, &mut tier.kept, &windows, [tier.lost, tier.total], rates, || std::mem::replace(looked, true), self.stress.map(|seed| seed ^ (self.made << 32) ^ fid as u64)).0
                }
            };
            if let Some(Parts(short)) = &mut code { tier::damage(short, self.fault, |_| 0); }
            let (settled, again, next) = tier::after(code.as_ref(), tier.lost, self.stress.is_some());
            if again { tier.lost = 0; }
            if !settled { tier.next = next; }
            tier.state = if settled { State::Settled } else { State::Idle };
            match code {
                None => {}
                Some(Whole) => found.push((fid, None)),
                Some(Parts(short)) => found.push((fid, Some(short))),
            }
            // what was generated before the price was known gets its first look when it is
            if !priced { self.ask(fid); }
        }
        if found.is_empty() { return None; }
        // What is generated: a function, the form of its class, or either cut down. The passes that
        // were left for when code is made run now, on that.
        let given: Vec<&Function> = found.iter().map(|(fid, short)| short.as_ref().unwrap_or(self.twins.function(model, *fid))).collect();
        let ready: Vec<_> = given.iter().map(|function| crate::opt::ready(model, function)).collect();
        // (the model's own function, whole and for itself: what the passes made of it is worth keeping)
        for ((fid, short), made) in found.iter().zip(&ready) {
            if let (None, None, std::borrow::Cow::Owned(made)) = (short, self.twins.class(*fid), made) { self.prepared.push((*fid, made.clone())); }
        }
        let parts: Vec<Part> = found.iter().zip(&ready).map(|((fid, _), function)| Part { place: first + *fid as u32, function, bases: self.twins.bases(*fid) }).collect();
        let mut generated = generate(model, &parts, Cells { scratch: (&raw mut SCRATCH) as u32, left: (&raw mut LEFT) as u32, twin: (&raw mut TWIN) as u32 }, packed);
        // the host reckons what generating costs per instruction reported, and `tier::decide` what it
        // will cost per instruction of what it would give: so the report says what was given
        for (function, (_, numbers)) in given.iter().zip(&mut generated.report) { numbers[0] = function.code.len(); }
        self.pending = found.iter().zip(&generated.report).map(|((fid, _), (_, numbers))| (*fid, numbers[8] > 0)).collect();
        self.made += found.len() as u64;
        Some(generated)
    }

    /// The module of the last `generate` is in place: its functions run from now on.
    ///
    /// # Safety
    /// The module has been instantiated on this instance's memory and its functions are in the table.
    pub unsafe fn bind(&mut self) {
        for (fid, exits) in std::mem::take(&mut self.pending) {
            // on wasm32 a function pointer is an index into the function table
            let function = unsafe { std::mem::transmute::<usize, Compiled>(self.first as usize + fid) };
            // the code is every member's
            for &member in self.twins.members(fid) { self.code[member] = if exits { Code::Parts(function) } else { Code::All(function) }; }
            self.tiers[fid].generated += 1;
        }
    }

    /// What this run adds to the model for a prepared copy of it (`model::Kept`): the functions the
    /// passes were run on whole.
    pub fn kept(&self) -> crate::model::Kept { crate::model::Kept { made: self.prepared.clone(), origins: Vec::new(), functions: None } }

    /// Per function that was generated: its name, how often, the calls that left its code and the
    /// instructions the interpreter ran for them; as JSON.
    pub fn report(&self, model: &Model) -> String {
        let rows: Vec<String> = self.tiers.iter().zip(&model.functions).filter(|(tier, _)| tier.generated > 0).map(|(tier, function)| format!(
            "{{\"name\":{},\"generated\":{},\"exits\":{},\"again\":{}}}", serde_json::to_string(&function.name).unwrap(), tier.generated, tier.exits, tier.again)).collect();
        format!("[{}]", rows.join(","))
    }

    /// A call of a function that has no code for it: none at all, or none for where the call went.
    #[inline(never)]
    fn interpret(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        let before = self.interp.ran;
        let value = self.interp.call(model, fid, t, slots, y, out);
        let ran = self.interp.ran - before;
        // all but `called` is kept with the lead of its class
        let lead = self.twins.lead(fid);
        if !std::mem::replace(&mut self.tiers[fid].called, true) {
            // a first call is often not like the others (it sets things up): what it reached is no
            // guide and it is not counted, but the function is asked for, in case all of it is cheap
            // enough to generate on the strength of being used
            self.interp.take(fid);
            self.ask(lead);
        } else {
            let tier = &mut self.tiers[lead];
            tier.lost += ran;
            tier.total += ran;
            tier.calls += 1;
            if tier.lost >= tier.next && tier.state == State::Idle {
                // what every member has reached
                tier.windows.extend(self.twins.members(lead).iter().map(|&member| self.interp.take(member)).filter(|window| !window.is_empty()));
                self.ask(lead);
            }
        }
        value
    }
}

impl crate::sim::Exec for Tiered {
    /// A run pauses at the next row when functions wait for the host: a row's time is one the run
    /// stops at anyway, so a run paused there records exactly what a run in one piece does.
    fn pause(&self) -> bool { !self.waiting.is_empty() }

    #[inline]
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        unsafe { TWIN = self.twins.cells(fid); CALLED = fid; }
        match self.code[fid] {
            Code::All(function) => unsafe { function(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t) },
            Code::Parts(function) => {
                let value = unsafe { function(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t) };
                if unsafe { LEFT } == 0 { return value; }
                unsafe { LEFT = 0; }
                let before = self.interp.ran;
                let value = self.interpret(model, fid, t, slots, y, out);
                let lead = self.twins.lead(fid);
                self.tiers[lead].exits += 1;
                self.tiers[lead].again += self.interp.ran - before;
                value
            }
            Code::None => self.interpret(model, fid, t, slots, y, out),
        }
    }
}
