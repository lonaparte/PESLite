//! Which part of a function is worth compiling, when, and how compiled code leaves for the rest.
//!
//! Every function can run in the interpreter, which records where control goes (`Interp::record`)
//! and counts the instructions it runs. Compiling only the parts that have run makes the cost of
//! compiling a function that of its used part, whatever its size. Where control would enter a part
//! that is not there, the compiled code leaves (`EXIT`) and the interpreter runs the call again
//! from its start; so that it can, the code first puts back what it has changed in memory (`cut`).
//!
//! When to compile, and how much, follows from three numbers the back ends have anyway (`Rates`)
//! and from the interpreter's count (`decide`); no size decides anything. Both back ends decide
//! here and differ only in how they make code.

use crate::model::{control, link, Function, Ins};
use crate::ops::*;

/// Whether a part starts at `pc`: control arrives at a part from the control instruction before
/// it; after a BR or RET it does not arrive at all.
fn starts_part(code: &[Ins], pc: usize) -> bool { pc == 0 || (control(code[pc - 1].op as i64) && !matches!(code[pc - 1].op as i64, BR | RET)) }

/// What has to be put back in memory before a call can be run again from its start.
///
/// Memory is as it was when the call began except where the call has stored. A place it stored to
/// without reading it before needs nothing: the second run, which goes the same way, stores there
/// again before it reads. A place it had read before (in the text; once a loop has begun the text
/// is no guide, and every place counts) must be put back. This follows the instructions that are
/// kept and collects those places. A store to a place only known when it runs cannot be put back
/// if anything read may be that place: from there on the call cannot be run again.
struct Again {
    possible: bool,
    read: std::collections::HashSet<(i32, i32)>,
    back: Vec<(i32, i32)>,
    /// a loop has begun
    looped: bool,
    /// The constructs that are open: whether each is a loop, and for an IF the ELSE or END that
    /// closes the arm being followed (the instruction knows where that is; a BLOCK or LOOP does not).
    open: Vec<(bool, Option<usize>)>,
    /// how many of them are loops
    loops: usize,
}

impl Again {
    fn note(&mut self, i: &Ins) {
        let mut store = |space: i32, index: i32| {
            if (self.looped || self.read.contains(&(space, index))) && !self.back.contains(&(space, index)) { self.back.push((space, index)); }
        };
        match i.op as i64 {
            LOAD => { self.read.insert((i.b, i.c)); }
            VLOAD => self.read.extend([(i.b, i.c), (i.b, i.c + 1)]),
            LOADX => self.read.extend((i.c..i.c + i.d).map(|index| (i.b, index))),
            STORE => store(i.a, i.b),
            VSTORE => { store(i.a, i.b); store(i.a, i.b + 1); }
            STOREX => if self.looped || (i.b..i.b + i.c).any(|index| self.read.contains(&(i.a, index))) { self.possible = false; }
            // what the host did cannot be undone, and a second run would call it again
            CALL => self.possible = false,
            IF => self.open.push((false, Some(i.target as usize - 1))),
            ELSE => if let Some(arm) = self.open.last_mut() { arm.1 = Some(i.target as usize - 1); }
            BLOCK => self.open.push((false, None)),
            LOOP => { self.open.push((true, None)); self.looped = true; self.loops += 1; }
            END => if self.open.pop().is_some_and(|(is_loop, _)| is_loop) { self.loops -= 1; }
            _ => {}
        }
    }
}

/// `function` cut down to the parts marked in `reached` (as `Interp::record`): what a back end
/// compiles. Every other part is replaced by one EXIT, before which the places in memory that the
/// call may have changed after reading them are stored back; they are read into registers of
/// their own when the function starts. Registers are renumbered so that the result has no more
/// than it names (a compiler pays for each one declared). A call that comes to an EXIT is run
/// again from its start, with the same parameter, by something that has the whole function.
///
/// From where a call could not be run again (see `Again`) nothing is cut: the parts there are
/// kept whether they ran or not.
pub fn cut(function: &Function, reached: &[u8]) -> Function {
    let code = &function.code;
    // the parts to leave out: their first instruction, the ELSE or END that closes the arm they
    // are in (the number of instructions if in none), and how many places to put back
    let mut parts: Vec<(usize, usize, usize)> = Vec::new();
    // What a part inside a loop puts back is only known where the loop ends: what follows the
    // part in the loop may have run before it. `settled` parts know.
    let mut settled = 0;
    let mut again = Again { possible: true, read: Default::default(), back: Vec::new(), looped: false, open: Vec::new(), loops: 0 };
    let mut pc = 0;
    while pc < code.len() && again.possible {
        if starts_part(code, pc) && reached.get(pc).copied().unwrap_or(0) == 0 {
            // Where the arm ends that the part is in. For the arm of an IF that is known, and
            // nothing of the part is looked at: cutting costs what is kept, not what is left out.
            let end = match again.open.last() {
                None => code.len(),
                Some(&(_, Some(end))) => end,
                Some(&(_, None)) => {
                    let (mut depth, mut end) = (0usize, pc);
                    loop {
                        match code[end].op as i64 {
                            IF | BLOCK | LOOP => depth += 1,
                            END => { if depth == 0 { break end; } depth -= 1; }
                            _ => {}
                        }
                        end += 1;
                    }
                }
            };
            parts.push((pc, end, 0));
            // the ELSE or END closes the arm in the compiled code too; what follows it is a part of its own
            if let Some(closing) = code.get(end) { again.note(closing); }
            pc = end + 1;
        } else {
            again.note(&code[pc]);
            pc += 1;
        }
        if again.possible && again.loops == 0 {
            for part in &mut parts[settled..] { part.2 = again.back.len(); }
            settled = parts.len();
        }
    }
    parts.truncate(settled);
    // the places are read at the start into registers after the function's own
    let back = &again.back[..parts.last().map_or(0, |part| part.2)];
    let saved = |place: usize| (function.nf + place) as i32;
    let ins = |op: i64, a: i32, b: i32, c: i32| Ins::new(op, [a, b, c, 0, 0]);
    let mut short: Vec<Ins> = back.iter().enumerate().map(|(k, &(space, index))| ins(LOAD, saved(k), space, index)).collect();
    let (mut next, mut pc) = (0, 0);
    while pc < code.len() {
        if next < parts.len() && parts[next].0 == pc {
            short.extend(back[..parts[next].2].iter().enumerate().map(|(k, &(space, index))| ins(STORE, space, index, saved(k))));
            short.push(ins(EXIT, 0, 0, 0));
            pc = parts[next].1;
            next += 1;
        } else {
            short.push(code[pc]);
            pc += 1;
        }
    }
    // New numbers: per kind the registers that are named, in order, each numbered by its place
    // there (which costs what is kept, however many registers the full function has). The
    // parameters are the first of their kind and stay so.
    let reals = function.params.iter().filter(|&&p| p != b'b').count() as i32;
    let mut named = [(0..reals).collect::<Vec<i32>>(), (0..function.params.len() as i32 - reals).collect(), Vec::new()];
    for i in &short {
        for &(k, kind) in i.reads().iter().chain(i.writes()) { named[kind as usize].push(i.operands()[k as usize]); }
    }
    if function.ret_kind > 0 { named[function.ret_kind as usize - 1].push(function.ret as i32); }
    for registers in &mut named { registers.sort_unstable(); registers.dedup(); }
    let rename = |kind: usize, r: i32| named[kind].binary_search(&r).expect("a register that is named") as i32;
    for i in short.iter_mut() {
        let mut values = i.operands();
        for &(k, kind) in i.reads().iter().chain(i.writes()) { values[k as usize] = rename(kind as usize, values[k as usize]); }
        *i = i.with(values);
    }
    let ret = if function.ret_kind > 0 { rename(function.ret_kind as usize - 1, function.ret as i32) as usize } else { 0 };
    let mut short = Function {
        name: function.name.clone(), params: function.params.clone(),
        nf: named[0].len().max(1), nb: named[1].len().max(1), nv: named[2].len(),
        ret_kind: function.ret_kind, ret, code: short, made: function.made,
    };
    link(&short.name, &mut short.code).expect("a function cut down keeps the structure of the full one");
    short
}

/// What a back end knows of time, in nanoseconds: by its own clock, or as its host tells it.
#[derive(Clone, Copy, Debug)]
pub struct Rates {
    /// what the interpreter takes for an instruction
    pub pace: f64,
    /// what compiling takes per instruction given to the compiler; None while nothing has been compiled
    pub price: Option<f64>,
    /// how long the model has been worked on: loading it, preparing it, running it
    pub elapsed: f64,
    /// the longest function the price was measured on, in instructions given to the compiler
    pub longest: usize,
    /// making the code takes the time of the thread that runs the model: there is no other thread
    /// to make it, or none that is free
    pub own: bool,
}

impl Rates {
    /// Whether compiling `size` instructions has paid when the interpreter has run `work`
    /// instructions for want of them: compiling should take no longer than the interpreter has
    /// already spent. Had the need been known, compiling at once would have cost that much, so
    /// finding out costs at most as much again.
    fn paid(&self, price: f64, size: usize, work: u64) -> bool { price * size as f64 <= self.pace * work as f64 }

    /// Whether compiling `size` instructions ahead of any need is in order: it should take no
    /// longer than the model has been worked on in all, so that a wrong guess never more than
    /// doubles what has been spent. Short code is in order almost at once, long code only when
    /// much has gone before; there is no size at which the rule changes.
    ///
    /// The price is what compiling took per instruction for functions up to the longest it was
    /// measured on. Compiling one function is not linear in its length: a compiler handles the
    /// state of every register at every construct, and a longer function has more of both, so
    /// beyond what was measured the time can grow with the square of the length. Where the guess
    /// takes the running thread's own time (`own`), that is what it is held against: a price that
    /// says too little there stops the run for the difference, and a guess has nothing to set
    /// against it. On a thread that would otherwise be idle the same mistake costs processor
    /// time that nobody waited for, and the price is taken as it is.
    fn ahead(&self, price: f64, size: usize) -> bool {
        let beyond = if self.own { (size as f64 / self.longest.max(1) as f64).max(1.0) } else { 1.0 };
        price * size as f64 * beyond <= self.elapsed
    }
}

/// What `decide` found worth compiling.
pub enum Code {
    /// the whole function: its code will never need replacing
    Whole,
    /// the function cut down to the parts in `kept`
    Parts(Function),
}

/// Add to `kept` what `windows` have (records of what interpreters reached since they last gave
/// one); the places that are new, so that they can be taken out again.
pub fn join(kept: &mut Vec<u8>, windows: &[Vec<u8>]) -> Vec<usize> {
    let mut news = Vec::new();
    for window in windows {
        if kept.len() < window.len() { kept.resize(window.len(), 0); }
        // (a record is mostly unmarked, and long for a long function: eight places at a look)
        for (at, eight) in window.chunks(8).enumerate() {
            if eight.try_into().is_ok_and(|eight| u64::from_ne_bytes(eight) == 0) { continue; }
            for (k, &mark) in eight.iter().enumerate() {
                let place = at * 8 + k;
                if mark != 0 && kept[place] == 0 { kept[place] = 1; news.push(place); }
            }
        }
    }
    news
}

/// What to compile of `function` now, if anything. `kept`: the parts its present code has (empty
/// if it has none). `windows`: what interpreters have reached since this was last asked. `lost`:
/// the instructions interpreted for the function since its present code was decided on, or ever
/// if it has none; `total`: all of them. A function's first call counts in neither and is in no
/// window: it is often not like the others (it sets things up). `first`: the function has not
/// been looked at before with the price known.
///
/// The whole function is tried first: it is compiled when that has paid by all the interpreter
/// has done for it. At the first look, when nothing is known but that the function is used, it
/// is also compiled ahead of that if it is cheap enough to guess (`Rates::ahead`: a function
/// that is used at all is likely to be used again); later the run has said more than a guess
/// can. Then the parts the code has with those reached lately, which must have paid by what the
/// interpreter has done since the present code. Parts that have not paid are forgotten: a part
/// that runs once in a long while never pays, one that goes on running is in a later window,
/// when the interpreter has done more. While nothing has been compiled, and so nothing is known
/// of the price, the parts a later call reached are compiled without asking: that takes time in
/// proportion to what has run.
///
/// With None the caller asks again when `lost` has doubled: each look costs about as much as the
/// function is long, and that way all the looks together cost no more than a few of them.
pub fn decide(function: &Function, kept: &mut Vec<u8>, windows: &[Vec<u8>], lost: u64, total: u64, rates: &Rates, first: bool) -> Option<Code> {
    let size = function.code.len();
    if let Some(price) = rates.price { if rates.paid(price, size, total) || first && rates.ahead(price, size) { return Some(Code::Whole); } }
    let news = join(kept, windows);
    if news.is_empty() { return None; }
    // A cut that cannot pay is not made. Cutting takes far longer per instruction than
    // interpreting it did (sets of the places read, registers renumbered, the code linked), so a
    // look at a function of which a large part has just run once cost several times what that
    // call had. The cut function has at least the parts that are new, each up to and with the
    // instruction that ends it: control only comes to a part through the start of every arm
    // around it, so `cut` keeps every part an interpreter marked. Those are counted in no time,
    // and the decision is the same as with the cut made.
    let code = &function.code;
    let part = |place: usize| code[place..].iter().position(|i| control(i.op as i64)).map_or(code.len() - place, |end| end + 1);
    let least: usize = news.iter().filter(|&&place| place < code.len() && starts_part(code, place)).map(|&place| part(place)).sum();
    let pays = |size: usize| rates.price.is_none_or(|price| rates.paid(price, size, lost));
    let short = pays(least).then(|| cut(function, kept)).filter(|short| pays(short.code.len()));
    if short.is_none() { for place in news { kept[place] = 0; } }
    short.map(Code::Parts)
}

/// One look at a function that was asked for, for both back ends: what to compile of it now, if
/// anything. `function`: the function, or the form of its class; `set_up`: it is the one that
/// sets a run up; `work`: `lost` and `total` as `decide` has them; `looked`: asked once the
/// price is known whether the function has been looked at with it before, and told so that it
/// has been now. In a test of the exits (`stress`: a seed, another for every look) it is what has
/// run of the function with parts left out at random, and then the parts that code is cut down
/// to are given as well, which are not `kept`.
#[allow(clippy::too_many_arguments)]
pub fn look(function: &Function, set_up: bool, kept: &mut Vec<u8>, windows: &[Vec<u8>], work: [u64; 2], rates: &Rates, looked: impl FnOnce() -> bool, stress: Option<u64>) -> (Option<Code>, Option<Vec<u8>>) {
    let Some(seed) = stress else {
        // (no guess for the function that sets a run up: a run calls it once)
        let first = rates.price.is_some() && !looked() && !set_up;
        return (decide(function, kept, windows, work[0], work[1], rates, first), None);
    };
    join(kept, windows);
    let reached = forget(kept, seed);
    ((!kept.is_empty()).then(|| Code::Parts(cut(function, &reached))), Some(reached))
}

/// What a look leaves of a function: whether it is settled (its code is all of it, or every
/// part of it that has an end: it is not asked for again); whether `lost` starts again from
/// nothing, its code being new; and `next`, when it is asked for again: with no code now, when
/// the interpreter has done as much again (in a test of the exits, at once).
pub fn after(code: Option<&Code>, lost: u64, stress: bool) -> (bool, bool, u64) {
    match code {
        None => (false, false, if stress { 0 } else { 2 * lost }),
        Some(Code::Whole) => (true, false, 0),
        Some(Code::Parts(short)) => (!short.code.iter().any(|i| i.op as i64 == EXIT), true, 0),
    }
}

/// Which of the functions that wait is decided on while nothing is known of the price; the
/// others wait until its code has told it. A model with states spends its time in the
/// derivative, which every step calls several times: that one it is, and what its calls have
/// run (which is what gets compiled, unasked) is a fair sample of the model's code. A model
/// without states has no such function: there it is the one called most often, of equals the
/// one asked for first. `waiting`: the functions in the order they were asked for, each with
/// how often it has been called.
pub fn unpriced(states: bool, derivative: usize, mut waiting: impl DoubleEndedIterator<Item = (usize, u64)>) -> Option<usize> {
    if states { waiting.find(|&(fid, _)| fid == derivative) } else { waiting.rev().max_by_key(|&(_, calls)| calls) }.map(|(fid, _)| fid)
}

/// The next of a sequence of numbers that look random, for the tests that choose at random.
pub fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*state ^ (*state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// For a test of the exits: `kept` with parts left out at random (one in two, four, eight or
/// sixteen: short functions should lose some too, long ones not all); another choice for every
/// `seed`. Code made from it leaves calls all the time and at all places.
pub fn forget(kept: &[u8], seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut next = move || random(&mut state);
    let one_in = 2 << (next() % 4);
    kept.iter().map(|&mark| if mark != 0 && next() % one_in == 0 { 0 } else { mark }).collect()
}

/// Ways to damage a cut-down function, for a test of the tests of exits to show that they would
/// notice: a place in memory not put back before an exit, two places put back as each other, an
/// exit that goes on instead.
#[derive(Clone, Copy, PartialEq, Default)]
pub enum Fault { #[default] None, NotPutBack, Exchanged, NotLeft }

/// Put `fault` into the cut-down function `short`, at the place `choose` picks of as many as there
/// are for it; false if there is none.
pub fn damage(short: &mut Function, fault: Fault, choose: impl FnOnce(usize) -> usize) -> bool {
    let code = &mut short.code;
    let is = |code: &[Ins], pc: usize, op: i64| code[pc].op as i64 == op;
    // (the stores right before an exit are those that put memory back for running the call again)
    let places: Vec<usize> = (0..code.len()).filter(|&pc| is(code, pc, EXIT) && match fault {
        Fault::None => false,
        Fault::NotPutBack => pc >= 1 && is(code, pc - 1, STORE),
        Fault::Exchanged => pc >= 2 && is(code, pc - 1, STORE) && is(code, pc - 2, STORE),
        Fault::NotLeft => true,
    }).collect();
    if places.is_empty() { return false; }
    let pc = places[choose(places.len())];
    match fault {
        Fault::None => {}
        Fault::NotPutBack => code[pc - 1].op = NOP as u8,
        Fault::Exchanged => (code[pc - 1].c, code[pc - 2].c) = (code[pc - 2].c, code[pc - 1].c),
        Fault::NotLeft => code[pc].op = NOP as u8,
    }
    true
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::interp::Interp;
    use crate::model::Model;

    /// A function with nested conditionals, a block left early, a counted loop and all three kinds
    /// of register; memory: slots 0..4 in, state 0..2, out 0..3.
    pub(crate) fn sample() -> Model {
        let code: Vec<[i64; 6]> = vec![
            [LOAD, 1, 0, 0, 0, 0],            // f1 = slots[0]
            [LOAD, 2, 0, 1, 0, 0],            // f2 = slots[1]
            [CONST, 3, 0, 0, 0, 0],           // f3 = 0
            [CONST, 4, 1, 0, 0, 0],           // f4 = 1
            [VLOAD, 0, 1, 0, 0, 0],           // v0 = state[0..2]
            [LT, 0, 1, 2, 0, 0],              // b0 = f1 < f2
            [IF, 0, 0, 0, 0, 0],
            [ADD, 5, 1, 0, 0, 0],             //   f5 = f1 + t
            [LT, 1, 3, 5, 0, 0],              //   b1 = 0 < f5
            [IF, 1, 0, 0, 0, 0],
            [MUL, 6, 5, 5, 0, 0],             //     f6 = f5 * f5
            [VPACK, 1, 6, 4, 0, 0],           //     v1 = (f6, 1)
            [VADD, 0, 0, 1, 0, 0],            //     v0 += v1
            [ELSE, 0, 0, 0, 0, 0],
            [NEG, 6, 5, 0, 0, 0],             //     f6 = -f5
            [STORE, 2, 2, 6, 0, 0],           //     out[2] = f6
            [END, 0, 0, 0, 0, 0],
            [ADD, 3, 3, 6, 0, 0],             //   f3 += f6
            [ELSE, 0, 0, 0, 0, 0],
            [BLOCK, 0, 0, 0, 0, 0],
            [LOAD, 7, 0, 2, 0, 0],            //     f7 = slots[2]
            [F2B, 2, 7, 0, 0, 0],             //     b2 = f7 != 0
            [BRIF, 0, 2, 0, 0, 0],            //     leave the block if b2
            [SUB, 3, 2, 1, 0, 0],             //     f3 = f2 - f1
            [VNEG, 0, 0, 0, 0, 0],            //     v0 = -v0
            [END, 0, 0, 0, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [LOAD, 8, 0, 3, 0, 0],            // f8 = slots[3]: how often the loop runs
            [CONST, 9, 0, 0, 0, 0],           // f9 = 0, the counter
            [BLOCK, 0, 0, 0, 0, 0],
            [LOOP, 0, 0, 0, 0, 0],
            [LT, 3, 9, 8, 0, 0],              //   b3 = f9 < f8
            [NOT, 4, 3, 0, 0, 0],
            [BRIF, 1, 4, 0, 0, 0],            //   leave when done
            [ADD, 3, 3, 9, 0, 0],             //   f3 += f9
            [ADD, 9, 9, 4, 0, 0],             //   f9 += 1
            [BR, 0, 0, 0, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [STORE, 2, 0, 3, 0, 0],           // out[0] = f3
            [VEXTRACT, 10, 0, 0, 0, 0],
            [STORE, 2, 1, 10, 0, 0],          // out[1] = lane 0 of v0
            [VSTORE, 1, 0, 0, 0, 0],          // state[0..2] = v0
            [MOV, 0, 3, 0, 0, 0],             // result
        ];
        let flat: Vec<String> = code.iter().flatten().map(|v| v.to_string()).collect();
        let text = format!(
            r#"{{"n_state": 2, "n_slot": 4, "pool": ["0.0", "1.0"],
                "functions": [{{"name": "f", "params": "f", "nf": 11, "nb": 5, "nv": 2, "ret": ["f", 0], "code": [{}]}},
                              {{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}}],
                "entry": {{"init": 1, "evaluate": 1, "sync": 1, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.1, "dt": 0.01, "time_eps": 1e-10, "action_times": [], "stop_on_trip": false}},
                "records": [{{"name": "f", "columns": [], "width": 3, "fid": 0}}], "slot_names": []}}"#,
            flat.join(", "));
        Model::parse(&text).expect("test model")
    }

    /// One call from the given memory; everything it leaves behind, as bits.
    fn outcome(interp: &mut Interp, model: &Model, slots: &[f64], y: &[f64], out: &[f64]) -> Vec<u64> {
        let (mut slots, mut y, mut out) = (slots.to_vec(), y.to_vec(), out.to_vec());
        let result = interp.call(model, 0, 0.25, &mut slots, &mut y, &mut out);
        std::iter::once(result).chain(slots).chain(y).chain(out).map(f64::to_bits).collect()
    }

    fn exits(function: &Function) -> usize { function.code.iter().filter(|i| i.op as i64 == EXIT).count() }

    /// The sample with a store to the state it has read, put before the first conditional.
    fn early(store: Ins) -> Model {
        let mut model = sample();
        model.functions[0].code.insert(5, store);
        link("f", &mut model.functions[0].code).unwrap();
        model
    }

    /// The sample with slot 2 read through an index, raised by one and stored, before the first conditional.
    fn indexed() -> Model {
        let mut model = sample();
        let ins = |op: i64, a: i32, b: i32, c: i32, d: i32, e: i32| Ins { op: op as u8, a, b, c, d, e, target: 0 };
        // f3 is 0 and f4 is 1 there: slots[2 + 0] + 1
        for (k, i) in [ins(LOADX, 5, 0, 2, 2, 3), ins(ADD, 5, 5, 4, 0, 0), ins(STORE, 0, 2, 5, 0, 0)].into_iter().enumerate() { model.functions[0].code.insert(5 + k, i); }
        link("f", &mut model.functions[0].code).unwrap();
        model
    }

    /// The exits of a cut-down function are exactly where control would enter a part that did not run.
    #[test]
    fn exits_where_nothing_ran() {
        let model = sample();
        let function = &model.functions[0];
        let mut interp = Interp::new(&model);
        // f1 < f2 and 0 < f5: the inner ELSE arm, the outer ELSE arm and the loop body do not run;
        // nor does the END after the loop's END (the loop is only left by its branch)
        outcome(&mut interp, &model, &[1.0, 2.0, 0.0, 0.0], &[0.0, 0.0], &[0.0; 3]);
        let short = cut(function, interp.record(0));
        assert_eq!(exits(&short), 4);
        // without parts (14..16), (19..26), (34..37) and with an EXIT for each and for 38
        assert_eq!(short.code.len(), function.code.len() - 2 - 7 - 3 + 4);
        // nothing is stored on the way to any of them, so nothing is put back
        assert!(short.code.iter().take_while(|i| i.op as i64 != EXIT).all(|i| i.op as i64 != STORE));
        // after calls that take the other arms, those exits are gone
        outcome(&mut interp, &model, &[2.0, 1.0, 0.0, 2.0], &[0.0, 0.0], &[0.0; 3]);
        outcome(&mut interp, &model, &[-3.0, 2.0, 0.0, 0.0], &[0.0, 0.0], &[0.0; 3]);
        assert_eq!(exits(&cut(function, interp.record(0))), 1);
        // nothing has run: an exit and nothing else
        assert_eq!(cut(function, &[]).code.len(), 1);
    }

    /// What is put back before an exit, and where no exit is possible.
    #[test]
    fn what_a_call_run_again_needs() {
        let model = sample();
        let mut interp = Interp::new(&model);
        outcome(&mut interp, &model, &[1.0, 2.0, 0.0, 0.0], &[0.0, 0.0], &[0.0; 3]);
        let mut reached = interp.record(0).to_vec();
        reached.insert(5, 0);
        // both elements of the state are read at the start and stored back before every exit
        let stored = early(Ins { op: VSTORE as u8, a: 1, b: 0, c: 0, d: 0, e: 0, target: 0 });
        let short = cut(&stored.functions[0], &reached);
        assert_eq!(exits(&short), 4);
        assert!(short.code[..2].iter().all(|i| i.op as i64 == LOAD && i.b == 1));
        assert_eq!(short.code.iter().filter(|i| i.op as i64 == STORE && i.a == 1).count(), 2 * 4);
        // a store to a place known only when it runs, to state that was read: nothing after it is cut
        let unknown = early(Ins { op: STOREX as u8, a: 1, b: 0, c: 2, d: 3, e: 4, target: 0 });
        let short = cut(&unknown.functions[0], &reached);
        assert_eq!((exits(&short), short.code.len()), (0, unknown.functions[0].code.len()));
        // a slot read through an index and then stored: read at the start, stored back before every exit (and stored once by the function)
        let indexed = indexed();
        let mut reached = interp.record(0).to_vec();
        for _ in 0..3 { reached.insert(5, 0); }
        let short = cut(&indexed.functions[0], &reached);
        assert_eq!(exits(&short), 4);
        assert!(short.code[0].op as i64 == LOAD && (short.code[0].b, short.code[0].c) == (0, 2));
        assert_eq!(short.code.iter().filter(|i| i.op as i64 == STORE && (i.a, i.b) == (0, 2)).count(), 4 + 1);
    }

    /// Cut a function down to what some calls reached and run the cut-down function on other
    /// inputs; whenever it leaves by an exit, run the full function from the memory it left: every
    /// result is that of the full function run once. With and without a store to state that was read.
    #[test]
    fn a_cut_function_and_the_call_run_again() {
        let stored = early(Ins { op: VSTORE as u8, a: 1, b: 0, c: 0, d: 0, e: 0, target: 0 });
        let inputs: [[f64; 4]; 6] = [[1.0, 2.0, 0.0, 3.0], [-3.0, 2.0, 0.0, 0.0], [2.0, 1.0, 0.0, 2.0], [2.0, 1.0, 1.0, 5.0], [0.5, 0.5, 0.0, 1.0], [1.0, 2.0, 0.0, 0.0]];
        let (y, out) = ([0.75, -1.5], [9.0, 9.0, 9.0]);
        let (mut taken, mut finished) = (0, 0);
        for model in [sample(), stored, indexed()] {
            // every choice of calls that came before, as the record the function is cut down by
            for seen in 0u32..(1 << inputs.len()) {
                let mut recorder = Interp::new(&model);
                for (k, slots) in inputs.iter().enumerate() { if seen >> k & 1 == 1 { outcome(&mut recorder, &model, slots, &y, &out); } }
                let mut short = sample();
                short.functions[0] = cut(&model.functions[0], recorder.record(0));
                for slots in &inputs {
                    let whole = outcome(&mut Interp::new(&model), &model, slots, &y, &out);
                    let mut compiled = Interp::new(&short);
                    let (mut s1, mut y1, mut o1) = (slots.to_vec(), y.to_vec(), out.to_vec());
                    let result = compiled.call(&short, 0, 0.25, &mut s1, &mut y1, &mut o1);
                    if !compiled.left {
                        let all: Vec<u64> = std::iter::once(result).chain(s1).chain(y1).chain(o1).map(f64::to_bits).collect();
                        assert_eq!(all, whole, "the cut-down function alone, record {seen:b}, slots {slots:?}");
                        finished += 1;
                        continue;
                    }
                    // an interpreter of the full function with leftovers of another call in its registers
                    let mut second = Interp::new(&model);
                    outcome(&mut second, &model, &[7.0, -7.0, 0.0, 4.0], &[3.0, 4.0], &[0.0; 3]);
                    assert_eq!(outcome(&mut second, &model, &s1, &y1, &o1), whole, "run again, record {seen:b}, slots {slots:?}");
                    taken += 1;
                }
            }
        }
        assert!(taken > 200 && finished > 200, "{taken} exits taken, {finished} calls finished without one");
    }

    /// A function with a loop (slot 0: how many rounds) and a part that only runs when slot 2 is
    /// not zero: cut down to what a call without that part reaches, a call that comes to the part
    /// leaves with memory as it found it, and run again gives what the whole function gives.
    fn a_loop_left_in_its_second_round(code: &[[i64; 6]]) {
        let flat: Vec<String> = code.iter().flatten().map(|v| v.to_string()).collect();
        let text = format!(
            r#"{{"n_state": 1, "n_slot": 3, "pool": ["0.0", "1.0"],
                "functions": [{{"name": "f", "params": "f", "nf": 10, "nb": 5, "ret": ["f", 9], "code": [{}]}},
                              {{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}}],
                "entry": {{"init": 1, "evaluate": 1, "sync": 1, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.1, "dt": 0.01, "time_eps": 1e-10, "action_times": [], "stop_on_trip": false}},
                "records": [{{"name": "f", "columns": [], "width": 1, "fid": 0}}], "slot_names": []}}"#, flat.join(", "));
        let model = Model::parse(&text).expect("test model");
        let call = |interp: &mut Interp, model: &Model, slots: &mut Vec<f64>| -> (f64, bool) {
            let (mut y, mut out) = (vec![0.0], vec![0.0]);
            let result = interp.call(model, 0, 0.0, slots, &mut y, &mut out);
            (result, interp.left)
        };
        // the usual call: three rounds, the seldom part never
        let mut recorder = Interp::new(&model);
        call(&mut recorder, &model, &mut vec![3.0, 10.0, 0.0]);
        let mut short = Model::parse(&text).unwrap();
        short.functions[0] = cut(&model.functions[0], recorder.record(0));
        // (the seldom part, and what follows the loop's END: the loop is only left by its branch)
        assert_eq!(exits(&short.functions[0]), 2);
        // a call that comes to it: the whole function in one go, and the cut-down one followed by the call run again
        let mut whole = vec![3.0, 10.0, 1.0];
        let expected = call(&mut Interp::new(&model), &model, &mut whole);
        assert_ne!(whole[1], 10.0, "the whole function stores to slot 1");
        let mut slots = vec![3.0, 10.0, 1.0];
        let (_, left) = call(&mut Interp::new(&short), &short, &mut slots);
        assert!(left, "the call comes to the part that is not there");
        assert_eq!(slots, [3.0, 10.0, 1.0], "memory as the call found it");
        let again = call(&mut Interp::new(&model), &model, &mut slots);
        assert_eq!((again.0, &slots), (expected.0, &whole));
    }

    /// In a loop the text is no guide to what was read before it was stored: here the store to
    /// slot 1 comes first in the text, and runs in the second round, after the first round has
    /// read the slot. A call that leaves in the second round must have put the slot back.
    #[test]
    fn a_store_before_its_read_in_the_text_of_a_loop() {
        a_loop_left_in_its_second_round(&[
            [CONST, 1, 0, 0, 0, 0],           // f1 = 0, the round
            [CONST, 2, 1, 0, 0, 0],           // f2 = 1
            [LOAD, 3, 0, 0, 0, 0],            // f3 = slots[0]: how many rounds
            [CONST, 9, 0, 0, 0, 0],           // f9 = 0, the sum
            [BLOCK, 0, 0, 0, 0, 0],
            [LOOP, 0, 0, 0, 0, 0],
            [LT, 0, 1, 3, 0, 0], [NOT, 1, 0, 0, 0, 0], [BRIF, 1, 1, 0, 0, 0],
            [LE, 2, 2, 1, 0, 0],              //   b2: not the first round
            [IF, 2, 0, 0, 0, 0],
            [ADD, 4, 1, 9, 0, 0],
            [STORE, 0, 1, 4, 0, 0],           //     slots[1] = round + sum
            [END, 0, 0, 0, 0, 0],
            [LT, 3, 1, 2, 0, 0],              //   b3: the first round
            [IF, 3, 0, 0, 0, 0],
            [LOAD, 5, 0, 1, 0, 0],            //     the sum takes slots[1] as the call found it
            [ADD, 9, 9, 5, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [LOAD, 6, 0, 2, 0, 0], [F2B, 4, 6, 0, 0, 0], [AND, 4, 4, 2, 0, 0],
            [IF, 4, 0, 0, 0, 0],              //   the part that seldom runs: after the store
            [ADD, 9, 9, 2, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [ADD, 1, 1, 2, 0, 0],
            [BR, 0, 0, 0, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [STORE, 2, 0, 9, 0, 0],
        ]);
    }

    /// What a part inside a loop has to put back is only known where the loop ends: here the
    /// store to slot 1 follows the seldom part in the text, and has run (in the first round)
    /// when the second round comes to the part.
    #[test]
    fn a_store_after_the_part_that_leaves_in_the_text_of_a_loop() {
        a_loop_left_in_its_second_round(&[
            [CONST, 1, 0, 0, 0, 0],           // f1 = 0, the round
            [CONST, 2, 1, 0, 0, 0],           // f2 = 1
            [LOAD, 3, 0, 0, 0, 0],            // f3 = slots[0]: how many rounds
            [LOAD, 9, 0, 1, 0, 0],            // f9 = slots[1], the sum starts with it
            [BLOCK, 0, 0, 0, 0, 0],
            [LOOP, 0, 0, 0, 0, 0],
            [LT, 0, 1, 3, 0, 0], [NOT, 1, 0, 0, 0, 0], [BRIF, 1, 1, 0, 0, 0],
            [LE, 2, 2, 1, 0, 0],              //   b2: not the first round
            [LOAD, 6, 0, 2, 0, 0], [F2B, 4, 6, 0, 0, 0], [AND, 4, 4, 2, 0, 0],
            [IF, 4, 0, 0, 0, 0],              //   the part that seldom runs: before the store
            [ADD, 9, 9, 2, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [ADD, 4, 1, 9, 0, 0],
            [STORE, 0, 1, 4, 0, 0],           //   slots[1] = round + sum, in every round
            [ADD, 1, 1, 2, 0, 0],
            [BR, 0, 0, 0, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [END, 0, 0, 0, 0, 0],
            [STORE, 2, 0, 9, 0, 0],
        ]);
    }

    /// What is compiled when: nothing of a function called once unless it is cheap, the parts a
    /// later call reached when they have paid or cost next to nothing, the whole function when
    /// that has, and never a part that ran once in a long while.
    #[test]
    fn what_is_worth_compiling() {
        let model = sample();
        let function = &model.functions[0];
        let size = function.code.len();
        let window = |slots: &[f64]| {
            let mut interp = Interp::new(&model);
            outcome(&mut interp, &model, slots, &[0.0, 0.0], &[0.0; 3]);
            interp.take(0)
        };
        let usual = window(&[1.0, 2.0, 0.0, 0.0]);
        let rare = window(&[2.0, 1.0, 0.0, 2.0]);
        let rates = |price: Option<f64>, elapsed: f64| Rates { pace: 1.0, price, elapsed, longest: size, own: true };
        let parts = |code: Option<Code>| match code { Some(Code::Parts(short)) => exits(&short), Some(Code::Whole) => 0, None => usize::MAX };
        // called once (no window), price known: the whole function if that is cheap, else nothing
        assert!(matches!(decide(function, &mut Vec::new(), &[], 0, 0, &rates(Some(1.0), size as f64), true), Some(Code::Whole)));
        assert!(decide(function, &mut Vec::new(), &[], 0, 0, &rates(Some(1.0), size as f64 - 1.0), true).is_none());
        // a function twice as long as any the price was measured on is held against twice the price
        assert!(decide(function, &mut Vec::new(), &[], 0, 0, &Rates { longest: size / 2, ..rates(Some(1.0), 2.0 * size as f64 - 1.0) }, true).is_none());
        assert!(matches!(decide(function, &mut Vec::new(), &[], 0, 0, &Rates { longest: size / 2, ..rates(Some(1.0), 2.0 * size as f64) }, true), Some(Code::Whole)));
        // (on a thread of its own the price is taken as it is)
        assert!(matches!(decide(function, &mut Vec::new(), &[], 0, 0, &Rates { longest: 1, own: false, ..rates(Some(1.0), size as f64) }, true), Some(Code::Whole)));
        // nothing compiled yet: what a later call reached, without asking the price
        let mut kept = Vec::new();
        assert_eq!(parts(decide(function, &mut kept, &[usual.clone()], 10, 10, &rates(None, 0.0), true)), 4);
        // a part that ran once does not pay: it is forgotten, and the code stays as it is
        let before = kept.clone();
        assert!(decide(function, &mut kept, &[rare.clone()], 10, 20, &rates(Some(1.0), 0.0), false).is_none());
        assert_eq!(kept, before);
        // nothing new: nothing to compile, however much was lost
        assert!(decide(function, &mut kept, &[usual.clone()], 1_000_000, 20, &rates(Some(1e9), 0.0), false).is_none());
        // it runs again when the interpreter has done as much as compiling with it takes: with it,
        // then (the inner ELSE arm and the END after the loop are still left out)
        assert_eq!(parts(decide(function, &mut kept, &[rare.clone()], size as u64, 30, &rates(Some(1.0), 0.0), false)), 2);
        // and the whole function once all the interpreter did for it comes to that
        assert!(matches!(decide(function, &mut kept, &[], 0, size as u64, &rates(Some(1.0), 0.0), false), Some(Code::Whole)));
        // a guess is only made at the first look: later the same function, as cheap, is not compiled ahead
        assert!(decide(function, &mut Vec::new(), &[], 0, 0, &rates(Some(1.0), size as f64), false).is_none());
    }
}
