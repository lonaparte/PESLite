//! What the two fuzz programs share: their random numbers, a call on filled memory, the faults,
//! and the test of the exits of a function cut down.
use peslite_kernel::{jit::Jit, model::{Function, Model}, sim::Exec, tier::{self, Fault}};

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 { tier::random(&mut self.0) }
    pub fn pick(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    pub fn chance(&mut self, p: f64) -> bool { (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 1.0 < p }
}

/// One call on freshly filled memory: the result and the three spaces as bits, NaNs made one.
pub fn call(exec: &mut dyn Exec, model: &Model, fid: usize, input: usize) -> Vec<u64> {
    const VALUES: [f64; 12] = [0.25, -3.0, 1e5, 0.0, 17.5, -0.125, -0.0, f64::INFINITY, 2.0, f64::NAN, 1e-310, -7.0];
    let fill = |n: usize, s: usize| -> Vec<f64> { (0..n).map(|i| VALUES[(i * (input + 1) + s + 5 * input) % if input == 0 { 6 } else { 12 }] * (1 + i % 3) as f64).collect() };
    let (mut slots, mut y, mut out) = (fill(model.n_slot, 0), fill(model.n_state, 1), fill(model.records[0].width, 2));
    let t = 0.375 + input as f64;
    let result = exec.call(model, fid, t, &mut slots, &mut y, &mut out);
    std::iter::once(result).chain(slots).chain(y).chain(out).map(|v| if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() }).collect()
}

/// Where two results of `call` first differ, for a message.
pub fn difference(result: &[u64], reference: &[u64]) -> String {
    let at = result.iter().zip(reference).position(|(a, b)| a != b).unwrap();
    format!("value {at}: {:e} instead of {:e}", f64::from_bits(result[at]), f64::from_bits(reference[at]))
}

/// The faults put into cut-down functions, to see that the tests of the exits notice.
pub const FAULTS: [(Fault, &str); 3] = [
    (Fault::NotPutBack, "a place in memory not put back"), (Fault::Exchanged, "two places put back as each other"),
    (Fault::NotLeft, "an exit that goes on instead"),
];

/// `function` cut down (`tier::cut`) to what `record` says ran of it, with one part in two, four
/// or sixteen forgotten at random, or none; and damaged, if a `fault` is asked for: None where it
/// cannot be put in.
pub fn cut_down(function: &Function, mut record: Vec<u8>, rng: &mut Rng, fault: Option<Fault>) -> Option<Function> {
    record.resize(function.code.len() + 1, 0);
    let one_in = [0, 2, 4, 16][rng.pick(4)];
    for mark in record.iter_mut() { if one_in > 0 && rng.pick(one_in) == 0 { *mark = 0; } }
    let mut short = tier::cut(function, &record);
    if let Some(fault) = fault { if !tier::damage(&mut short, fault, |places| rng.pick(places)) { return None; } }
    Some(short)
}

/// What a test of the exits found: calls compared, calls of those that left their code, and calls
/// that did not come out as they should.
#[derive(Default)]
pub struct Exits { pub compared: usize, pub left: u64, pub different: usize }

impl Exits {
    /// Code cut down is in `jit`: every call of `calls` (function, input, what the whole function
    /// gives in the interpreter) must come out the same bit for bit, where the code leaves it
    /// too. `what` the code is, for the message; with `fault` it was damaged, nothing is said,
    /// and `different` counts once if any call showed it.
    pub fn compare<'a>(&mut self, jit: &mut Jit, model: &Model, calls: impl Iterator<Item = (usize, usize, &'a Vec<u64>)>, what: &str, fault: bool) {
        let before = (jit.stats().exits, self.different);
        for (fid, input, reference) in calls {
            self.compared += 1;
            let result = call(jit, model, fid, input);
            if &result == reference { continue; }
            self.different += 1;
            if !fault && self.different <= 5 { eprintln!("DIFFERENT: {what}, function {}, input {input}, {}", model.functions[fid].name, difference(&result, reference)); }
        }
        self.left += jit.stats().exits - before.0;
        if fault { self.different = before.1 + (self.different > before.1) as usize; }
    }
}
