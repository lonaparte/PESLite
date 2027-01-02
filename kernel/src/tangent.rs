//! The simulation loop with tangents: how the state and the slots at a later time change with
//! the state and the slots (or a parameter held in a slot) at an earlier one.
//!
//! [`Tangents::derive`] makes, for every function the loop runs, the function that also carries
//! one direction through it (`ad::tangent`): the time, the state, the slots and an f64 result all
//! have a tangent. [`advance`] is `sim::advance` with any number of [`Direction`]s carried along.
//! The values are `sim::advance`'s (it is the same loop), and what the directions hold
//! at the end is the exact derivative of that computation, not of the differential equation:
//!
//! * Every model function is run once more per direction, on that direction's own copy of the
//!   state and the slots with the tangents beside them. So a jump at an event (a controller's
//!   sample, a reset of a state) needs no rule of its own.
//! * An event's time is a function's result and has a tangent like any value. Between an event at
//!   a time that moves and the next, the Runge-Kutta steps are differentiated with their step
//!   length and their times moving too. This is what the saltation matrix of a switching instant
//!   is the continuous limit of, and here it follows from differentiating what is computed.
//! * Times that do not move (rows, actions, the end) have tangent zero.
//!
//! The derivative exists where a small change keeps the order of the events and the branches the
//! functions take. Where two times coincide exactly and only one of them moves, it does not;
//! such places are counted in [`Trace::ties`].
//!
//! The loop is `sim`'s own (`sim::advance_with`): this module is what it carries. Only intervals
//! taken by Runge-Kutta are differentiated: no stiffness engine is attached.

use crate::ad;
use crate::model::Model;
use crate::sim::{Exec, Results, State};

/// The tangent functions of a model, appended to it. Make them after the scalar passes and
/// before pairing and the executors.
pub struct Tangents {
    n_state: usize,
    n_slot: usize,
    /// per model function: its tangent function, for those the loop runs
    of: Vec<Option<usize>>,
    pub reach: Reach,
}

/// What of a model's slots belongs to its state in the wider sense, read off its functions
/// (the scalar ones: before pairing). Nothing is added to the model.
pub struct Reach {
    /// per slot: whether its value can reach the state through arithmetic (see `ad::Flow`)
    pub reach: Vec<bool>,
    /// per slot: whether a function the loop runs writes it
    pub written: Vec<bool>,
    /// per unit: the slots its next-event function reads
    pub times: Vec<Vec<usize>>,
}

/// The functions the loop runs, each with the outputs it may address.
fn functions(model: &Model) -> Vec<(usize, usize)> {
    let entry = &model.entry;
    let mut list = vec![(entry.scalar.unwrap_or(entry.evaluate), model.n_state), (entry.sync, 0)];
    if entry.reconcile >= 0 { list.push((entry.reconcile as usize, 0)); }
    list.extend(entry.accumulate.into_iter().chain(entry.reseed).map(|fid| (fid, 0)));
    if let Some(events) = &entry.events {
        let count = events.change.len();
        list.extend([(events.watch, count)].into_iter().chain(events.scheduled.map(|fid| (fid, count))).chain(events.start.map(|fid| (fid, 0))));
        list.extend(events.change.iter().map(|&fid| (fid, model.n_state)));
    }
    for unit in &entry.units { for fid in [unit.next, unit.protect, unit.sense, unit.actuate] { list.push((fid, 0)); } }
    for &fid in &entry.actions { list.push((fid, 0)); }
    let mut seen = vec![false; model.functions.len()];
    list.retain(|(fid, _)| !std::mem::replace(&mut seen[*fid], true));
    list
}

impl Reach {
    pub fn of(model: &Model) -> Result<Reach, String> {
        let (n_state, n_slot) = (model.n_state, model.n_slot);
        let mut written = vec![false; n_slot];
        let mut flows = Vec::new();
        for (fid, n_out) in functions(model) {
            let function = &model.functions[fid];
            for i in &function.code {
                if let Some((0, 0, first, count)) = i.site() { written[first as usize..(first + count) as usize].fill(true); }
            }
            flows.push(ad::flow(function, n_state, n_out, n_slot)?);
        }
        // what can reach the state: the states themselves, what the derivative reads, what decides
        // an event's time, and then whatever is written into any of those
        let mut reach = vec![false; n_slot];
        loop {
            let mut grew = false;
            for flow in &flows {
                for (target, members) in &flow.writes {
                    let wanted = match target { ad::Cell::Slot(index) => reach[*index], _ => true };
                    if !wanted { continue; }
                    for slot in members.iter().filter_map(|m| flow.slot(*m)) { if !reach[slot] { reach[slot] = true; grew = true; } }
                }
            }
            if !grew { break; }
        }
        let times = model.entry.units.iter().map(|unit| {
            model.functions[unit.next].code.iter().filter(|i| i.op as i64 == crate::ops::LOAD && i.b == 0).map(|i| i.c as usize).collect()
        }).collect();
        Ok(Reach { reach, written, times })
    }
}

impl Tangents {
    pub fn derive(model: &mut Model) -> Result<Tangents, String> {
        let (n_state, n_slot) = (model.n_state, model.n_slot);
        let reach = Reach::of(model)?;
        let mut of = vec![None; model.functions.len()];
        for (fid, n_out) in functions(model) {
            let function = model.functions[fid].clone();
            let mut derived = ad::tangent(&function, &mut model.pool, model.given, n_state, n_out, n_slot)?;
            crate::opt::optimize_function(&mut derived);
            model.functions.push(derived);
            of[fid] = Some(model.functions.len() - 1);
        }
        of[model.entry.evaluate] = of[model.entry.scalar.unwrap_or(model.entry.evaluate)];
        Ok(Tangents { n_state, n_slot, of, reach })
    }

    /// Every function the loop with tangents runs: the model's own and their tangents.
    pub fn functions(&self) -> Vec<usize> {
        let mut list: Vec<usize> = self.of.iter().enumerate().filter_map(|(fid, tangent)| tangent.map(|t| [fid, t])).flatten().collect();
        list.sort_unstable();
        list.dedup();
        list
    }
}

/// One direction: a copy of the state and the slots, with the tangents beside them.
#[derive(Clone)]
pub struct Direction {
    /// the tangent of the present time
    pub time: f64,
    /// `[y, tangent]`
    pub y: Vec<f64>,
    /// `[slots, tangent, the seed of the time, the tangent of a function's result]`
    pub slots: Vec<f64>,
    /// false once every tangent is zero: they stay zero, and the direction is no longer run
    pub alive: bool,
}

impl Direction {
    /// The zero direction at a state.
    pub fn at(s: &State) -> Direction {
        let (n, m) = (s.y.len(), s.slots.len());
        let mut y = vec![0.0; 2 * n];
        y[..n].copy_from_slice(&s.y);
        let mut slots = vec![0.0; 2 * m + 2];
        slots[..m].copy_from_slice(&s.slots);
        Direction { time: 0.0, y, slots, alive: true }
    }
    pub fn state(&self) -> &[f64] { &self.y[self.y.len() / 2..] }
    pub fn state_mut(&mut self) -> &mut [f64] { let n = self.y.len() / 2; &mut self.y[n..] }
    pub fn slots(&self) -> &[f64] { let m = self.slots.len() / 2 - 1; &self.slots[m..2 * m] }
    pub fn slots_mut(&mut self) -> &mut [f64] { let m = self.slots.len() / 2 - 1; &mut self.slots[m..2 * m] }
    fn zero(&self) -> bool { self.time == 0.0 && self.state().iter().all(|v| *v == 0.0) && self.slots().iter().all(|v| *v == 0.0) }
}

/// What a call of `advance` saw besides the values.
#[derive(Clone, Default)]
pub struct Trace {
    /// slots that held the time of an event that happened
    pub event_slots: Vec<bool>,
    /// events handled (instants at which a unit was due or an action applied)
    pub events: u64,
    /// per direction: events at an instant whose time moves in that direction
    pub moving: Vec<u64>,
    /// per direction: intervals that ended at a time that moves in that direction and at a fixed
    /// time at once. The derivative carried is that of the moving time coming first.
    pub ties: Vec<u64>,
    /// Runge-Kutta steps
    pub steps: u64,
    /// calls of model functions, and of tangent functions
    pub model_calls: u64,
    pub calls: u64,
    /// the largest magnitude each state and each slot had at an event, a row or the end
    pub peak_y: Vec<f64>,
    pub peak_slots: Vec<f64>,
}

/// Buffers of the loop.
pub struct Work {
    plain: crate::sim::Work,
    /// the stage points of a step after the first, which is the state
    x: [Vec<f64>; 3],
    none: Vec<f64>,
    /// per direction: the tangent of every unit's next event time
    next_tangent: Vec<Vec<f64>>,
    /// per direction: the four slopes of a step, `[value, tangent]` each; and a stage point
    slopes: Vec<[Vec<f64>; 4]>,
    point: Vec<f64>,
}

impl Work {
    pub fn new(model: &Model) -> Work {
        let n = model.n_state;
        let zeros = || vec![0.0; n];
        Work { plain: crate::sim::Work::new(model), x: [zeros(), zeros(), zeros()], none: vec![0.0; 2], next_tangent: Vec::new(), slopes: Vec::new(), point: vec![0.0; 2 * n] }
    }
}

/// The directions as the loop carries them.
struct Carried<'a> {
    tangents: &'a Tangents,
    directions: &'a mut [Direction],
    trace: &'a mut Trace,
    x: &'a mut [Vec<f64>; 3],
    none: &'a mut Vec<f64>,
    next_tangent: &'a mut Vec<Vec<f64>>,
    slopes: &'a mut Vec<[Vec<f64>; 4]>,
    point: &'a mut Vec<f64>,
    /// the unit whose event the present interval ends at, when it is a unit's and not a fixed time
    unit: Option<usize>,
    /// steps of the present interval taken so far
    taken: i64,
}

impl crate::sim::Carry for Carried<'_> {
    /// The same function with each direction, on the direction's own copy of the values.
    fn called<E: Exec>(&mut self, model: &Model, exec: &mut E, fid: usize, s: &State) {
        self.trace.model_calls += 1;
        // (the units' next event times are done in `interval`, whichever way the loop gets them)
        let Some(tangent) = self.tangents.of[fid].filter(|_| !model.entry.units.iter().any(|unit| unit.next == fid)) else { return };
        let m = self.tangents.n_slot;
        for d in self.directions.iter_mut().filter(|d| d.alive) {
            d.slots[2 * m] = d.time;
            exec.call(model, tangent, s.t, &mut d.slots, &mut d.y, self.none);
            self.trace.calls += 1;
        }
    }

    /// The tangent of every unit's next event time, and which of them, if any, the interval ends at.
    fn interval<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &State, next: &[f64], end: f64, boundary: f64) {
        let m = self.tangents.n_slot;
        self.trace.model_calls += 1;
        for (k, unit) in model.entry.units.iter().enumerate() {
            let tangent = self.tangents.of[unit.next].expect("the tangent of a unit's next event time");
            for (d, times) in self.directions.iter_mut().zip(self.next_tangent.iter_mut()) {
                if !d.alive { times[k] = 0.0; continue; }
                d.slots[2 * m] = d.time;
                exec.call(model, tangent, s.t, &mut d.slots, &mut d.y, self.none);
                self.trace.calls += 1;
                times[k] = d.slots[2 * m + 1];
            }
        }
        // the earliest unit; an action's time, a row's and the end do not move
        let mut first = None;
        for k in 0..model.entry.units.len() { if first.is_none_or(|f: usize| next[k] < next[f]) { first = Some(k); } }
        let run = &model.run;
        let action = if s.action_index < run.action_times.len() { run.action_times[s.action_index] } else { f64::INFINITY };
        let fixed = end.min(s.next_output).min(action);
        self.unit = first.filter(|f| next[*f] <= fixed && next[*f] < f64::INFINITY);
        if let (Some(unit), true) = (self.unit, boundary == fixed) {
            for (index, d) in self.directions.iter().enumerate() { if d.alive && self.next_tangent[index][unit] != 0.0 { self.trace.ties[index] += 1; } }
        }
        self.taken = 0;
    }

    fn engine(&mut self) {
        assert!(self.directions.is_empty(), "the stiffness engine took an interval: directions are carried through Runge-Kutta steps only");
    }

    /// The step with each direction: the step length and the stage times move with the two ends
    /// of the interval.
    fn step<E: Exec>(&mut self, model: &Model, exec: &mut E, s: &State, h: f64, count: i64, k: &[Vec<f64>; 4]) {
        let (n, m) = (self.tangents.n_state, self.tangents.n_slot);
        let evaluate = self.tangents.of[model.entry.evaluate].expect("the derivative's tangent");
        let wide = crate::rk::wide();
        let t = s.t;
        // the stage points, as the loop formed them
        let [x1, x2, x3] = &mut *self.x;
        crate::rk::stage(wide, x1, &s.y, h, 0.5, &k[0]);
        crate::rk::stage(wide, x2, &s.y, h, 0.5, &k[1]);
        crate::rk::last(wide, x3, &s.y, h, &k[2]);
        for (index, d) in self.directions.iter_mut().enumerate() {
            if !d.alive { continue; }
            let to = self.unit.map_or(0.0, |unit| self.next_tangent[index][unit]);
            let dh = (to - d.time) / count as f64;
            let dt = d.time + self.taken as f64 * dh;
            let slopes = &mut self.slopes[index];
            let point = &mut *self.point;
            // stage points: the state, then y + c h k of the stage before; (c, the time's part of the step)
            for (stage, (c, part)) in [(0.0, 0.0), (0.5, 0.5), (0.5, 0.5), (1.0, 1.0)].into_iter().enumerate() {
                if stage == 0 { point.copy_from_slice(&d.y); } else {
                    point[..n].copy_from_slice(&self.x[stage - 1]);
                    let before = &slopes[stage - 1];
                    for i in 0..n { point[n + i] = d.y[n + i] + dh * (c * before[i]) + h * (c * before[n + i]); }
                }
                d.slots[2 * m] = dt + part * dh;
                exec.call(model, evaluate, t + part * h, &mut d.slots, point, &mut slopes[stage]);
                self.trace.calls += 1;
            }
            let [a, b, c, e] = &*slopes;
            for i in 0..n {
                d.y[n + i] += dh / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + e[i]) + h / 6.0 * (a[n + i] + 2.0 * b[n + i] + 2.0 * c[n + i] + e[n + i]);
            }
            // the direction's copy of the state moves as the loop's is about to
            crate::rk::combine(wide, &mut d.y[..n], h, &k[0], &k[1], &k[2], &k[3]);
        }
        self.taken += 1;
        self.trace.steps += 1;
        self.trace.model_calls += 4;
    }

    fn arrived(&mut self, s: &State, next: &[f64], due: bool) {
        for (d, times) in self.directions.iter_mut().zip(self.next_tangent.iter()) { d.time = self.unit.map_or(0.0, |unit| times[unit]); }
        self.peaks(s);
        if !due { return; }
        self.trace.events += 1;
        for (index, d) in self.directions.iter().enumerate() { if d.alive && d.time != 0.0 { self.trace.moving[index] += 1; } }
        for (k, slots) in self.tangents.reach.times.iter().enumerate() {
            if next[k] <= s.t { for &slot in slots { if s.slots[slot] == next[k] { self.trace.event_slots[slot] = true; } } }
        }
        // A direction whose tangents are all zero stays so: it need not be run again. Most that
        // die do so at the first events (a register that is loaded before it is read), so it
        // is looked for at the second event, the third, the fifth and so on.
        if (self.trace.events - 1).is_power_of_two() { for d in self.directions.iter_mut().filter(|d| d.alive) { if d.zero() { d.alive = false; } } }
    }
}

impl Carried<'_> {
    fn peaks(&mut self, s: &State) {
        for (peak, value) in self.trace.peak_y.iter_mut().zip(&s.y) { if value.abs() > *peak { *peak = value.abs(); } }
        for (peak, value) in self.trace.peak_slots.iter_mut().zip(&s.slots) { if value.abs() > *peak { *peak = value.abs(); } }
    }
}

/// `sim::advance` with the directions carried along; see the module's head.
#[allow(clippy::too_many_arguments)]
pub fn advance<E: Exec>(model: &Model, tangents: &Tangents, exec: &mut E, work: &mut Work, s: &mut State, directions: &mut [Direction],
                        until: f64, results: &mut Results, trace: &mut Trace) {
    let (n, m) = (tangents.n_state, tangents.n_slot);
    work.next_tangent.resize(directions.len(), vec![0.0; model.entry.units.len().max(1)]);
    work.slopes.resize(directions.len(), [vec![0.0; 2 * n], vec![0.0; 2 * n], vec![0.0; 2 * n], vec![0.0; 2 * n]]);
    trace.event_slots.resize(m, false);
    trace.moving.resize(directions.len(), 0);
    trace.ties.resize(directions.len(), 0);
    trace.peak_y.resize(n, 0.0);
    trace.peak_slots.resize(m, 0.0);
    let Work { plain, x, none, next_tangent, slopes, point } = work;
    let mut carried = Carried { tangents, directions, trace, x, none, next_tangent, slopes, point, unit: None, taken: 0 };
    crate::sim::advance_with(model, exec, plain, s, until, results, &mut carried);
    carried.peaks(s);
}

/// A switched converter with a sampled controller, for tests here and in `shoot`: an LC filter
/// behind a switch that closes at every sample and opens a duty ratio later, the duty ratio
/// from a PI controller of the output voltage. The switching instant moves with the state.
#[cfg(test)]
pub(crate) mod example {
    use crate::model::Model;
    use crate::ops;

    pub const SAMPLE: f64 = 5e-5;
    /// slots: the switch, the next sample, the next opening, the sample count, the integrator,
    /// the reference, the duty ratio, the proportional gain
    pub const SLOTS: [&str; 8] = ["q", "t_sample", "t_switch", "k", "integral", "reference", "duty", "gain"];

    /// Instructions from text: one per line, the opcode's name and its operands; `$x` is a constant.
    fn assemble(text: &str, pool: &mut Vec<String>) -> String {
        let mut code: Vec<i64> = Vec::new();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let mut words = line.split_whitespace();
            let name = words.next().unwrap();
            let op = ops::NAMES.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no instruction {name}"));
            let mut operands: Vec<i64> = words.map(|w| match w.strip_prefix('$') {
                Some(constant) => {
                    let at = pool.iter().position(|c| c == constant).unwrap_or_else(|| { pool.push(constant.to_string()); pool.len() - 1 });
                    at as i64
                }
                None => w.parse().unwrap_or_else(|_| panic!("operand {w}")),
            }).collect();
            operands.resize(5, 0);
            code.push(op as i64);
            code.extend(operands);
        }
        code.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")
    }

    pub fn model() -> Model {
        let mut pool = Vec::new();
        let init = assemble("CONST 0 $0.5\n STORE 0 4 0\n CONST 0 $24\n STORE 0 5 0\n CONST 0 $0.01\n STORE 0 7 0\n CONST 0 $inf\n STORE 0 2 0", &mut pool);
        // di/dt = (q 48 − v) / L, dv/dt = (i − v / R) / C
        let evaluate = assemble("LOAD 1 1 0\n LOAD 2 1 1\n LOAD 3 0 0\n CONST 4 $48\n MUL 5 3 4\n SUB 5 5 2\n CONST 6 $2000\n MUL 7 5 6\n STORE 2 0 7
                                 CONST 8 $0.1\n MUL 9 2 8\n SUB 9 1 9\n CONST 10 $10000\n MUL 11 9 10\n STORE 2 1 11", &mut pool);
        let next = assemble("LOAD 1 0 1\n LOAD 2 0 2\n MIN 0 1 2", &mut pool);
        let protect = assemble("BCONST 0 0", &mut pool);
        // at a sample: the integrator and the duty ratio from the voltage's error
        let sense = assemble("LOAD 1 0 1\n SUB 2 0 1\n ABS 2 2\n CONST 3 $1e-10\n LT 1 2 3\n IF 1
                              LOAD 4 0 5\n LOAD 5 1 1\n SUB 6 4 5\n LOAD 7 0 4\n CONST 8 $0.001\n MUL 9 6 8\n ADD 7 7 9\n STORE 0 4 7
                              LOAD 10 0 7\n MUL 11 6 10\n ADD 11 11 7\n CONST 12 $0.05\n MAX 11 11 12\n CONST 13 $0.95\n MIN 11 11 13\n STORE 0 6 11
                              END\n BCONST 0 0", &mut pool);
        // at a sample: close the switch, count, set the next sample and the opening; at the opening: open
        let actuate = assemble("LOAD 1 0 1\n SUB 2 0 1\n ABS 2 2\n CONST 3 $1e-10\n LT 1 2 3\n IF 1
                                CONST 4 $1\n STORE 0 0 4\n LOAD 5 0 3\n ADD 5 5 4\n STORE 0 3 5\n CONST 6 $5e-5\n MUL 7 5 6\n STORE 0 1 7
                                LOAD 8 0 6\n MUL 9 8 6\n ADD 9 0 9\n STORE 0 2 9
                                ELSE\n LOAD 10 0 2\n SUB 11 0 10\n ABS 11 11\n LT 2 11 3\n IF 2
                                CONST 12 $0\n STORE 0 0 12\n CONST 13 $inf\n STORE 0 2 13\n END\n END\n BCONST 0 0", &mut pool);
        let record = assemble("STORE 2 0 0\n LOAD 1 1 0\n STORE 2 1 1\n LOAD 2 1 1\n STORE 2 2 2", &mut pool);
        let constants: Vec<String> = pool.iter().map(|c| format!("\"{c}\"")).collect();
        let names: Vec<String> = SLOTS.iter().map(|n| format!("\"{n}\"")).collect();
        let text = format!(r#"{{"n_state": 2, "n_slot": 8, "pool": [{}], "functions": [
            {{"name": "init", "params": "", "nf": 1, "nb": 1, "ret": ["", 0], "code": [{init}]}},
            {{"name": "evaluate", "params": "f", "nf": 12, "nb": 1, "ret": ["", 0], "code": [{evaluate}]}},
            {{"name": "sync", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
            {{"name": "next", "params": "", "nf": 3, "nb": 1, "ret": ["f", 0], "code": [{next}]}},
            {{"name": "protect", "params": "f", "nf": 1, "nb": 1, "ret": ["b", 0], "code": [{protect}]}},
            {{"name": "sense", "params": "f", "nf": 14, "nb": 2, "ret": ["b", 0], "code": [{sense}]}},
            {{"name": "actuate", "params": "f", "nf": 14, "nb": 3, "ret": ["b", 0], "code": [{actuate}]}},
            {{"name": "record", "params": "f", "nf": 3, "nb": 1, "ret": ["", 0], "code": [{record}]}}],
            "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": -1, "units": [{{"name": "converter", "next": 3, "protect": 4, "sense": 5, "actuate": 6}}], "actions": []}},
            "run": {{"end": 1e9, "output_period": 5e-5, "dt": 2.5e-6, "time_eps": 1e-10, "action_times": [], "stop_on_trip": false}},
            "records": [{{"name": "states", "columns": ["t", "i", "v"], "width": 3, "fid": 7}}], "slot_names": [{}]}}"#,
            constants.join(","), names.join(","));
        let mut model = Model::parse(&text).expect("the test model");
        crate::opt::prepare(&mut model, false);
        model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::Interp;
    use crate::sim;

    fn bits(s: &State) -> Vec<u64> { s.y.iter().chain(&s.slots).map(|v| v.to_bits()).chain([s.t.to_bits()]).collect() }

    /// The state of the example after `periods` samples, by the plain loop.
    fn at(model: &Model, exec: &mut Interp, periods: f64) -> State {
        let mut work = sim::Work::new(model);
        let mut s = sim::initial(model, exec, &mut work);
        sim::advance(model, exec, &mut work, &mut s, periods * example::SAMPLE, &mut Results { tables: vec![Vec::new()] });
        s
    }

    #[test]
    fn the_values_are_those_of_the_plain_loop() {
        let mut model = example::model();
        let tangents = Tangents::derive(&mut model).unwrap();
        let mut exec = Interp::new(&model);
        let start = at(&model, &mut exec, 7.0);
        let until = 31.5 * example::SAMPLE;
        let (mut plain, mut rows) = (start.clone(), Results { tables: vec![Vec::new()] });
        sim::advance(&model, &mut exec, &mut sim::Work::new(&model), &mut plain, until, &mut rows);
        // with no direction, and with one in every state and slot
        for count in [0, model.n_state + model.n_slot] {
            let mut directions: Vec<Direction> = (0..count).map(|j| {
                let mut d = Direction::at(&start);
                if j < model.n_state { d.state_mut()[j] = 1.0 } else { d.slots_mut()[j - model.n_state] = 1.0 }
                d
            }).collect();
            let (mut s, mut with, mut trace) = (start.clone(), Results { tables: vec![Vec::new()] }, Trace::default());
            advance(&model, &tangents, &mut exec, &mut Work::new(&model), &mut s, &mut directions, until, &mut with, &mut trace);
            assert_eq!(bits(&s), bits(&plain));
            assert!(with.tables[0].iter().zip(&rows.tables[0]).all(|(a, b)| a.to_bits() == b.to_bits()) && with.tables[0].len() == rows.tables[0].len());
            assert_eq!(trace.events, 49, "a sample and an opening in every period");
            // every direction's own copy of the values has stayed with them
            for d in directions.iter().filter(|d| d.alive) {
                assert!(d.y[..model.n_state].iter().zip(&s.y).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(d.slots[..model.n_slot].iter().zip(&s.slots).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    /// Central differences of the plain loop from `start` to `until` in one state or slot, with
    /// the step where rounding and truncation balance: the cube root of the rounding unit, of
    /// the variable's size.
    fn differences(model: &Model, exec: &mut Interp, start: &State, until: f64, j: usize, size: f64) -> Vec<f64> {
        let h = size * f64::EPSILON.cbrt();
        let mut ends = Vec::new();
        for sign in [1.0, -1.0] {
            let mut s = start.clone();
            if j < model.n_state { s.y[j] += sign * h } else { s.slots[j - model.n_state] += sign * h }
            sim::advance(model, exec, &mut sim::Work::new(model), &mut s, until, &mut Results { tables: vec![Vec::new()] });
            ends.push(s);
        }
        let (up, down) = (&ends[0], &ends[1]);
        up.y.iter().zip(&down.y).chain(up.slots.iter().zip(&down.slots)).map(|(a, b)| (a - b) / (2.0 * h)).collect()
    }

    #[test]
    fn tangents_through_moving_events_match_differences() {
        let mut model = example::model();
        let tangents = Tangents::derive(&mut model).unwrap();
        let mut exec = Interp::new(&model);
        // in the transient, over three periods and a half: three samples and four openings, the last interval cut by the end
        let start = at(&model, &mut exec, 12.25);
        let until = 15.75 * example::SAMPLE;
        let sizes = [10.0, 24.0, 1.0, example::SAMPLE, example::SAMPLE, 1.0, 0.5, 24.0, 0.5, 0.01];
        let mut moved = 0;
        let mut worst = 0.0f64;
        for j in [0, 1, 3, 4, 6, 7, 9] {
            let mut d = Direction::at(&start);
            if j < 2 { d.state_mut()[j] = 1.0 } else { d.slots_mut()[j - 2] = 1.0 }
            let mut directions = [d];
            let (mut s, mut trace) = (start.clone(), Trace::default());
            advance(&model, &tangents, &mut exec, &mut Work::new(&model), &mut s, &mut directions, until, &mut Results { tables: vec![Vec::new()] }, &mut trace);
            moved += trace.moving[0];
            let d = &directions[0];
            let tangent: Vec<f64> = d.state().iter().chain(d.slots()).copied().collect();
            let difference = differences(&model, &mut exec, &start, until, j, sizes[j]);
            for i in 0..tangent.len() {
                if !difference[i].is_finite() { continue; }   // the opening that is not scheduled: infinite
                // relative to the sizes of the two variables: both errors of the differences are about the rounding unit to the power 2/3
                let error = (tangent[i] - difference[i]).abs() * sizes[j] / sizes[i];
                worst = worst.max(error);
                assert!(error < 1e-8, "d {i} / d {j}: tangent {} against difference {}", tangent[i], difference[i]);
            }
        }
        eprintln!("tangents against central differences: worst {worst:.2e} of the variables' sizes");
        assert!(moved > 0, "an opening's time moves with the state");
    }

    #[test]
    fn a_parameter_carried_from_the_start() {
        // the proportional gain and the reference, seeded at time zero and carried through 40 periods
        let mut model = example::model();
        let tangents = Tangents::derive(&mut model).unwrap();
        let mut exec = Interp::new(&model);
        let start = at(&model, &mut exec, 0.0);
        let until = 40.5 * example::SAMPLE;
        for (slot, size) in [(7, 0.01), (5, 24.0)] {
            let mut d = Direction::at(&start);
            d.slots_mut()[slot] = 1.0;
            let mut directions = [d];
            let mut s = start.clone();
            advance(&model, &tangents, &mut exec, &mut Work::new(&model), &mut s, &mut directions, until, &mut Results { tables: vec![Vec::new()] }, &mut Trace::default());
            let difference = differences(&model, &mut exec, &start, until, 2 + slot, size);
            for i in 0..2 {
                let tangent = directions[0].state()[i];
                assert!((tangent - difference[i]).abs() < 1e-8 * [10.0, 24.0][i] / size, "d y{i} / d slot {slot}: {tangent} against {}", difference[i]);
            }
        }
    }
}
