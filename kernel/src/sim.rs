//! The simulation loop. All of a simulation's state is one `State` value: copying it is a snapshot.

use crate::model::Model;

/// Runs model functions; implemented by the interpreter and by compiled code.
pub trait Exec {
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64;
    // NEEDED BY wasmgen.rs: its host compiles between the pieces of a run, so `advance` has to return
    // when there is something to compile; asked once a row.
    /// Whether `advance` should return at the row it has just recorded, short of where it was to go.
    fn pause(&self) -> bool { false }
}

impl Exec for crate::interp::Interp {
    #[inline]
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        crate::interp::Interp::call(self, model, fid, t, slots, y, out)
    }
}

#[derive(Clone)]
pub struct State {
    pub t: f64,
    pub y: Vec<f64>,
    pub slots: Vec<f64>,
    pub output_index: i64,
    pub next_output: f64,
    pub action_index: usize,
    pub n_rhs: u64,
    pub finished: bool,
    /// The time the time-only part of the derivative was last computed for, while it is still valid.
    pub stage_time: f64,
    pub stage_valid: bool,
    /// Whether the slots-only part of the derivative is current.
    pub slots_valid: bool,
    /// What stiffness detection and the exponential stepper keep between intervals (see `expo`).
    pub expo: crate::expo::Memory,
}

/// Recorded rows, one flat row-major table per record.
#[derive(Clone, Default)]
pub struct Results {
    pub tables: Vec<Vec<f64>>,
}

pub struct Work {
    k: [Vec<f64>; 4],
    x: Vec<f64>,
    row: Vec<f64>,
    none: Vec<f64>,
    /// every unit's next event time, as the merged function writes them
    next: Vec<f64>,
    /// per function: does it write slots (which the time-only part of the derivative may read)
    writes: Vec<bool>,
    /// Stiffness detection and the exponential stepper, when one is attached (see `expo::attach`).
    pub expo: Option<Box<crate::expo::Engine>>,
}

impl Work {
    pub fn new(model: &Model) -> Work {
        let n = model.n_state;
        let width = model.records.iter().map(|r| r.width).max().unwrap_or(0);
        // a function matters to the cached parts of the derivative when it writes a slot they read
        let mut read = vec![false; model.n_slot];
        let mut read_all = false;
        if let Some(stage) = model.entry.stage {
            for fid in [stage.slots, stage.time].into_iter().flatten() {
                for i in &model.functions[fid].code {
                    let op = i.op as i64;
                    if op == crate::ops::LOAD && i.b == 0 { read[i.c as usize] = true; }
                    if op == crate::ops::VLOAD && i.b == 0 { read[i.c as usize] = true; read[i.c as usize + 1] = true; }
                    if op == crate::ops::LOADX && i.b == 0 { read_all = true; }
                }
            }
        }
        // without cached parts no function matters to them, and nothing needs looking at
        let writes = model.functions.iter().map(|f| model.entry.stage.is_some() && f.code.iter().any(|i| {
            let op = i.op as i64;
            (op == crate::ops::STORE && i.a == 0 && (read_all || read[i.b as usize]))
                || (op == crate::ops::VSTORE && i.a == 0 && (read_all || read[i.b as usize] || read[i.b as usize + 1]))
                || (op == crate::ops::STOREX && i.a == 0 && (read_all || read[i.b as usize..(i.b + i.c) as usize].iter().any(|&r| r)))
        })).collect();
        Work { k: [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]], x: vec![0.0; n], row: vec![0.0; width], none: vec![0.0; 1], next: vec![0.0; model.entry.units.len().max(1)], writes, expo: None }
    }
}

pub fn initial<E: Exec>(model: &Model, exec: &mut E, work: &mut Work) -> State {
    let mut state = State {
        t: 0.0,
        y: vec![0.0; model.n_state],
        slots: vec![0.0; model.n_slot],
        output_index: 0,
        next_output: 0.0,
        action_index: 0,
        n_rhs: 0,
        finished: false,
        stage_time: 0.0,
        stage_valid: false,
        slots_valid: false,
        expo: Default::default(),
    };
    exec.call(model, model.entry.init, 0.0, &mut state.slots, &mut state.y, &mut work.none);
    let period = model.run.output_period;
    state.output_index = ((state.t / period - 1e-9).ceil() as i64).max(0);
    state.next_output = state.output_index as f64 * period;
    state
}

#[inline]
fn step<E: Exec>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, h: f64) {
    let t = s.t;
    let stage = model.entry.stage;
    let f = model.entry.evaluate;
    // the derivative at one stage; its time-only part is reused while the time and the slots stay the same
    macro_rules! rhs { ($time:expr, $y:expr, $k:expr) => {{
        let time = $time;
        match stage {
            Some(parts) => {
                if let Some(first) = parts.slots {
                    if !s.slots_valid {
                        exec.call(model, first, time, &mut s.slots, $y, &mut work.none);
                        s.slots_valid = true;
                        s.stage_valid = false;
                    }
                }
                if let Some(second) = parts.time {
                    if !(s.stage_valid && s.stage_time == time) {
                        exec.call(model, second, time, &mut s.slots, $y, &mut work.none);
                        s.stage_time = time;
                        s.stage_valid = true;
                    }
                }
                exec.call(model, parts.state, time, &mut s.slots, $y, $k);
            }
            None => { exec.call(model, f, time, &mut s.slots, $y, $k); }
        }
    }}; }
    // the same element-wise arithmetic as plain loops, in a form the compiler turns into vector instructions
    let wide = crate::rk::wide();
    let [k0, k1, k2, k3] = &mut work.k;
    let x = &mut work.x;
    rhs!(t, &mut s.y, k0);
    crate::rk::stage(wide, x, &s.y, h, 0.5, k0);
    rhs!(t + 0.5 * h, x, k1);
    crate::rk::stage(wide, x, &s.y, h, 0.5, k1);
    rhs!(t + 0.5 * h, x, k2);
    crate::rk::last(wide, x, &s.y, h, k2);
    rhs!(t + 1.0 * h, x, k3);
    crate::rk::combine(wide, &mut s.y, h, k0, k1, k2, k3);
    s.t += h;
    s.n_rhs += 4;
}

fn integrate<E: Exec>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, target: f64) {
    let span = target - s.t;
    if span <= 0.0 { return; }
    // with an engine attached: Runge-Kutta only where its step is proven stable, the exponential
    // stepper elsewhere (it may leave a short remainder from a later `s.t` for Runge-Kutta)
    if let Some(mut engine) = work.expo.take() {
        let done = engine.integrate(model, exec, s, target);
        work.expo = Some(engine);
        if done { s.t = target; return; }
    }
    let span = target - s.t;
    if span <= 0.0 { s.t = target; return; }
    let count = ((span / model.run.dt - 1e-9).ceil() as i64).max(1);
    let h = span / count as f64;
    for _ in 0..count { step(model, exec, work, s, h); }
    s.t = target;
}

fn snapshot<E: Exec>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, results: &mut Results) {
    exec.call(model, model.entry.sync, s.t, &mut s.slots, &mut s.y, &mut work.none);
    for (k, record) in model.records.iter().enumerate() {
        exec.call(model, record.fid, s.t, &mut s.slots, &mut s.y, &mut work.row);
        results.tables[k].extend_from_slice(&work.row[..record.width]);
    }
}

/// Advance until `until` (or the model's end, whichever is first), recording rows on the way.
pub fn advance<E: Exec>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, until: f64, results: &mut Results) {
    let run = &model.run;
    let eps = run.time_eps;
    let end = run.end.min(until);
    let entry = &model.entry;
    let units = &entry.units;
    macro_rules! call { ($fid:expr) => {{
        let fid = $fid;
        if work.writes[fid] { s.stage_valid = false; s.slots_valid = false; }
        exec.call(model, fid, s.t, &mut s.slots, &mut s.y, &mut work.none)
    }}; }
    macro_rules! reconcile { () => { if entry.reconcile >= 0 { call!(entry.reconcile as usize); } }; }
    let mut due = vec![false; units.len()];
    // The run ends because every pass either moves time forward, records a row, applies an action
    // or handles a unit's event, and a unit has at most one event at an instant. A model that breaks
    // the last part (a period that is zero, negative or not a number) would hold time still for
    // ever; it is stopped at the first pass that shows it. `handled[k]` is when unit k last had an event.
    let mut handled = vec![f64::NAN; units.len()];
    while !s.finished {
        let mut circuit = f64::INFINITY;
        match entry.next_all {
            Some(all) => {
                exec.call(model, all, s.t, &mut s.slots, &mut s.y, &mut work.next);
                for k in 0..units.len() { circuit = circuit.min(work.next[k]); }
            }
            None => for unit in units { circuit = circuit.min(call!(unit.next)); },
        }
        if circuit < s.t - eps { panic!("the model stopped: an event is due at {circuit}, before the present time {}", s.t); }
        if s.action_index < run.action_times.len() { circuit = circuit.min(run.action_times[s.action_index]); }
        let boundary = end.min(s.next_output).min(circuit);
        if boundary > s.t + eps { integrate(model, exec, work, s, boundary); } else { s.t = boundary; }
        call!(entry.sync);
        if circuit <= s.t + eps {
            let mut applied = false;
            while s.action_index < run.action_times.len() && run.action_times[s.action_index] <= s.t + eps {
                call!(entry.actions[s.action_index]);
                applied = true;
                s.action_index += 1;
            }
            if applied { reconcile!(); call!(entry.sync); }
            match entry.next_all {
                Some(all) => { exec.call(model, all, s.t, &mut s.slots, &mut s.y, &mut work.next); }
                None => for (k, unit) in units.iter().enumerate() { work.next[k] = call!(unit.next); },
            }
            for (k, unit) in units.iter().enumerate() {
                let own = work.next[k] <= s.t + eps;
                if own && handled[k] == s.t { panic!("the model stopped: {} has an event at {} again after handling it", unit.name, s.t); }
                if own { handled[k] = s.t; }
                // an action concerns every unit
                due[k] = applied || own;
            }
            let mut trip = false;
            for (k, unit) in units.iter().enumerate() { if due[k] { trip = (call!(unit.protect) != 0.0) || trip; } }
            if trip { reconcile!(); }
            if run.stop_on_trip && trip { snapshot(model, exec, work, s, results); s.finished = true; break; }
            if trip { call!(entry.sync); }
            for (k, unit) in units.iter().enumerate() { if due[k] && call!(unit.sense) != 0.0 { call!(entry.sync); } }
            for (k, unit) in units.iter().enumerate() { if due[k] { trip = (call!(unit.actuate) != 0.0) || trip; } }
            reconcile!();
            if run.stop_on_trip && trip { snapshot(model, exec, work, s, results); s.finished = true; break; }
        }
        if s.t >= run.end - eps { snapshot(model, exec, work, s, results); s.finished = true; break; }
        if (s.next_output - s.t).abs() < eps {
            snapshot(model, exec, work, s, results);
            s.output_index += 1;
            s.next_output = s.output_index as f64 * run.output_period;
            // NEEDED BY wasmgen.rs: the state is that of a call which was to go up to this row
            if exec.pause() { break; }
        }
        if s.t >= end - eps { break; }
    }
}
