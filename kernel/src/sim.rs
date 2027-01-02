//! The simulation loop. All of a simulation's state is one `State` value: copying it is a snapshot.

use crate::model::Model;

/// Runs model functions; implemented by the interpreter and by compiled code.
pub trait Exec {
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64;
    // NEEDED BY tiered.rs: its host compiles between the pieces of a run, so `advance` has to return
    // when there is something to compile; asked once a row.
    /// Whether `advance` should return at the row it has just recorded, short of where it was to go.
    fn pause(&self) -> bool { false }
}

// The loop below is written once; `tangent` carries directions through it.
/// What a run carries along besides its values. A plain run carries nothing (`()`): every method
/// is empty and the loop is what it was. `tangent` carries directions (how the values change
/// with earlier ones), and is told here what it needs to follow the loop.
pub trait Carry {
    /// Model function `fid` has just been called at the present time, on `s`.
    #[inline(always)]
    fn called<E: Exec>(&mut self, _model: &Model, _exec: &mut E, _fid: usize, _s: &State) {}
    /// Every unit's next event time is in `next`; the loop will go to `boundary` (`end` is where this call of `advance` ends).
    #[inline(always)]
    fn interval<E: Exec>(&mut self, _model: &Model, _exec: &mut E, _s: &State, _next: &[f64], _end: f64, _boundary: f64) {}
    /// The stiffness engine is asked for the interval.
    #[inline(always)]
    fn engine(&mut self) {}
    /// One of `count` Runge-Kutta steps of length `h` from `s` has its four slopes in `k`; the state is not yet moved.
    #[inline(always)]
    fn step<E: Exec>(&mut self, _model: &Model, _exec: &mut E, _s: &State, _h: f64, _count: i64, _k: &[Vec<f64>; 4]) {}
    /// The time is the boundary now; `due`: an event or an action falls there.
    #[inline(always)]
    fn arrived(&mut self, _s: &State, _next: &[f64], _due: bool) {}
}

impl Carry for () {}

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
    /// An adaptive run's step and the error ratio of its last accepted step (see `adaptive`).
    pub h: f64,
    pub error: f64,
    /// What stiffness detection and the exponential stepper keep between intervals (see `expo`).
    pub expo: crate::expo::Memory,
}

/// Recorded rows, one flat row-major table per record.
#[derive(Clone, Default)]
pub struct Results {
    pub tables: Vec<Vec<f64>>,
}

impl Results {
    pub fn new(model: &Model) -> Results { Results { tables: vec![Vec::new(); model.records.len()] } }

    /// Every record's rows as a file of f64 in `directory`, and the names of its columns beside it.
    pub fn write(&self, model: &Model, directory: &str) -> std::io::Result<()> {
        std::fs::create_dir_all(directory)?;
        for (record, table) in model.records.iter().zip(&self.tables) {
            // (a value at a time into room that is there: the bytes one by one took ten times as long)
            let mut bytes = Vec::with_capacity(8 * table.len());
            for value in table { bytes.extend_from_slice(&value.to_le_bytes()); }
            std::fs::write(format!("{directory}/{}.f64", record.name), &bytes)?;
            std::fs::write(format!("{directory}/{}.columns.json", record.name), serde_json::to_string(&record.columns).unwrap())?;
        }
        Ok(())
    }
}

pub struct Work {
    k: [Vec<f64>; 4],
    x: Vec<f64>,
    row: Vec<f64>,
    none: Vec<f64>,
    /// every unit's next event time, as the merged function writes them
    next: Vec<f64>,
    /// Stiffness detection and the exponential stepper, when one is attached (see `expo::attach`).
    pub expo: Option<Box<crate::expo::Engine>>,
    /// What watching a model's devices takes, when it has any (see `Events`).
    watched: Option<Box<Watched>>,
    /// The stages of an adaptive step, when the run has one.
    stages: Vec<Vec<f64>>,
}

/// The values a model's watched devices are looked at with (see `watched`, `settle`).
struct Watched {
    /// the state at the start of the step and at its end, and the derivative there
    y0: Vec<f64>,
    y1: Vec<f64>,
    f1: Vec<f64>,
    /// a state between them, and the state just before an instant that `settle` hands on
    x: Vec<f64>,
    left: Vec<f64>,
    /// per device: its margin where the step starts, the margins just computed, its scheduled time
    m0: Vec<f64>,
    m: Vec<f64>,
    due: Vec<f64>,
    pending: Vec<bool>,
    /// instants found in a row that did not move time
    stalled: usize,
    /// what locating cost (see `Work::located`)
    counts: [u64; 4],
}

impl Work {
    pub fn new(model: &Model) -> Work {
        let n = model.n_state;
        let width = model.records.iter().map(|r| r.width).max().unwrap_or(0);
        let watched = model.entry.events.as_ref().map(|events| {
            let count = events.change.len();
            Box::new(Watched { y0: vec![0.0; n], y1: vec![0.0; n], f1: vec![0.0; n], x: vec![0.0; n], left: vec![0.0; n],
                               m0: vec![0.0; count], m: vec![0.0; count], due: vec![f64::INFINITY; count], pending: vec![false; count], stalled: 0, counts: [0; 4] })
        });
        let stages = if model.run.adaptive.is_some() { vec![vec![0.0; n]; 9] } else { Vec::new() };
        Work { k: [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]], x: vec![0.0; n], row: vec![0.0; width], none: vec![0.0; 1], next: vec![0.0; model.entry.units.len().max(1)], expo: None, watched, stages }
    }
}

impl Work {
    /// For a model with watched devices: the instants found inside steps, the derivatives they took (the one at a
    /// step's end and the steps again to the instant), the looks at the devices on the cubic, the steps taken again.
    pub fn located(&self) -> Option<[u64; 4]> { self.watched.as_ref().map(|w| w.counts) }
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
        h: model.run.adaptive.as_ref().and_then(|a| a.h).unwrap_or(f64::NAN),
        error: model.run.adaptive.as_ref().map_or(0.0, |a| a.error),
        expo: Default::default(),
    };
    // (the open parameters' values are the model's once they are known to go together: `fold::settle`)
    assert!(model.settled, "a model's parameters are settled (fold::settle) before it runs");
    crate::model::Parameter::place(&model.parameters, &mut state.slots);
    exec.call(model, model.entry.init, 0.0, &mut state.slots, &mut state.y, &mut work.none);
    // the devices settle as the model is made, what it does then follows, and they settle again as the run starts
    if let Some(events) = &model.entry.events {
        settle(model, exec, work, &mut state, false, &mut ());
        if let Some(start) = events.start { exec.call(model, start, 0.0, &mut state.slots, &mut state.y, &mut work.none); }
        settle(model, exec, work, &mut state, false, &mut ());
    }
    let period = model.run.output_period;
    state.output_index = ((state.t / period - 1e-9).ceil() as i64).max(0);
    state.next_output = state.output_index as f64 * period;
    state
}

/// A run from the start to `until`, with the stiffness engine `expo` if there is one: what it
/// worked with (which has the engine), the state it came to and its rows.
pub fn run<E: Exec>(model: &Model, exec: &mut E, expo: Option<Box<crate::expo::Engine>>, until: f64) -> (Work, State, Results) {
    let mut work = Work { expo, ..Work::new(model) };
    let mut state = initial(model, exec, &mut work);
    let mut results = Results::new(model);
    advance(model, exec, &mut work, &mut state, until, &mut results);
    (work, state, results)
}

#[inline]
fn step<E: Exec, C: Carry>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, h: f64, count: i64, carry: &mut C) {
    let t = s.t;
    let f = model.entry.evaluate;
    macro_rules! rhs { ($time:expr, $y:expr, $k:expr) => { exec.call(model, f, $time, &mut s.slots, $y, $k) }; }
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
    carry.step(model, exec, s, h, count, &work.k);
    let [k0, k1, k2, k3] = &work.k;
    crate::rk::combine(wide, &mut s.y, h, k0, k1, k2, k3);
    s.t += h;
    s.n_rhs += 4;
}

/// The Runge–Kutta steps that cover `span`: how many, and how long each. (The stiffness engine
/// judges that step before it is taken: it asks here.)
pub fn steps(model: &Model, span: f64) -> (i64, f64) {
    let count = ((span / model.run.dt - 1e-9).ceil() as i64).max(1);
    (count, span / count as f64)
}

fn integrate<E: Exec, C: Carry>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, target: f64, carry: &mut C) {
    let span = target - s.t;
    if span <= 0.0 { return; }
    if let Some(settings) = &model.run.adaptive { adaptive(model, exec, work, s, target, settings); s.t = target; return; }
    if model.entry.events.is_some() { watched(model, exec, work, s, target, carry); s.t = target; return; }
    // with an engine attached: Runge-Kutta only where its step is proven stable, the exponential
    // stepper elsewhere (it may leave a short remainder from a later `s.t` for Runge-Kutta)
    if let Some(mut engine) = work.expo.take().filter(|_| !crate::host::failed()) {
        let done = engine.integrate(model, exec, s, target);
        work.expo = Some(engine);
        carry.engine();
        if done { s.t = target; return; }
    }
    let span = target - s.t;
    if span <= 0.0 { s.t = target; return; }
    let (count, h) = steps(model, span);
    // (a run that stops ends at once: `host::fail`)
    for _ in 0..count { if crate::host::failed() { break; } step(model, exec, work, s, h, count, carry); }
    s.t = target;
}

/// The instants closer to `t` than this are one, for a model with watched devices.
fn resolution(model: &Model, t: f64) -> f64 { model.entry.events.as_ref().map_or(0.0, |events| events.resolution * t.abs().max(1.0)) }

/// The watched devices' margins at the present time and state (the watch function syncs first),
/// and their scheduled times.
fn look<E: Exec, C: Carry>(model: &Model, exec: &mut E, s: &mut State, w: &mut Watched, carry: &mut C) {
    let events = model.entry.events.as_ref().unwrap();
    exec.call(model, events.watch, s.t, &mut s.slots, &mut s.y, &mut w.m);
    carry.called(model, exec, events.watch, s);
    if let Some(scheduled) = events.scheduled {
        exec.call(model, scheduled, s.t, &mut s.slots, &mut s.y, &mut w.due);
        carry.called(model, exec, scheduled, s);
    }
}

/// Bring the watched devices to a pattern that holds at the present time: a device is pending
/// when its margin is below zero or its scheduled time has come; every pending one is changed,
/// each after its margin and time are looked at again (an earlier change can settle it), and
/// this is repeated until none is pending. `left`: the first changes are told the state just
/// before the instant (the watched values' `left`), not the present one. A model that does not
/// settle in its own count of passes is stopped, as it would hold time still for ever.
fn settle<E: Exec, C: Carry>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, mut left: bool, carry: &mut C) {
    let events = model.entry.events.as_ref().unwrap();
    let mut w = work.watched.take().unwrap();
    for _ in 0..events.passes {
        if crate::host::failed() { work.watched = Some(w); return; }
        look(model, exec, s, &mut w, carry);
        let now = s.t + resolution(model, s.t);
        for k in 0..events.change.len() { w.pending[k] = w.m[k] < 0.0 || w.due[k] <= now; }
        if !w.pending.contains(&true) {
            w.m0.copy_from_slice(&w.m);
            work.watched = Some(w);
            return;
        }
        for k in 0..events.change.len() {
            if !w.pending[k] { continue; }
            look(model, exec, s, &mut w, carry);
            if w.due[k] <= now || w.m[k] < 0.0 {
                if !left { w.left.copy_from_slice(&s.y); }
                exec.call(model, events.change[k], s.t, &mut s.slots, &mut s.y, &mut w.left);
                carry.called(model, exec, events.change[k], s);
            }
        }
        left = false;
    }
    panic!("the model stopped: its devices cannot settle without time advancing (at {})", s.t);
}

/// `integrate` for a model with watched devices: Runge-Kutta steps, each followed by a look at
/// the devices' margins. Where a margin is below zero at a step's end, the step is taken again
/// up to the earliest instant where one of those reaches zero, and the devices settle there; a
/// device's scheduled time ends the steps as a boundary does. The instant is found on the cubic
/// that the step's ends and their derivatives make (a derivative more), without stepping again.
/// (No stiffness engine: it is not attached to such a model.)
fn watched<E: Exec, C: Carry>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, target: f64, carry: &mut C) {
    let events = model.entry.events.as_ref().unwrap();
    settle(model, exec, work, s, false, carry);
    while s.t < target - resolution(model, target) && !crate::host::failed() {
        let w = work.watched.as_mut().unwrap();
        let scheduled = w.due.iter().fold(f64::INFINITY, |least, &due| if due < least { due } else { least });
        let end = target.min(scheduled);
        let (count, h) = steps(model, end - s.t);
        let mut found = None;
        for k in 0..count {
            let (t0, w) = (s.t, work.watched.as_mut().unwrap());
            w.y0.copy_from_slice(&s.y);
            step(model, exec, work, s, h, count, carry);
            if k + 1 == count { s.t = end; }
            let w = work.watched.as_mut().unwrap();
            look(model, exec, s, w, carry);
            if w.m.iter().all(|&m| m >= 0.0) { w.m0.copy_from_slice(&w.m); w.stalled = 0; continue; }
            found = Some((t0, s.t - t0));
            break;
        }
        let Some((t0, h)) = found else {
            if end < target { settle(model, exec, work, s, false, carry); }
            continue;
        };
        // the cubic through the step's ends, with the derivatives there: the first stage's, and one more
        let mut w = work.watched.take().unwrap();
        w.y1.copy_from_slice(&s.y);
        exec.call(model, model.entry.evaluate, s.t, &mut s.slots, &mut w.y1, &mut w.f1);
        s.n_rhs += 1;
        w.counts[0] += 1;
        w.counts[1] += 1;
        let f0 = &work.k[0];
        let at = |w: &mut Watched, theta: f64| {
            let (a, b) = (1.0 - theta, theta);
            let (h00, h10, h01, h11) = ((1.0 + 2.0 * b) * a * a, b * a * a, b * b * (3.0 - 2.0 * b), -b * b * a);
            for i in 0..w.x.len() { w.x[i] = h00 * w.y0[i] + h10 * h * f0[i] + h01 * w.y1[i] + h11 * h * w.f1[i]; }
        };
        // the least margin of the devices that are below zero at the end, along the cubic: from
        // at or above zero to below, to the model's resolution of time (Illinois' false position)
        let crossing: Vec<usize> = (0..w.m.len()).filter(|&k| w.m[k] < 0.0).collect();
        let least = |m: &[f64]| crossing.iter().fold(f64::INFINITY, |least, &k| if m[k] < least { m[k] } else { least });
        let past = least(&w.m);
        let (mut lo, mut hi, mut low, mut high, mut kept) = (0.0, 1.0, least(&w.m0), past, 0i8);
        while (hi - lo) * h > resolution(model, t0) && !crate::host::failed() {
            let mut theta = (lo * high - hi * low) / (high - low);
            if !(theta > lo && theta < hi) { theta = 0.5 * (lo + hi); }
            if !(theta > lo && theta < hi) { break; }
            at(&mut w, theta);
            exec.call(model, events.watch, t0 + theta * h, &mut s.slots, &mut w.x, &mut w.m);
            w.counts[2] += 1;
            let value = least(&w.m);
            if value < 0.0 {
                (hi, high) = (theta, value);
                if kept == -1 { low *= 0.5; }
                kept = -1;
            } else {
                (lo, low) = (theta, value);
                if kept == 1 { high *= 0.5; }
                kept = 1;
            }
        }
        // the state just before the instant: on the cubic, where the margins are not yet below zero
        at(&mut w, lo);
        w.left.copy_from_slice(&w.x);
        work.watched = Some(w);
        // One step from the step's start to the instant. The cubic and the steps differ by their errors: where the
        // state the step comes to is not yet past the crossing, that state is the one just before, and the instant
        // is looked for again on the steps themselves, between there and the step's end (where it is past).
        let mut theta = hi;
        (high, kept) = (past, 0);
        loop {
            s.y.copy_from_slice(&work.watched.as_ref().unwrap().y0);
            s.t = t0;
            step(model, exec, work, s, theta * h, 1, carry);
            s.t = t0 + theta * h;
            let w = work.watched.as_mut().unwrap();
            w.counts[1] += 4;
            w.counts[3] += 1;
            look(model, exec, s, w, carry);
            let value = least(&w.m);
            if value < 0.0 || crate::host::failed() { break; }
            w.left.copy_from_slice(&s.y);
            let a = theta;
            low = value;
            if kept == 1 { high *= 0.5; }
            kept = 1;
            if (1.0 - a) * h <= resolution(model, t0) {
                s.y.copy_from_slice(&w.y1);
                s.t = t0 + h;
                break;
            }
            theta = (a * high - low) / (high - low);
            if !(theta > a && theta < 1.0) { theta = 0.5 * (a + 1.0); }
            if !(theta > a && theta < 1.0) { theta = 1.0; }
        }
        let w = work.watched.as_mut().unwrap();
        w.stalled = if s.t - t0 <= resolution(model, t0) { w.stalled + 1 } else { 0 };
        if w.stalled >= events.passes { panic!("the model stopped: its devices change again and again without time advancing (at {})", s.t); }
        let left = scheduled > s.t + resolution(model, s.t);
        settle(model, exec, work, s, left, carry);
    }
}

/// `integrate` for a run whose step an error estimate chooses: the Dormand-Prince pair of orders
/// five and four, the step and the last error ratio carried from interval to interval in the
/// state. Its arithmetic is the exported simulator's, operation for operation.
fn adaptive<E: Exec>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, target: f64, a: &crate::model::Adaptive) {
    let span = target - s.t;
    let max_step = a.max_step.unwrap_or(f64::INFINITY);
    // std::min(a, b) and std::max(a, b), as C++ has them
    let min = |a: f64, b: f64| if b < a { b } else { a };
    let max = |a: f64, b: f64| if a < b { b } else { a };
    let mut h = if s.h.is_finite() { s.h } else { span };
    h = min(h, min(span, max_step));
    let f = model.entry.evaluate;
    let [k1, k2, k3, k4, k5, k6, k7, x, y1] = &mut work.stages[..] else { unreachable!() };
    macro_rules! rhs { ($time:expr, $y:expr, $k:expr) => {{ exec.call(model, f, $time, &mut s.slots, $y, $k); s.n_rhs += 1; }}; }
    rhs!(s.t, &mut s.y, k1);
    let end_epsilon = 1e-15 * max(1.0, target.abs());
    let wide = crate::rk::wide();
    while s.t < target - end_epsilon && !crate::host::failed() {
        let t = s.t;
        if t + h > target { h = target - t; }
        crate::rk::sum(wide, x, &s.y, h, [0.2], [k1]);
        rhs!(t + h * 0.2, x, k2);
        crate::rk::sum(wide, x, &s.y, h, [0.075, 0.225], [k1, k2]);
        rhs!(t + h * 0.3, x, k3);
        crate::rk::sum(wide, x, &s.y, h, [0.9777777777777777, -3.7333333333333334, 3.5555555555555554], [k1, k2, k3]);
        rhs!(t + h * 0.8, x, k4);
        crate::rk::sum(wide, x, &s.y, h, [2.9525986892242035, -11.595793324188385, 9.822892851699436, -0.2908093278463649], [k1, k2, k3, k4]);
        rhs!(t + h * 0.8888888888888888, x, k5);
        crate::rk::sum(wide, x, &s.y, h, [2.8462752525252526, -10.757575757575758, 8.906422717743473, 0.2784090909090909, -0.2735313036020583], [k1, k2, k3, k4, k5]);
        rhs!(t + h * 1.0, x, k6);
        crate::rk::sum(wide, y1, &s.y, h, [0.09114583333333333, 0.44923629829290207, 0.6510416666666666, -0.322376179245283, 0.13095238095238096], [k1, k3, k4, k5, k6]);
        rhs!(t + h, y1, k7);
        let error = crate::rk::error(&s.y, y1, h, [0.0012326388888888888, -0.0042527702905061394, 0.03697916666666667, -0.05086379716981132, 0.0419047619047619, -0.025],
                                     [k1, k3, k4, k5, k6, k7], a.atol, a.rtol);
        if error <= 1.0 || h <= 1e-15 {
            s.t += h;
            s.y.copy_from_slice(y1);
            std::mem::swap(k1, k7);
            let factor = if error == 0.0 { 5.0 } else { a.safety * libm::pow(error, -0.14) * libm::pow(s.error, 0.08) };
            let factor = if factor < 0.2 { 0.2 } else if 5.0 < factor { 5.0 } else { factor };
            s.error = max(error, 1e-4);
            h = min(h * factor, max_step);
        } else {
            h *= max(0.1, a.safety * libm::pow(error, -0.25));
        }
    }
    s.h = h;
}

fn snapshot<E: Exec, C: Carry>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, results: &mut Results, carry: &mut C) {
    exec.call(model, model.entry.sync, s.t, &mut s.slots, &mut s.y, &mut work.none);
    carry.called(model, exec, model.entry.sync, s);
    for (k, record) in model.records.iter().enumerate() {
        exec.call(model, record.fid, s.t, &mut s.slots, &mut s.y, &mut work.row);
        results.tables[k].extend_from_slice(&work.row[..record.width]);
    }
}

/// Advance until `until` (or the model's end, whichever is first), recording rows on the way.
pub fn advance<E: Exec>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, until: f64, results: &mut Results) {
    advance_with(model, exec, work, s, until, results, &mut ())
}

/// `advance`, with something carried along (see `Carry`).
pub fn advance_with<E: Exec, C: Carry>(model: &Model, exec: &mut E, work: &mut Work, s: &mut State, until: f64, results: &mut Results, carry: &mut C) {
    let run = &model.run;
    let eps = run.time_eps;
    let end = run.end.min(until);
    // asked to go to a time that is past, there is nothing to do; without this
    // the time was set back to it, with the state left as it was.
    if end < s.t { return; }
    let entry = &model.entry;
    let units = &entry.units;
    macro_rules! call { ($fid:expr) => {{
        let fid = $fid;
        let value = exec.call(model, fid, s.t, &mut s.slots, &mut s.y, &mut work.none);
        carry.called(model, exec, fid, s);
        value
    }}; }
    macro_rules! reconcile { () => { if entry.reconcile >= 0 { call!(entry.reconcile as usize); } }; }
    // What a model sums over time (see `Entry`) is brought up to the present before an event
    // changes anything and before what a trip changes, and started again after the event.
    macro_rules! accumulate { () => { if let Some(fid) = entry.accumulate { call!(fid); } }; }
    let mut due = vec![false; units.len()];
    // The run ends because every pass either moves time forward, records a row, applies an action
    // or handles a unit's event, and a unit has at most one event at an instant. A model that breaks
    // the last part (a period that is zero, negative or not a number) would hold time still for
    // ever; it is stopped at the first pass that shows it. `handled[k]` is when unit k last had an event.
    let mut handled = vec![f64::NAN; units.len()];
    // with a unit that goes with every boundary, a boundary can be its tick alone and no event of the circuit
    let ticks = units.iter().any(|unit| unit.every);
    // a failed call of the host's (`host`) ends the run where it failed: at its instant, before a row
    while !s.finished && !crate::host::failed() {
        let mut circuit = f64::INFINITY;
        match entry.next_all {
            Some(all) => {
                exec.call(model, all, s.t, &mut s.slots, &mut s.y, &mut work.next);
                for k in 0..units.len() { circuit = circuit.min(work.next[k]); }
            }
            None => for (k, unit) in units.iter().enumerate() { work.next[k] = call!(unit.next); circuit = circuit.min(work.next[k]); },
        }
        if circuit < s.t - eps { panic!("the model stopped: an event is due at {circuit}, before the present time {}", s.t); }
        if s.action_index < run.action_times.len() { circuit = circuit.min(run.action_times[s.action_index]); }
        let boundary = end.min(s.next_output).min(circuit);
        carry.interval(model, exec, s, &work.next, end, boundary);
        if boundary > s.t + eps { integrate(model, exec, work, s, boundary, carry); } else { s.t = boundary; }
        carry.arrived(s, &work.next, circuit <= s.t + eps);
        call!(entry.sync);
        // (a stop in the steps or the sync ends the run at this instant, before anything more of it is done)
        if crate::host::failed() { break; }
        if circuit <= s.t + eps {
            let of_circuit = !ticks || run.action_times.get(s.action_index).is_some_and(|&at| at <= s.t + eps)
                || units.iter().enumerate().any(|(k, unit)| !unit.every && work.next[k] <= s.t + eps);
            if of_circuit { accumulate!(); }
            let mut applied = false;
            while s.action_index < run.action_times.len() && run.action_times[s.action_index] <= s.t + eps {
                call!(entry.actions[s.action_index]);
                applied = true;
                s.action_index += 1;
            }
            if applied { reconcile!(); call!(entry.sync); }
            if crate::host::failed() { break; }
            if entry.events.is_some() { settle(model, exec, work, s, false, carry); }
            match entry.next_all {
                Some(all) => { exec.call(model, all, s.t, &mut s.slots, &mut s.y, &mut work.next); }
                None => for (k, unit) in units.iter().enumerate() { work.next[k] = call!(unit.next); },
            }
            for (k, unit) in units.iter().enumerate() {
                let own = work.next[k] <= s.t + eps;
                if own && handled[k] == s.t { panic!("the model stopped: {} has an event at {} again after handling it", unit.name, s.t); }
                if own { handled[k] = s.t; }
                // an action concerns every unit
                due[k] = applied || own || unit.every;
            }
            let mut trip = false;
            for (k, unit) in units.iter().enumerate() { if due[k] { trip = (call!(unit.protect) != 0.0) || trip; } }
            if crate::host::failed() { break; }
            if trip { reconcile!(); accumulate!(); }
            if run.stop_on_trip && trip { snapshot(model, exec, work, s, results, carry); s.finished = true; break; }
            if trip { call!(entry.sync); }
            for (k, unit) in units.iter().enumerate() { if due[k] && call!(unit.sense) != 0.0 { call!(entry.sync); } }
            for (k, unit) in units.iter().enumerate() { if due[k] { trip = (call!(unit.actuate) != 0.0) || trip; } }
            reconcile!();
            if trip { accumulate!(); }
            if entry.events.is_some() { settle(model, exec, work, s, false, carry); }
            if run.stop_on_trip && trip { snapshot(model, exec, work, s, results, carry); s.finished = true; break; }
            if let Some(reseed) = entry.reseed { if of_circuit || trip { call!(reseed); } }
            if crate::host::failed() { break; }
        }
        if s.t >= run.end - eps { snapshot(model, exec, work, s, results, carry); s.finished = true; break; }
        if (s.next_output - s.t).abs() < eps {
            snapshot(model, exec, work, s, results, carry);
            s.output_index += 1;
            s.next_output = s.output_index as f64 * run.output_period;
            // NEEDED BY tiered.rs: the state is that of a call which was to go up to this row
            if exec.pause() { break; }
        }
        if s.t >= end - eps { break; }
    }
}

#[cfg(test)]
mod tests {
    //! The event loop on models small enough to say what must come out: every time is a whole
    //! number of ticks of 1/1024 s, so every event time, row time and count is exact and is
    //! compared for equality. What a model means is written down a second time, in whole ticks
    //! (`expected`), and the loop is held to it under every executor and in pieces.
    use super::*;
    use crate::interp::Interp;
    use crate::ops::*;

    const TICK: f64 = 1.0 / 1024.0;
    /// the models' time tolerance
    const EPS: f64 = TICK / 1048576.0;
    // slots: the rate of the first state, counts of actions, syncs and reconciles, a number the
    // units raise and the copy of it that a sync makes, then per unit its next event time and
    // counts of its events and of the calls of its three functions
    const RATE: usize = 0;
    const ACTIONS: usize = 1;
    const SYNCS: usize = 2;
    const RECONCILES: usize = 3;
    const RAW: usize = 4;
    const SEEN: usize = 5;
    const PER_UNIT: usize = 5;
    const NEXT: usize = 0;
    const COUNT: usize = 1;
    const PROTECTS: usize = 2;
    const SENSES: usize = 3;
    const ACTUATES: usize = 4;
    fn unit_slot(unit: usize, what: usize) -> usize { 6 + PER_UNIT * unit + what }

    /// A model: units with an event every `period` ticks from tick `first` on, actions at given
    /// ticks, an output every `output` ticks, an end. Three states when `states`: one that grows
    /// at the rate the events set, a clock, and one whose derivative depends on the time and on
    /// both (so that the steps between events matter to the last bit). An event of an even unit
    /// adds 1 to the rate, of an odd unit takes it from 3 (the order of two events at one instant
    /// shows); an action doubles it and adds 5. A unit trips when its protection (or, with
    /// `trip.2`, its actuation) finds it has had `trip.1` events. So that a sync that is left out
    /// shows: an event also adds to the rate the copy the last sync made of a number, and then
    /// raises the number; with `sense_sync` so does every sensing, which then asks for a sync.
    #[derive(Clone)]
    struct Bench {
        units: Vec<(u32, u32)>,
        actions: Vec<u32>,
        output: u32,
        end: u32,
        /// the Runge–Kutta step, in ticks
        dt: f64,
        states: bool,
        trip: Option<(usize, u32, bool)>,
        stop_on_trip: bool,
        /// every unit's sensing asks for a sync
        sense_sync: bool,
        /// how far after their ticks the actions are, as a fraction of the time tolerance (below 1:
        /// within rounding of the tick, which is then still the instant they are applied at)
        action_late: f64,
    }

    impl Bench {
        fn plain(units: &[(u32, u32)], actions: &[u32], output: u32, end: u32) -> Bench {
            Bench { units: units.to_vec(), actions: actions.to_vec(), output, end, dt: 1.0, states: true, trip: None, stop_on_trip: false, sense_sync: false, action_late: 0.0 }
        }
        fn n_state(&self) -> usize { if self.states { 3 } else { 0 } }
        fn n_slot(&self) -> usize { 6 + PER_UNIT * self.units.len() }
        fn width(&self) -> usize { 1 + self.n_state() + self.n_slot() }

        fn model(&self) -> Model {
            let mut pool: Vec<f64> = Vec::new();
            let mut k = |value: f64| -> i64 {
                match pool.iter().position(|v| v.to_bits() == value.to_bits()) { Some(at) => at as i64, None => { pool.push(value); pool.len() as i64 - 1 } }
            };
            let (zero, one) = (k(0.0), k(1.0));
            // slot += 1, through registers 1 and 2
            let count = |slot: usize| -> Vec<[i64; 6]> { vec![[LOAD, 1, 0, slot as i64, 0, 0], [CONST, 2, one, 0, 0, 0], [ADD, 1, 1, 2, 0, 0], [STORE, 0, slot as i64, 1, 0, 0]] };
            let mut functions: Vec<(String, &str, Vec<[i64; 6]>, (&str, usize))> = Vec::new();
            let mut init = vec![[CONST, 0, one, 0, 0, 0], [STORE, 0, RATE as i64, 0, 0, 0]];
            for (u, &(_, first)) in self.units.iter().enumerate() {
                init.extend([[CONST, 1, k(first as f64 * TICK), 0, 0, 0], [STORE, 0, unit_slot(u, NEXT) as i64, 1, 0, 0]]);
            }
            functions.push(("init".into(), "", init, ("", 0)));
            let evaluate = if self.states { vec![
                [LOAD, 1, 0, RATE as i64, 0, 0], [STORE, 2, 0, 1, 0, 0],
                [CONST, 2, one, 0, 0, 0], [STORE, 2, 1, 2, 0, 0],
                [LOAD, 3, 1, 0, 0, 0], [LOAD, 4, 1, 2, 0, 0], [MUL, 5, 0, 3, 0, 0], [SUB, 6, 5, 4, 0, 0], [STORE, 2, 2, 6, 0, 0],
            ] } else { Vec::new() };
            functions.push(("evaluate".into(), "f", evaluate, ("", 0)));
            let mut sync = count(SYNCS);
            sync.extend([[LOAD, 3, 0, RAW as i64, 0, 0], [STORE, 0, SEEN as i64, 3, 0, 0]]);
            functions.push(("sync".into(), "f", sync, ("", 0)));
            let mut record = vec![[STORE, 2, 0, 0, 0, 0]];
            for j in 0..self.n_state() { record.extend([[LOAD, 1, 1, j as i64, 0, 0], [STORE, 2, 1 + j as i64, 1, 0, 0]]); }
            for s in 0..self.n_slot() { record.extend([[LOAD, 1, 0, s as i64, 0, 0], [STORE, 2, (1 + self.n_state() + s) as i64, 1, 0, 0]]); }
            functions.push(("record".into(), "f", record, ("", 0)));
            functions.push(("reconcile".into(), "f", count(RECONCILES), ("", 0)));
            for (u, &(period, first)) in self.units.iter().enumerate() {
                let slot = |what: usize| unit_slot(u, what) as i64;
                let trips = |at_actuate: bool| self.trip.filter(|trip| trip.0 == u && trip.2 == at_actuate).map(|trip| trip.1);
                functions.push((format!("next{u}"), "", vec![[LOAD, 0, 0, slot(NEXT), 0, 0]], ("f", 0)));
                let mut protect = count(unit_slot(u, PROTECTS));
                match trips(false) {
                    Some(events) => protect.extend([[LOAD, 3, 0, slot(COUNT), 0, 0], [CONST, 4, k(events as f64), 0, 0, 0], [EQ, 0, 3, 4, 0, 0], [B2F, 5, 0, 0, 0, 0]]),
                    None => protect.push([CONST, 5, zero, 0, 0, 0]),
                }
                functions.push((format!("protect{u}"), "f", protect, ("f", 5)));
                let mut sense = count(unit_slot(u, SENSES));
                if self.sense_sync { sense.extend(count(RAW)); }
                sense.push([CONST, 5, if self.sense_sync { one } else { zero }, 0, 0, 0]);
                functions.push((format!("sense{u}"), "f", sense, ("f", 5)));
                // an action concerns every unit, so this is called when the unit has no event too
                let mut actuate = count(unit_slot(u, ACTUATES));
                actuate.extend([
                    [CONST, 10, zero, 0, 0, 0],
                    [LOAD, 3, 0, slot(NEXT), 0, 0], [LE, 0, 3, 0, 0, 0], [IF, 0, 0, 0, 0, 0],
                    [LOAD, 4, 0, slot(COUNT), 0, 0], [ADD, 4, 4, 2, 0, 0], [STORE, 0, slot(COUNT), 4, 0, 0],
                    [CONST, 5, k(period as f64 * TICK), 0, 0, 0], [MUL, 6, 4, 5, 0, 0], [CONST, 7, k(first as f64 * TICK), 0, 0, 0], [ADD, 6, 6, 7, 0, 0], [STORE, 0, slot(NEXT), 6, 0, 0],
                    [LOAD, 8, 0, RATE as i64, 0, 0], [LOAD, 9, 0, SEEN as i64, 0, 0], [ADD, 8, 8, 9, 0, 0],
                ]);
                if u % 2 == 0 { actuate.push([ADD, 8, 8, 2, 0, 0]); } else { actuate.extend([[CONST, 9, k(3.0), 0, 0, 0], [SUB, 8, 9, 8, 0, 0]]); }
                actuate.extend([[STORE, 0, RATE as i64, 8, 0, 0], [LOAD, 9, 0, RAW as i64, 0, 0], [ADD, 9, 9, 2, 0, 0], [STORE, 0, RAW as i64, 9, 0, 0]]);
                if let Some(events) = trips(true) { actuate.extend([[CONST, 9, k(events as f64), 0, 0, 0], [EQ, 1, 4, 9, 0, 0], [B2F, 10, 1, 0, 0, 0]]); }
                actuate.push([END, 0, 0, 0, 0, 0]);
                functions.push((format!("actuate{u}"), "f", actuate, ("f", 10)));
            }
            let (two, five) = (k(2.0), k(5.0));
            for a in 0..self.actions.len() {
                let mut action = count(ACTIONS);
                action.extend([[LOAD, 3, 0, RATE as i64, 0, 0], [CONST, 4, two, 0, 0, 0], [MUL, 3, 3, 4, 0, 0], [CONST, 4, five, 0, 0, 0], [ADD, 3, 3, 4, 0, 0], [STORE, 0, RATE as i64, 3, 0, 0]]);
                functions.push((format!("action{a}"), "f", action, ("", 0)));
            }
            let text = |f: &(String, &str, Vec<[i64; 6]>, (&str, usize))| format!(
                r#"{{"name": "{}", "params": "{}", "nf": 11, "nb": 2, "ret": ["{}", {}], "code": [{}]}}"#,
                f.0, f.1, f.3.0, f.3.1, f.2.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
            let units: Vec<String> = (0..self.units.len()).map(|u| format!(
                r#"{{"name": "unit{u}", "next": {}, "protect": {}, "sense": {}, "actuate": {}}}"#, 5 + 4 * u, 6 + 4 * u, 7 + 4 * u, 8 + 4 * u)).collect();
            let first_action = 5 + 4 * self.units.len();
            let json = format!(
                r#"{{"n_state": {}, "n_slot": {}, "pool": [{}], "functions": [{}],
                    "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": 4, "units": [{}], "actions": [{}]}},
                    "run": {{"end": {:?}, "output_period": {:?}, "dt": {:?}, "time_eps": {:?}, "action_times": [{}], "stop_on_trip": {}}},
                    "records": [{{"name": "states", "columns": [], "width": {}, "fid": 3}}], "slot_names": []}}"#,
                self.n_state(), self.n_slot(), pool.iter().map(|v| format!("\"{v:?}\"")).collect::<Vec<_>>().join(","),
                functions.iter().map(text).collect::<Vec<_>>().join(","), units.join(","),
                (0..self.actions.len()).map(|a| (first_action + a).to_string()).collect::<Vec<_>>().join(","),
                self.end as f64 * TICK, self.output as f64 * TICK, self.dt * TICK, EPS,
                self.actions.iter().map(|&t| format!("{:?}", t as f64 * TICK + self.action_late * EPS)).collect::<Vec<_>>().join(","), self.stop_on_trip, self.width());
            Model::parse(&json).expect("the test model")
        }

        /// What the model means, in whole ticks: per row its tick, the first state as it would
        /// be without rounding, and the slots (the count of syncs left out: it is how the loop
        /// does its work, not what the model asks; where a sync is due is part of the meaning:
        /// after time has moved, after an action, after a trip, after a sensing that asks for
        /// one, before a row). And the largest magnitude the first state had.
        fn expected(&self) -> (Vec<(u32, f64, Vec<f64>)>, f64) {
            let units = self.units.len();
            let (mut rate, mut actions, mut reconciles, mut raw) = (1.0f64, 0u32, 0u32, 0u32);
            // the copy of `raw` made by the last sync
            let mut seen;
            let mut next: Vec<u32> = self.units.iter().map(|unit| unit.1).collect();
            let mut counts = vec![[0u32; 4]; units];
            let (mut t, mut y, mut largest) = (0u32, 0.0f64, 0.0f64);
            let (mut action, mut output) = (0usize, 0u32);
            let mut rows = Vec::new();
            loop {
                let circuit = next.iter().copied().chain(self.actions.get(action).copied()).min().unwrap_or(u32::MAX);
                let boundary = self.end.min(output).min(circuit);
                y += rate * ((boundary - t) as f64 * TICK);
                largest = largest.max(y.abs());
                t = boundary;
                seen = raw;
                let mut stop = false;
                if circuit <= t {
                    let mut applied = false;
                    while action < self.actions.len() && self.actions[action] <= t { rate = 2.0 * rate + 5.0; actions += 1; action += 1; applied = true; }
                    if applied { reconciles += 1; seen = raw; }
                    let due: Vec<bool> = (0..units).map(|u| applied || next[u] <= t).collect();
                    let mut trip = false;
                    for u in 0..units { if due[u] {
                        counts[u][1] += 1;
                        if self.trip.is_some_and(|x| x.0 == u && !x.2 && x.1 == counts[u][0]) { trip = true; }
                    } }
                    if trip { reconciles += 1; }
                    stop = self.stop_on_trip && trip;
                    if !stop {
                        if trip { seen = raw; }
                        for u in 0..units { if due[u] { counts[u][2] += 1; if self.sense_sync { raw += 1; seen = raw; } } }
                        for u in 0..units { if due[u] {
                            counts[u][3] += 1;
                            if next[u] <= t {
                                counts[u][0] += 1;
                                next[u] = self.units[u].1 + counts[u][0] * self.units[u].0;
                                rate += seen as f64;
                                rate = if u % 2 == 0 { rate + 1.0 } else { 3.0 - rate };
                                raw += 1;
                                if self.trip.is_some_and(|x| x.0 == u && x.2 && x.1 == counts[u][0]) { trip = true; }
                            }
                        } }
                        reconciles += 1;
                        stop = self.stop_on_trip && trip;
                    }
                }
                let last = stop || t >= self.end;
                if last || t == output {
                    seen = raw;
                    let mut slots = vec![rate, actions as f64, f64::NAN, reconciles as f64, raw as f64, seen as f64];
                    for u in 0..units { slots.push(next[u] as f64 * TICK); slots.extend(counts[u].iter().map(|&c| c as f64)); }
                    rows.push((t, y, slots));
                    output += self.output;
                }
                if last { return (rows, largest); }
            }
        }
    }

    /// The rows of a whole run and the state it ends in, as bits.
    fn whole<E: Exec>(model: &Model, exec: &mut E) -> (Vec<u64>, Vec<u64>, State) {
        let (_, state, results) = run(model, exec, None, f64::INFINITY);
        assert!(state.finished);
        (bits(&results.tables[0]), end_bits(&state), state)
    }

    fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }
    fn end_bits(state: &State) -> Vec<u64> { bits(&state.y).into_iter().chain(bits(&state.slots)).chain([state.t.to_bits(), state.n_rhs]).collect() }

    /// A run in pieces: `stops` gives, from the state so far, the time the next piece is to go to.
    fn pieces<E: Exec>(model: &Model, exec: &mut E, mut stops: impl FnMut(&State) -> f64) -> (Vec<u64>, Vec<u64>) {
        let mut work = Work::new(model);
        let mut state = initial(model, exec, &mut work);
        let mut results = Results::new(model);
        let mut calls = 0;
        while !state.finished {
            let until = stops(&state);
            advance(model, exec, &mut work, &mut state, until, &mut results);
            calls += 1;
            assert!(calls < 100_000, "the pieces do not get to the end");
        }
        (bits(&results.tables[0]), end_bits(&state))
    }

    /// An executor that asks for a pause at every row, as one with functions waiting to be compiled does.
    struct Pausing(Interp);
    impl Exec for Pausing {
        fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 { self.0.call(model, fid, t, slots, y, out) }
        fn pause(&self) -> bool { true }
    }

    fn benches() -> Vec<(&'static str, Bench)> {
        let plain = Bench::plain;
        vec![
            // unit 0 at every output time; both units at ticks 24, 48, 72, 96; the end at an output time and at events of both
            ("events at output times, two units at one instant", plain(&[(8, 8), (12, 12)], &[], 16, 96)),
            // the first event and an action at the very start, an action at an event and one at the end
            ("an action and an event at the start and at the end", plain(&[(8, 0)], &[0, 40, 96], 16, 96)),
            // nothing divides anything: the step is 2 ticks, the period 3, the output 16, and the end is between two rows
            ("a period that divides neither the output period nor the step, an end between rows", Bench { dt: 2.0, ..plain(&[(3, 3), (5, 2)], &[7, 21], 16, 50) }),
            ("a step longer than every interval", Bench { dt: 64.0, ..plain(&[(3, 1)], &[10], 4, 40) }),
            ("a step that is no whole number of ticks", Bench { dt: 0.75, ..plain(&[(7, 7)], &[], 5, 33) }),
            ("two units always due together, with an action and a row at the same instants", plain(&[(16, 16), (16, 16)], &[16, 32, 33], 16, 64)),
            ("no states", Bench { states: false, ..plain(&[(8, 8), (12, 4)], &[20], 16, 70) }),
            ("no units", plain(&[], &[5, 30], 16, 64)),
            ("no units and no actions", plain(&[], &[], 16, 40)),
            ("no units, no actions, no states", Bench { states: false, ..plain(&[], &[], 16, 40) }),
            ("an end before the first row after the start", plain(&[(3, 3)], &[], 16, 7)),
            ("an end at the start", plain(&[(3, 0)], &[0], 16, 0)),
            ("a trip found by the protection, the run goes on", Bench { trip: Some((0, 3, false)), ..plain(&[(8, 8), (12, 12)], &[], 16, 96) }),
            ("a trip found by the protection stops the run", Bench { trip: Some((1, 2, false)), stop_on_trip: true, ..plain(&[(8, 8), (12, 12)], &[30], 16, 96) }),
            ("a trip at an actuation stops the run", Bench { trip: Some((0, 4, true)), stop_on_trip: true, ..plain(&[(8, 8), (12, 12)], &[], 16, 96) }),
            ("a trip at an actuation, the run goes on", Bench { trip: Some((1, 1, true)), ..plain(&[(8, 8), (12, 12)], &[], 16, 96) }),
            ("sensing asks for a sync", Bench { sense_sync: true, ..plain(&[(8, 8), (12, 12)], &[24], 16, 96) }),
            ("an output period longer than the run", plain(&[(8, 8)], &[], 200, 96)),
            // an action due half a tolerance after a row (tick 16), an event (24), both (48), the end: applied with them, at their time
            ("actions within rounding of a row, of an event, of the end", Bench { action_late: 0.5, ..plain(&[(12, 12)], &[16, 24, 48, 96], 16, 96) }),
        ]
    }

    /// Every bench, run by the interpreter on the model as it was loaded: its rows are what the model means.
    #[test]
    fn rows_are_what_the_model_means() {
        for (name, bench) in benches() {
            let model = bench.model();
            let (rows, _, state) = whole(&model, &mut Interp::new(&model));
            let (expected, largest) = bench.expected();
            let width = bench.width();
            assert_eq!(rows.len(), expected.len() * width, "{name}: the number of rows");
            // every step adds a few roundings of the size of what it adds to
            let allowed = state.n_rhs as f64 * f64::EPSILON * largest.max(bench.end as f64 * TICK);
            for (r, (tick, y, slots)) in expected.iter().enumerate() {
                let row: Vec<f64> = rows[r * width..(r + 1) * width].iter().map(|b| f64::from_bits(*b)).collect();
                assert_eq!(row[0], *tick as f64 * TICK, "{name}: the time of row {r}");
                if bench.states {
                    assert!((row[1] - y).abs() <= allowed, "{name}: row {r}: the first state is {}, and {y} is what the events add up to", row[1]);
                    assert!((row[2] - row[0]).abs() <= allowed, "{name}: row {r}: the clock shows {} at {}", row[2], row[0]);
                }
                for (s, value) in slots.iter().enumerate() {
                    if s != SYNCS { assert_eq!(row[1 + bench.n_state() + s], *value, "{name}: row {r}, slot {s}"); }
                }
            }
            assert_eq!(state.t, expected.last().unwrap().0 as f64 * TICK, "{name}: where the run ended");
        }
    }

    /// The same rows and the same state at the end, to the bit, from the model prepared (optimized,
    /// one next-event function for all units, paired) and from compiled code.
    #[test]
    fn every_executor_gives_the_same_rows() {
        for (name, bench) in benches() {
            let model = bench.model();
            let reference = whole(&model, &mut Interp::new(&model));
            let mut prepared = bench.model();
            crate::opt::prepare(&mut prepared, true);
            assert_eq!(prepared.entry.next_all.is_some(), bench.units.len() >= 2, "{name}: one next-event function for several units");
            let interpreted = whole(&prepared, &mut Interp::new(&prepared));
            assert!(reference.0 == interpreted.0 && reference.1 == interpreted.1, "{name}: the prepared model");
            #[cfg(feature = "jit")]
            {
                let shared = std::sync::Arc::new(prepared);
                let compiled = whole(&shared, &mut crate::jit::Jit::new(&shared, std::time::Instant::now()));
                assert!(reference.0 == compiled.0 && reference.1 == compiled.1, "{name}: compiled code");
                let functions: Vec<usize> = (0..shared.functions.len()).collect();
                let compiled = whole(&shared, &mut crate::jit::Jit::whole(&shared, &functions));
                assert!(reference.0 == compiled.0 && reference.1 == compiled.1, "{name}: every function compiled before the run");
            }
        }
    }

    /// A run in pieces that end where the loop stops anyway (a row, an event, an action, the end)
    /// is the run in one go, to the bit: one row at a time as `pesk_advance_rows` asks, one tick
    /// at a time (which ends pieces on every event and between any two), with a pause at every
    /// row, and with every piece asked for twice.
    #[test]
    fn pieces_are_the_whole() {
        for (name, bench) in benches() {
            let model = bench.model();
            let (rows, end, _) = whole(&model, &mut Interp::new(&model));
            let period = model.run.output_period;
            let by_rows = pieces(&model, &mut Interp::new(&model), |state| state.output_index as f64 * period);
            assert!(by_rows == (rows.clone(), end.clone()), "{name}: a row at a time");
            let paused = pieces(&model, &mut Pausing(Interp::new(&model)), |_| f64::INFINITY);
            assert!(paused == (rows.clone(), end.clone()), "{name}: a pause at every row");
            // Every piece is one pass of the loop more than the run in one go has, and every pass
            // syncs: with pieces that end elsewhere than at a row, that count is not the run's.
            let (width, slot) = (bench.width(), bench.n_state() + SYNCS);
            let unsynced = |rows: &[u64], end: &[u64]| -> (Vec<u64>, Vec<u64>) {
                (rows.iter().enumerate().filter(|(index, _)| index % width != 1 + slot).map(|(_, v)| *v).collect(),
                 end.iter().enumerate().filter(|(index, _)| *index != slot).map(|(_, v)| *v).collect())
            };
            // (a tick is a time the loop stops at only if the step divides it: else the pieces are other steps)
            if bench.dt == 1.0 {
                let mut tick = 0u32;
                let by_ticks = pieces(&model, &mut Interp::new(&model), |_| { tick += 1; (tick - 1) as f64 * TICK });
                assert!(unsynced(&by_ticks.0, &by_ticks.1) == unsynced(&rows, &end), "{name}: a tick at a time");
            }
            let mut again = false;
            let mut last = 0.0;
            let twice = pieces(&model, &mut Interp::new(&model), |state| { again = !again; if again { last = state.output_index as f64 * period; } last });
            assert!(unsynced(&twice.0, &twice.1) == unsynced(&rows, &end), "{name}: every piece asked for twice");
        }
    }

    /// A piece that ends anywhere else cuts an interval in two, which are other steps: the times
    /// of the rows, the events and every count are still the same, and the states to rounding.
    #[test]
    fn pieces_that_end_between_events() {
        for (name, bench) in benches() {
            let model = bench.model();
            let (rows, _, state) = whole(&model, &mut Interp::new(&model));
            let mut at = 0.0;
            // (a piece of 87/32 ticks: its ends are exact, and either on an event or far from one)
            let (cut, _) = pieces(&model, &mut Interp::new(&model), |_| { at += 2.71875 * TICK; at });
            assert_eq!(cut.len(), rows.len(), "{name}: the number of rows");
            let width = bench.width();
            let (_, largest) = bench.expected();
            // (the third state depends on the steps taken, not only on their rounding: it is not compared)
            let allowed = 2.0 * state.n_rhs as f64 * f64::EPSILON * largest.max(bench.end as f64 * TICK);
            for (index, (a, b)) in rows.iter().zip(&cut).enumerate() {
                let column = index % width;
                let is_state = column >= 1 && column <= bench.n_state();
                if !is_state && column != 1 + bench.n_state() + SYNCS { assert_eq!(a, b, "{name}: row {}, column {column}", index / width); }
                if is_state && column < 3 { assert!((f64::from_bits(*a) - f64::from_bits(*b)).abs() <= allowed, "{name}: row {}, state {}", index / width, column - 1); }
            }
        }
    }

    /// Asked to go to a time it has passed, the loop leaves everything as it is.
    #[test]
    fn a_piece_that_ends_in_the_past_changes_nothing() {
        let bench = Bench::plain(&[(8, 8), (12, 12)], &[20], 16, 96);
        let model = bench.model();
        let mut exec = Interp::new(&model);
        let (mut work, mut state, mut results) = run(&model, &mut exec, None, 40.0 * TICK);
        let (before, rows) = (end_bits(&state), results.tables[0].len());
        for until in [39.0 * TICK, 16.0 * TICK, 0.0, -1.0, f64::NEG_INFINITY] {
            advance(&model, &mut exec, &mut work, &mut state, until, &mut results);
            assert!(end_bits(&state) == before && results.tables[0].len() == rows, "asked to go to {until} from {}", 40.0 * TICK);
        }
        advance(&model, &mut exec, &mut work, &mut state, f64::INFINITY, &mut results);
        let (whole_rows, whole_end, _) = whole(&model, &mut Interp::new(&model));
        assert!(bits(&results.tables[0]) == whole_rows && end_bits(&state) == whole_end);
    }

    /// A unit whose event does not move on would hold time still for ever: the run is stopped and says why.
    #[test]
    #[should_panic(expected = "again after handling it")]
    fn a_period_of_zero_is_stopped() {
        let model = Bench::plain(&[(0, 8)], &[], 16, 96).model();
        whole(&model, &mut Interp::new(&model));
    }

    /// A unit whose next event lies before the present time: the run is stopped and says why.
    #[test]
    #[should_panic(expected = "before the present time")]
    fn an_event_in_the_past_is_stopped() {
        let mut model = Bench::plain(&[(8, 8)], &[], 16, 96).model();
        // the unit's next event, as the model starts: one tick before the start
        model.pool.push(-TICK);
        let slot = unit_slot(0, NEXT) as i32;
        let constant = model.pool.len() as i32 - 1;
        let store = model.functions[0].code.iter().position(|i| i.op as i64 == STORE && i.a == 0 && i.b == slot).unwrap();
        model.functions[0].code[store - 1].b = constant;
        whole(&model, &mut Interp::new(&model));
    }

    /// A model with one state falling at rate one from 1 and two watched devices, A and B: each
    /// is admissible while the state is above its level (`a`, `b`), and its change writes down
    /// when it happened, in which order, and the state it was told was just before. A device that
    /// has changed is not watched any more. `cascade`: A's change makes B's margin negative at
    /// once. `scheduled`: A is not watched but scheduled at that time. `stuck`: A's change leaves
    /// it as it was.
    fn watched_model(a: f64, b: f64, dt: f64, cascade: bool, scheduled: Option<f64>, stuck: bool) -> Model {
        // slots: 0 the rate, 1 how many changes, 2 A's time, 3 B's time, 4 and 5 who changed first and second,
        // 6 A has changed, 7 B has changed, 8 the state A was told, 9 A pushes B
        let mut pool: Vec<f64> = Vec::new();
        let mut k = |value: f64| -> i64 { pool.push(value); pool.len() as i64 - 1 };
        let (minus, zero, one, inf, level_a, level_b, at) = (k(-1.0), k(0.0), k(1.0), k(f64::INFINITY), k(a), k(b), k(scheduled.unwrap_or(f64::INFINITY)));
        let margin = |flag: i64, level: i64, out: i64| -> Vec<[i64; 6]> { vec![
            [LOAD, 1, 1, 0, 0, 0], [CONST, 2, level, 0, 0, 0], [SUB, 3, 1, 2, 0, 0], [CONST, 4, inf, 0, 0, 0],
            [LOAD, 5, 0, flag, 0, 0], [F2B, 0, 5, 0, 0, 0], [SELECT, 6, 0, 4, 3, 0], [STORE, 2, out, 6, 0, 0]] };
        let mut watch = margin(6, level_a, 0);
        if scheduled.is_some() { watch.extend([[CONST, 6, inf, 0, 0, 0], [STORE, 2, 0, 6, 0, 0]]); }
        let mut b_margin = margin(7, level_b, 1);
        if cascade { b_margin.splice(6..6, [[LOAD, 7, 0, 9, 0, 0], [F2B, 1, 7, 0, 0, 0], [CONST, 8, minus, 0, 0, 0], [SELECT, 3, 1, 8, 3, 0], [SELECT, 6, 0, 4, 3, 0]]); b_margin.remove(5 + 5); }
        watch.extend(b_margin);
        let change = |who: i64, time: i64, flag: i64| -> Vec<[i64; 6]> {
            let mut code = vec![[STORE, 0, time, 0, 0, 0], [CONST, 3, one, 0, 0, 0]];
            // (a change that leaves its device as it was writes nothing down: it is called again and again)
            if !(stuck && who == 0) {
                code.extend([[LOAD, 1, 0, 1, 0, 0], [CONST, 2, if who == 0 { zero } else { one }, 0, 0, 0], [STOREX, 0, 4, 2, 1, 2],
                             [ADD, 1, 1, 3, 0, 0], [STORE, 0, 1, 1, 0, 0], [STORE, 0, flag, 3, 0, 0]]);
            }
            if who == 0 { code.extend([[LOAD, 4, 2, 0, 0, 0], [STORE, 0, 8, 4, 0, 0]]); if cascade { code.push([STORE, 0, 9, 3, 0, 0]); } }
            code
        };
        let functions: Vec<(&str, &str, Vec<[i64; 6]>, (&str, usize))> = vec![
            ("init", "", vec![[CONST, 1, minus, 0, 0, 0], [STORE, 0, 0, 1, 0, 0], [CONST, 2, one, 0, 0, 0], [STORE, 1, 0, 2, 0, 0]], ("", 0)),
            ("evaluate", "f", vec![[LOAD, 1, 0, 0, 0, 0], [STORE, 2, 0, 1, 0, 0]], ("", 0)),
            ("sync", "f", Vec::new(), ("", 0)),
            ("record", "f", (0..10).flat_map(|slot| [[LOAD, 1, 0, slot, 0, 0], [STORE, 2, slot + 2, 1, 0, 0]]).chain([[STORE, 2, 0, 0, 0, 0], [LOAD, 1, 1, 0, 0, 0], [STORE, 2, 1, 1, 0, 0]]).collect(), ("", 0)),
            ("watch", "f", watch, ("", 0)),
            ("change_a", "f", change(0, 2, 6), ("", 0)),
            ("change_b", "f", change(1, 3, 7), ("", 0)),
            // (with no schedule nothing names this function, and it may write nothing)
            ("scheduled", "f", if scheduled.is_none() { Vec::new() } else { vec![[LOAD, 1, 0, 6, 0, 0], [F2B, 0, 1, 0, 0, 0], [CONST, 2, at, 0, 0, 0], [CONST, 3, inf, 0, 0, 0],
                                    [SELECT, 4, 0, 3, 2, 0], [STORE, 2, 0, 4, 0, 0], [STORE, 2, 1, 3, 0, 0]] }, ("", 0)),
        ];
        let text = |f: &(&str, &str, Vec<[i64; 6]>, (&str, usize))| format!(
            r#"{{"name": "{}", "params": "{}", "nf": 9, "nb": 2, "ret": ["{}", {}], "code": [{}]}}"#,
            f.0, f.1, f.3.0, f.3.1, f.2.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        let functions = functions.iter().map(text).collect::<Vec<_>>().join(",");
        Model::parse(&format!(
            r#"{{"n_state": 1, "n_slot": 10, "pool": [{}], "functions": [{functions}],
                "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": -1, "units": [], "actions": [],
                           "events": {{"watch": 4, "change": [5, 6], {} "passes": 8, "resolution": 1e-15}}}},
                "run": {{"end": 1.0, "output_period": 1.0, "dt": {dt:?}, "time_eps": 1e-12, "action_times": [], "stop_on_trip": false}},
                "records": [{{"name": "states", "columns": [], "width": 12, "fid": 3}}], "slot_names": []}}"#,
            pool.iter().map(|v| format!("\"{v:?}\"")).collect::<Vec<_>>().join(","), if scheduled.is_some() { r#""scheduled": 7,"# } else { "" })).expect("the test model")
    }

    /// The last row of a watched model's run (see `watched_model`), the same from every executor.
    fn watched_row(model: Model) -> Vec<f64> {
        let (_, state, results) = run(&model, &mut Interp::new(&model), None, f64::INFINITY);
        assert!(state.finished);
        #[cfg(feature = "jit")]
        {
            let shared = std::sync::Arc::new(model);
            let (_, _, compiled) = run(&shared, &mut crate::jit::Jit::whole(&shared, &(0..shared.functions.len()).collect::<Vec<_>>()), None, f64::INFINITY);
            assert_eq!(bits(&compiled.tables[0]), bits(&results.tables[0]), "compiled code");
        }
        results.tables[0][results.tables[0].len() - 12..].to_vec()
    }

    /// A device changes at the instant its margin reaches zero inside a step, at the end of a
    /// step, or by its schedule; of two inside one step the earlier changes first; one change
    /// that makes another device's margin negative is followed by that one's at the same instant.
    #[test]
    fn devices_change_where_their_margins_reach_zero() {
        // (the state falls along a straight line, which the steps and the cubic follow exactly:
        // what is found is the instant itself, to the model's resolution of time)
        let near = |found: f64, instant: f64, what: &str| assert!((found - instant).abs() <= 4e-15, "{what}: {found:?} for {instant:?}");
        // columns: 0 t, 1 the state, 2 + slot
        let row = watched_row(watched_model(0.3, -10.0, 0.25, false, None, false));
        near(row[4], 0.7, "inside a step");
        assert_eq!((row[3], row[6]), (1.0, 0.0), "one change, A's");
        assert!(row[10] >= 0.3 && row[10] - 0.3 <= 4e-15, "A was told the state just before: {}", row[10]);
        near(row[1], 0.0, "the state at the end");
        let row = watched_row(watched_model(0.3, 0.25, 1.0, false, None, false));
        near(row[4], 0.7, "the earlier of two in one step");
        near(row[5], 0.75, "the later of two in one step");
        assert_eq!((row[3], row[6], row[7]), (2.0, 0.0, 1.0), "A first, then B");
        let row = watched_row(watched_model(0.5, -10.0, 0.25, false, None, false));
        near(row[4], 0.5, "at the end of a step");
        assert_eq!(row[3], 1.0, "found once");
        let row = watched_row(watched_model(0.3, -10.0, 0.25, true, None, false));
        near(row[4], 0.7, "the first of a cascade");
        assert_eq!((row[4], row[3], row[6], row[7]), (row[5], 2.0, 0.0, 1.0), "B at A's instant, after A");
        let row = watched_row(watched_model(-10.0, -10.0, 0.25, false, Some(0.375), false));
        assert_eq!((row[4], row[3]), (0.375, 1.0), "at its scheduled time");
    }

    /// A device whose change leaves it pending holds time still: the run is stopped and says why.
    #[test]
    #[should_panic(expected = "cannot settle")]
    fn devices_that_do_not_settle_are_stopped() {
        watched_row(watched_model(0.3, -10.0, 0.25, false, None, true));
    }

    /// The adaptive step is the exported simulator's Dormand-Prince pair: a model with one state,
    /// y' = -60 (y - cos 7t), against the same formulas written here once more, bit for bit,
    /// with a first step that is rejected and the step carried from row to row.
    #[test]
    fn the_adaptive_step_is_the_dormand_prince_pair() {
        let (rate, omega, atol, rtol) = (60.0, 7.0, 1e-6, 1e-8);
        let mut pool: Vec<f64> = Vec::new();
        let mut k = |value: f64| -> i64 { pool.push(value); pool.len() as i64 - 1 };
        let (r, w, one) = (k(-rate), k(omega), k(1.0));
        let evaluate = vec![[LOAD, 1, 1, 0, 0, 0], [CONST, 2, w, 0, 0, 0], [MUL, 3, 0, 2, 0, 0], [COS, 4, 3, 0, 0, 0], [SUB, 5, 1, 4, 0, 0], [CONST, 6, r, 0, 0, 0], [MUL, 7, 6, 5, 0, 0], [STORE, 2, 0, 7, 0, 0]];
        let functions = [("init", "", vec![[CONST, 1, one, 0, 0, 0], [STORE, 1, 0, 1, 0, 0]]), ("evaluate", "f", evaluate), ("sync", "f", Vec::new()),
                         ("record", "f", vec![[STORE, 2, 0, 0, 0, 0], [LOAD, 1, 1, 0, 0, 0], [STORE, 2, 1, 1, 0, 0]])]
            .iter().map(|(name, params, code)| format!(r#"{{"name": "{name}", "params": "{params}", "nf": 9, "nb": 1, "ret": ["", 0], "code": [{}]}}"#,
                                                       code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(",");
        let model = Model::parse(&format!(
            r#"{{"n_state": 1, "n_slot": 0, "pool": [{}], "functions": [{functions}], "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 0.5, "output_period": 0.0625, "dt": 0.0, "time_eps": 1e-12, "action_times": [], "stop_on_trip": false,
                         "adaptive": {{"atol": {atol:?}, "rtol": {rtol:?}, "safety": 0.9, "error": 1.0}}}},
                "records": [{{"name": "states", "columns": [], "width": 2, "fid": 3}}], "slot_names": []}}"#,
            pool.iter().map(|v| format!("\"{v:?}\"")).collect::<Vec<_>>().join(","))).expect("the test model");
        let (_, state, results) = run(&model, &mut Interp::new(&model), None, f64::INFINITY);
        // the same, written out: every interval from row to row, the step and error ratio carried
        let f = |t: f64, y: f64| -rate * (y - libm::cos(t * omega));
        let (mut t, mut y, mut h, mut previous, mut calls, mut rejected) = (0.0f64, 1.0f64, f64::NAN, 1.0f64, 0u64, 0);
        let mut rows = vec![0.0, 1.0];
        for row in 1..=8 {
            let target = row as f64 * 0.0625;
            let span = target - t;
            h = if h.is_finite() { h } else { span };
            h = if span < h { span } else { h };
            let mut k1 = f(t, y);
            calls += 1;
            while t < target - 1e-15 * 1f64.max(target.abs()) {
                if t + h > target { h = target - t; }
                let k2 = f(t + h * 0.2, y + h * (0.2 * k1));
                let k3 = f(t + h * 0.3, y + h * (0.075 * k1 + 0.225 * k2));
                let k4 = f(t + h * 0.8, y + h * (0.9777777777777777 * k1 + -3.7333333333333334 * k2 + 3.5555555555555554 * k3));
                let k5 = f(t + h * 0.8888888888888888, y + h * (2.9525986892242035 * k1 + -11.595793324188385 * k2 + 9.822892851699436 * k3 + -0.2908093278463649 * k4));
                let k6 = f(t + h * 1.0, y + h * (2.8462752525252526 * k1 + -10.757575757575758 * k2 + 8.906422717743473 * k3 + 0.2784090909090909 * k4 + -0.2735313036020583 * k5));
                let y1 = y + h * (0.09114583333333333 * k1 + 0.44923629829290207 * k3 + 0.6510416666666666 * k4 + -0.322376179245283 * k5 + 0.13095238095238096 * k6);
                let k7 = f(t + h, y1);
                calls += 6;
                let estimate = (h * (0.0012326388888888888 * k1 + -0.0042527702905061394 * k3 + 0.03697916666666667 * k4 + -0.05086379716981132 * k5 + 0.0419047619047619 * k6 + -0.025 * k7)).abs();
                let error = estimate / (atol + rtol * y.abs().max(y1.abs()));
                if error <= 1.0 {
                    (t, y, k1) = (t + h, y1, k7);
                    let factor = (0.9 * libm::pow(error, -0.14) * libm::pow(previous, 0.08)).clamp(0.2, 5.0);
                    previous = error.max(1e-4);
                    h *= factor;
                } else {
                    rejected += 1;
                    h *= 0.1f64.max(0.9 * libm::pow(error, -0.25));
                }
            }
            t = target;
            rows.extend([t, y]);
        }
        assert!(rejected >= 1, "a step is rejected");
        assert_eq!(bits(&results.tables[0]), bits(&rows), "the rows");
        assert_eq!((state.n_rhs, state.h.to_bits(), state.error.to_bits()), (calls, h.to_bits(), previous.to_bits()), "the work, and what is carried");
        // and in pieces, a row at a time: the same
        let by_rows = pieces(&model, &mut Interp::new(&model), |state| state.output_index as f64 * 0.0625);
        assert_eq!(by_rows.0, bits(&rows), "a row at a time");
    }

    /// Where the loop calls `accumulate` and `reseed` (see `Entry`). Every function of a model with
    /// one unit (events at ticks 2 and 4, a trip from its second pass on) and one action (tick 3)
    /// writes down that it was called and when; the rows are at ticks 0 and 5.
    #[test]
    fn sums_over_time_are_brought_up_and_started_again_around_an_event() {
        const LOG: usize = 3;
        let model = |sums: &str, stop_on_trip: bool| -> Model {
            let mut pool: Vec<f64> = Vec::new();
            let mut k = |value: f64| -> i64 { pool.push(value); pool.len() as i64 - 1 };
            let (zero, one, period, scale) = (k(0.0), k(1.0), k(2.0 * TICK), k(16.0 / TICK));
            // slots: how many calls are written down, the unit's next event and how many it has had, then per call 16 x its tick + who
            let mut log = |who: f64| -> Vec<[i64; 6]> { vec![
                [LOAD, 1, 0, 0, 0, 0], [CONST, 2, scale, 0, 0, 0], [MUL, 3, 0, 2, 0, 0], [CONST, 4, k(who), 0, 0, 0], [ADD, 3, 3, 4, 0, 0], [STOREX, 0, LOG as i64, 64, 1, 3],
                [CONST, 4, one, 0, 0, 0], [ADD, 1, 1, 4, 0, 0], [STORE, 0, 0, 1, 0, 0]] };
            let with = |mut code: Vec<[i64; 6]>, more: &[[i64; 6]]| { code.extend_from_slice(more); code };
            let functions: Vec<(&str, &str, Vec<[i64; 6]>, (&str, usize))> = vec![
                ("init", "", vec![[CONST, 1, period, 0, 0, 0], [STORE, 0, 1, 1, 0, 0]], ("", 0)),
                ("evaluate", "f", Vec::new(), ("", 0)),
                ("sync", "f", log(1.0), ("", 0)),
                ("record", "f", vec![[STORE, 2, 0, 0, 0, 0]], ("", 0)),
                ("accumulate", "f", log(2.0), ("", 0)),
                ("reseed", "f", log(3.0), ("", 0)),
                ("next", "", vec![[LOAD, 0, 0, 1, 0, 0]], ("f", 0)),
                ("protect", "f", with(log(4.0), &[[LOAD, 5, 0, 2, 0, 0], [CONST, 6, one, 0, 0, 0], [EQ, 0, 5, 6, 0, 0], [B2F, 7, 0, 0, 0, 0]]), ("f", 7)),
                ("sense", "f", with(log(5.0), &[[CONST, 7, zero, 0, 0, 0]]), ("f", 7)),
                ("actuate", "f", with(log(6.0), &[
                    [CONST, 7, zero, 0, 0, 0], [LOAD, 5, 0, 1, 0, 0], [LE, 0, 5, 0, 0, 0], [IF, 0, 0, 0, 0, 0],
                    [LOAD, 6, 0, 2, 0, 0], [CONST, 8, one, 0, 0, 0], [ADD, 6, 6, 8, 0, 0], [STORE, 0, 2, 6, 0, 0],
                    [CONST, 8, period, 0, 0, 0], [ADD, 5, 5, 8, 0, 0], [STORE, 0, 1, 5, 0, 0], [END, 0, 0, 0, 0, 0]]), ("f", 7)),
                ("action", "f", log(7.0), ("", 0)),
            ];
            let text = |f: &(&str, &str, Vec<[i64; 6]>, (&str, usize))| format!(
                r#"{{"name": "{}", "params": "{}", "nf": 9, "nb": 1, "ret": ["{}", {}], "code": [{}]}}"#,
                f.0, f.1, f.3.0, f.3.1, f.2.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
            let functions = functions.iter().map(text).collect::<Vec<_>>().join(",");
            Model::parse(&format!(
                r#"{{"n_state": 0, "n_slot": {}, "pool": [{}], "functions": [{functions}],
                    "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": -1, {sums} "units": [{{"name": "unit", "next": 6, "protect": 7, "sense": 8, "actuate": 9}}], "actions": [10]}},
                    "run": {{"end": {:?}, "output_period": {:?}, "dt": {:?}, "time_eps": {:?}, "action_times": [{:?}], "stop_on_trip": {stop_on_trip}}},
                    "records": [{{"name": "states", "columns": [], "width": 1, "fid": 3}}], "slot_names": []}}"#,
                LOG + 64, pool.iter().map(|v| format!("\"{v:?}\"")).collect::<Vec<_>>().join(","), 5.0 * TICK, 8.0 * TICK, TICK, EPS, 3.0 * TICK)).expect("the test model")
        };
        // who was called when: S a sync, A accumulate, R reseed, P/N/U the unit's protection, sensing and actuation, X the action
        let calls = |state: &State| -> String {
            (0..state.slots[0] as usize).map(|at| { let entry = state.slots[LOG + at] as usize; format!("{}{}", [' ', 'S', 'A', 'R', 'P', 'N', 'U', 'X'][entry % 16], entry / 16) }).collect::<Vec<_>>().join(" ")
        };
        // tick 0: a row. Tick 2: the unit's event. Tick 3: the action, at which the unit trips. Tick 4: its event, tripped. Tick 5: the end.
        let all = "S0 S0 S2 A2 P2 N2 U2 R2 S3 A3 X3 S3 P3 A3 S3 N3 U3 A3 R3 S4 A4 P4 A4 S4 N4 U4 A4 R4 S5 S5";
        let both = r#""accumulate": 4, "reseed": 5,"#;
        for (sums, stop_on_trip, expected) in [
            (both, false, all.to_string()),
            // a run that stops at a trip ends with the row of that instant: the sums are brought up for it and not started again
            (both, true, "S0 S0 S2 A2 P2 N2 U2 R2 S3 A3 X3 S3 P3 A3 S3".to_string()),
            (r#""accumulate": 4,"#, false, all.replace(" R2", "").replace(" R3", "").replace(" R4", "")),
            (r#""reseed": 5,"#, false, all.split(' ').filter(|call| !call.starts_with('A')).collect::<Vec<_>>().join(" ")),
            // a model without them is run as it always was
            ("", false, all.split(' ').filter(|call| !call.starts_with(['A', 'R'])).collect::<Vec<_>>().join(" ")),
        ] {
            let model = model(sums, stop_on_trip);
            let (_, state, results) = run(&model, &mut Interp::new(&model), None, f64::INFINITY);
            assert_eq!(calls(&state), expected, "accumulate and reseed given as `{sums}`, stopping at a trip: {stop_on_trip}");
            assert_eq!(results.tables[0], if stop_on_trip { vec![0.0, 3.0 * TICK] } else { vec![0.0, 5.0 * TICK] });
            #[cfg(feature = "jit")]
            {
                let shared = std::sync::Arc::new(model);
                let (_, compiled, _) = run(&shared, &mut crate::jit::Jit::whole(&shared, &(0..shared.functions.len()).collect::<Vec<_>>()), None, f64::INFINITY);
                assert_eq!(calls(&compiled), expected, "compiled code");
            }
        }
    }
}
