//! The periodic steady state of a model without simulating to it: the fixed point of the map over
//! one period, found by Newton's method with the map's exact derivative (`tangent`).
//!
//! **What the unknowns are.** Everything that can reach the state through arithmetic and is
//! written while the model runs: the states and the slots `Tangents::reach` names (controllers'
//! integrators, held duty ratios, registers waiting to be loaded, times of coming events). After
//! one period with a direction per candidate, three kinds drop out by what their derivative is,
//! exactly, with nothing to choose:
//!
//! * a candidate whose direction died (every tangent zero) was overwritten before it was read:
//!   its value at the start of a period does not matter;
//! * a candidate whose value at the end is its value at the start plus something that depends on
//!   nothing (its row of the derivative is the unit row) is a counter, and one whose value at
//!   the end depends on no unknown but on a counter that advances is a clock (the time of the
//!   next sample): periodic means periodic apart from those, and they are left as the
//!   simulation has them;
//! * the rest are the unknowns `x`, with `P(x)` their values a period later.
//!
//! A slot that held the time of an event during the period is a time: it is periodic when it has
//! advanced by the period. An unknown that advanced by a turn or more is tried as an angle, with
//! one plain period: it is one when a full turn added to it at the start of a period is a full
//! turn more at the end and leaves every other unknown where it was. An angle is periodic when
//! it has advanced by whole turns.
//!
//! **The iteration** never goes back in time. From the state at `t` it simulates one period with
//! tangents, which gives `P(x)`, `Φ = ∂P/∂x` and the tangents of everything else. A step `δ`
//! solves `(I − Φ) δ = P(x) − x`, and the state at the end of the period becomes what a period
//! from `x + δ` would have ended at, to first order: every state and slot moves by its tangents
//! times `δ`. For a map that is affine (events at fixed times, nothing saturated) that is the
//! fixed point after one period.
//!
//! **Whether a step is kept** is decided by a plain period from the state it gives: the residual
//! `P(x) − x` of that period, relative to the magnitude of each unknown, must be smaller than it
//! was before the step. That period's residual is also the next step's right side: steps go on
//! with the same `Φ` (a period with tangents costs as many plain periods as it has directions
//! alive, several times over) for as long as they are kept. When one is not, the step is undone
//! and `Φ` is formed again there; when the first step with a new `Φ` is not kept, the model is
//! not near enough to a periodic state for the linearisation, or is not periodic yet (a start-up
//! ramp is still running, say), and plain periods are simulated instead, twice as many each time
//! this happens.
//!
//! **When it stops.** When every residual is no more than rounding explains: one unit in the last
//! place of each unknown changes the residual through `I − Φ`, and an unknown is taken to gather
//! one such rounding at every call of a model function in the period. Failing that, when a step is not
//! kept although the convergence of the steps before, continued, predicts a step below one unit
//! in the last place.

use crate::model::Model;
use crate::sim::{Exec, Results, State};
use crate::dense::{largest, spacing, unit_less};
use crate::tangent::{self, Direction, Tangents, Trace};

/// A state or a slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Var { State(usize), Slot(usize) }

impl Var {
    pub fn value(&self, s: &State) -> f64 { match *self { Var::State(i) => s.y[i], Var::Slot(i) => s.slots[i] } }
    pub fn tangent(&self, d: &Direction) -> f64 { match *self { Var::State(i) => d.state()[i], Var::Slot(i) => d.slots()[i] } }
    pub fn name(&self, model: &Model) -> String {
        match *self { Var::State(i) => format!("y[{i}]"), Var::Slot(i) => model.slot_names.get(i).filter(|n| !n.is_empty()).cloned().unwrap_or(format!("slot[{i}]")) }
    }
}

/// The candidates of a model: every state, and the slots that can reach the state and are written.
pub fn candidates(model: &Model, reach: &tangent::Reach) -> Vec<Var> {
    (0..model.n_state).map(Var::State).chain((0..model.n_slot).filter(|&i| reach.reach[i] && reach.written[i]).map(Var::Slot)).collect()
}

/// A full turn of an angle.
pub const TURN: f64 = std::f64::consts::TAU;

/// One period from a state, with its derivative.
pub struct Period {
    pub vars: Vec<Var>,
    pub length: f64,
    /// the candidates' values at the start and at the end
    pub start: Vec<f64>,
    pub end: Vec<f64>,
    /// per candidate: the tangent of everything at the end with respect to it at the start
    pub columns: Vec<Direction>,
    pub trace: Trace,
}

/// Simulate from `s` to `until`, one period of `length` later (`s` ends up there), with a
/// direction for each of `vars`.
#[allow(clippy::too_many_arguments)]
pub fn period<E: Exec>(model: &Model, tangents: &Tangents, exec: &mut E, work: &mut tangent::Work, s: &mut State, vars: &[Var], length: f64, until: f64, results: &mut Results) -> Period {
    let start: Vec<f64> = vars.iter().map(|v| v.value(s)).collect();
    let zero = Direction::at(s);
    let mut columns: Vec<Direction> = vars.iter().map(|v| {
        let mut d = zero.clone();
        match *v { Var::State(i) => d.state_mut()[i] = 1.0, Var::Slot(i) => d.slots_mut()[i] = 1.0 }
        d
    }).collect();
    let mut trace = Trace::default();
    tangent::advance(model, tangents, exec, work, s, &mut columns, until, results, &mut trace);
    let end = vars.iter().map(|v| v.value(s)).collect();
    Period { vars: vars.to_vec(), length, start, end, columns, trace }
}

/// `period` with the directions shared out among threads, each with an executor of its own from
/// `make`. Every thread simulates the period itself, with its share of the directions: a
/// direction's tangents depend on no other direction, so the result is that of `period`, bit for
/// bit, on any number of threads.
#[allow(clippy::too_many_arguments)]
pub fn period_shared<E: Exec>(model: &Model, tangents: &Tangents, make: &(dyn Fn() -> E + Sync), s: &mut State, vars: &[Var], length: f64, until: f64, results: &mut Results) -> Period {
    // dealt out in turn: the directions that die at the first event are not all in one share
    let threads = crate::par::threads().min(vars.len()).max(1);
    let shares: Vec<Vec<usize>> = (0..threads).map(|k| (k..vars.len()).step_by(threads).collect()).collect();
    let begin = s.clone();
    let tables = results.tables.len();
    let parts = crate::par::map(shares.iter(), make, |exec, share| {
        let mut state = begin.clone();
        let mut rows = Results { tables: vec![Vec::new(); tables] };
        let own: Vec<Var> = share.iter().map(|&i| vars[i]).collect();
        let p = period(model, tangents, exec, &mut tangent::Work::new(model), &mut state, &own, length, until, &mut rows);
        (state, rows, p)
    });
    let mut columns: Vec<Option<Direction>> = vec![None; vars.len()];
    let mut trace = Trace::default();
    let (mut moving, mut ties, mut calls) = (vec![0; vars.len()], vec![0; vars.len()], 0);
    for (k, (share, (state, rows, p))) in shares.iter().zip(parts).enumerate() {
        calls += p.trace.calls;
        for (j, (&i, column)) in share.iter().zip(p.columns).enumerate() {
            (moving[i], ties[i]) = (p.trace.moving[j], p.trace.ties[j]);
            columns[i] = Some(column);
        }
        // the values, the rows and what was seen of the events are every share's alike: the first's are taken
        if k == 0 {
            *s = state;
            for (table, more) in results.tables.iter_mut().zip(rows.tables) { table.extend(more); }
            trace = p.trace;
        }
    }
    (trace.moving, trace.ties, trace.calls) = (moving, ties, calls);
    let columns = columns.into_iter().map(|c| c.expect("every direction is in a share")).collect();
    Period { vars: vars.to_vec(), length, start: vars.iter().map(|v| v.value(&begin)).collect(), end: vars.iter().map(|v| v.value(s)).collect(), columns, trace }
}

/// The period map linearised at one period: its unknowns, their derivative and their sizes.
pub struct Linear {
    /// positions in `Period::vars` of the unknowns
    pub unknowns: Vec<usize>,
    /// of the candidates that are counters or clocks
    pub counters: Vec<usize>,
    /// per candidate: whether it is an angle
    pub turn: Vec<bool>,
    /// `∂P/∂x` over the unknowns, row-major
    pub phi: Vec<f64>,
    /// Per unknown: the magnitude of the terms that formed it. Its own largest magnitude over the
    /// period (of an angle a turn, of a time the period: where their zero lies means nothing),
    /// or, if that is more, the sum over the unknowns it is formed from of their magnitudes times
    /// its derivative with respect to them. An integrator that has settled at zero is the
    /// rounding of what it sums, not a number with a size of its own.
    pub scale: Vec<f64>,
    /// per unknown: one unit in the last place of the largest number it was stored as
    pub ulp: Vec<f64>,
    /// How many roundings an unknown is taken to have gathered over the period: one at every call
    /// of a model function.
    pub roundings: f64,
}

/// A residual of the period map and the step it asks for.
#[derive(Clone)]
pub struct Step {
    /// per unknown: `P(x) − x` and the step
    pub residual: Vec<f64>,
    pub delta: Vec<f64>,
    /// unknowns the equations leave free (a multiplier of exactly one that is no counter)
    pub free: Vec<usize>,
    /// the largest `|P(x) − x| / scale` and `|δ| / scale`
    pub residual_size: f64,
    pub size: f64,
    /// the largest `|δ|` in units in the last place of what the unknown is formed from
    pub units: f64,
    /// the largest residual over what one unit in the last place of every unknown explains
    pub over_rounding: f64,
}

impl Linear {
    /// How far candidate `i` is from periodic over a period from the value `start` to `end`.
    pub fn moved(&self, p: &Period, i: usize, start: f64, end: f64) -> f64 {
        let time = matches!(p.vars[i], Var::Slot(slot) if p.trace.event_slots[slot]);
        let moved = end - start - if time { p.length } else { 0.0 };
        if self.turn[i] { moved - TURN * (moved / TURN).round() } else { moved }
    }

    /// How far apart two states are in the unknowns, each relative to its scale, when both are at
    /// the start of a period: a time is compared after the time between the states, an angle up
    /// to whole turns.
    pub fn apart(&self, p: &Period, a: &State, b: &State) -> f64 {
        largest(self.unknowns.iter().zip(&self.scale).map(|(&i, scale)| {
            let time = matches!(p.vars[i], Var::Slot(slot) if p.trace.event_slots[slot]);
            let mut away = p.vars[i].value(a) - p.vars[i].value(b) - if time { a.t - b.t } else { 0.0 };
            if self.turn[i] { away -= TURN * (away / TURN).round(); }
            if away == 0.0 { 0.0 } else { away.abs() / scale }
        }))
    }

    /// The unknowns of a period and their derivative; `turn` says which candidates are angles.
    pub fn of(p: &Period, turn: Vec<bool>) -> Linear {
        let count = p.vars.len();
        let entry = |i: usize, j: usize| if p.columns[j].alive { p.vars[i].tangent(&p.columns[j]) } else { 0.0 };
        // the start of a period matters for a candidate when its direction reaches a candidate at the end
        let mut active: Vec<usize> = (0..count).filter(|&j| p.columns[j].alive && (0..count).any(|i| entry(i, j) != 0.0)).collect();
        // counters: at the end, the value at the start plus something that depends on no unknown
        let mut counters = Vec::new();
        loop {
            let found: Vec<usize> = active.iter().copied().filter(|&i| active.iter().all(|&j| entry(i, j) == if i == j { 1.0 } else { 0.0 })).collect();
            if found.is_empty() { break; }
            active.retain(|i| !found.contains(i));
            counters.extend(found);
        }
        // and clocks: what is made of nothing but counters that advance (the time of the next
        // sample, from the count of samples). What is made of values that are held is an unknown:
        // a register on the way from a reference to the switches is not where it will be until
        // the reference has come through.
        loop {
            let advances = |c: usize| p.end[c] != p.start[c];
            let found: Vec<usize> = active.iter().copied().filter(|&i| active.iter().all(|&j| entry(i, j) == 0.0) && counters.iter().any(|&c| advances(c) && entry(i, c) != 0.0)).collect();
            if found.is_empty() { break; }
            active.retain(|i| !found.contains(i));
            counters.extend(found);
        }
        let n = active.len();
        let phi: Vec<f64> = (0..n * n).map(|k| entry(active[k / n], active[k % n])).collect();
        let stored: Vec<f64> = active.iter().map(|&i| match p.vars[i] { Var::State(k) => p.trace.peak_y[k], Var::Slot(k) => p.trace.peak_slots[k] }).collect();
        let size: Vec<f64> = active.iter().zip(&stored).map(|(&i, stored)| match p.vars[i] {
            _ if turn[i] => TURN,
            Var::Slot(k) if p.trace.event_slots[k] => p.length,
            _ => *stored,
        }).collect();
        let scale = (0..n).map(|i| (0..n).map(|j| phi[i * n + j].abs() * size[j]).sum::<f64>().max(size[i])).collect();
        let ulp = stored.iter().map(|v| spacing(*v)).collect();
        Linear { unknowns: active, counters, turn, phi, scale, ulp, roundings: p.trace.model_calls as f64 }
    }

    /// The step for the residual of a period that took the candidates from `start` to `end`.
    pub fn step(&self, p: &Period, start: &[f64], end: &[f64]) -> Step {
        let n = self.unknowns.len();
        let residual: Vec<f64> = self.unknowns.iter().map(|&i| self.moved(p, i, start[i], end[i])).collect();
        let mut a = unit_less(n, &self.phi);
        let mut delta = residual.clone();
        let free = crate::dense::solve(n, &mut a, &mut delta).into_iter().map(|k| self.unknowns[k]).collect();
        let relative = |values: &[f64]| largest(values.iter().zip(&self.scale).map(|(v, s)| if *v == 0.0 { 0.0 } else { v.abs() / s }));
        // one unit in the last place of what unknown i is formed from, and what such units explain of residual i
        let formed = |i: usize| (0..n).map(|j| self.phi[i * n + j].abs() * self.ulp[j]).sum::<f64>().max(self.ulp[i]);
        let explained = |i: usize| (0..n).map(|j| ((if i == j { 1.0 } else { 0.0 }) - self.phi[i * n + j]).abs() * self.ulp[j]).sum::<f64>();
        let units = largest((0..n).map(|i| if delta[i] == 0.0 { 0.0 } else { delta[i].abs() / formed(i) }));
        let over_rounding = largest((0..n).map(|i| if residual[i] == 0.0 { 0.0 } else { residual[i].abs() / explained(i) }));
        Step { residual_size: relative(&residual), size: relative(&delta), units, over_rounding, residual, delta, free }
    }

    /// Whether unknown `j` (a position in `Period::vars`) is an angle: from `begin` with a full
    /// turn added to it, a plain period ends with a full turn more in it and every other unknown
    /// where the period `p` ended (`end`). "Where it ended" allows for rounding (the sine of an
    /// angle and of the angle a turn on differ in their last places): a value may differ by less
    /// than the geometric mean of one unit in its last place and the change the derivative
    /// predicts for a turn that is not a symmetry, and not at all where it predicts none.
    #[allow(clippy::too_many_arguments)]
    fn is_turn<E: Exec>(&self, model: &Model, exec: &mut E, plain: &mut crate::sim::Work, begin: &State, end: &State, p: &Period, j: usize, results: &mut Results) -> bool {
        let mut s = begin.clone();
        match p.vars[j] { Var::State(i) => s.y[i] += TURN, Var::Slot(i) => s.slots[i] += TURN }
        crate::sim::advance(model, exec, plain, &mut s, end.t, results);
        s.t == end.t && self.unknowns.iter().zip(&self.scale).all(|(&k, scale)| {
            let own = if k == j { 1.0 } else { 0.0 };
            let difference = p.vars[k].value(&s) - p.vars[k].value(end) - own * TURN;
            let predicted = ((p.vars[k].tangent(&p.columns[j]) - own) * TURN).abs();
            difference == 0.0 || difference.abs() < (spacing(*scale) * predicted).sqrt()
        })
    }

    /// Move the state at the end of a period to where a period from `x + δ` would have ended, to
    /// first order.
    pub fn apply(&self, p: &Period, step: &Step, s: &mut State) {
        for (&j, &delta) in self.unknowns.iter().zip(&step.delta) {
            if delta == 0.0 { continue; }
            let d = &p.columns[j];
            for (value, tangent) in s.y.iter_mut().zip(d.state()) { *value += tangent * delta; }
            for (value, tangent) in s.slots.iter_mut().zip(d.slots()) { if *tangent != 0.0 { *value += tangent * delta; } }
        }
    }
}

impl Linear {
    /// How the periodic state moves with a candidate that is held (a parameter in a slot: its
    /// row is the unit row, so it is among the counters): per unknown, `(I − Φ)⁻¹ ∂P/∂p`.
    pub fn sensitivity(&self, p: &Period, parameter: usize) -> Vec<f64> {
        let n = self.unknowns.len();
        let mut a = unit_less(n, &self.phi);
        let mut d: Vec<f64> = self.unknowns.iter().map(|&i| p.vars[i].tangent(&p.columns[parameter])).collect();
        crate::dense::solve(n, &mut a, &mut d);
        d
    }

    /// The modes of the period map at this linearisation, slowest first; `length` is the period.
    pub fn modes(&self, length: f64) -> Option<Vec<Mode>> {
        let n = self.unknowns.len();
        let values = crate::dense::eigenvalues(n, &self.phi)?;
        Some(values.into_iter().map(|multiplier| {
            let size = crate::dense::modulus(multiplier);
            let right = crate::dense::eigenvector(n, &self.phi, multiplier, false);
            let left = crate::dense::eigenvector(n, &self.phi, multiplier, true);
            let shares: Vec<f64> = left.iter().zip(&right).map(|(u, v)| crate::dense::modulus((u.0 * v.0 - u.1 * v.1, u.0 * v.1 + u.1 * v.0))).collect();
            let total: f64 = shares.iter().sum();
            Mode { multiplier, rate: libm::log(size) / length, frequency: libm::atan2(multiplier.1, multiplier.0) / (TURN * length), participation: shares.iter().map(|v| v / total).collect(), right, left }
        }).collect())
    }
}

/// One mode of the period map: an eigenvalue of `Φ` (a Floquet multiplier) and what it means in
/// continuous time. A perturbation along `right` is multiplied by `multiplier` every period.
pub struct Mode {
    pub multiplier: crate::dense::Complex,
    /// `ln |μ| / T`, per second: negative when the mode decays
    pub rate: f64,
    /// `arg μ / (2π T)` in hertz: the oscillation as seen once a period, so known only up to
    /// multiples of `1 / T`
    pub frequency: f64,
    /// right and left eigenvectors over the unknowns (`Φ v = μ v`, `uᵀ Φ = μ uᵀ`)
    pub right: Vec<crate::dense::Complex>,
    pub left: Vec<crate::dense::Complex>,
    /// per unknown: `|u_i v_i|` as a share of their sum
    pub participation: Vec<f64>,
}

impl Mode {
    /// The change of the multiplier for a change `dphi` of `Φ`, to first order: `uᵀ dΦ v / uᵀ v`.
    pub fn change(&self, dphi: &[f64]) -> crate::dense::Complex {
        let n = self.right.len();
        let (mut top, mut bottom) = ((0.0, 0.0), (0.0, 0.0));
        let add = |sum: &mut (f64, f64), a: (f64, f64), b: (f64, f64), scale: f64| { sum.0 += (a.0 * b.0 - a.1 * b.1) * scale; sum.1 += (a.0 * b.1 + a.1 * b.0) * scale; };
        for i in 0..n {
            add(&mut bottom, self.left[i], self.right[i], 1.0);
            for j in 0..n { if dphi[i * n + j] != 0.0 { add(&mut top, self.left[i], self.right[j], dphi[i * n + j]); } }
        }
        let d = bottom.0 * bottom.0 + bottom.1 * bottom.1;
        ((top.0 * bottom.0 + top.1 * bottom.1) / d, (top.1 * bottom.0 - top.0 * bottom.1) / d)
    }
}

/// The period map linearised at `s` (which ends a period later), with directions for `extra`
/// (parameters in slots, say) after the candidates. `turn`: which candidates are angles, as a
/// solution found them. With `make`, on several threads.
#[allow(clippy::too_many_arguments)]
pub fn linearise<E: Exec>(model: &Model, tangents: &Tangents, exec: &mut E, make: Option<&(dyn Fn() -> E + Sync)>, s: &mut State, length: f64, turn: &[bool], extra: &[Var]) -> (Period, Linear) {
    let mut vars = candidates(model, &tangents.reach);
    for v in extra { if !vars.contains(v) { vars.push(*v); } }
    let mut results = Results::new(model);
    let until = s.t + length;
    let p = match make {
        Some(make) => period_shared(model, tangents, make, s, &vars, length, until, &mut results),
        None => period(model, tangents, exec, &mut tangent::Work::new(model), s, &vars, length, until, &mut results),
    };
    let mut turns = turn.to_vec();
    turns.resize(vars.len(), false);
    let linear = Linear::of(&p, turns);
    (p, linear)
}

/// One line of the iteration's history: a step and what became of it.
#[derive(Clone, Debug)]
pub struct Line {
    /// the start of the period whose residual the step is for
    pub t: f64,
    /// whether that period was simulated with tangents (a new linearisation) or was a plain one
    pub linearised: bool,
    /// periods simulated so far, with tangents and without
    pub tangent_periods: u64,
    pub plain_periods: u64,
    pub unknowns: usize,
    pub residual_size: f64,
    pub size: f64,
    pub units: f64,
    pub over_rounding: f64,
    /// the residual of the plain period after the step, when the step was tried
    pub after: Option<f64>,
    /// whether the step was kept
    pub kept: bool,
    /// what the period with tangents took, in seconds
    pub seconds: f64,
}

pub struct Solution {
    pub converged: bool,
    pub history: Vec<Line>,
    /// the last period simulated with tangents, what it gave, and the last step looked at
    pub period: Period,
    pub linear: Linear,
    pub step: Step,
    pub tangent_calls: u64,
}

/// Find the periodic state from `s` on. `s` ends at the end of a period whose residual is the
/// last line of the history. At most `budget` periods are simulated, with tangents or without.
/// With `make`, the periods with tangents are shared out among threads (`period_shared`).
#[allow(clippy::too_many_arguments)]
pub fn solve<E: Exec>(model: &Model, tangents: &Tangents, exec: &mut E, make: Option<&(dyn Fn() -> E + Sync)>, s: &mut State, length: f64, budget: u64, mut each: impl FnMut(&Line)) -> Solution {
    let vars = candidates(model, &tangents.reach);
    let values = |s: &State| -> Vec<f64> { vars.iter().map(|v| v.value(s)).collect() };
    let mut work = tangent::Work::new(model);
    let mut plain = crate::sim::Work::new(model);
    let mut results = Results::new(model);
    let mut history: Vec<Line> = Vec::new();
    let (mut tangent_periods, mut plain_periods, mut tangent_calls) = (0u64, 0u64, 0u64);
    let mut backoff = 1u64;
    // per candidate: whether it is an angle, once it has been tried
    let mut turn: Vec<Option<bool>> = vec![None; vars.len()];
    // period ends are counted from the start, not added up, so they do not drift from the model's own clocks
    let origin = s.t;
    let mut ends = 0u64;
    loop {
        // a period with tangents from here: the map and its derivative
        for table in results.tables.iter_mut() { table.clear(); }
        ends += 1;
        let begin = s.clone();
        let started = std::time::Instant::now();
        let until = origin + ends as f64 * length;
        let p = match make {
            Some(make) => period_shared(model, tangents, make, s, &vars, length, until, &mut results),
            None => period(model, tangents, exec, &mut work, s, &vars, length, until, &mut results),
        };
        let seconds = started.elapsed().as_secs_f64();
        tangent_periods += 1;
        tangent_calls += p.trace.calls;
        let mut linear = Linear::of(&p, vec![false; vars.len()]);
        // an unknown that advanced by a turn or more may be an angle
        let far: Vec<usize> = linear.unknowns.iter().copied().filter(|&j| turn[j].is_none() && ((p.end[j] - p.start[j]) / TURN).round() != 0.0).collect();
        for j in far {
            turn[j] = Some(linear.is_turn(model, exec, &mut plain, &begin, s, &p, j, &mut results));
            plain_periods += 1;
        }
        if turn.iter().any(|t| *t == Some(true)) { linear = Linear::of(&p, turn.iter().map(|t| *t == Some(true)).collect()); }
        let mut step = linear.step(&p, &p.start, &p.end);
        let mut linearised = true;
        let mut start_t = begin.t;
        // the steps kept with this linearisation: (size, units in the last place)
        let mut kept: Vec<(f64, f64)> = Vec::new();
        loop {
            let mut line = Line { t: start_t, linearised, tangent_periods, plain_periods, unknowns: linear.unknowns.len(), residual_size: step.residual_size, size: step.size,
                                  units: step.units, over_rounding: step.over_rounding, after: None, kept: false, seconds: if linearised { seconds } else { 0.0 } };
            let done = step.over_rounding <= linear.roundings || tangent_periods + plain_periods >= budget || s.finished;
            if done {
                let converged = step.over_rounding <= linear.roundings;
                each(&line);
                history.push(line);
                return Solution { converged, history, period: p, linear, step, tangent_calls };
            }
            // the step, and a plain period from where it leads
            let unmoved = s.clone();
            linear.apply(&p, &step, s);
            let moved = values(s);
            ends += 1;
            start_t = s.t;
            crate::sim::advance(model, exec, &mut plain, s, origin + ends as f64 * length, &mut results);
            plain_periods += 1;
            let next = linear.step(&p, &moved, &values(s));
            line.after = Some(next.residual_size);
            line.plain_periods = plain_periods;
            if next.residual_size < step.residual_size && !s.finished {
                line.kept = true;
                kept.push((step.size, step.units));
                each(&line);
                history.push(line);
                step = next;
                linearised = false;
                continue;
            }
            // Not kept. What the convergence so far makes of the next step, in units in the last
            // place: the last step's units times the ratio of the last two sizes (of the last
            // size to a whole, after one step). Below one unit, rounding is what holds it.
            let predicted = match kept[..] { [.., before, last] => last.1 * (last.0 / before.0), [last] => last.1 * last.0, [] => f64::INFINITY };
            *s = unmoved;
            ends -= 1;
            if predicted < 1.0 {
                each(&line);
                history.push(line);
                return Solution { converged: true, history, period: p, linear, step, tangent_calls };
            }
            if linearised {
                // the first step of a linearisation: not near a periodic state; on with the simulation itself
                ends += backoff;
                crate::sim::advance(model, exec, &mut plain, s, origin + ends as f64 * length, &mut results);
                plain_periods += backoff;
                backoff *= 2;
                line.plain_periods = plain_periods;
            }
            each(&line);
            history.push(line);
            break;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// the same from plain periods alone

/// Which of `vars` matter at the state `s`: a state always; a slot when the run from `s` with the
/// slot moved does not become the run from `s` itself. The two are compared in every state and
/// slot after the first event and then after twice as long each time, up to a period:
/// once they are the same they stay so, and a slot that is written before it is read is found
/// at the first of these. Also returns the periods of simulation this took.
pub fn alive<E: Exec>(model: &Model, exec: &mut E, work: &mut crate::sim::Work, s: &State, vars: &[Var], length: f64) -> (Vec<bool>, f64) {
    let mut results = Results::new(model);
    let mut none = vec![0.0; 1];
    let mut probe = s.clone();
    let first = model.entry.units.iter().map(|unit| exec.call(model, unit.next, probe.t, &mut probe.slots, &mut probe.y, &mut none)).fold(f64::INFINITY, f64::min);
    // the times at which the runs are compared, as spans from the start
    let mut spans = Vec::new();
    let mut span = first - s.t;
    while span > 0.0 && span < length { spans.push(span); span *= 2.0; }
    spans.push(length);
    let mut reference = Vec::new();
    let mut run = s.clone();
    for span in &spans {
        crate::sim::advance(model, exec, work, &mut run, s.t + span, &mut results);
        reference.push(run.clone());
    }
    // The same: to the bit where the loop is Runge-Kutta's. The stiffness engine keeps a memory of
    // its own (its anchor, the sizes the states have had) that the moved slot may have touched before
    // it was overwritten, and its steps then differ in their rounding: so a value may differ by
    // less than the geometric mean of one unit in its last place and what the move was (the
    // rounding unit to the power two thirds, of the value).
    let near = libm::pow(f64::EPSILON, 2.0 / 3.0);
    let same = |a: &State, b: &State| a.t == b.t && a.y.iter().zip(&b.y).chain(a.slots.iter().zip(&b.slots)).all(|(x, y)| x.to_bits() == y.to_bits() || (x - y).abs() <= near * x.abs().max(y.abs()));
    let mut spent = 1.0;
    let matters = vars.iter().map(|v| {
        let Var::Slot(slot) = *v else { return true };
        let mut moved = s.clone();
        // by the cube root of the rounding unit of its value (of one, for a slot at zero): far above rounding, far below the value
        moved.slots[slot] += libm::cbrt(f64::EPSILON) * if moved.slots[slot] == 0.0 || !moved.slots[slot].is_finite() { 1.0 } else { moved.slots[slot].abs() };
        if !moved.slots[slot].is_finite() { return false; }
        for (span, there) in spans.iter().zip(&reference) {
            crate::sim::advance(model, exec, work, &mut moved, s.t + span, &mut results);
            if same(&moved, there) { spent += span / length; return false; }
        }
        spent += 1.0;
        true
    }).collect();
    for table in results.tables.iter_mut() { table.clear(); }
    (matters, spent)
}

/// One cycle of `extrapolate`: the plain periods it took, how far from periodic the last of them
/// was, and what became of the point extrapolated from them.
#[derive(Clone, Debug)]
pub struct Cycle {
    /// plain periods simulated so far, and those of this cycle
    pub periods: u64,
    pub window: usize,
    /// candidates taken as unknowns; the largest change of one over the cycle's last period, as a
    /// part of the largest it has had; and the states' in units in their last place
    pub unknowns: usize,
    pub residual: f64,
    pub units: f64,
    /// when the point was not kept: the most that one unit in the last place of every unknown at
    /// the start of a period moved a state at its end, in units in the state's last place
    pub probe: f64,
    /// what the cycle's periods say the residual at the extrapolated point is
    pub predicted: f64,
    /// whether the point was kept: the period after it was nearer periodic than the one before it
    pub kept: bool,
}

pub struct Extrapolated {
    pub converged: bool,
    pub cycles: Vec<Cycle>,
    /// the candidates, which of them are unknowns in the last cycle, and their scales
    pub vars: Vec<Var>,
    pub unknown: Vec<bool>,
    pub scale: Vec<f64>,
    /// per candidate: how far from periodic over the last period simulated
    pub residual: Vec<f64>,
}

/// The periodic state from plain periods alone, by extrapolating their sequence (reduced rank
/// extrapolation, in cycles). No derivative is used, so the loop is `sim::advance` itself, with
/// whatever `work` has attached (the stiffness engine, say), and nothing is known about the map
/// but what its periods show:
///
/// * The candidates are `Reach`'s. A slot among them whose value at the start does not matter
///   (it is written before it is read) is found by trying: the run from the start with that slot
///   moved is, a few events on, the run without, bit for bit (`alive`, once per model state:
///   it costs a period for every slot that does matter). One whose change over a period is the
///   same in every period of a cycle, to within the spacing of its values, is a counter, a clock
///   or held, and is left alone. One that held the time of a unit's next event advances with the time. One
///   that changes by a turn or more every period, by the same number of turns, is an angle.
/// * An unknown is measured by the largest change over a period it has had since the start:
///   a controller's integrator that settles at zero has no size of its own, and without the
///   map's derivative nothing says what it is formed from. Only a state has a size that means
///   something by itself (its largest value at a period's end, or that change if larger).
/// * A cycle goes on taking periods while the residual predicted for the extrapolated point,
///   as a rate of reduction per period spent, keeps getting better (see there). Then the point
///   is taken, and kept if the next period from it is nearer periodic than the last one was.
///
/// It stops when the states' residual is no more than rounding explains: one unit in the last
/// place of each state's size for every derivative evaluated in the period. When a point is not
/// kept, what a unit in the last place explains is measured instead of taken to be the state's
/// own: the cycle's last period is run again from a start with every unknown moved to the next
/// number, and what that changes in each state at the end is one unit's worth (the rounding of
/// an angle stored as hundreds of radians is a thousand units of the currents it turns).
#[allow(clippy::too_many_arguments)]
pub fn extrapolate<E: Exec>(model: &Model, reach: &tangent::Reach, exec: &mut E, work: &mut crate::sim::Work, s: &mut State, length: f64, budget: u64, mut each: impl FnMut(&Cycle)) -> Extrapolated {
    let vars = candidates(model, reach);
    let count = vars.len();
    let values = |s: &State| -> Vec<f64> { vars.iter().map(|v| v.value(s)).collect() };
    let mut results = Results::new(model);
    let mut none = vec![0.0; 1];
    let (matters, tried) = alive(model, exec, work, s, &vars, length);
    let origin = s.t;
    let mut periods = tried.ceil() as u64;
    let mut cycles: Vec<Cycle> = Vec::new();
    // per candidate: the largest change it has had over a period, whether it held an event's time
    let mut swing = vec![0.0f64; count];
    let mut time = vec![false; count];
    let mut backoff = 1u64;
    let norm = |u: &[f64]| u.iter().map(|v| v * v).sum::<f64>().sqrt();
    let largest = |u: &[f64]| u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    // one plain period; the candidates at its end
    let mut period = |s: &mut State, periods: &mut u64, ends: &mut u64, time: &mut Vec<bool>, exec: &mut E| -> Vec<f64> {
        // which slots hold the time of a unit's next event now
        for (unit, slots) in model.entry.units.iter().zip(&reach.times) {
            let next = exec.call(model, unit.next, s.t, &mut s.slots, &mut s.y, &mut none);
            for (i, v) in vars.iter().enumerate() { if let Var::Slot(slot) = v { if slots.contains(slot) && s.slots[*slot] == next { time[i] = true; } } }
        }
        *periods += 1;
        *ends += 1;
        crate::sim::advance(model, exec, work, s, origin + *ends as f64 * length, &mut results);
        for table in results.tables.iter_mut() { table.clear(); }
        vars.iter().map(|v| v.value(s)).collect()
    };
    // (period ends are counted apart from the periods spent: trying the slots took some)
    let mut ends = 0u64;
    // the candidates at the ends of the cycle's periods; a cycle starts with the period that tried the point before it
    let mut x = vec![values(s)];
    let mut rhs = s.n_rhs;
    // the state the last period of the cycle started from
    let mut from = s.clone();
    loop {
        let (mut unknown, mut turns, mut scale, mut u, mut xi, mut predicted): (Vec<bool>, Vec<f64>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>, f64);
        let (mut best, mut stalled) = (f64::INFINITY, 0);
        loop {
            if x.len() < 2 { rhs = s.n_rhs; from = s.clone(); x.push(period(s, &mut periods, &mut ends, &mut time, exec)); }
            let m = x.len() - 1;
            // d[k] = x[k + 1] − x[k], less the period for a time
            let d: Vec<Vec<f64>> = x.windows(2).map(|p| (0..count).map(|i| p[1][i] - p[0][i] - if time[i] { length } else { 0.0 }).collect()).collect();
            // counters, clocks and what is held: the same change every period, to the spacing of the values
            unknown = (0..count).map(|i| {
                let steady = m >= 2 && d.iter().all(|p| (p[i] - d[0][i]).abs() <= spacing(x[m][i]) + spacing(x[0][i]));
                matters[i] && !steady && x.iter().all(|p| p[i].is_finite())
            }).collect();
            // angles: the same whole turns every period, taken off
            turns = (0..count).map(|i| {
                let whole = (d[0][i] / TURN).round();
                if unknown[i] && whole != 0.0 && d.iter().all(|p| (p[i] / TURN).round() == whole) { whole * TURN } else { 0.0 }
            }).collect();
            for i in 0..count { let moved = (d[m - 1][i] - turns[i]).abs(); if unknown[i] && moved > swing[i] { swing[i] = moved; } }
            scale = swing.clone();
            for i in 0..count { if scale[i] == 0.0 { unknown[i] = false; } }
            u = d.iter().map(|p| (0..count).map(|i| if unknown[i] { (p[i] - turns[i]) / scale[i] } else { 0.0 }).collect()).collect();
            // the combination of the periods' ends whose changes cancel best: u[0] + W ξ smallest, W the changes of the changes
            let w: Vec<Vec<f64>> = u.windows(2).map(|p| p[1].iter().zip(&p[0]).map(|(a, b)| a - b).collect()).collect();
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let columns = w.len();
            let mut normal: Vec<f64> = (0..columns * columns).map(|k| dot(&w[k / columns], &w[k % columns])).collect();
            xi = (0..columns).map(|k| -dot(&w[k], &u[0])).collect();
            let dependent = !crate::dense::solve(columns, &mut normal, &mut xi).is_empty();
            let left: Vec<f64> = (0..count).map(|i| u[0][i] + (0..columns).map(|j| w[j][i] * xi[j]).sum::<f64>()).collect();
            predicted = norm(&left);
            // What the cycle has bought per period so far: the prediction against the residual it
            // started with, as a rate per period. A cycle goes on while that rate gets better. It
            // may stand still for one period, since an oscillating mode takes two periods to be
            // caught (it is a pair), but not for two.
            let rate = libm::pow(predicted / norm(&u[0]), 1.0 / m as f64);
            if rate < best { best = rate; stalled = 0; } else { stalled += 1; }
            let full = columns >= unknown.iter().filter(|b| **b).count();
            if stalled >= 2 || (m >= 2 && (dependent || full)) || periods >= budget || s.finished { break; }
            from = s.clone();
            x.push(period(s, &mut periods, &mut ends, &mut time, exec));
        }
        let m = x.len() - 1;
        let residual = largest(&u[m - 1]);
        // the states' residual in rounding units: one unit in the last place of a state's size for every derivative evaluated in a period
        let roundings = (s.n_rhs - rhs) as f64 / m as f64;
        let units = (0..count).filter(|&i| unknown[i] && matches!(vars[i], Var::State(_))).map(|i| {
            let size = x.iter().fold(swing[i], |m: f64, p| m.max(p[i].abs()));
            u[m - 1][i].abs() * scale[i] / spacing(size)
        }).fold(0.0, f64::max);
        let mut cycle = Cycle { periods, window: m, unknowns: unknown.iter().filter(|b| **b).count(), residual, units, probe: 0.0, predicted, kept: false };
        let result = |converged: bool, cycles: Vec<Cycle>| {
            let residual = (0..count).map(|i| if unknown[i] { u[m - 1][i] * scale[i] } else { 0.0 }).collect();
            Extrapolated { converged, cycles, vars: vars.clone(), unknown: unknown.clone(), scale: scale.clone(), residual }
        };
        if units <= roundings || periods >= budget || s.finished {
            each(&cycle);
            cycles.push(cycle);
            return result(units <= roundings, cycles);
        }
        // the extrapolated point, as a correction of the state the cycle ended at, and a period from it
        let unmoved = s.clone();
        for (i, v) in vars.iter().enumerate() {
            if !unknown[i] { continue; }
            // x[0] + Σ ξ_j u_j against x[m] = x[0] + Σ u_j, in the candidate's own units
            let correction = scale[i] * ((0..xi.len()).map(|j| u[j][i] * xi[j]).sum::<f64>() - (0..m).map(|j| u[j][i]).sum::<f64>());
            match *v { Var::State(k) => s.y[k] += correction, Var::Slot(k) => s.slots[k] += correction }
        }
        let moved = values(s);
        rhs = s.n_rhs;
        let after = period(s, &mut periods, &mut ends, &mut time, exec);
        let next: Vec<f64> = (0..count).map(|i| if unknown[i] { (after[i] - moved[i] - if time[i] { length } else { 0.0 } - turns[i]) / scale[i] } else { 0.0 }).collect();
        if largest(&next) < residual && !s.finished {
            cycle.kept = true;
            each(&cycle);
            cycles.push(cycle);
            x = vec![moved, after];
            continue;
        }
        // Not kept: is it rounding that holds it? The cycle's last period again, from a start one
        // unit in the last place away in every unknown: what that moves each state by at the end.
        *s = unmoved;
        ends -= 1;
        let mut near = from.clone();
        for (i, v) in vars.iter().enumerate() {
            if !unknown[i] { continue; }
            let cell = match *v { Var::State(k) => &mut near.y[k], Var::Slot(k) => &mut near.slots[k] };
            *cell = f64::from_bits(cell.to_bits() + 1);
        }
        // (that period ends where the cycle ended)
        ends -= 1;
        let end = period(&mut near, &mut periods, &mut ends, &mut time, exec);
        // (rounding that would explain a change as large as the state itself explains nothing: the
        // map has a jump within one unit of this state, and no digits are claimed there)
        let explained = (0..count).filter(|&i| unknown[i] && matches!(vars[i], Var::State(_))).all(|i| {
            let unit = (end[i] - x[m][i]).abs().max(spacing(x[m][i]));
            let size = x.iter().fold(swing[i], |m: f64, p| m.max(p[i].abs()));
            (u[m - 1][i] * scale[i]).abs() <= roundings * unit && roundings * unit < size
        });
        cycle.probe = (0..count).filter(|&i| unknown[i] && matches!(vars[i], Var::State(_))).map(|i| (end[i] - x[m][i]).abs() / spacing(x[m][i])).fold(0.0, f64::max);
        each(&cycle);
        cycles.push(cycle);
        if explained { return result(true, cycles); }
        // not near a periodic state: on with the simulation itself, twice as long each time
        let mut end = Vec::new();
        for _ in 0..backoff { if periods < budget { end = period(s, &mut periods, &mut ends, &mut time, exec); } }
        if end.is_empty() { end = values(s); }
        backoff *= 2;
        x = vec![end];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::Interp;
    use crate::sim;
    use crate::tangent::example;

    #[test]
    fn the_periodic_state_of_a_switched_converter_under_control() {
        let mut model = example::model();
        let tangents = Tangents::derive(&mut model).unwrap();
        let mut exec = Interp::new(&model);
        let mut work = sim::Work::new(&model);
        let mut rows = Results { tables: vec![Vec::new()] };
        let mut s = sim::initial(&model, &mut exec, &mut work);
        sim::advance(&model, &mut exec, &mut work, &mut s, 5.0 * example::SAMPLE, &mut rows);
        let mut long = s.clone();
        let solution = solve(&model, &tangents, &mut exec, None, &mut s, example::SAMPLE, 100, |_| {});
        let (linear, p) = (&solution.linear, &solution.period);
        assert!(solution.converged, "{:?}", solution.history);
        // the unknowns: the two states, the controller's integrator, and what is pending at a sample
        let names: Vec<String> = linear.unknowns.iter().map(|&i| p.vars[i].name(&model)).collect();
        assert!(["y[0]", "y[1]", "integral"].iter().all(|n| names.iter().any(|m| m == n)), "{names:?}");
        assert!(linear.counters.iter().any(|&i| p.vars[i].name(&model) == "k"), "the sample count is a counter");
        let last = solution.history.last().unwrap();
        assert!(last.tangent_periods <= 3, "{:?}", solution.history);
        // plain simulation from the same start comes to the same state, slowly
        let mut periods = 0;
        let mut distance = f64::INFINITY;
        while distance > 1e-11 && periods < 40000 {
            periods += 1;
            sim::advance(&model, &mut exec, &mut work, &mut long, (5 + periods) as f64 * example::SAMPLE, &mut rows);
            distance = linear.apart(p, &long, &s);
        }
        eprintln!("switched converter: {} periods with tangents and {} plain; plain simulation is within {distance:.1e} after {periods} periods; residual {:.1e}",
                  last.tangent_periods, last.plain_periods, solution.step.residual_size);
        assert!(distance <= 1e-11, "plain simulation stays {distance} away");
        assert!(periods > 10 * (last.tangent_periods + last.plain_periods), "the transient is long: {periods} periods");
    }

    /// The periodic state of the example, and the state it was found from.
    fn settled(model: &Model, tangents: &Tangents, exec: &mut Interp, reference: Option<f64>) -> (State, Solution) {
        let mut work = sim::Work::new(model);
        let mut s = sim::initial(model, exec, &mut work);
        if let Some(value) = reference { s.slots[5] = value; }
        sim::advance(model, exec, &mut work, &mut s, 5.0 * example::SAMPLE, &mut Results { tables: vec![Vec::new()] });
        let solution = solve(model, tangents, exec, None, &mut s, example::SAMPLE, 100, |_| {});
        assert!(solution.converged);
        (s, solution)
    }

    #[test]
    fn the_slowest_mode_is_what_a_perturbation_decays_with() {
        let mut model = example::model();
        let tangents = Tangents::derive(&mut model).unwrap();
        let mut exec = Interp::new(&model);
        let (mut s, solution) = settled(&model, &tangents, &mut exec, None);
        let fixed = s.clone();
        let (p, linear) = linearise(&model, &tangents, &mut exec, None, &mut s, example::SAMPLE, &solution.linear.turn, &[]);
        let modes = linear.modes(example::SAMPLE).unwrap();
        let slowest = &modes[0];
        let size = crate::dense::modulus(slowest.multiplier);
        assert!(size < 1.0 && size > 0.99 && slowest.multiplier.1 != 0.0, "a lightly damped oscillation: {:?}", slowest.multiplier);
        assert!(slowest.rate < 0.0 && slowest.frequency.abs() > 100.0);
        // the states of the filter take part, the integrator hardly
        let share = |name: &str| linear.unknowns.iter().zip(&slowest.participation).find(|(i, _)| p.vars[**i].name(&model) == name).map(|(_, v)| *v).unwrap();
        assert!(share("y[0]") + share("y[1]") > 0.9, "{:?}", slowest.participation);
        // two plain runs, one with the current moved a little: the amplitude of the mode in their
        // difference (through the left eigenvector) is multiplied by the multiplier every period
        let (mut base, mut other) = (fixed.clone(), fixed.clone());
        other.y[0] += 10.0 * f64::EPSILON.cbrt();
        let mut work = sim::Work::new(&model);
        let mut amplitudes = Vec::new();
        for k in 0..200 {
            let amplitude = linear.unknowns.iter().zip(&slowest.left).fold((0.0, 0.0), |sum, (&i, u)| {
                let d = p.vars[i].value(&other) - p.vars[i].value(&base);
                (sum.0 + u.0 * d, sum.1 + u.1 * d)
            });
            amplitudes.push(amplitude);
            for state in [&mut base, &mut other] { sim::advance(&model, &mut exec, &mut work, state, fixed.t + (k + 1) as f64 * example::SAMPLE, &mut Results { tables: vec![Vec::new()] }); }
        }
        let (a, b) = (amplitudes[20], amplitudes[21]);
        let d = a.0 * a.0 + a.1 * a.1;
        let measured = ((b.0 * a.0 + b.1 * a.1) / d, (b.1 * a.0 - b.0 * a.1) / d);
        let off = crate::dense::modulus((measured.0 - slowest.multiplier.0, measured.1 - slowest.multiplier.1));
        eprintln!("slowest mode {:?}: measured {measured:?}, {off:.1e} off", slowest.multiplier);
        assert!(off < 1e-6, "measured {measured:?} against {:?}", slowest.multiplier);
    }

    #[test]
    fn the_periodic_state_from_plain_periods_alone() {
        let mut model = example::model();
        let tangents = Tangents::derive(&mut model).unwrap();
        let mut exec = Interp::new(&model);
        let (reference, solution) = settled(&model, &tangents, &mut exec, None);
        let mut work = sim::Work::new(&model);
        let mut s = sim::initial(&model, &mut exec, &mut work);
        sim::advance(&model, &mut exec, &mut work, &mut s, 5.0 * example::SAMPLE, &mut Results { tables: vec![Vec::new()] });
        let found = extrapolate(&model, &tangents.reach, &mut exec, &mut work, &mut s, example::SAMPLE, 2000, |_| {});
        assert!(found.converged, "{:?}", found.cycles);
        // the unknowns it settles on by trying: the two states and the integrator; the sample count is left alone
        let names: Vec<String> = found.vars.iter().zip(&found.unknown).filter(|(_, u)| **u).map(|(v, _)| v.name(&model)).collect();
        assert!(["y[0]", "y[1]", "integral"].iter().all(|n| names.iter().any(|m| m == n)) && !names.iter().any(|m| m == "k"), "{names:?}");
        let apart = solution.linear.apart(&solution.period, &s, &reference);
        let periods = found.cycles.last().unwrap().periods;
        eprintln!("from plain periods alone: {periods} periods, {apart:.1e} from the state found with tangents");
        assert!(apart < 1e-10, "{apart} from the state found with tangents");
        // (plain simulation needs about nine thousand periods for as much)
        assert!(periods < 1000, "{periods} periods");
    }

    #[test]
    fn how_the_periodic_state_moves_with_a_parameter() {
        // with the voltage reference, held in a slot: exactly, and by the difference of two solutions
        let mut model = example::model();
        let tangents = Tangents::derive(&mut model).unwrap();
        let mut exec = Interp::new(&model);
        let (mut s, solution) = settled(&model, &tangents, &mut exec, None);
        let (p, linear) = linearise(&model, &tangents, &mut exec, None, &mut s, example::SAMPLE, &solution.linear.turn, &[Var::Slot(5)]);
        let exact = linear.sensitivity(&p, p.vars.iter().position(|v| *v == Var::Slot(5)).unwrap());
        let h = 24.0 * f64::EPSILON.cbrt();
        let (up, _) = settled(&model, &tangents, &mut exec, Some(24.0 + h));
        let (down, _) = settled(&model, &tangents, &mut exec, Some(24.0 - h));
        let mut checked = 0;
        for (k, &i) in linear.unknowns.iter().enumerate() {
            let time = matches!(p.vars[i], Var::Slot(slot) if p.trace.event_slots[slot]);
            let difference = (p.vars[i].value(&up) - p.vars[i].value(&down) - if time { up.t - down.t } else { 0.0 }) / (2.0 * h);
            assert!((exact[k] - difference).abs() < 1e-7 * linear.scale[k] / 24.0, "{}: {} against {difference}", p.vars[i].name(&model), exact[k]);
            checked += 1;
        }
        // the voltage follows the reference one for one (the controller integrates the error)
        let voltage = linear.unknowns.iter().position(|&i| p.vars[i] == Var::State(1)).unwrap();
        assert!((exact[voltage] - 1.0).abs() < 1e-9 && checked >= 3, "d v / d reference = {}", exact[voltage]);
    }
}
