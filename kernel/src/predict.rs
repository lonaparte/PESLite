//! The kernel's routines for a predictive controller's optimization: what a model's call
//! (`ops::CALL`) of an external with a `Predictive` problem runs, in place of the host's function.
//!
//! Over the horizon, stage k predicts x' = A x + B u + offset from the state before it and its
//! input, and y = C x'. The cost is the sum over the stages of (y - r)ᵀ Q (y - r) + uᵀ R u
//! + (u - u_before)ᵀ S (u - u_before), u_before being the stage's previous input (for the first
//! stage the input applied now). Each of the first `moves` stages has an input of its own and the
//! later ones hold the last; inputs lie within the input bounds, and outputs, where their bounds are
//! finite, within those (to the feasibility tolerance).
//!
//! * A continuous set of inputs (`Problem::continuous`): the cost is condensed into a quadratic in
//!   the stacked inputs, and that is minimized under the bounds by a primal active-set method
//!   (`Qp`), from the previous input held over the moves and projected onto the constraints.
//! * A finite set (`Problem::finite`): every sequence of admissible actions over the moves is
//!   predicted and costed (no more than the limit of evaluations); the least cost wins, and of
//!   costs within a few rounding units of each other the action nearest the previous input.
//!
//! These are the methods of the exported simulator's own routines (the package's predictive
//! controllers write them into their C++), with every tolerance and limit theirs and every sum
//! taken in the same order, so that the kernel's results and counts are the export's. (Loops are
//! nested here as suits slices where that leaves each sum's order as it is.) The problem comes in
//! the places of the call (`model::Layout`), and so does the result.
//!
//! In the browser's kernel this is in the package built for size (`prep`), though it runs at every
//! sample of a controller: built for speed it was 9.6 KB larger (29.5 KB against 19.9) and no faster
//! there (the three examples' second runs under Node: 3.5, 8.1, 10.0 ms against 3.6, 6.3, 10.0).

use crate::model::{Layout, Predictive};

/// std::max and std::min as C++ has them: the first unless the second is strictly beyond it.
fn max(a: f64, b: f64) -> f64 { if a < b { b } else { a } }
fn min(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
/// std::clamp(v, low, high).
fn clamp(v: f64, low: f64, high: f64) -> f64 { if v < low { low } else if high < v { high } else { v } }
/// Pieces of one allocation (`store`), zero, of the lengths given: the buffers of a call, which
/// runs at every sample, taken at once.
fn pieces<const N: usize>(store: &mut Vec<f64>, lengths: [usize; N]) -> [&mut [f64]; N] {
    store.clear();
    store.resize(lengths.iter().sum(), 0.0);
    let mut rest = &mut store[..];
    lengths.map(|length| {
        let (piece, after) = std::mem::take(&mut rest).split_at_mut(length);
        rest = after;
        piece
    })
}
/// `start` plus the products of `a` and `b`, added one after the other.
fn dot(start: f64, a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).fold(start, |sum, (a, b)| sum + a * b) }

/// `solve` as compiled code calls it, with the problem's sizes (`jit`, `wasmgen`; the browser's
/// kernel exports it as `pesk_predictive`).
///
/// # Safety
/// `places` addresses the places of a problem of these sizes, which a model's check has made sure of.
pub unsafe extern "C" fn call(states: usize, inputs: usize, outputs: usize, horizon: usize, moves: usize, actions: usize, places: *mut f64) {
    let p = Predictive { states, inputs, outputs, horizon, moves, actions };
    let count = p.layout().expect("a problem the model was checked to have").end;
    solve(&p, unsafe { std::slice::from_raw_parts_mut(places, count) });
}

/// Solve the problem in `places` (laid out as `Predictive::layout` says) and write the result there:
/// the input, the objective, the iterations, the evaluations and whether it succeeded (1 or 0).
/// Where it did not, the input and the objective are zero.
pub fn solve(p: &Predictive, places: &mut [f64]) {
    let at = p.layout().expect("a problem the model was checked to have");
    let (given, result) = places[..at.end].split_at_mut(at.result);
    let problem = Problem::of(p, at, given);
    let (action, rest) = result.split_at_mut(p.inputs);
    let ([objective, iterations, evaluations], found) = if p.actions == 0 { problem.continuous(action) } else { problem.finite(action) };
    if !found { action.fill(0.0); }
    rest.copy_from_slice(&[if found { objective } else { 0.0 }, iterations, evaluations, if found { 1.0 } else { 0.0 }]);
}

/// One stage model, row-major, as it lies among the places.
struct Stage<'a> { a: &'a [f64], b: &'a [f64], c: &'a [f64], offset: &'a [f64] }

/// The parts of a problem, by name.
struct Problem<'a> {
    p: Predictive,
    at: Layout,
    places: &'a [f64],
    initial: &'a [f64],
    previous: &'a [f64],
    q: &'a [f64],
    r: &'a [f64],
    s: &'a [f64],
    /// input least and most, output least and most
    bounds: [f64; 4],
    limits: &'a [f64],
    actions: &'a [f64],
}

impl<'a> Problem<'a> {
    fn of(p: &Predictive, at: Layout, places: &'a [f64]) -> Problem<'a> {
        let (u, y) = (p.inputs, p.outputs);
        let (q, rest) = places[at.weights..at.bounds].split_at(y * y);
        let (r, s) = rest.split_at(u * u);
        Problem {
            p: *p, at, places, q, r, s,
            initial: &places[at.initial..at.references],
            previous: &places[at.previous..at.weights],
            bounds: places[at.bounds..at.limits].try_into().unwrap(),
            limits: &places[at.limits..at.actions],
            actions: &places[at.actions..at.result],
        }
    }

    /// Stage k's model and reference.
    fn stage(&self, k: usize) -> (Stage<'a>, &'a [f64]) {
        let (x, u, y) = (self.p.states, self.p.inputs, self.p.outputs);
        let (a, rest) = self.places[k * self.at.stage..(k + 1) * self.at.stage].split_at(x * x);
        let (b, rest) = rest.split_at(x * u);
        let (c, offset) = rest.split_at(y * x);
        (Stage { a, b, c, offset }, &self.places[self.at.references + k * y..self.at.references + (k + 1) * y])
    }

    /// The continuous set: the cost condensed over the horizon into ½ zᵀ H z + gᵀ z + constant of
    /// the stacked inputs z (moves × inputs), the outputs' bounds as rows of a matrix on z, then
    /// `Qp::solve` from the previous input held over the moves. The objective and the iterations
    /// (twice: the export counts its evaluations so); whether it was found.
    fn continuous(&self, action: &mut [f64]) -> ([f64; 3], bool) {
        let (x, u, y, moves) = (self.p.states, self.p.inputs, self.p.outputs, self.p.moves);
        let n = moves * u;
        let mut store = Vec::new();
        // the quadratic; the state with z zero, and how it moves with z, then the same at the next
        // stage; the outputs likewise; the stage's own input as a function of z, the previous stage's,
        // and the step between them (the first stage's step is from the input applied now, no
        // function of z); the outputs' bounds as rows on z
        let bounded = self.bounds[2].is_finite() || self.bounds[3].is_finite();
        let rows_count = if bounded { self.p.horizon * y } else { 0 };
        let [hessian, linear, mut free, mut response, mut next_free, mut next_response, output_free, output_response, error,
             mut selection, mut prior, step, step_offset, zero, rows, row_lower, row_upper, z] =
            pieces(&mut store, [n * n, n, x, x * n, x, x * n, y, y * n, y, u * n, u * n, u * n, u, u, rows_count * n, rows_count, rows_count, n]);
        let mut constant = 0.0;
        free.copy_from_slice(self.initial);
        for (to, from) in step_offset.iter_mut().zip(self.previous) { *to = -from; }
        let [input_min, input_max, output_min, output_max] = self.bounds;
        for k in 0..self.p.horizon {
            let ((stage, reference), first) = (self.stage(k), k.min(moves - 1) * u);
            next_response.fill(0.0);
            for row in 0..x {
                let into = &mut next_response[row * n..(row + 1) * n];
                next_free[row] = stage.offset[row];
                for inner in 0..x {
                    let a = stage.a[row * x + inner];
                    next_free[row] += a * free[inner];
                    for (to, from) in into.iter_mut().zip(&response[inner * n..(inner + 1) * n]) { *to += a * from; }
                }
                for (to, b) in into[first..first + u].iter_mut().zip(&stage.b[row * u..(row + 1) * u]) { *to += b; }
            }
            (free, next_free) = (next_free, free);
            (response, next_response) = (next_response, response);
            output_response.fill(0.0);
            for row in 0..y {
                let into = &mut output_response[row * n..(row + 1) * n];
                output_free[row] = 0.0;
                for inner in 0..x {
                    let c = stage.c[row * x + inner];
                    output_free[row] += c * free[inner];
                    for (to, from) in into.iter_mut().zip(&response[inner * n..(inner + 1) * n]) { *to += c * from; }
                }
                error[row] = output_free[row] - reference[row];
            }
            add_cost(hessian, linear, &mut constant, output_response, error, self.q);
            selection.fill(0.0);
            for row in 0..u { selection[row * n + first + row] = 1.0; }
            add_cost(hessian, linear, &mut constant, selection, zero, self.r);
            for (to, (s, p)) in step.iter_mut().zip(selection.iter().zip(prior.iter())) { *to = s - p; }
            add_cost(hessian, linear, &mut constant, step, step_offset, self.s);
            (prior, selection) = (selection, prior);
            step_offset.fill(0.0);
            if bounded {
                for row in 0..y {
                    let at = k * y + row;
                    rows[at * n..(at + 1) * n].copy_from_slice(&output_response[row * n..(row + 1) * n]);
                    row_lower[at] = output_min - output_free[row];
                    row_upper[at] = output_max - output_free[row];
                }
            }
        }
        for (k, v) in z.iter_mut().enumerate() { *v = self.previous[k % u]; }
        let [limit, tolerance, feasibility] = self.limits.try_into().unwrap();
        let qp = Qp { n, hessian, linear, lower: input_min, upper: input_max, rows, row_lower, row_upper };
        let (found, iterations) = qp.solve(z, limit as usize, tolerance, feasibility);
        action.copy_from_slice(&z[..u]);
        let mut objective = constant;
        for row in 0..n {
            objective += linear[row] * z[row];
            for column in 0..n { objective += 0.5 * z[row] * hessian[row * n + column] * z[column]; }
        }
        ([objective, iterations as f64, iterations as f64], found)
    }

    /// The finite set: every sequence of admissible actions over the moves, the last held to the
    /// end of the horizon, predicted and costed in turn (the first move varying slowest). The
    /// objective, the iterations (none) and the evaluations (the sequences, or the limit where
    /// there would be more); whether one was found.
    fn finite(&self, action: &mut [f64]) -> ([f64; 3], bool) {
        let (x, u, y, moves) = (self.p.states, self.p.inputs, self.p.outputs, self.p.moves);
        let [input_min, input_max, output_min, output_max] = self.bounds;
        let [limit, feasibility] = self.limits.try_into().unwrap();
        let limit = limit as usize;
        let allowed: Vec<&[f64]> = self.actions.chunks_exact(u).filter(|action| action.iter().all(|&v| v >= input_min && v <= input_max)).collect();
        if allowed.is_empty() { return ([0.0; 3], false); }
        let mut plans = 1usize;
        for _ in 0..moves {
            if plans > limit / allowed.len() { return ([0.0, 0.0, limit as f64], false); }
            plans *= allowed.len();
        }
        let mut store = Vec::new();
        let [span, states, costs, next, error, step] = pieces(&mut store, [u, (moves + 1) * x, moves + 1, x, y, u]);
        // each input's span over the allowed actions, the measure of a distance between two of them
        for (input, span) in span.iter_mut().enumerate() {
            let (low, high) = allowed.iter().fold((allowed[0][input], allowed[0][input]), |(low, high), action| (min(low, action[input]), max(high, action[input])));
            *span = if high > low { high - low } else { 1.0 };
        }
        let (mut found, mut best, mut nearest) = (false, f64::INFINITY, f64::INFINITY);
        // The sequences in order, the first move's action the slowest to change. What the stages up to a
        // move come to (the state, the cost so far, the input before) is the same for every sequence that
        // begins with the same actions: it is kept per move and taken again, and a move after which the
        // outputs leave their bounds rules out every sequence that begins so.
        let (mut choices, mut priors) = (vec![0; moves], vec![self.previous; moves + 1]);
        states[..x].copy_from_slice(self.initial);
        let mut from = 0;
        loop {
            let mut reached = from;
            while reached < moves {
                let input = allowed[choices[reached]];
                let (mut cost, mut prior) = (costs[reached], priors[reached]);
                let (before, after) = states.split_at_mut((reached + 1) * x);
                let (state, mut feasible) = (&mut after[..x], true);
                state.copy_from_slice(&before[reached * x..]);
                // (the last move's action is held to the end of the horizon)
                let last = if reached + 1 == moves { self.p.horizon } else { reached + 1 };
                for (stage, reference) in (reached..last).map(|k| self.stage(k)) {
                    for ((next, offset), (a, b)) in next.iter_mut().zip(stage.offset).zip(stage.a.chunks_exact(x).zip(stage.b.chunks_exact(u))) {
                        *next = dot(dot(*offset, a, state), b, input);
                    }
                    for ((error, reference), c) in error.iter_mut().zip(reference).zip(stage.c.chunks_exact(x)) {
                        let output = dot(0.0, c, next);
                        feasible = feasible && output >= output_min - feasibility && output <= output_max + feasibility;
                        *error = output - reference;
                    }
                    if !feasible { break; }
                    for (e, q) in error.iter().zip(self.q.chunks_exact(y)) {
                        for (f, q) in error.iter().zip(q) { cost += e * q * f; }
                    }
                    for ((step, input), prior) in step.iter_mut().zip(input).zip(prior) { *step = input - prior; }
                    for ((v, d), (r, s)) in input.iter().zip(step.iter()).zip(self.r.chunks_exact(u).zip(self.s.chunks_exact(u))) {
                        for ((w, e), (r, s)) in input.iter().zip(step.iter()).zip(r.iter().zip(s)) {
                            cost += v * r * w;
                            cost += d * s * e;
                        }
                    }
                    state.copy_from_slice(next);
                    prior = input;
                }
                if !feasible { break; }
                (costs[reached + 1], priors[reached + 1]) = (cost, prior);
                reached += 1;
            }
            let cost = costs[moves];
            if reached == moves && cost.is_finite() {
                let first = allowed[choices[0]];
                let distance = (0..u).fold(0.0, |distance, input| distance + (first[input] - self.previous[input]).abs() / span[input]);
                // costs this close are equal: the nearer action wins, and of equally near ones the first
                let tie = 32.0 * f64::EPSILON * max(max(1.0, cost.abs()), best.abs());
                let better = !found || cost < best - tie;
                let tied = found && (cost - best).abs() <= tie;
                if better || tied && distance < nearest {
                    action.copy_from_slice(first);
                    (found, best, nearest) = (true, cost, distance);
                }
            }
            // the next sequence after every one that begins as this one does up to the move reached
            let Some(change) = (0..=reached.min(moves - 1)).rev().find(|&move_| choices[move_] + 1 < allowed.len()) else { break };
            choices[change] += 1;
            choices[change + 1..].fill(0);
            from = change;
        }
        ([best, 0.0, plans as f64], found)
    }
}

/// To `hessian` (n × n), `linear` (n) and `constant`: the cost (m z + offset)ᵀ W (m z + offset)
/// of the stacked inputs z, m having as many rows of n as W (square) has, with the factor 2 of a
/// quadratic ½ zᵀ H z + gᵀ z. Every entry takes its terms in the order of W's rows and columns.
///
/// A term that is zero is left out where that changes no bit: where it is the product of a zero
/// factor and a finite number (here: where every number of m and the offset is finite). (A sum that starts at +0 and has only terms added never holds -0,
/// and to anything else adding a zero of either sign adds nothing.) Most of the terms are such:
/// a stage's input and its step are one input of z each, and weights are mostly diagonal.
fn add_cost(hessian: &mut [f64], linear: &mut [f64], constant: &mut f64, m: &[f64], offset: &[f64], w: &[f64]) {
    let (n, width) = (linear.len(), offset.len());
    let finite = m.iter().chain(offset).all(|v| v.is_finite());
    for left in 0..n {
        let into = &mut hessian[left * n..(left + 1) * n];
        for row in 0..width {
            for column in 0..width {
                let factor = 2.0 * m[row * n + left] * w[row * width + column];
                if factor == 0.0 && finite { continue; }
                for (to, m) in into.iter_mut().zip(&m[column * n..(column + 1) * n]) { *to += factor * m; }
                linear[left] += factor * offset[column];
            }
        }
    }
    for row in 0..width {
        for column in 0..width { *constant += offset[row] * w[row * width + column] * offset[column]; }
    }
}

/// Solve a x = b (`a` size × size, row-major) in place, b becoming x, by elimination with
/// partial pivoting: of the entries of a column on and below the diagonal the largest, the first
/// of equal ones. False where a pivot is no larger than ε max(1, |a|max) size or a result is not
/// finite: then the working set's rows are dependent, as near as rounding can tell, and there is no
/// step. (The export's own test. The kernel's `dense::solve` decides by another, which goes on
/// with the unknowns it finds free, and costs twice as much here, keeping what it needs for that.)
fn eliminate(size: usize, a: &mut [f64], b: &mut [f64]) -> bool {
    let largest = a.iter().fold(0.0, |largest, v| max(largest, v.abs()));
    let threshold = f64::EPSILON * max(1.0, largest) * size as f64;
    for column in 0..size {
        let pivot = (column + 1..size).fold(column, |pivot, row| if a[row * size + column].abs() > a[pivot * size + column].abs() { row } else { pivot });
        if !(a[pivot * size + column].abs() > threshold) { return false; }
        if pivot != column {
            let (above, below) = a.split_at_mut(pivot * size);
            above[column * size..(column + 1) * size].swap_with_slice(&mut below[..size]);
            b.swap(column, pivot);
        }
        let (above, below) = a.split_at_mut((column + 1) * size);
        let pivot_row = &above[column * size..];
        for (row, entries) in below.chunks_exact_mut(size).enumerate() {
            let multiplier = entries[column] / pivot_row[column];
            entries[column] = 0.0;
            for (entry, from) in entries[column + 1..].iter_mut().zip(&pivot_row[column + 1..]) { *entry -= multiplier * from; }
            b[column + 1 + row] -= multiplier * b[column];
        }
    }
    for row in (0..size).rev() {
        for column in row + 1..size { b[row] -= a[row * size + column] * b[column]; }
        b[row] /= a[row * size + row];
    }
    b.iter().all(|v| v.is_finite())
}

/// minimize ½ zᵀ H z + gᵀ z over z (n) with every element within [lower, upper] and every
/// row of `rows` (n wide) times z within its own bounds.
struct Qp<'a> { n: usize, hessian: &'a [f64], linear: &'a [f64], lower: f64, upper: f64, rows: &'a [f64], row_lower: &'a [f64], row_upper: &'a [f64] }

impl Qp<'_> {
    /// The primal active-set method from `z`, which comes back the solution where it succeeds;
    /// with the iterations taken (none where no point within the constraints is found).
    ///
    /// The constraints are inequalities a z <= b, each with the error it may have: the bounds of
    /// each element of z, and each row of `rows` scaled to a largest entry of 1 (a row that is
    /// zero is only checked). First z is moved onto the constraints by projections, one violated
    /// inequality at a time (at most max(32, 8 per inequality) sweeps). Then each iteration
    /// solves the equality-constrained problem of the working set for a step: none, and every
    /// multiplier at least -stop, is the optimum; none, and a multiplier below, that constraint
    /// leaves the set; else z takes as much of the step as no other inequality blocks, and one that
    /// blocks joins the set. The quadratic is divided by its largest coefficient (or 1), and its
    /// matrix has 1e-12 added to the diagonal, so that a step exists where H is singular.
    fn solve(&self, z: &mut [f64], limit: usize, tolerance: f64, feasibility: f64) -> (bool, usize) {
        let n = self.n;
        // the inequalities a z <= b, each with its allowed error (at most two per bound and per row);
        // a row as it is given; the system of an iteration and its right side (at most 2n unknowns)
        let most = 2 * (n + self.row_lower.len());
        let mut store = Vec::new();
        let [a, b, allowed, unit, system, right] = pieces(&mut store, [most * n, most, most, n, 4 * n * n, 2 * n]);
        let mut count = 0;
        let mut interval = |row: &[f64], low: f64, high: f64, error: f64| {
            for (limit, sign) in [(high, 1.0), (-low, -1.0)] {
                if !limit.is_finite() { continue; }
                for (to, v) in a[count * n..(count + 1) * n].iter_mut().zip(row) { *to = sign * v; }
                (b[count], allowed[count]) = (limit, error);
                count += 1;
            }
            count
        };
        let mut bounds = 0;
        for k in 0..n {
            unit.fill(0.0);
            unit[k] = 1.0;
            bounds = interval(unit, self.lower, self.upper, feasibility);
        }
        for (k, row) in self.rows.chunks_exact(n).enumerate() {
            let scale = row.iter().fold(0.0, |scale, v| max(scale, v.abs()));
            if !(scale > 0.0) {
                if 0.0 < self.row_lower[k] - feasibility || 0.0 > self.row_upper[k] + feasibility { return (false, 0); }
                continue;
            }
            for (to, v) in unit.iter_mut().zip(row) { *to = v / scale; }
            interval(unit, self.row_lower[k] / scale, self.row_upper[k] / scale, feasibility / scale);
        }
        let row = |c: usize| &a[c * n..(c + 1) * n];
        let scale = self.hessian.iter().chain(self.linear).fold(1.0, |scale, v| max(scale, v.abs()));
        for v in z.iter_mut() { *v = clamp(*v, self.lower, self.upper); }
        for _ in 0..(8 * count).max(32) {
            let mut violation = 0.0;
            for c in 0..count {
                let (value, norm) = row(c).iter().zip(z.iter()).fold((-b[c], 0.0), |(value, norm), (entry, v)| (value + entry * v, norm + entry * entry));
                violation = max(violation, value - allowed[c]);
                if value > allowed[c] && norm > 0.0 {
                    for (v, entry) in z.iter_mut().zip(row(c)) { *v -= value / norm * entry; }
                }
            }
            if violation <= 0.0 { break; }
        }
        let feasible = |z: &[f64], first: usize| (first..count).all(|c| !(dot(-b[c], row(c), z) > allowed[c]));
        if !feasible(z, 0) { return (false, 0); }
        let mut working: Vec<usize> = Vec::with_capacity(n);
        let mut active = vec![false; count];
        let stop = max(tolerance, 128.0 * f64::EPSILON);
        for iteration in 1..=limit {
            // the quadratic's matrix and its gradient at z, with the working set's rows beside and below
            let size = n + working.len();
            let (system, right) = (&mut system[..size * size], &mut right[..size]);
            (system.fill(0.0), right.fill(0.0));
            for r in 0..n {
                let h = &self.hessian[r * n..(r + 1) * n];
                right[r] = -h.iter().zip(z.iter()).fold(self.linear[r] / scale, |gradient, (h, v)| gradient + h / scale * v);
                for (to, h) in system[r * size..r * size + n].iter_mut().zip(h) { *to = h / scale; }
                system[r * size + r] += 1e-12;
            }
            for (k, &c) in working.iter().enumerate() {
                for (column, &entry) in row(c).iter().enumerate() {
                    system[column * size + n + k] = entry;
                    system[(n + k) * size + column] = entry;
                }
            }
            if !eliminate(size, system, right) { return (false, iteration); }
            let step = &right[..n];
            if step.iter().fold(0.0, |norm, v| max(norm, v.abs())) <= stop {
                // the most negative multiplier below -stop leaves the set; none: this is the optimum
                let (mut leaving, mut least) = (None, -stop);
                for (k, &multiplier) in right[n..].iter().enumerate() { if multiplier < least { (least, leaving) = (multiplier, Some(k)); } }
                let Some(k) = leaving else {
                    for v in z.iter_mut() {
                        if !(*v >= self.lower - feasibility && *v <= self.upper + feasibility) { return (false, iteration); }
                        *v = clamp(*v, self.lower, self.upper);
                    }
                    return (feasible(z, bounds), iteration);
                };
                active[working.remove(k)] = false;
                continue;
            }
            let (mut alpha, mut blocking) = (1.0, None);
            for c in (0..count).filter(|&c| !active[c]) {
                let (direction, gap) = row(c).iter().zip(step).zip(z.iter()).fold((0.0, b[c]), |(direction, gap), ((entry, s), v)| (direction + entry * s, gap - entry * v));
                if direction > stop && gap / direction < alpha { (alpha, blocking) = (max(0.0, gap / direction), Some(c)); }
            }
            for (v, s) in z.iter_mut().zip(step) { *v += alpha * s; }
            if let Some(c) = blocking {
                if working.len() == n { return (false, iteration); }
                active[c] = true;
                working.push(c);
            }
        }
        (false, limit)
    }
}

#[cfg(test)]
mod tests {
    //! The routines on problems whose answers are known: an optimum inside the bounds and one on a
    //! bound, a start no input can make feasible, a quadratic without curvature, a working set that
    //! fills, ties among actions, a limit of evaluations; the finite set against its sequences
    //! enumerated one by one as the export does; and a model's call of a routine, interpreted and
    //! compiled.
    use super::*;

    /// The places of a problem: stage models (A, B, C, offset), the initial state, references,
    /// previous input, weights, bounds, limits and actions, with room for the result.
    struct Given { p: Predictive, stages: Vec<[Vec<f64>; 4]>, initial: Vec<f64>, references: Vec<f64>, previous: Vec<f64>, weights: [Vec<f64>; 3], bounds: [f64; 4], limits: Vec<f64>, actions: Vec<f64> }

    impl Given {
        fn places(&self) -> Vec<f64> {
            let mut places: Vec<f64> = self.stages.iter().flatten().flatten().copied().collect();
            for part in [&self.initial, &self.references, &self.previous, &self.weights[0], &self.weights[1], &self.weights[2]] { places.extend(part); }
            places.extend(self.bounds);
            places.extend(&self.limits);
            places.extend(&self.actions);
            assert_eq!(places.len(), self.p.layout().unwrap().result, "the parts fill the problem");
            places.resize(self.p.layout().unwrap().end, f64::NAN);
            places
        }
        /// The input, objective, iterations, evaluations and success.
        fn solved(&self) -> (Vec<f64>, [f64; 4]) {
            let mut places = self.places();
            solve(&self.p, &mut places);
            let result = &places[self.p.layout().unwrap().result..];
            (result[..self.p.inputs].to_vec(), result[self.p.inputs..].try_into().unwrap())
        }
    }

    /// One state x' = x + b u + o, y = x, over one stage: cost q (y - r)² + s (u - p)², u in [low, high].
    fn scalar(b: f64, o: f64, r: f64, p: f64, q: f64, s: f64, low: f64, high: f64) -> Given {
        Given {
            p: Predictive { states: 1, inputs: 1, outputs: 1, horizon: 1, moves: 1, actions: 0 },
            stages: vec![[vec![1.0], vec![b], vec![1.0], vec![o]]], initial: vec![0.25], references: vec![r], previous: vec![p],
            weights: [vec![q], vec![0.0], vec![s]], bounds: [low, high, f64::NEG_INFINITY, f64::INFINITY], limits: vec![100.0, 1e-9, 1e-7], actions: vec![],
        }
    }

    #[test]
    fn an_optimum_inside_the_bounds_is_the_quadratic_s_minimum() {
        let (b, o, r, p, q, s) = (2.0, 0.5, 1.5, 0.1, 1.0, 0.01);
        let given = scalar(b, o, r, p, q, s, -10.0, 10.0);
        let (u, [objective, iterations, evaluations, success]) = given.solved();
        let best = (q * b * (r - 0.25 - o) + s * p) / (q * b * b + s);
        assert!((u[0] - best).abs() <= 1e-12, "{} for {best}", u[0]);
        let cost = |u: f64| q * (0.25 + b * u + o - r).powi(2) + s * (u - p).powi(2);
        assert!((objective - cost(u[0])).abs() <= 1e-12, "objective {objective}");
        // one step to the minimum, and one that finds no step and no multiplier
        assert_eq!((iterations, evaluations, success), (2.0, 2.0, 1.0));
    }

    #[test]
    fn a_bound_in_the_way_holds_the_input_on_it() {
        // the minimum is at u = 0.3125, beyond the bound 0.2; the multiplier of the bound is positive
        let (u, [_, iterations, _, success]) = scalar(2.0, 0.5, 1.5, 0.1, 1.0, 0.0, -1.0, 0.2).solved();
        assert_eq!((u[0], success), (0.2, 1.0), "on the bound exactly");
        assert_eq!(iterations, 2.0, "a step to the bound, then none");
        // from the other side of the minimum, onto the lower bound
        let (u, [_, _, _, success]) = scalar(2.0, 0.5, -3.0, 0.1, 1.0, 0.0, -0.5, 1.0).solved();
        assert_eq!((u[0], success), (-0.5, 1.0));
    }

    #[test]
    fn a_start_no_input_makes_feasible_is_refused() {
        // y = 0.25 + 2 u + 0.5 with u in [-1, 1] is at most 2.75: an output bound of 10 cannot be met
        let mut given = scalar(2.0, 0.5, 1.5, 0.1, 1.0, 0.01, -1.0, 1.0);
        given.bounds[2] = 10.0;
        let (u, [objective, iterations, evaluations, success]) = given.solved();
        assert_eq!((u[0], objective, iterations, evaluations, success), (0.0, 0.0, 0.0, 0.0, 0.0));
        // nor are input bounds that leave nothing (least above most)
        let (_, [.., success]) = scalar(2.0, 0.5, 1.5, 0.1, 1.0, 0.01, 1.0, -1.0).solved();
        assert_eq!(success, 0.0);
        // an output bound on a stage whose output no input moves: only checked, and here it holds
        let mut given = scalar(0.0, 0.5, 1.5, 0.1, 1.0, 0.01, -1.0, 1.0);
        given.bounds[3] = 1.0;
        assert_eq!(given.solved().1[3], 1.0);
        given.bounds[3] = 0.5;
        assert_eq!(given.solved().1, [0.0; 4], "a fixed output above its bound");
    }

    #[test]
    fn a_quadratic_without_curvature_keeps_the_previous_input() {
        // no weight at all: every input costs nothing, and the start (the previous input) is optimal
        let (u, [objective, iterations, _, success]) = scalar(2.0, 0.5, 1.5, 0.3, 0.0, 0.0, -1.0, 1.0).solved();
        assert_eq!((u[0], objective, iterations, success), (0.3, 0.0, 1.0, 1.0));
        // a previous input outside the bounds starts from the nearest bound
        let (u, [.., success]) = scalar(2.0, 0.5, 1.5, 3.0, 0.0, 0.0, -1.0, 1.0).solved();
        assert_eq!((u[0], success), (1.0, 1.0));
    }

    /// The elimination of a step: the solution where the pivots are clear of the export's test
    /// (here one needs a row exchange), and none where the rows are dependent, as near as a pivot
    /// of the test's size, or where a result is not finite.
    #[test]
    fn elimination_solves_or_says_there_is_no_step() {
        // (the first column's pivot is in the last row, the second's in the last row then)
        let (mut a, mut b) = (vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 2.0, 0.0, 4.0], vec![6.0, 3.0, 10.0]);
        assert!(eliminate(3, &mut a, &mut b));
        assert_eq!(b, [1.0, 2.0, 2.0]);
        let (mut a, mut b) = (vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 1.0], vec![1.0, 2.0, 3.0]);
        assert!(!eliminate(3, &mut a, &mut b), "two rows the same but for a factor");
        // a pivot of 3 ε max(1, 4) is not one, one a little larger is
        let small = f64::EPSILON * 4.0 * 2.0;
        assert!(!eliminate(2, &mut [4.0, 0.0, 0.0, small], &mut [1.0, 1.0]));
        assert!(eliminate(2, &mut [4.0, 0.0, 0.0, 2.0 * small], &mut [1.0, 1.0]));
        assert!(!eliminate(2, &mut [1.0, 0.0, 0.0, 1.0], &mut [f64::INFINITY, 1.0]), "a result that is not finite");
    }

    /// The least of ½ zᵀ H z + gᵀ z over the points where some of the inequalities hold as
    /// equalities and the rest hold, found by trying every choice of those: the optimum, for a
    /// problem this small.
    fn least(n: usize, hessian: &[f64], linear: &[f64], rows: &[f64], low: &[f64], high: &[f64]) -> f64 {
        let count = low.len();
        let objective = |z: &[f64]| (0..n).fold(0.0, |sum, r| sum + linear[r] * z[r] + (0..n).fold(0.0, |s, c| s + 0.5 * z[r] * hessian[r * n + c] * z[c]));
        let mut best = f64::INFINITY;
        for choice in 0..3usize.pow(count as u32) {
            let taken: Vec<(usize, f64)> = (0..count).filter_map(|k| match choice / 3usize.pow(k as u32) % 3 { 1 => Some((k, low[k])), 2 => Some((k, high[k])), _ => None }).collect();
            let size = n + taken.len();
            let (mut a, mut b) = (vec![0.0; size * size], vec![0.0; size]);
            for r in 0..n { for c in 0..n { a[r * size + c] = hessian[r * n + c]; } b[r] = -linear[r]; }
            for (j, &(k, value)) in taken.iter().enumerate() {
                for c in 0..n { a[c * size + n + j] = rows[k * n + c]; a[(n + j) * size + c] = rows[k * n + c]; }
                b[n + j] = value;
            }
            if !eliminate(size, &mut a, &mut b) { continue; }
            let z = &b[..n];
            let holds = (0..count).all(|k| { let v = dot(0.0, &rows[k * n..(k + 1) * n], z); v >= low[k] - 1e-9 && v <= high[k] + 1e-9 });
            if holds { best = best.min(objective(z)); }
        }
        best
    }

    /// The active-set method against the optimum found by trying every choice of active
    /// inequalities, on random problems: convex quadratics, bounds and rows of either side, starts
    /// inside and outside them. Where the method succeeds its point holds every inequality and its
    /// value is the optimum's (to the tolerance the method stops at).
    #[test]
    fn the_active_set_method_finds_the_optimum() {
        let mut state = 5u64;
        let mut uniform = move || (crate::tier::random(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
        let (mut succeeded, mut bound, mut unprojected) = (0, 0, 0);
        for _ in 0..400 {
            let (n, m) = (1 + (uniform() * 3.0) as usize, (uniform() * 3.0) as usize);
            // H = Lᵀ L + a little on the diagonal: positive definite, its scale at random
            let l: Vec<f64> = (0..n * n).map(|_| uniform() - 0.5).collect();
            let scale = libm::pow(10.0, 4.0 * uniform() - 2.0);
            let hessian: Vec<f64> = (0..n * n).map(|k| scale * ((0..n).fold(0.0, |s, i| s + l[i * n + k / n] * l[i * n + k % n]) + if k / n == k % n { 0.05 } else { 0.0 })).collect();
            let linear: Vec<f64> = (0..n).map(|_| scale * (4.0 * uniform() - 2.0)).collect();
            let rows: Vec<f64> = (0..m * n).map(|_| 2.0 * uniform() - 1.0).collect();
            let (row_lower, row_upper): (Vec<f64>, Vec<f64>) = (0..m).map(|_| { let c = uniform() - 0.5; (c - 0.6 * uniform(), c + 0.6 * uniform()) }).unzip();
            let (lower, upper) = (-1.0 + 0.5 * uniform(), 1.0 - 0.5 * uniform());
            let qp = Qp { n, hessian: &hessian, linear: &linear, lower, upper, rows: &rows, row_lower: &row_lower, row_upper: &row_upper };
            let mut z: Vec<f64> = (0..n).map(|_| 3.0 * uniform() - 1.5).collect();
            let (found, iterations) = qp.solve(&mut z, 100, 1e-9, 1e-7);
            // the bounds as rows too, for the trial of every choice
            let mut all = rows.clone();
            for k in 0..n { all.extend((0..n).map(|c| if c == k { 1.0 } else { 0.0 })); }
            let (low, high): (Vec<f64>, Vec<f64>) = row_lower.iter().copied().chain(std::iter::repeat_n(lower, n)).zip(row_upper.iter().copied().chain(std::iter::repeat_n(upper, n))).unzip();
            let best = least(n, &hessian, &linear, &all, &low, &high);
            // (the projections may not reach a point where every inequality holds, in their sweeps:
            // then the method has not begun; once it has, it does not fail on these problems)
            if !found {
                assert_eq!(iterations, 0, "the method failed after it began; the optimum is {best}");
                unprojected += best.is_finite() as usize;
                continue;
            }
            succeeded += 1;
            bound += z.iter().any(|&v| v == lower || v == upper) as usize;
            for k in 0..m + n {
                let v = dot(0.0, &all[k * n..(k + 1) * n], &z);
                assert!(v >= low[k] - 1e-7 && v <= high[k] + 1e-7, "inequality {k}: {v} outside [{}, {}]", low[k], high[k]);
            }
            // How far above the optimum the method may stop, from its stopping rule: the step (of the
            // quadratic divided by c, its largest coefficient or 1) and every multiplier within `stop` of
            // zero. By convexity f(z) - f* <= c (Ĥ p + Aᵀλ)ᵀ(z* - z), and each term is at most stop
            // times how far an inequality or an element of z can move in the box; with the 1e-12 on the
            // diagonal besides.
            let c = hessian.iter().chain(&linear).fold(1.0f64, |c, v| c.max(v.abs()));
            let width = upper - lower;
            let gap = c * (1e-9 * width * n as f64 * (2 * (m + n) + n) as f64 + 1e-12 * n as f64 * width * width);
            let value = (0..n).fold(0.0, |sum, r| sum + linear[r] * z[r] + (0..n).fold(0.0, |s, c| s + 0.5 * z[r] * hessian[r * n + c] * z[c]));
            assert!(value - best <= gap, "{value} above the optimum {best} by more than {gap}");
        }
        println!("{succeeded} solved, {bound} on a bound, {unprojected} not projected onto inequalities that can hold");
        assert!(succeeded > 200 && bound > 50, "{succeeded} solved, {bound} on a bound");
    }

    /// One state x' = 0.5 x + u + o (y = x) over `horizon` stages, the inputs `actions` (one each).
    fn finite(horizon: usize, moves: usize, actions: &[f64], previous: f64, reference: f64, output_max: f64, limit: f64) -> Given {
        Given {
            p: Predictive { states: 1, inputs: 1, outputs: 1, horizon, moves, actions: actions.len() },
            stages: (0..horizon).map(|k| [vec![0.5], vec![1.0], vec![1.0], vec![0.1 * k as f64]]).collect(),
            initial: vec![0.0], references: vec![reference; horizon], previous: vec![previous],
            weights: [vec![1.0], vec![0.0], vec![0.0]], bounds: [-1.0, 1.0, f64::NEG_INFINITY, output_max], limits: vec![limit, 1e-7], actions: actions.to_vec(),
        }
    }

    #[test]
    fn ties_go_to_the_action_nearest_the_previous_input_then_to_the_first() {
        // with the reference halfway between 0 and 1, both cost the same
        let (u, [objective, _, evaluations, success]) = finite(1, 1, &[0.0, 1.0], 0.9, 0.5, f64::INFINITY, 100.0).solved();
        assert_eq!((u[0], objective, evaluations, success), (1.0, 0.25, 2.0, 1.0), "the nearer");
        let (u, _) = finite(1, 1, &[0.0, 1.0], 0.1, 0.5, f64::INFINITY, 100.0).solved();
        assert_eq!(u[0], 0.0, "the nearer");
        let (u, _) = finite(1, 1, &[1.0, 0.0], 0.5, 0.5, f64::INFINITY, 100.0).solved();
        assert_eq!(u[0], 1.0, "as near: the first");
        // an action outside the input bounds is never taken, a cheaper one or not
        let (u, [.., evaluations, _]) = finite(1, 1, &[0.0, 2.0, 0.6], 0.0, 1.9, f64::INFINITY, 100.0).solved();
        assert_eq!((u[0], evaluations), (0.6, 2.0));
    }

    #[test]
    fn evaluations_beyond_the_limit_and_sequences_none_of_which_holds_are_failures() {
        // 3 actions over 3 moves are 27 sequences, more than 20; 2 over 2 are 4, as many as 4
        let (u, [objective, iterations, evaluations, success]) = finite(3, 3, &[0.0, 0.5, 1.0], 0.0, 0.5, f64::INFINITY, 20.0).solved();
        assert_eq!((u[0], objective, iterations, evaluations, success), (0.0, 0.0, 0.0, 20.0, 0.0));
        let (_, [.., evaluations, success]) = finite(2, 2, &[0.0, 1.0], 0.0, 0.5, f64::INFINITY, 4.0).solved();
        assert_eq!((evaluations, success), (4.0, 1.0));
        // every first output is at least 0: none is below -0.5
        let (_, [.., evaluations, success]) = finite(2, 2, &[0.0, 0.5, 1.0], 0.0, 0.5, -0.5, 100.0).solved();
        assert_eq!((evaluations, success), (9.0, 0.0));
        // no admissible action
        let (_, result) = finite(1, 1, &[2.0, -3.0], 0.0, 0.5, f64::INFINITY, 100.0).solved();
        assert_eq!(result, [0.0; 4]);
    }

    /// The finite set as the export enumerates it: every sequence from the start, one after the other.
    fn enumerated(given: &Given) -> (Vec<f64>, [f64; 4]) {
        let (p, u) = (given.p, given.p.inputs);
        let places = given.places();
        let problem = Problem::of(&p, p.layout().unwrap(), &places[..p.layout().unwrap().result]);
        let allowed: Vec<&[f64]> = given.actions.chunks(u).filter(|a| a.iter().all(|&v| v >= given.bounds[0] && v <= given.bounds[1])).collect();
        let plans = allowed.len().pow(p.moves as u32);
        let (mut best, mut action, mut nearest, mut found) = (f64::INFINITY, vec![0.0; u], f64::INFINITY, false);
        for plan in 0..plans {
            let choice = |m: usize| allowed[plan / allowed.len().pow((p.moves - 1 - m) as u32) % allowed.len()];
            let (mut state, mut prior, mut cost, mut feasible) = (given.initial.clone(), given.previous.as_slice(), 0.0, true);
            for k in 0..p.horizon {
                let ((stage, reference), input) = (problem.stage(k), choice(k.min(p.moves - 1)));
                let next: Vec<f64> = (0..p.states).map(|r| {
                    let mut v = stage.offset[r];
                    for c in 0..p.states { v += stage.a[r * p.states + c] * state[c]; }
                    for c in 0..u { v += stage.b[r * u + c] * input[c]; }
                    v
                }).collect();
                let output: Vec<f64> = (0..p.outputs).map(|r| (0..p.states).fold(0.0, |v, c| v + stage.c[r * p.states + c] * next[c])).collect();
                feasible = output.iter().all(|&y| y >= given.bounds[2] - given.limits[1] && y <= given.bounds[3] + given.limits[1]);
                if !feasible { break; }
                for r in 0..p.outputs { for c in 0..p.outputs { cost += (output[r] - reference[r]) * problem.q[r * p.outputs + c] * (output[c] - reference[c]); } }
                for r in 0..u { for c in 0..u {
                    cost += input[r] * problem.r[r * u + c] * input[c];
                    cost += (input[r] - prior[r]) * problem.s[r * u + c] * (input[c] - prior[c]);
                } }
                (state, prior) = (next, input);
            }
            if !feasible { continue; }
            let span: Vec<f64> = (0..u).map(|i| { let (l, h) = allowed.iter().fold((allowed[0][i], allowed[0][i]), |(l, h), a| (min(l, a[i]), max(h, a[i]))); if h > l { h - l } else { 1.0 } }).collect();
            let distance = (0..u).fold(0.0, |d, i| d + (choice(0)[i] - given.previous[i]).abs() / span[i]);
            let tie = 32.0 * f64::EPSILON * max(max(1.0, cost.abs()), best.abs());
            if !found || cost < best - tie || (cost - best).abs() <= tie && distance < nearest {
                (best, nearest, found) = (cost, distance, true);
                action = choice(0).to_vec();
            }
        }
        (if found { action } else { vec![0.0; u] }, [if found { best } else { 0.0 }, 0.0, plans as f64, if found { 1.0 } else { 0.0 }])
    }

    /// Sequences that share their first moves share what those moves come to, and sequences ruled
    /// out by a move are skipped together: the same result, bit for bit, as one sequence at a time.
    #[test]
    fn the_finite_set_is_what_enumerating_every_sequence_gives() {
        let mut state = 11u64;
        let mut uniform = move || (crate::tier::random(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
        for _ in 0..300 {
            let (horizon, actions) = (1 + (uniform() * 4.0) as usize, 2 + (uniform() * 3.0) as usize);
            let moves = 1 + (uniform() * horizon as f64) as usize;
            let (x, u, y) = (1 + (uniform() * 3.0) as usize, 1 + (uniform() * 2.0) as usize, 1 + (uniform() * 2.0) as usize);
            let (low, high) = (-0.6 - uniform(), 0.6 + uniform());
            let mut random = |count: usize, scale: f64| -> Vec<f64> { (0..count).map(|_| scale * (uniform() - 0.5)).collect() };
            let given = Given {
                p: Predictive { states: x, inputs: u, outputs: y, horizon, moves, actions },
                stages: (0..horizon).map(|_| [random(x * x, 1.5), random(x * u, 2.0), random(y * x, 2.0), random(x, 0.5)]).collect(),
                initial: random(x, 1.0), references: random(horizon * y, 1.0), previous: random(u, 1.0),
                weights: [random(y * y, 1.0), random(u * u, 0.1), random(u * u, 0.1)],
                // (often an output bound that some sequences break; actions that tie in their cost now and then)
                bounds: [-0.8, 0.8, low, high], limits: vec![1e6, 1e-7],
                actions: random(actions * u, 2.0).iter().map(|v| (v * 4.0).round() / 4.0).collect(),
            };
            let (action, result) = given.solved();
            assert_eq!((action.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), result.map(f64::to_bits)),
                       { let (a, r) = enumerated(&given); (a.iter().map(|v| v.to_bits()).collect(), r.map(f64::to_bits)) });
        }
    }

    /// A model whose action stores a problem's numbers and calls the routine: interpreted,
    /// optimized and compiled, the same places come out, those `solve` writes.
    #[test]
    fn a_model_calls_the_routine_as_the_routine_is_called() {
        use crate::ops::*;
        let given = scalar(2.0, 0.5, 1.5, 0.1, 1.0, 0.01, -10.0, 10.0);
        let (places, end) = (given.places(), given.p.layout().unwrap().end);
        let pool: Vec<String> = places.iter().map(|v| format!("\"{v:?}\"")).collect();
        let mut code: Vec<[i64; 6]> = Vec::new();
        for k in 0..places.len() as i64 {
            if places[k as usize].is_nan() { continue; }
            code.extend([[CONST, 1, k, 0, 0, 0], [STORE, 0, k, 1, 0, 0]]);
        }
        code.push([CALL, 0, 0, 0, end as i64, 0]);
        let text = code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        let json = format!(
            r#"{{"n_state": 1, "n_slot": {end}, "pool": [{}], "externals": [{{"name": "p", "predictive": {}}}],
                "functions": [{{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
                              {{"name": "f", "params": "f", "nf": 2, "nb": 1, "ret": ["", 0], "code": [{text}]}}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": [1]}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [0.5], "stop_on_trip": false}},
                "records": [{{"name": "r", "columns": [], "width": 0, "fid": 0}}], "slot_names": []}}"#,
            pool.join(","), serde_json::to_string(&given.p).unwrap());
        let mut want = places.clone();
        solve(&given.p, &mut want);
        let plain = std::sync::Arc::new(crate::model::Model::parse(&json).unwrap());
        let mut optimized = crate::model::Model::parse(&json).unwrap();
        crate::opt::prepare(&mut optimized, true);
        let optimized = std::sync::Arc::new(optimized);
        let run = |exec: &mut dyn crate::sim::Exec, model: &crate::model::Model| {
            let mut slots = vec![f64::NAN; end];
            exec.call(model, 1, 0.5, &mut slots, &mut [0.0], &mut []);
            slots.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let want: Vec<u64> = want.iter().map(|v| v.to_bits()).collect();
        assert_eq!(run(&mut crate::interp::Interp::new(&plain), &plain), want, "interpreted");
        assert_eq!(run(&mut crate::interp::Interp::new(&optimized), &optimized), want, "optimized");
        #[cfg(feature = "jit")]
        assert_eq!(run(&mut crate::jit::Jit::whole(&plain, &[1]), &plain), want, "compiled");
        // a call that hands the routine other than its problem's places is refused
        let call = format!("{CALL},0,0,0,{end},0");
        assert_eq!(json.matches(&call).count(), 1);
        let refusal = crate::model::Model::parse(&json.replace(&call, &format!("{CALL},0,0,0,{},0", end - 1))).err().unwrap();
        assert!(refusal.contains(&format!("CALL hands {} places to a routine whose problem has {end}", end - 1)), "{refusal}");
    }
}
