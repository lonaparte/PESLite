//! steady solve  MODEL --period T [--from T0] [--budget N] [--transient K] [--verbose]
//! steady modes  MODEL --period T [--from T0] [--perturb NAME] [--slot NAME] [--show N] [--vector] [--no-measure]
//! steady check  MODEL --period T [--from T0]
//! steady sens   MODEL --slot NAME [--at T0] --until T1 [--repeat N]
//! steady affine MODEL --period T [--from T0] [--exact]
//! steady extrapolate MODEL --period T [--from T0] [--budget N] [--modes] [--reference] [--verbose]
//! steady events MODEL [--from T0] --until T1
//! common: [--engine jit|interp] [--whole] [--one-thread]
//!
//! `solve` finds the periodic steady state of a model after time T0 (by default the first whole
//! period after the last action; later actions are dropped) by Newton's method on the map over
//! one period (`shoot`), and says how it got there and how good the result is against plain
//! simulation from the same start (`--transient K` periods of it).
//! `modes` lists the modes of the period map at that state (its multipliers, what they mean in
//! continuous time, which unknowns take part), measures the slowest from two plain runs that
//! differ by a small perturbation, and with `--slot` gives how the steady state and the modes
//! move with that slot's value, against differences of two solutions.
//! `check` compares the derivative of the period map from T0 with central differences.
//! `sens` carries the tangent with respect to a slot's value from T0 to T1 and compares the
//! states' with central differences of two runs.
//! `affine` is for a model whose map over a period is affine in the state and moves nothing else
//! (no feedback from the state to the slots): the fixed point by one linear solve, from the
//! transition matrices the stiffness engine holds, with no tangents; compared with `solve`'s.
//! The period is simulated as a run would (Runge-Kutta where it is stable), or with `--exact`
//! by the exponential stepper throughout, which follows the differential equation itself.
//! `extrapolate` finds the periodic state from plain periods alone (`shoot::extrapolate`): no
//! derivative, the stiffness engine attached as in a run. With `--modes`, the multipliers there
//! from differences of plain periods (for models the tangents do not reach: stiff ones).
//! `events` lists when each unit's events fall: what the units' own periods are.
//! `--whole` compiles every function before the run, for timings without the compiler in them.
//! Periods with tangents are shared out among threads (PESK_THREADS says how many) unless
//! `--one-thread` is given; the results are the same bits either way.
use peslite_kernel::{dense, interp::Interp, jit::Jit, model::Model, shoot, sim, tangent};
use std::sync::Arc;
use std::time::Instant;

struct Options { arguments: Vec<String> }
impl Options {
    fn value(&self, name: &str) -> Option<String> { self.arguments.iter().position(|a| a == name).map(|i| self.arguments[i + 1].clone()) }
    fn number(&self, name: &str) -> Option<f64> { self.value(name).map(|v| v.parse().unwrap_or_else(|_| panic!("{name}: a number"))) }
    fn flag(&self, name: &str) -> bool { self.arguments.iter().any(|a| a == name) }
}

/// The model ready for tangents, and a stiffness engine for it. Actions later than `from`
/// are dropped: the steady state asked for is that of the model as it is then.
fn load(path: &str, from: Option<f64>, config: peslite_kernel::expo::Config) -> (Model, tangent::Tangents, Option<peslite_kernel::expo::Engine>) {
    let mut model = Model::load(&std::fs::read(path).expect("model file")).expect("model");
    if let Some(from) = from {
        let kept = model.run.action_times.iter().filter(|t| **t <= from + model.run.time_eps).count();
        model.run.action_times.truncate(kept);
        model.entry.actions.truncate(kept);
    }
    peslite_kernel::opt::prepare(&mut model, false);
    let tangents = tangent::Tangents::derive(&mut model).unwrap_or_else(|why| panic!("no tangents: {why}"));
    let engine = peslite_kernel::expo::attach(&mut model, config).ok();
    // the steady state is looked for as far on as it takes
    model.run.end = f64::MAX;
    (model, tangents, engine)
}

fn bits(s: &sim::State) -> Vec<u64> { s.y.iter().chain(&s.slots).map(|v| v.to_bits()).collect() }

/// What every command works with.
struct Bench<'a, E> {
    model: &'a Model,
    tangents: &'a tangent::Tangents,
    exec: &'a mut E,
    /// more executors, for periods with tangents on several threads; none with `--one-thread`
    make: Option<&'a (dyn Fn() -> E + Sync)>,
    plain: sim::Work,
    rows: sim::Results,
}

impl<E: sim::Exec> Bench<'_, E> {
    /// Plain simulation of `s` up to `until`; the rows are not kept.
    fn run(&mut self, s: &mut sim::State, until: f64) {
        sim::advance(self.model, self.exec, &mut self.plain, s, until, &mut self.rows);
        for table in self.rows.tables.iter_mut() { table.clear(); }
    }
    fn start(&mut self, from: f64) -> sim::State {
        let mut s = sim::initial(self.model, self.exec, &mut self.plain);
        self.run(&mut s, from);
        s
    }
    fn slot(&self, name: &str) -> usize { self.model.slot_names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no slot named {name}")) }
}

fn period_and_start(model: &Model, options: &Options) -> (f64, f64) {
    let length = options.number("--period").expect("--period T");
    let last_action = model.run.action_times.iter().copied().fold(0.0, f64::max);
    (length, options.number("--from").unwrap_or((last_action / length).ceil() * length))
}

fn report(line: &shoot::Line) {
    eprintln!("t {:.6}: {} unknowns, residual {:.3e} ({:.3e} of one rounding), step {:.3e} ({:.3e} units in the last place){}{}", line.t, line.unknowns, line.residual_size, line.over_rounding, line.size, line.units,
              match (line.after, line.kept) { (Some(after), true) => format!("; after the step {after:.3e}: kept"), (Some(after), false) => format!("; after the step {after:.3e}: undone"), _ => String::new() },
              if line.linearised { format!("  [with tangents, {:.3} ms]", line.seconds * 1e3) } else { String::new() });
}

fn complex(v: dense::Complex) -> String { format!("[{:.12}, {:.12}]", v.0, v.1) }

fn solve<E: sim::Exec>(b: &mut Bench<E>, options: &Options) {
    let (model, tangents) = (b.model, b.tangents);
    let (length, from) = period_and_start(model, options);
    let budget = options.number("--budget").unwrap_or(1000.0) as u64;
    let verbose = options.flag("--verbose");
    let started = Instant::now();
    let start = b.start(from);
    let to_start_ms = started.elapsed().as_secs_f64() * 1e3;
    let mut s = start.clone();

    // the loop with tangents computes the values of the plain loop
    let mut plain = start.clone();
    b.run(&mut plain, from + length);
    let mut with = start.clone();
    tangent::advance(model, tangents, b.exec, &mut tangent::Work::new(model), &mut with, &mut [], from + length, &mut b.rows, &mut tangent::Trace::default());
    let identical = bits(&plain) == bits(&with) && plain.t == with.t;

    let started = Instant::now();
    let solution = shoot::solve(model, tangents, b.exec, b.make, &mut s, length, budget, |line| if verbose { report(line) });
    let solve_ms = started.elapsed().as_secs_f64() * 1e3;
    let (p, linear, step) = (&solution.period, &solution.linear, &solution.step);
    let n = linear.unknowns.len();
    let name = |i: usize| p.vars[i].name(model);

    // against plain simulation from the same start: how far it is from the periodic state after each period
    let periods = options.number("--transient").unwrap_or(0.0) as u64;
    let mut transient = Vec::new();
    let mut plain_ms = f64::INFINITY;
    let mut state = start.clone();
    for k in 0..periods {
        transient.push(linear.apart(p, &state, &s));
        let started = Instant::now();
        b.run(&mut state, from + (k + 1) as f64 * length);
        plain_ms = plain_ms.min(started.elapsed().as_secs_f64() * 1e3);
    }
    // the periods plain simulation needs to come within a distance: the first after which it stays within
    let within = |level: f64| transient.iter().rposition(|d| !(*d <= level)).map(|k| k + 1).filter(|k| *k < transient.len());
    // one more plain period from the result: where it ends against where it started
    let mut after = s.clone();
    b.run(&mut after, s.t + length);
    let holds = linear.apart(p, &after, &s);
    // the multipliers of the period map at the result
    let mut at_result = s.clone();
    let (_, there) = shoot::linearise(model, tangents, b.exec, b.make, &mut at_result, length, &linear.turn, &[]);
    let multipliers = dense::eigenvalues(there.unknowns.len(), &there.phi);

    let history: Vec<String> = solution.history.iter().map(|l| format!("{{\"t\": {}, \"tangents\": {}, \"unknowns\": {}, \"residual\": {:.3e}, \"over_rounding\": {:.3e}, \"step\": {:.3e}, \"units\": {:.3e}, \"after\": {}, \"kept\": {}, \"ms\": {:.3}}}",
        l.t, l.linearised, l.unknowns, l.residual_size, l.over_rounding, l.size, l.units, l.after.map_or("null".into(), |a| format!("{a:.3e}")), l.kept, l.seconds * 1e3)).collect();
    let last = solution.history.last().unwrap();
    println!("{{\"period\": {length}, \"from\": {from}, \"states\": {}, \"slots\": {}, \"candidates\": {}, \"unknowns\": {n}, \"counters\": {}, \"free\": {:?},", model.n_state, model.n_slot, p.vars.len(), linear.counters.len(), step.free.iter().map(|&i| name(i)).collect::<Vec<_>>());
    println!(" \"values_identical_to_plain_loop\": {identical}, \"converged\": {}, \"tangent_periods\": {}, \"plain_periods\": {}, \"tangent_calls\": {}, \"model_calls_per_period\": {}, \"events_per_period\": {}, \"moving_events\": {}, \"ties\": {}, \"steps_per_period\": {},",
             solution.converged, last.tangent_periods, last.plain_periods, solution.tangent_calls, p.trace.model_calls, p.trace.events, linear.unknowns.iter().map(|&i| p.trace.moving[i]).sum::<u64>(), linear.unknowns.iter().map(|&i| p.trace.ties[i]).sum::<u64>(), p.trace.steps);
    println!(" \"history\": [{}],", history.join(",\n   "));
    println!(" \"residual\": {:.3e}, \"residual_over_one_rounding\": {:.3e}, \"roundings_allowed\": {}, \"one_more_plain_period_moves\": {holds:.3e},", step.residual_size, step.over_rounding, linear.roundings);
    if let Some(m) = &multipliers {
        println!(" \"largest_multiplier\": {:.9}, \"multipliers\": [{}],", m.first().map_or(0.0, |v| dense::modulus(*v)), m.iter().take(8).map(|v| complex(*v)).collect::<Vec<_>>().join(", "));
    }
    if periods > 0 {
        let levels: Vec<String> = [1e-3, 1e-6, 1e-9, 1e-12].iter().map(|l| format!("\"{l:e}\": {}", within(*l).map_or("null".into(), |k| k.to_string()))).collect();
        let at: Vec<String> = (0..).map(|k| 10usize << k).take_while(|k| *k < transient.len()).map(|k| format!("\"{k}\": {:.2e}", transient[k])).collect();
        println!(" \"plain_start_distance\": {:.3e}, \"plain_periods_to_within\": {{{}}}, \"plain_periods_to_the_same\": {}, \"plain_distance_after\": {{{}}},",
                 transient[0], levels.join(", "), within(step.residual_size.max(holds)).map_or("null".into(), |k| k.to_string()), at.join(", "));
        println!(" \"plain_period_ms\": {plain_ms:.4},");
    }
    println!(" \"to_start_ms\": {to_start_ms:.3}, \"solve_ms\": {solve_ms:.3}}}");
    if verbose {
        let is_time = |i: usize| matches!(p.vars[i], shoot::Var::Slot(slot) if p.trace.event_slots[slot]);
        eprintln!("unknowns:");
        for (k, &i) in linear.unknowns.iter().enumerate() {
            eprintln!("  {:40} {:+.16e}  scale {:.3e}  residual {:+.3e}  step {:+.3e}{}", name(i), p.vars[i].value(&s), linear.scale[k], step.residual[k], step.delta[k], if is_time(i) { "  (a time)" } else if linear.turn[i] { "  (an angle)" } else { "" });
        }
        eprintln!("counters: {}", linear.counters.iter().map(|&i| format!("{} ({:+e} a period)", name(i), p.end[i] - p.start[i])).collect::<Vec<_>>().join(", "));
    }
}

/// The multiplier a scalar sequence decays with: the root or the pair of roots of the recurrence
/// of order one or two that fits it best.
fn fit(z: &[f64], pair: bool) -> dense::Complex {
    if !pair {
        let (mut top, mut bottom) = (0.0, 0.0);
        for w in z.windows(2) { top += w[1] * w[0]; bottom += w[0] * w[0]; }
        return (top / bottom, 0.0);
    }
    // z[k + 2] = a z[k + 1] + b z[k], by least squares
    let (mut s11, mut s12, mut s22, mut r1, mut r2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for w in z.windows(3) { s11 += w[1] * w[1]; s12 += w[1] * w[0]; s22 += w[0] * w[0]; r1 += w[2] * w[1]; r2 += w[2] * w[0]; }
    let det = s11 * s22 - s12 * s12;
    let (a, c) = ((r1 * s22 - r2 * s12) / det, (r2 * s11 - r1 * s12) / det);
    let q = a * a / 4.0 + c;
    if q >= 0.0 { (a / 2.0 + q.sqrt(), 0.0) } else { (a / 2.0, (-q).sqrt()) }
}

fn modes<E: sim::Exec>(b: &mut Bench<E>, options: &Options) {
    let (model, tangents) = (b.model, b.tangents);
    let (length, from) = period_and_start(model, options);
    let verbose = options.flag("--verbose");
    let mut s = b.start(from);
    let solution = shoot::solve(model, tangents, b.exec, b.make, &mut s, length, 1000, |line| if verbose { report(line) });
    assert!(solution.converged, "no periodic state found");
    let turn = solution.linear.turn.clone();
    let parameter = options.value("--slot").map(|name| shoot::Var::Slot(b.slot(&name)));
    let extra: Vec<shoot::Var> = parameter.into_iter().collect();
    // the map at the periodic state
    let fixed = s.clone();
    let (p, linear) = shoot::linearise(model, tangents, b.exec, b.make, &mut s, length, &turn, &extra);
    let modes = linear.modes(length).expect("eigenvalues");
    let n = linear.unknowns.len();
    let name = |k: usize| p.vars[linear.unknowns[k]].name(model);
    let show = options.number("--show").unwrap_or(8.0) as usize;
    println!("{{\"period\": {length}, \"at\": {}, \"unknowns\": {n}, \"residual\": {:.3e},", fixed.t, solution.step.residual_size);
    println!(" \"modes\": [");
    for (k, mode) in modes.iter().enumerate().take(show) {
        let size = dense::modulus(mode.multiplier);
        let mut shares: Vec<(f64, String)> = mode.participation.iter().enumerate().map(|(i, v)| (*v, name(i))).collect();
        shares.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top: Vec<String> = shares.iter().take(4).filter(|(v, _)| *v >= 0.01).map(|(v, name)| format!("\"{name}\": {v:.3}")).collect();
        // the damping ratio of the oscillation the multiplier shows (its frequency is known up to multiples of 1 / T)
        let omega = shoot::TURN * mode.frequency;
        let damping = -mode.rate / mode.rate.hypot(omega);
        // with --vector: the largest components of the right eigenvector, as magnitude and angle
        // (degrees) relative to the largest: which unknowns move together and which against each other
        let shape = if options.flag("--vector") {
            let mut parts: Vec<(f64, f64, String)> = Vec::new();
            let lead = (0..n).max_by(|&i, &j| (dense::modulus(mode.right[i]) / linear.scale[i]).total_cmp(&(dense::modulus(mode.right[j]) / linear.scale[j]))).unwrap();
            let reference = (dense::modulus(mode.right[lead]) / linear.scale[lead], mode.right[lead].1.atan2(mode.right[lead].0));
            for i in 0..n {
                let v = mode.right[i];
                parts.push((dense::modulus(v) / linear.scale[i] / reference.0, (v.1.atan2(v.0) - reference.1).to_degrees().rem_euclid(360.0), name(i)));
            }
            parts.sort_by(|a, b| b.0.total_cmp(&a.0));
            format!(", \"vector\": {{{}}}", parts.iter().take(8).map(|(size, angle, name)| format!("\"{name}\": [{size:.3}, {angle:.1}]")).collect::<Vec<_>>().join(", "))
        } else { String::new() };
        println!("   {{\"multiplier\": {}, \"modulus\": {size:.12}, \"rate_per_s\": {:.6e}, \"time_constant_s\": {:.6e}, \"frequency_hz\": {:.6}, \"damping_ratio\": {damping:.6}, \"participation\": {{{}}}{shape}}}{}",
                 complex(mode.multiplier), mode.rate, -1.0 / mode.rate, mode.frequency, top.join(", "), if k + 1 < modes.len().min(show) { "," } else { "" });
    }
    println!(" ],");

    if options.flag("--no-measure") { println!(" \"measured\": null}}"); return; }
    // The slowest mode measured: two plain runs from the periodic state, one with an unknown moved
    // a little, and the decay of their difference. The size of the move balances what it leaves
    // of the map's curvature against rounding: the cube root of the rounding unit, of the unknown's scale.
    let slowest = &modes[0];
    let pair = slowest.multiplier.1 != 0.0;
    let moved = match options.value("--perturb") {
        Some(wanted) => (0..n).find(|&k| name(k) == wanted).unwrap_or_else(|| panic!("{wanted} is not an unknown")),
        None => (0..n).max_by(|&i, &j| slowest.participation[i].total_cmp(&slowest.participation[j])).unwrap(),
    };
    let h = linear.scale[moved] * f64::EPSILON.cbrt();
    let (mut base, mut other) = (fixed.clone(), fixed.clone());
    match p.vars[linear.unknowns[moved]] { shoot::Var::State(i) => other.y[i] += h, shoot::Var::Slot(i) => other.slots[i] += h }
    // A mode that decays is fitted from when the faster modes have fallen below the same fraction
    // of it, until the difference has fallen to the geometric mean of its start and the residual
    // the periodic state was found to (below that, rounding in the runs is in the fit). A mode
    // that grows leaves the range where the map is linear, so it is followed from the start
    // and only while it grows by a factor e: the fit then has the other modes in it, and the
    // left eigenvector is what takes them out.
    let group = if pair { 2 } else { 1 };
    let faster = modes.get(group).map_or(0.0, |m| dense::modulus(m.multiplier));
    let size = dense::modulus(slowest.multiplier);
    let grows = size >= 1.0;
    let first = if grows || faster == 0.0 { 1 } else { (f64::EPSILON.cbrt().ln() / (faster / size).ln()).ceil() as usize };
    let floor = (f64::EPSILON.cbrt() * solution.step.residual_size.max(f64::EPSILON)).sqrt();
    let span = if grows { (1.0 / size.ln()).ceil().min(1e4).max(4.0) as usize } else { ((floor / f64::EPSILON.cbrt()).ln() / size.ln()).ceil().max(4.0) as usize };
    let mut z = Vec::new();
    let mut vectors: Vec<Vec<f64>> = Vec::new();
    for k in 0..first + span {
        if k >= first {
            let d: Vec<f64> = linear.unknowns.iter().map(|&i| p.vars[i].value(&other) - p.vars[i].value(&base)).collect();
            z.push(d[moved]);
            vectors.push(d);
        }
        b.run(&mut base, fixed.t + (k + 1) as f64 * length);
        b.run(&mut other, fixed.t + (k + 1) as f64 * length);
    }
    let measured = fit(&z, pair);
    // and through the left eigenvector, which takes the slowest mode out of the difference whatever else is in it
    let amplitude = |d: &[f64]| -> dense::Complex { slowest.left.iter().zip(d).fold((0.0, 0.0), |sum, (u, v)| (sum.0 + u.0 * v, sum.1 + u.1 * v)) };
    // (over the first half of the fit's periods, where the difference is furthest above rounding)
    let half = (vectors.len() - 1) / 2;
    let (a0, a1) = (amplitude(&vectors[0]), amplitude(&vectors[half]));
    let ratio = { let d = a0.0 * a0.0 + a0.1 * a0.1; ((a1.0 * a0.0 + a1.1 * a0.1) / d, (a1.1 * a0.0 - a1.0 * a0.1) / d) };
    let steps = half as f64;
    // the root of the ratio nearest the predicted multiplier
    let predicted_angle = slowest.multiplier.1.atan2(slowest.multiplier.0);
    let mut angle = ratio.1.atan2(ratio.0) / steps;
    angle += shoot::TURN / steps * ((predicted_angle - angle) * steps / shoot::TURN).round();
    let projected = { let r = dense::modulus(ratio).powf(1.0 / steps); (r * angle.cos(), r * angle.sin()) };
    let off = |m: dense::Complex| dense::modulus((m.0 - slowest.multiplier.0, m.1.abs() - slowest.multiplier.1.abs())) / size;
    println!(" \"slowest_mode_measured\": {{\"moved\": \"{}\", \"by\": {h:.3e}, \"grows\": {grows}, \"periods\": [{first}, {}], \"predicted\": {}, \"fitted\": {}, \"fitted_differs_by\": {:.3e}, \"through_left_vector\": {}, \"through_left_vector_differs_by\": {:.3e}}}{}",
             name(moved), first + span, complex(slowest.multiplier), complex(measured), off(measured), complex(projected), off(projected), if parameter.is_some() { "," } else { "" });

    // how the periodic state and the modes move with a slot's value: exactly, and by differences of two solutions
    if let Some(shoot::Var::Slot(slot)) = parameter {
        let exact = linear.sensitivity(&p, p.vars.iter().position(|v| *v == shoot::Var::Slot(slot)).unwrap());
        let value = fixed.slots[slot];
        // the multipliers are known to about the residual of the periodic state; the step balances that against curvature
        let h = value.abs().max(f64::MIN_POSITIVE) * solution.step.residual_size.max(f64::EPSILON).cbrt();
        let mut sides = Vec::new();
        for sign in [1.0, -1.0] {
            let mut side = fixed.clone();
            side.slots[slot] = value + sign * h;
            let found = shoot::solve(model, tangents, b.exec, b.make, &mut side, length, 1000, |_| {});
            assert!(found.converged, "no periodic state at the moved value");
            let at = side.clone();
            let (_, there) = shoot::linearise(model, tangents, b.exec, b.make, &mut side, length, &turn, &[]);
            assert!(there.unknowns == linear.unknowns, "the unknowns changed with the value");
            sides.push((at, there));
        }
        let (up, down) = (&sides[0], &sides[1]);
        let step = up.0.slots[slot] - down.0.slots[slot];
        let mut worst = 0.0f64;
        let mut lines = Vec::new();
        for k in 0..n {
            let i = linear.unknowns[k];
            let time = matches!(p.vars[i], shoot::Var::Slot(slot) if p.trace.event_slots[slot]);
            let mut moved = p.vars[i].value(&up.0) - p.vars[i].value(&down.0) - if time { up.0.t - down.0.t } else { 0.0 };
            if turn[i] { moved -= shoot::TURN * (moved / shoot::TURN).round(); }
            let difference = moved / step;
            let error = (exact[k] - difference).abs() * value.abs() / linear.scale[k];
            worst = worst.max(error);
            lines.push(format!("\"{}\": [{:.9e}, {:.9e}]", name(k), exact[k], difference));
        }
        println!(" \"slot\": \"{}\", \"value\": {value}, \"step\": {h:.3e},", model.slot_names[slot]);
        println!(" \"steady_state_per_unit_of_slot\": {{\"exact_and_difference\": {{{}}}, \"worst_disagreement_of_scale\": {worst:.3e}}},", lines.join(", "));
        let dphi: Vec<f64> = up.1.phi.iter().zip(&down.1.phi).map(|(a, b)| (a - b) / step).collect();
        let (above, below) = (up.1.modes(length).unwrap_or_default(), down.1.modes(length).unwrap_or_default());
        let nearest = |list: &[shoot::Mode], m: dense::Complex| list.iter().map(|x| x.multiplier).min_by(|a, b| dense::modulus((a.0 - m.0, a.1 - m.1)).total_cmp(&dense::modulus((b.0 - m.0, b.1 - m.1)))).unwrap();
        let mut lines = Vec::new();
        for mode in modes.iter().take(show) {
            let formula = mode.change(&dphi);
            let (a, c) = (nearest(&above, mode.multiplier), nearest(&below, mode.multiplier));
            let direct = ((a.0 - c.0) / step, (a.1 - c.1) / step);
            lines.push(format!("   {{\"multiplier\": {}, \"by_left_and_right_vectors\": {}, \"by_difference_of_multipliers\": {}}}", complex(mode.multiplier), complex(formula), complex(direct)));
        }
        println!(" \"multipliers_per_unit_of_slot\": [\n{}\n ]", lines.join(",\n"));
    }
    println!("}}");
}

/// The derivative of the period map from T0 against central differences of plain periods: at a
/// step of the cube root of the rounding unit (of the unknown's scale) and at twice that,
/// extrapolated, so that rounding is what is left of their error.
fn check<E: sim::Exec>(b: &mut Bench<E>, options: &Options) {
    let (model, tangents) = (b.model, b.tangents);
    let (length, from) = period_and_start(model, options);
    let start = b.start(from);
    let mut s = start.clone();
    let (p, linear) = shoot::linearise(model, tangents, b.exec, b.make, &mut s, length, &[], &[]);
    let n = linear.unknowns.len();
    let (mut worst, mut worst_at, mut compared, mut kinks, mut tied) = (0.0f64, String::new(), 0, 0, 0);
    let mut plain_periods = 0;
    for (c, &j) in linear.unknowns.iter().enumerate() {
        // where a time that moves with this unknown coincided with one that does not, the map has no derivative in it
        if p.trace.ties[j] > 0 { tied += 1; continue; }
        let h = linear.scale[c] * f64::EPSILON.cbrt();
        let mut ends = Vec::new();
        for sign in [1.0, -1.0, 2.0, -2.0] {
            let mut moved = start.clone();
            match p.vars[j] { shoot::Var::State(i) => moved.y[i] += sign * h, shoot::Var::Slot(i) => moved.slots[i] += sign * h }
            b.run(&mut moved, s.t);
            plain_periods += 1;
            ends.push(moved);
        }
        for (r, &i) in linear.unknowns.iter().enumerate() {
            let value = |k: usize| p.vars[i].value(&ends[k]);
            // the difference over the step and over twice the step, and the two extrapolated to no step:
            // what is left is of fourth order in the step
            let (narrow, wider) = ((value(0) - value(1)) / (2.0 * h), (value(2) - value(3)) / (4.0 * h));
            let difference = (4.0 * narrow - wider) / 3.0;
            let tangent = linear.phi[r * n + c];
            let error = (tangent - difference).abs() * linear.scale[c] / linear.scale[r];
            // where the two disagree by more than curvature can explain, the map has a kink there
            if (narrow - wider).abs() * linear.scale[c] / linear.scale[r] > f64::EPSILON.cbrt() { kinks += 1; continue; }
            compared += 1;
            if error > worst { worst = error; worst_at = format!("d {} / d {}: tangent {tangent:.12e}, differences {difference:.12e}", p.vars[i].name(model), p.vars[j].name(model)); }
        }
    }
    println!("{{\"period\": {length}, \"from\": {from}, \"unknowns\": {n}, \"entries_compared\": {compared}, \"entries_at_a_kink\": {kinks}, \"unknowns_at_a_tie\": {tied}, \"plain_periods\": {plain_periods}, \"worst_disagreement_of_scale\": {worst:.3e}, \"differences_own_error\": {:.1e}, \"worst\": \"{worst_at}\"}}",
             f64::EPSILON.powf(2.0 / 3.0));
}

/// The tangent of the states with respect to a slot's value, carried from T0 to T1, against
/// central differences of two runs; and what it costs beside a run.
fn sens<E: sim::Exec>(b: &mut Bench<E>, options: &Options) {
    let (model, tangents) = (b.model, b.tangents);
    let slot = b.slot(&options.value("--slot").expect("--slot NAME"));
    let at = options.number("--at").unwrap_or(0.0);
    let until = options.number("--until").expect("--until T1");
    let repeat = options.number("--repeat").unwrap_or(5.0) as usize;
    let start = b.start(at);
    let value = start.slots[slot];
    let (mut plain_ms, mut tangent_ms) = (f64::INFINITY, f64::INFINITY);
    let mut end = start.clone();
    let mut direction = tangent::Direction::at(&start);
    let mut trace = tangent::Trace::default();
    for _ in 0..repeat {
        end = start.clone();
        let started = Instant::now();
        b.run(&mut end, until);
        plain_ms = plain_ms.min(started.elapsed().as_secs_f64() * 1e3);
        let mut with = start.clone();
        direction = tangent::Direction::at(&start);
        direction.slots_mut()[slot] = 1.0;
        trace = tangent::Trace::default();
        let started = Instant::now();
        tangent::advance(model, tangents, b.exec, &mut tangent::Work::new(model), &mut with, std::slice::from_mut(&mut direction), until, &mut b.rows, &mut trace);
        tangent_ms = tangent_ms.min(started.elapsed().as_secs_f64() * 1e3);
        for table in b.rows.tables.iter_mut() { table.clear(); }
        assert!(bits(&with) == bits(&end), "the loop with tangents left the values of the plain loop");
    }
    // Central differences at several steps around the one where rounding and curvature would
    // balance if the run were exact to the rounding unit (its cube root, of the value). A run's
    // own rounding is more than that, so the best agreement lies at a larger step: the
    // disagreement falls as one over the step while rounding rules, and rises with its square
    // once curvature does.
    let largest = end.y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut lines = Vec::new();
    let mut best = f64::INFINITY;
    for factor in [1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4] {
        let h = value.abs().max(f64::MIN_POSITIVE) * f64::EPSILON.cbrt() * factor;
        let mut ends = Vec::new();
        for sign in [1.0, -1.0] {
            let mut moved = start.clone();
            moved.slots[slot] = value + sign * h;
            b.run(&mut moved, until);
            ends.push(moved);
        }
        let step = (value + h) - (value - h);
        let worst = (0..model.n_state).map(|i| (direction.state()[i] - (ends[0].y[i] - ends[1].y[i]) / step).abs()).fold(0.0, f64::max);
        let size = direction.state().iter().fold(0.0f64, |m, v| m.max(v.abs()));
        best = best.min(worst / size);
        lines.push(format!("\"{h:.2e}\": {:.3e}", worst / size));
    }
    println!("{{\"slot\": \"{}\", \"value\": {value}, \"from\": {at}, \"until\": {until}, \"largest_state\": {largest:.6e}, \"largest_tangent\": {:.6e}, \"tangents\": {:?},",
             model.slot_names[slot], direction.state().iter().fold(0.0f64, |m, v| m.max(v.abs())), direction.state());
    println!(" \"disagreement_with_central_differences_by_step\": {{{}}}, \"best_agreement\": {best:.3e},", lines.join(", "));
    println!(" \"plain_run_ms\": {plain_ms:.3}, \"run_with_one_tangent_ms\": {tangent_ms:.3}, \"ratio\": {:.2}, \"model_calls\": {}, \"tangent_calls\": {}, \"moving_events\": {}, \"ties\": {}}}",
             tangent_ms / plain_ms, trace.model_calls, trace.calls, trace.moving[0], trace.ties[0]);
}

/// The fixed point of a period map that is affine in the state alone, by one linear solve with
/// the product of the engine's transition matrices; against the fixed point `solve` finds with
/// tangents (of the Runge-Kutta steps, not of the differential equation) and a long plain run.
fn affine<E: sim::Exec>(b: &mut Bench<E>, engine: peslite_kernel::expo::Engine, options: &Options) {
    let (model, tangents) = (b.model, b.tangents);
    let (length, from) = period_and_start(model, options);
    let n = model.n_state;
    let start = b.start(from);
    // one period with the engine keeping the product of its transition matrices
    let mut work = sim::Work::new(model);
    let mut engine = Box::new(engine);
    engine.product = Some(dense::unit_less(n, &[]));
    work.expo = Some(engine);
    let mut s = start.clone();
    sim::advance(model, b.exec, &mut work, &mut s, from + length, &mut b.rows);
    let stats = s.expo.stats.clone();
    let phi = work.expo.as_mut().unwrap().product.take().expect("an interval was not affine, or the Jacobian was not the anchor");
    // y(T) = Φ y(0) + g, and the fixed point (I − Φ) y = g
    let mut g: Vec<f64> = (0..n).map(|i| s.y[i] - (0..n).map(|j| phi[i * n + j] * start.y[j]).sum::<f64>()).collect();
    let mut a = dense::unit_less(n, &phi);
    let free = dense::solve(n, &mut a, &mut g);
    let fixed = g;
    // a period from the fixed point with the same stepper: where it ends
    let mut again = start.clone();
    again.y.copy_from_slice(&fixed);
    work.expo.as_mut().unwrap().product = None;
    sim::advance(model, b.exec, &mut work, &mut again, from + length, &mut b.rows);
    let peak = fixed.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let holds = again.y.iter().zip(&fixed).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / peak;
    // the same by Newton's method with tangents of the Runge-Kutta steps
    let mut newton = start.clone();
    let solution = shoot::solve(model, tangents, b.exec, b.make, &mut newton, length, 1000, |_| {});
    let apart = newton.y.iter().zip(&fixed).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / peak;
    let turn = solution.linear.turn.clone();
    let (p, there) = shoot::linearise(model, tangents, b.exec, b.make, &mut newton, length, &turn, &[]);
    let states: Vec<Option<usize>> = (0..n).map(|i| there.unknowns.iter().position(|&u| p.vars[u] == shoot::Var::State(i))).collect();
    let m = there.unknowns.len();
    let mut entries = 0.0f64;
    for i in 0..n { for j in 0..n { if let (Some(r), Some(c)) = (states[i], states[j]) { entries = entries.max((there.phi[r * m + c] - phi[i * n + j]).abs()); } } }
    let exact = dense::eigenvalues(n, &phi).unwrap_or_default();
    let stepped = dense::eigenvalues(m, &there.phi).unwrap_or_default();
    println!("{{\"period\": {length}, \"from\": {from}, \"states\": {n}, \"runge_kutta_intervals\": {}, \"exponential_steps\": {}, \"rejected\": {}, \"free\": {free:?},", stats.rk_intervals, stats.steps, stats.rejected);
    println!(" \"fixed_point\": {fixed:?},");
    println!(" \"a_period_from_it_moves\": {holds:.3e}, \"newton_with_tangents_converged\": {}, \"its_fixed_point\": {:?}, \"the_two_differ_by\": {apart:.3e},", solution.converged, newton.y);
    println!(" \"transition_matrix_against_tangents_largest_difference\": {entries:.3e},");
    println!(" \"multipliers_from_the_engine\": [{}],", exact.iter().take(4).map(|v| complex(*v)).collect::<Vec<_>>().join(", "));
    println!(" \"multipliers_from_tangents\": [{}]}}", stepped.iter().take(4).map(|v| complex(*v)).collect::<Vec<_>>().join(", "));
}

/// The periodic state from plain periods alone (`shoot::extrapolate`), with the stiffness engine
/// attached as in a run; with `--reference`, how far that is from what `solve` finds with tangents.
fn extrapolate<E: sim::Exec>(b: &mut Bench<E>, engine: Option<peslite_kernel::expo::Engine>, options: &Options) {
    let (model, tangents) = (b.model, b.tangents);
    let (length, from) = period_and_start(model, options);
    let budget = options.number("--budget").unwrap_or(1000.0) as u64;
    let verbose = options.flag("--verbose");
    b.plain.expo = engine.map(Box::new);
    let start = b.start(from);
    let mut s = start.clone();
    let started = Instant::now();
    let found = shoot::extrapolate(model, &tangents.reach, b.exec, &mut b.plain, &mut s, length, budget, |c| {
        if verbose { eprintln!("after {} periods: {} in the cycle, {} unknowns, changes {:.3e} of their largest, states {:.3e} units in the last place, predicted {:.3e}{}", c.periods, c.window, c.unknowns, c.residual, c.units, c.predicted, if c.kept { ": kept".to_string() } else { format!("; one unit at the start is {:.3e} at the end", c.probe) }); }
    });
    let ms = started.elapsed().as_secs_f64() * 1e3;
    let stats = s.expo.stats.clone();
    let cycles: Vec<String> = found.cycles.iter().map(|c| format!("{{\"periods\": {}, \"window\": {}, \"residual\": {:.3e}, \"units\": {:.3e}, \"predicted\": {:.3e}, \"kept\": {}}}", c.periods, c.window, c.residual, c.units, c.predicted, c.kept)).collect();
    let last = found.cycles.last().unwrap();
    println!("{{\"period\": {length}, \"from\": {from}, \"candidates\": {}, \"unknowns\": {}, \"converged\": {}, \"plain_periods\": {}, \"residual\": {:.3e}, \"ms\": {ms:.3}, \"exponential_intervals\": {}, \"runge_kutta_intervals\": {},",
             found.vars.len(), last.unknowns, found.converged, last.periods, last.residual, stats.expo_intervals, stats.rk_intervals);
    println!(" \"cycles\": [{}]{}", cycles.join(",\n   "), if options.flag("--reference") || options.flag("--modes") { "," } else { "}" });
    if verbose {
        for (i, v) in found.vars.iter().enumerate() { if found.unknown[i] { eprintln!("  {:40} {:+.16e}  scale {:.3e}  residual {:+.3e}", v.name(model), v.value(&s), found.scale[i], found.residual[i]); } }
        eprintln!("left alone: {}", found.vars.iter().enumerate().filter(|(i, _)| !found.unknown[*i]).map(|(_, v)| v.name(model)).collect::<Vec<_>>().join(", "));
    }
    if options.flag("--modes") {
        // The multipliers without tangents: the derivative of the period map at the state found,
        // by central differences of plain periods in each unknown (two steps, extrapolated). A step
        // starts at the cube root of the rounding unit of the unknown's size and is doubled until
        // it moves some state by that fraction of the state's size: a move that shows.
        let unknowns: Vec<usize> = (0..found.vars.len()).filter(|&i| found.unknown[i]).collect();
        let n = unknowns.len();
        let size = |state: &sim::State, i: usize| found.vars[i].value(state).abs().max(found.scale[i]);
        let mut phi = vec![0.0; n * n];
        let visible = f64::EPSILON.cbrt();
        for (c, &j) in unknowns.iter().enumerate() {
            let mut h = visible * size(&s, j);
            loop {
                let mut ends = Vec::new();
                for sign in [1.0, -1.0, 2.0, -2.0] {
                    let mut moved = s.clone();
                    match found.vars[j] { shoot::Var::State(k) => moved.y[k] += sign * h, shoot::Var::Slot(k) => moved.slots[k] += sign * h }
                    b.run(&mut moved, s.t + length);
                    ends.push(moved);
                }
                let shown = (0..model.n_state).map(|k| (ends[0].y[k] - ends[1].y[k]).abs() / ends[0].y[k].abs().max(f64::MIN_POSITIVE)).fold(0.0, f64::max);
                if shown < visible && h < 1.0 / f64::EPSILON { h *= 2.0; continue; }
                for (r, &i) in unknowns.iter().enumerate() {
                    let value = |k: usize| found.vars[i].value(&ends[k]);
                    phi[r * n + c] = (4.0 * (value(0) - value(1)) / (2.0 * h) - (value(2) - value(3)) / (4.0 * h)) / 3.0;
                }
                break;
            }
        }
        let multipliers = dense::eigenvalues(n, &phi).unwrap_or_default();
        println!(" \"multipliers_by_differences\": [{}],", multipliers.iter().take(8).map(|v| format!("{{\"modulus\": {:.6}, \"value\": {}}}", dense::modulus(*v), complex(*v))).collect::<Vec<_>>().join(", "));
    }
    if options.flag("--reference") {
        let mut reference = start.clone();
        let solution = shoot::solve(model, tangents, b.exec, b.make, &mut reference, length, 1000, |_| {});
        let (p, linear) = (&solution.period, &solution.linear);
        println!(" \"reference_converged\": {}, \"reference_residual\": {:.3e}, \"start_distance\": {:.3e}, \"distance_from_reference\": {:.3e}}}",
                 solution.converged, solution.step.residual_size, linear.apart(p, &start, &reference), linear.apart(p, &s, &reference));
    } else if options.flag("--modes") { println!(" \"done\": true}}"); }
}

/// The times at which each unit's next event falls from `--from` to `--until`: what the units' own periods are.
fn events<E: sim::Exec>(b: &mut Bench<E>, options: &Options) {
    let model = b.model;
    let until = options.number("--until").expect("--until T");
    let mut s = b.start(options.number("--from").unwrap_or(0.0));
    let mut none = vec![0.0; 1];
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); model.entry.units.len()];
    while s.t < until {
        let mut next = f64::INFINITY;
        for (k, unit) in model.entry.units.iter().enumerate() {
            let t = b.exec.call(model, unit.next, s.t, &mut s.slots, &mut s.y, &mut none);
            if times[k].last() != Some(&t) { times[k].push(t); }
            next = next.min(t);
        }
        if !(next > s.t) || next > until { break; }
        b.run(&mut s, next);
    }
    for (unit, times) in model.entry.units.iter().zip(&times) {
        let gaps: Vec<String> = times.windows(2).map(|w| format!("{:.9e}", w[1] - w[0])).collect();
        println!("{}: {} events from {:?}; gaps {}", unit.name, times.len(), times.first(), gaps.iter().take(24).cloned().collect::<Vec<_>>().join(" "));
    }
}

fn main() {
    let options = Options { arguments: std::env::args().collect() };
    let command = options.arguments.get(1).map(String::as_str).unwrap_or("");
    let path = options.arguments.get(2).expect("usage: steady solve|modes|check|sens|extrapolate|affine|events MODEL ...");
    let drop_after = if matches!(command, "solve" | "modes" | "check" | "affine" | "extrapolate") { options.number("--from") } else { None };
    // for `affine` the engine's anchor is always the present Jacobian (an exponential step is then
    // exact for an affine interval), and with `--exact` it takes every interval; else it is a run's
    use peslite_kernel::expo::{Config, Method};
    let config = match command {
        "affine" => Config { method: if options.flag("--exact") { Method::Exponential } else { Method::Auto }, keep_anchor: false, ..Default::default() },
        _ => Config::default(),
    };
    let (model, tangents, mut engine) = load(path, drop_after, config);
    let model = Arc::new(model);
    let shared = !options.flag("--one-thread");
    macro_rules! with { ($make:expr) => {{
        let make = $make;
        let mut exec = make();
        let mut bench = Bench { model: &model, tangents: &tangents, exec: &mut exec, make: if shared { Some(&make) } else { None }, plain: sim::Work::new(&model), rows: sim::Results::new(&model) };
        match command {
            "solve" => solve(&mut bench, &options),
            "modes" => modes(&mut bench, &options),
            "check" => check(&mut bench, &options),
            "sens" => sens(&mut bench, &options),
            "extrapolate" => extrapolate(&mut bench, engine.take(), &options),
            "affine" => affine(&mut bench, engine.take().expect("a Jacobian"), &options),
            "events" => events(&mut bench, &options),
            _ => panic!("usage: steady solve|modes|check|sens|extrapolate|affine|events MODEL ..."),
        }
    }}; }
    if options.value("--engine").as_deref() == Some("interp") {
        with!(|| Interp::new(&model))
    } else {
        let jit = if options.flag("--whole") { Jit::whole(&model, &tangents.functions()) } else { Jit::new(&model, Instant::now()) };
        with!(|| jit.handle())
    }
}
