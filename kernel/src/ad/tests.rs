//! Every rule against central differences, on small hand-written functions, on both executors.

use super::*;
use crate::interp::Interp;

/// A tiny assembler: register 0 is `t`, every helper returns the register it wrote.
struct Asm { pool: Vec<f64>, code: Vec<[i64; 6]>, nf: i64, nb: i64 }

impl Asm {
    fn new() -> Asm { Asm { pool: Vec::new(), code: Vec::new(), nf: 1, nb: 0 } }
    fn raw(&mut self, op: i64, a: i64, b: i64, c: i64, d: i64, e: i64) { self.code.push([op, a, b, c, d, e]); }
    fn f(&mut self) -> i64 { self.nf += 1; self.nf - 1 }
    fn b(&mut self) -> i64 { self.nb += 1; self.nb - 1 }
    fn k(&mut self, value: f64) -> i64 {
        self.pool.push(value);
        let r = self.f();
        self.raw(CONST, r, self.pool.len() as i64 - 1, 0, 0, 0);
        r
    }
    fn load(&mut self, space: i32, index: i64) -> i64 { let r = self.f(); self.raw(LOAD, r, space as i64, index, 0, 0); r }
    fn y(&mut self, j: i64) -> i64 { self.load(STATE, j) }
    fn store(&mut self, space: i32, index: i64, r: i64) { self.raw(STORE, space as i64, index, r, 0, 0); }
    fn out(&mut self, i: i64, r: i64) { self.store(OUT, i, r); }
    fn un(&mut self, op: i64, x: i64) -> i64 { let r = self.f(); self.raw(op, r, x, 0, 0, 0); r }
    fn bin(&mut self, op: i64, x: i64, y: i64) -> i64 { let r = self.f(); self.raw(op, r, x, y, 0, 0); r }
    fn cmp(&mut self, op: i64, x: i64, y: i64) -> i64 { let r = self.b(); self.raw(op, r, x, y, 0, 0); r }
    fn model(&self, n_state: usize, n_slot: usize) -> Model {
        let pool: Vec<String> = self.pool.iter().map(|v| format!("\"{v:?}\"")).collect();
        let code: Vec<String> = self.code.iter().flatten().map(|v| v.to_string()).collect();
        // the function under test is a record as wide as the outputs it writes; the model's own entries are an empty function
        let width = self.code.iter().map(|i| match i[0] {
            STORE if i[1] == OUT as i64 => i[2] + 1,
            STOREX if i[1] == OUT as i64 => i[2] + i[3],
            _ => 0,
        }).max().unwrap_or(0);
        let text = format!(
            r#"{{"n_state": {n_state}, "n_slot": {n_slot}, "pool": [{}],
                "functions": [{{"name": "f", "params": "f", "nf": {}, "nb": {}, "ret": ["", 0], "code": [{}]}},
                              {{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}}],
                "entry": {{"init": 1, "evaluate": 1, "sync": 1, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.1, "dt": 0.01, "time_eps": 1e-10, "action_times": [], "stop_on_trip": false}},
                "records": [{{"name": "f", "columns": [], "width": {width}, "fid": 0}}], "slot_names": []}}"#,
            pool.join(", "), self.nf, self.nb.max(1), code.join(", "));
        Model::parse(&text).expect("test model")
    }
}

/// Function `fid` of `model` at `point`, with outputs that start as zeros.
fn run<E: Exec>(model: &Model, exec: &mut E, fid: usize, slots: &[f64], point: &[f64], width: usize) -> Vec<f64> {
    let mut out = vec![0.0; width];
    exec.call(model, fid, 0.25, &mut slots.to_vec(), &mut point.to_vec(), &mut out);
    out
}

fn dense(pattern: &Pattern, values: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; pattern.rows * pattern.cols];
    for i in 0..pattern.rows {
        for p in pattern.row_start[i]..pattern.row_start[i + 1] { full[i * pattern.cols + pattern.col[p]] = values[p]; }
    }
    full
}

fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }

/// What `check` found of a function: every way an output can depend on a state, the entries a
/// derivative can be non-zero in, and of its Jacobian in one pass what each value varies with,
/// or why there is no such function.
struct Checked { pattern: Pattern, smooth: Pattern, one_pass: Result<Vec<Varies>, String> }

/// Differentiate function 0 of `model` both ways the stiffness engine has its Jacobian (by column
/// groups, and in one pass where that can be had), and compare each with central differences at
/// each point, and the two executors with each other.
fn check(mut model: Model, n_in: usize, n_out: usize, slots: &[f64], points: &[Vec<f64>], expect_one_pass: bool) -> Checked {
    let mut jac = Jacobian::new(&mut model, 0, n_in, n_out).expect("derivative");
    let smooth = pattern(&model.functions[0], n_in, n_out, false).unwrap();
    let one_pass = jacobian(&model.functions[0], &mut model.pool, model.given, n_in, n_out).map(|(function, layout)| {
        assert_eq!(layout, smooth, "the layout of the values");
        let varies = varies(&function, n_in, n_out + layout.nonzeros()).unwrap().split_off(n_out);
        model.functions.push(function);
        (model.functions.len() - 1, varies)
    });
    assert_eq!(one_pass.is_ok(), expect_one_pass, "one-pass: {:?}", one_pass.as_ref().err());
    let mut interp = Interp::new(&model);
    // NEEDED BY jit.rs: the compiler is what is compared here, so every function is compiled, whole
    #[cfg(feature = "jit")]
    let model = std::sync::Arc::new(model);
    #[cfg(feature = "jit")]
    let mut jit = crate::jit::Jit::whole(&model, &(0..model.functions.len()).collect::<Vec<_>>());
    for y in points {
        let f0 = run(&model, &mut interp, 0, slots, y, n_out);
        let mut fd = vec![0.0; n_out * n_in];
        for j in 0..n_in {
            let h = 1e-6 * (1.0 + y[j].abs());
            let (mut up, mut down) = (y.clone(), y.clone());
            up[j] += h;
            down[j] -= h;
            let (fu, fl) = (run(&model, &mut interp, 0, slots, &up, n_out), run(&model, &mut interp, 0, slots, &down, n_out));
            for i in 0..n_out {
                fd[i * n_in + j] = (fu[i] - fl[i]) / (up[j] - down[j]);
                if !jac.pattern.contains(i, j) { assert_eq!(fu[i].to_bits(), fl[i].to_bits(), "output {i} moves with state {j}, outside the pattern"); }
            }
        }
        let t = 0.25;
        let compressed = jac.compressed(&model, &mut interp, t, &mut slots.to_vec(), y).to_vec();
        let mut all = vec![("by groups", dense(&jac.pattern, &compressed))];
        if let Ok((fid, _)) = &one_pass {
            let one = run(&model, &mut interp, *fid, slots, y, n_out + smooth.nonzeros());
            assert_eq!(bits(&one[..n_out]), bits(&f0), "the one-pass function's own outputs");
            all.push(("one pass", dense(&smooth, &one[n_out..])));
            #[cfg(feature = "jit")]
            assert_eq!(bits(&run(&model, &mut jit, *fid, slots, y, n_out + smooth.nonzeros())), bits(&one), "one pass: jit and interpreter");
        }
        for (what, ad) in &all {
            for i in 0..n_out {
                for j in 0..n_in {
                    let (a, f) = (ad[i * n_in + j], fd[i * n_in + j]);
                    assert!((a - f).abs() <= 2e-6 * (1.0 + a.abs().max(f.abs())), "{what}: d out{i} / d y{j} at {y:?}: derivative {a}, differences {f}");
                    if !smooth.contains(i, j) { assert_eq!(a, 0.0, "{what}: entry ({i}, {j}) outside the smooth pattern"); }
                }
            }
        }
        // the product function with an arbitrary direction against the assembled matrix
        let seed: Vec<f64> = (0..n_in).map(|j| 0.3 + 0.37 * j as f64 - 0.11 * (j * j) as f64).collect();
        let point = [&y[..], &seed[..]].concat();
        let product = run(&model, &mut interp, jac.jvp_fid, slots, &point, 2 * n_out);
        assert_eq!(bits(&product[..n_out]), bits(&f0), "the product function's own outputs");
        for i in 0..n_out {
            let expected: f64 = (0..n_in).map(|j| all[0].1[i * n_in + j] * seed[j]).sum();
            assert!((product[n_out + i] - expected).abs() <= 1e-12 * (1.0 + expected.abs()), "J·seed row {i}: {} against {expected}", product[n_out + i]);
        }
        #[cfg(feature = "jit")]
        {
            assert_eq!(bits(jac.compressed(&model, &mut jit, t, &mut slots.to_vec(), y)), bits(&compressed), "by groups: jit and interpreter");
            assert_eq!(bits(&run(&model, &mut jit, jac.jvp_fid, slots, &point, 2 * n_out)), bits(&product), "the product function: jit and interpreter");
        }
    }
    Checked { pattern: jac.pattern, smooth, one_pass: one_pass.map(|(_, varies)| varies) }
}

fn points3() -> Vec<Vec<f64>> { vec![vec![0.3, 0.7, 0.55], vec![0.81, 0.33, 0.47], vec![0.12, 0.91, 0.66]] }

#[test]
fn every_math_rule() {
    let mut a = Asm::new();
    let (y0, y1, y2) = (a.y(0), a.y(1), a.y(2));
    // 0: sin·cos + tan
    let (s, c, t) = (a.un(SIN, y0), a.un(COS, y1), a.un(TAN, y2));
    let m = a.bin(MUL, s, c);
    let r = a.bin(ADD, m, t);
    a.out(0, r);
    // 1: exp(y0·y1) - log(y2) + log10(y1) + expm1(y2)
    let p = a.bin(MUL, y0, y1);
    let (e, l, l10, em1) = (a.un(EXP, p), a.un(LOG, y2), a.un(LOG10, y1), a.un(EXPM1, y2));
    let d = a.bin(SUB, e, l);
    let d = a.bin(ADD, d, em1);
    let r = a.bin(ADD, d, l10);
    a.out(1, r);
    // 2: atan(y0) + asin(y1/2) + acos(y2/2)
    let half = a.k(0.5);
    let (h1, h2) = (a.bin(MUL, y1, half), a.bin(MUL, y2, half));
    let (at, asn, acs) = (a.un(ATAN, y0), a.un(ASIN, h1), a.un(ACOS, h2));
    let s = a.bin(ADD, at, asn);
    let r = a.bin(ADD, s, acs);
    a.out(2, r);
    // 3: sinh + cosh + tanh
    let (sh, ch, th) = (a.un(SINH, y0), a.un(COSH, y1), a.un(TANH, y2));
    let s = a.bin(ADD, sh, ch);
    let r = a.bin(ADD, s, th);
    a.out(3, r);
    // 4: atan2(y0, y1) + pow(y1, y2) + hypot(y0, y2)
    let (a2, pw, hy) = (a.bin(ATAN2, y0, y1), a.bin(POW, y1, y2), a.bin(HYPOT, y0, y2));
    let s = a.bin(ADD, a2, pw);
    let r = a.bin(ADD, s, hy);
    a.out(4, r);
    // 5: fmod(7.3·y0, y1) + remainder(5.1·y2, y0)
    let (k1, k2) = (a.k(7.3), a.k(5.1));
    let (u, v) = (a.bin(MUL, y0, k1), a.bin(MUL, y2, k2));
    let (fm, rm) = (a.bin(FMOD, u, y1), a.bin(REMAINDER, v, y0));
    let r = a.bin(ADD, fm, rm);
    a.out(5, r);
    // 6: sqrt(y0 + y1) / (y2 + 2) + |y0 - y1| - (-y2)
    let two = a.k(2.0);
    let (s01, d01, y2p) = (a.bin(ADD, y0, y1), a.bin(SUB, y0, y1), a.bin(ADD, y2, two));
    let (sq, ab, ng) = (a.un(SQRT, s01), a.un(ABS, d01), a.un(NEG, y2));
    let q = a.bin(DIV, sq, y2p);
    let s = a.bin(ADD, q, ab);
    let r = a.bin(SUB, s, ng);
    a.out(6, r);
    // 7: min(y0, y1) + max(y1², y2) + pow(y0, 2.5) + y0 / 3 + 3 / y1
    let (e25, three) = (a.k(2.5), a.k(3.0));
    let y1y1 = a.bin(MUL, y1, y1);
    let (mn, mx, pw, dv, vd) = (a.bin(MIN, y0, y1), a.bin(MAX, y1y1, y2), a.bin(POW, y0, e25), a.bin(DIV, y0, three), a.bin(DIV, three, y1));
    let s = a.bin(ADD, mn, mx);
    let s = a.bin(ADD, s, pw);
    let s = a.bin(ADD, s, dv);
    let r = a.bin(ADD, s, vd);
    a.out(7, r);
    // 8: floor + ceil + trunc of scaled states, plus y0
    let k = a.k(10.3);
    let (f0, f1, f2) = (a.bin(MUL, y0, k), a.bin(MUL, y1, k), a.bin(MUL, y2, k));
    let (fl, ce, tr) = (a.un(FLOOR, f0), a.un(CEIL, f1), a.un(TRUNC, f2));
    let s = a.bin(ADD, fl, ce);
    let s = a.bin(ADD, s, tr);
    let r = a.bin(ADD, s, y0);
    a.out(8, r);
    // 9: sincos of a product
    let p = a.bin(MUL, y0, y1);
    let (s, c) = (a.f(), a.f());
    a.raw(SINCOS, s, c, p, 0, 0);
    let m = a.bin(MUL, s, c);
    let r = a.bin(ADD, m, c);
    a.out(9, r);
    // 10: pow with a constant base, a quotient of two states, atan2 and hypot with one constant side, b2f of a comparison
    let base = a.k(1.7);
    let big = a.cmp(GT, y0, y1);
    let (pw, q, a2, hy, flag) = (a.bin(POW, base, y2), a.bin(DIV, y0, y2), a.bin(ATAN2, base, y1), a.bin(HYPOT, y0, base), a.f());
    a.raw(B2F, flag, big, 0, 0, 0);
    let s = a.bin(ADD, pw, q);
    let s = a.bin(ADD, s, a2);
    let s = a.bin(ADD, s, hy);
    let r = a.bin(ADD, s, flag);
    a.out(10, r);
    let jac = check(a.model(3, 1), 3, 11, &[0.0], &points3(), true);
    assert_eq!(jac.smooth.row(0), &[0, 1, 2]);
    assert_eq!(jac.smooth.row(1), &[0, 1, 2]);
    assert_eq!(jac.smooth.row(8), &[0]);
    assert_eq!(jac.pattern.row(8), &[0, 1, 2]);
    assert_eq!(jac.smooth.row(10), &[0, 1, 2]);
}

#[test]
fn control_flow_and_reassigned_registers() {
    let mut a = Asm::new();
    let (y0, y1, y2) = (a.y(0), a.y(1), a.y(2));
    let r = a.bin(MUL, y0, y1);
    let c = a.cmp(LT, y0, y1);
    let half = a.k(0.5);
    a.raw(IF, c, 0, 0, 0, 0);
    a.raw(ADD, r, r, y0, 0, 0);
    a.raw(BLOCK, 0, 0, 0, 0, 0);
    let c2 = a.cmp(GT, y2, half);
    a.raw(BRIF, 0, c2, 0, 0, 0);
    a.raw(MUL, r, r, y2, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    a.raw(ELSE, 0, 0, 0, 0, 0);
    let bb = a.bin(MUL, y1, y1);
    a.raw(SUB, r, r, bb, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    a.out(0, r);
    // a loop: p = y2³ by repeated multiplication in place
    let (p, k, one, three) = (a.k(1.0), a.k(0.0), a.k(1.0), a.k(3.0));
    a.raw(LOOP, 0, 0, 0, 0, 0);
    a.raw(MUL, p, p, y2, 0, 0);
    a.raw(ADD, k, k, one, 0, 0);
    let again = a.cmp(LT, k, three);
    a.raw(BRIF, 0, again, 0, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    a.out(1, p);
    // a register assigned on one path only, read after the join
    let q = a.k(2.0);
    let c3 = a.cmp(GT, y1, half);
    a.raw(IF, c3, 0, 0, 0, 0);
    a.raw(MUL, q, y0, y2, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    let w = a.bin(MUL, q, y1);
    a.out(2, w);
    // an early return: output 4 is stored on one path only
    a.out(3, y0);
    let c4 = a.cmp(GT, y1, half);
    a.raw(IF, c4, 0, 0, 0, 0);
    a.raw(RET, 0, 0, 0, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    let z = a.bin(MUL, y0, y1);
    a.out(3, z);
    let z2 = a.bin(MUL, y2, y2);
    a.out(4, z2);
    let jac = check(a.model(3, 1), 3, 5, &[0.0], &points3(), true);
    assert_eq!(jac.smooth.row(1), &[2]);
    assert_eq!(jac.pattern.row(1), &[2]);
    assert_eq!(jac.smooth.row(4), &[2]);
    assert_eq!(jac.pattern.row(4), &[1, 2], "whether output 4 is written depends on y1");
    assert_eq!(jac.pattern.row(0), &[0, 1, 2]);
}

#[test]
fn results_that_overwrite_their_operands() {
    let mut a = Asm::new();
    let (y0, y1, y2) = (a.y(0), a.y(1), a.y(2));
    let r = a.un(MOV, y0);
    a.raw(MUL, r, r, r, 0, 0);
    a.raw(EXP, r, r, 0, 0, 0);
    a.out(0, r);
    let q = a.un(MOV, y1);
    a.raw(DIV, q, r, q, 0, 0);
    a.out(1, q);
    let (s, c) = (a.un(MOV, y2), a.f());
    a.raw(SINCOS, s, c, s, 0, 0);
    a.out(2, s);
    a.out(3, c);
    let (s2, c2) = (a.f(), a.un(MOV, y2));
    a.raw(SINCOS, s2, c2, c2, 0, 0);
    let both = a.bin(ADD, s2, c2);
    a.out(4, both);
    let m = a.un(MOV, y0);
    a.raw(MIN, m, m, y1, 0, 0);
    a.raw(MAX, m, y2, m, 0, 0);
    a.out(5, m);
    let w = a.un(MOV, y1);
    a.raw(ADD, w, w, y0, 0, 0);
    a.raw(SUB, w, y2, w, 0, 0);
    a.raw(NEG, w, w, 0, 0, 0);
    a.raw(MOV, w, w, 0, 0, 0);
    a.out(6, w);
    let v = a.un(MOV, y0);
    let c = a.cmp(LT, y0, y1);
    a.raw(SELECT, v, c, v, y2, 0);
    a.raw(SELECT, v, c, y1, v, 0);
    a.raw(SQRT, v, v, 0, 0, 0);
    a.raw(SIN, v, v, 0, 0, 0);
    a.raw(HYPOT, v, v, y0, 0, 0);
    a.raw(ATAN2, v, y1, v, 0, 0);
    a.raw(POW, v, v, v, 0, 0);
    a.raw(ABS, v, v, 0, 0, 0);
    a.raw(TANH, v, v, 0, 0, 0);
    a.raw(FMOD, v, y2, v, 0, 0);
    a.out(7, v);
    // the index register of a computed load is also its destination
    let i = a.k(1.0);
    a.raw(LOADX, i, STATE as i64, 0, 3, i);
    let sq = a.bin(MUL, i, i);
    a.out(8, sq);
    check(a.model(3, 1), 3, 9, &[0.0], &points3(), true);
}

#[test]
fn memory_that_the_function_writes() {
    let mut a = Asm::new();
    let (y0, y1, y2) = (a.y(0), a.y(1), a.y(2));
    // a slot written and read back carries its tangent
    let p = a.bin(MUL, y0, y1);
    a.store(SLOTS, 3, p);
    let u = a.load(SLOTS, 3);
    let r = a.bin(MUL, u, y2);
    a.out(0, r);
    // a slot never written is a constant
    let v = a.load(SLOTS, 1);
    let r = a.bin(MUL, v, y0);
    a.out(1, r);
    // an output read back
    let sq = a.bin(MUL, y1, y1);
    a.out(2, sq);
    let w = a.load(OUT, 2);
    let r = a.bin(ADD, w, y0);
    a.out(3, r);
    // a slot written on one path only: on the other its old value is a constant
    let half = a.k(0.5);
    let c = a.cmp(LT, y0, half);
    a.raw(IF, c, 0, 0, 0, 0);
    a.store(SLOTS, 4, y2);
    a.raw(END, 0, 0, 0, 0, 0);
    let x = a.load(SLOTS, 4);
    let r = a.bin(MUL, x, y1);
    a.out(4, r);
    // a slot overwritten with a constant after it held a state
    a.store(SLOTS, 5, y0);
    let k = a.k(4.0);
    a.store(SLOTS, 5, k);
    let x = a.load(SLOTS, 5);
    let r = a.bin(MUL, x, y2);
    a.out(5, r);
    let slots = [0.0, 1.5, 0.0, 9.0, 2.5, 0.0];
    let jac = check(a.model(3, 6), 3, 6, &slots, &points3(), true);
    assert_eq!(jac.smooth.row(0), &[0, 1, 2]);
    assert_eq!(jac.smooth.row(1), &[0]);
    assert_eq!(jac.smooth.row(4), &[1, 2]);
    assert_eq!(jac.pattern.row(4), &[0, 1, 2]);
}

#[test]
fn computed_indices() {
    // every case the product function handles; the one-pass Jacobian refuses the computed output index
    let mut a = Asm::new();
    let (y0, y1) = (a.y(0), a.y(1));
    let i = a.load(SLOTS, 0);
    let v = a.f();
    a.raw(LOADX, v, STATE as i64, 0, 3, i);
    let r = a.bin(MUL, v, v);
    a.out(0, r);
    let j = a.load(SLOTS, 1);
    let p = a.bin(MUL, y0, y1);
    a.raw(STOREX, OUT as i64, 1, 2, j, p);
    let table = a.f();
    a.raw(LOADX, table, SLOTS as i64, 2, 3, i);
    let r = a.bin(MUL, table, y1);
    a.out(3, r);
    a.raw(STOREX, SLOTS as i64, 5, 2, j, p);   // written, never read: no tangent to keep
    let model = a.model(3, 7);
    let slots = [2.0, 1.0, 10.0, 20.0, 30.0, 0.0, 0.0];
    let jac = check(model, 3, 4, &slots, &points3(), false);
    assert!(jac.one_pass.as_ref().unwrap_err().contains("computed index"), "{:?}", jac.one_pass);
    assert_eq!(jac.pattern.row(0), &[0, 1, 2]);
    assert_eq!(jac.pattern.row(1), &[0, 1]);
    assert_eq!(jac.pattern.row(2), &[0, 1]);

    // a computed state index alone is fine for the one-pass Jacobian too
    let mut a = Asm::new();
    let y1 = a.y(1);
    let i = a.load(SLOTS, 0);
    let v = a.f();
    a.raw(LOADX, v, STATE as i64, 1, 2, i);
    let r = a.bin(MUL, v, y1);
    a.out(0, r);
    for index in [0.0, 1.0] {
        let jac = check(a.model(3, 1), 3, 1, &[index], &points3(), true);
        assert_eq!(jac.smooth.row(0), &[1, 2]);
    }
}

#[test]
fn what_is_refused() {
    // a computed read of slots that hold state-dependent values
    let mut a = Asm::new();
    let y0 = a.y(0);
    a.store(SLOTS, 2, y0);
    let i = a.load(SLOTS, 0);
    let v = a.f();
    a.raw(LOADX, v, SLOTS as i64, 1, 3, i);
    a.out(0, v);
    let mut model = a.model(1, 4);
    let error = Jacobian::new(&mut model, 0, 1, 1).err().expect("refused");
    assert!(error.contains("LOADX") && error.contains("computed index"), "{error}");
    // the pattern is still available: it only needs the dependence analysis
    assert_eq!(pattern(&model.functions[0], 1, 1, true).unwrap().row(0), &[0]);

    // an index outside the declared sizes
    let mut a = Asm::new();
    let y5 = a.y(5);
    a.out(0, y5);
    let mut model = a.model(6, 1);
    let error = Jacobian::new(&mut model, 0, 3, 1).err().expect("refused");
    assert!(error.contains("state index 5"), "{error}");

    // an instruction without a rule
    let mut model = Asm::new().model(1, 1);
    model.functions[0].code.push(Ins { op: 200, a: 0, b: 0, c: 0, d: 0, e: 0, target: 0 });
    let error = Jacobian::new(&mut model, 0, 1, 1).err().expect("refused");
    assert!(error.contains("no derivative rule for instruction 200"), "{error}");

    // writing the state: the product function follows it, the one-pass Jacobian does not
    let mut a = Asm::new();
    let (y0, y1) = (a.y(0), a.y(1));
    let p = a.bin(MUL, y0, y1);
    a.store(STATE, 1, p);
    let again = a.y(1);
    let r = a.bin(MUL, again, y0);
    a.out(0, r);
    let mut model = a.model(2, 1);
    let jac = Jacobian::new(&mut model, 0, 2, 1).expect("the product function");
    assert!(jacobian(&model.functions[0], &mut model.pool, model.given, 2, 1).err().expect("refused").contains("writes the state"));
    let mut interp = Interp::new(&model);
    let y = [0.4, 0.9];
    let values = [[1.0, 0.0], [0.0, 1.0]].map(|seed| run(&model, &mut interp, jac.jvp_fid, &[0.0], &[y, seed].concat(), 2)[1]);
    // out = y0² · y1
    assert!((values[0] - 2.0 * y[0] * y[1]).abs() < 1e-14 && (values[1] - y[0] * y[0]).abs() < 1e-14, "{values:?}");
}

#[test]
fn dependence_through_conditions_and_colours() {
    let mut a = Asm::new();
    let (y0, y1, y2, y3) = (a.y(0), a.y(1), a.y(2), a.y(3));
    let half = a.k(0.5);
    let c = a.cmp(GT, y0, half);
    let r = a.f();
    a.raw(IF, c, 0, 0, 0, 0);
    a.raw(MOV, r, y1, 0, 0, 0);
    a.raw(ELSE, 0, 0, 0, 0, 0);
    a.raw(MUL, r, y2, y2, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    a.out(0, r);
    let fl = a.un(FLOOR, y0);
    let r = a.bin(ADD, fl, y1);
    a.out(1, r);
    a.out(2, y3);
    let d = a.bin(MUL, y3, y3);
    a.out(3, d);
    let jac = check(a.model(4, 1), 4, 4, &[0.0], &[vec![0.3, 0.7, 0.55, 0.2], vec![0.81, 0.33, 0.47, 0.6]], true);
    assert_eq!(jac.pattern.row(0), &[0, 1, 2]);
    assert_eq!(jac.smooth.row(0), &[1, 2]);
    assert_eq!(jac.pattern.row(1), &[0, 1]);
    assert_eq!(jac.smooth.row(1), &[1]);
    // d out0 / d y1 is 1 or absent depending on y0, d out0 / d y2 is 2·y2, d out1 / d y1 and d out2 / d y3 are 1
    assert_eq!(jac.one_pass, Ok(vec![Varies::WithState, Varies::WithState, Varies::Never, Varies::Never, Varies::WithState]));
    let colouring = colour(&jac.pattern);
    assert_eq!(colouring.count, 3);
    let c = &colouring.colour;
    assert!(c[0] != c[1] && c[0] != c[2] && c[1] != c[2]);
    // a branch out of an enclosing block makes what it skips depend on its condition
    let mut a = Asm::new();
    let (y0, y1) = (a.y(0), a.y(1));
    let half = a.k(0.5);
    let c = a.cmp(GT, y0, half);
    a.raw(BLOCK, 0, 0, 0, 0, 0);
    a.raw(IF, c, 0, 0, 0, 0);
    a.raw(BR, 1, 0, 0, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    a.out(0, y1);
    a.raw(END, 0, 0, 0, 0, 0);
    a.out(1, y1);
    let model = a.model(2, 1);
    let full = pattern(&model.functions[0], 2, 2, true).unwrap();
    assert_eq!(full.row(0), &[0, 1]);
    assert_eq!(full.row(1), &[1]);
    assert_eq!(pattern(&model.functions[0], 2, 2, false).unwrap().row(0), &[1]);
}

#[test]
fn tangent_of_everything_a_function_reads_and_writes() {
    // a function of the time, three states and six slots that writes slots (one through a
    // computed index, one on one path only), a state and an output, and returns a value from
    // two places
    let mut a = Asm::new();
    let (y0, y1, y2) = (a.y(0), a.y(1), a.y(2));
    let (s0, s1) = (a.load(SLOTS, 0), a.load(SLOTS, 1));
    // an output: sin(t s0) y0 + s1 y1
    let ts = a.bin(MUL, 0, s0);
    let sine = a.un(SIN, ts);
    let p = a.bin(MUL, sine, y0);
    let q = a.bin(MUL, s1, y1);
    let sum = a.bin(ADD, p, q);
    a.out(0, sum);
    // a slot that is an integrator: s2 += y2 s0, read back afterwards
    let s2 = a.load(SLOTS, 2);
    let inc = a.bin(MUL, y2, s0);
    let s2n = a.bin(ADD, s2, inc);
    a.store(SLOTS, 2, s2n);
    // a state reset from a slot and the time
    let s2b = a.load(SLOTS, 2);
    let reset = a.bin(MUL, s2b, 0);
    a.store(STATE, 1, reset);
    // slots 4 and 5 through a computed index (the index 1 picks slot 5), and read back the same way
    let one = a.k(1.0);
    let value = a.bin(MUL, y0, s1);
    a.raw(STOREX, SLOTS as i64, 4, 2, one, value);
    let back = a.f();
    a.raw(LOADX, back, SLOTS as i64, 4, 2, one);
    // the result: a time, from two places; slot 3 is written on one path only
    let half = a.k(0.5);
    let c = a.cmp(LT, y0, half);
    let result = a.f();
    a.raw(IF, c, 0, 0, 0, 0);
    let early = a.bin(ADD, 0, s1);
    a.raw(MOV, result, early, 0, 0, 0);
    a.store(SLOTS, 3, back);
    a.raw(RET, 0, 0, 0, 0, 0);
    a.raw(END, 0, 0, 0, 0, 0);
    let late = a.bin(MUL, s2b, back);
    a.raw(MOV, result, late, 0, 0, 0);
    let (n_state, n_slot, n_out) = (3usize, 6usize, 1usize);
    let mut model = a.model(n_state, n_slot);
    model.functions[0].ret_kind = 1;
    model.functions[0].ret = result as usize;
    let derived = tangent(&model.functions[0], &mut model.pool, model.given, n_state, n_out, n_slot).expect("tangent");
    model.functions.push(derived);
    let fid = model.functions.len() - 1;
    let mut interp = Interp::new(&model);
    #[cfg(feature = "jit")]
    let model = std::sync::Arc::new(model);
    #[cfg(feature = "jit")]
    let mut jit = crate::jit::Jit::whole(&model, &(0..model.functions.len()).collect::<Vec<_>>());
    // everything the function leaves behind, as one vector: the output, the state, the slots, the result
    let run = |interp: &mut Interp, t: f64, y: &[f64], slots: &[f64]| -> Vec<f64> {
        let (mut y, mut slots, mut out) = (y.to_vec(), slots.to_vec(), vec![0.0; n_out]);
        let result = interp.call(&model, 0, t, &mut slots, &mut y, &mut out);
        out.into_iter().chain(y).chain(slots).chain([result]).collect()
    };
    let slots0 = [1.3, 0.7, 0.2, 5.0, 6.0, 7.0];
    for (t, y) in [(0.25, [0.3, 0.7, 0.55]), (0.6, [0.81, 0.33, 0.47])] {
        let base = run(&mut interp, t, &y, &slots0);
        // one direction per input: the time, then the states, then the slots
        for input in 0..1 + n_state + n_slot {
            let mut point = y.to_vec();
            point.extend([0.0; 3]);
            let mut memory = slots0.to_vec();
            memory.extend(vec![0.0; n_slot + 2]);
            match input { 0 => memory[2 * n_slot] = 1.0, j if j <= n_state => point[n_state + j - 1] = 1.0, j => memory[n_slot + j - 1 - n_state] = 1.0 }
            let mut out = vec![0.0; 2 * n_out];
            let (mut point_jit, mut memory_jit, mut out_jit) = (point.clone(), memory.clone(), out.clone());
            let result = interp.call(&model, fid, t, &mut memory, &mut point, &mut out);
            // the values are the function's own, bit for bit
            let values: Vec<f64> = out[..n_out].iter().chain(&point[..n_state]).chain(&memory[..n_slot]).copied().chain([result]).collect();
            assert_eq!(bits(&values), bits(&base), "values at t = {t}, direction {input}");
            #[cfg(feature = "jit")]
            {
                let result_jit = crate::sim::Exec::call(&mut jit, &model, fid, t, &mut memory_jit, &mut point_jit, &mut out_jit);
                assert!(result_jit.to_bits() == result.to_bits() && bits(&memory_jit) == bits(&memory) && bits(&point_jit) == bits(&point) && bits(&out_jit) == bits(&out), "the executors differ");
            }
            let _ = (&mut point_jit, &mut memory_jit, &mut out_jit);
            let tangents: Vec<f64> = out[n_out..].iter().chain(&point[n_state..]).chain(&memory[n_slot..2 * n_slot]).copied().chain([memory[2 * n_slot + 1]]).collect();
            // central differences in that input
            let h = 1e-6;
            let moved = |sign: f64, interp: &mut Interp| {
                let (mut t, mut y, mut slots) = (t, y.to_vec(), slots0.to_vec());
                match input { 0 => t += sign * h, j if j <= n_state => y[j - 1] += sign * h, j => slots[j - 1 - n_state] += sign * h }
                run(interp, t, &y, &slots)
            };
            let (up, down) = (moved(1.0, &mut interp), moved(-1.0, &mut interp));
            for k in 0..base.len() {
                let difference = (up[k] - down[k]) / (2.0 * h);
                assert!((tangents[k] - difference).abs() <= 1e-8 * (1.0 + difference.abs()), "t = {t}: d value {k} / d input {input}: tangent {} against difference {difference}", tangents[k]);
            }
        }
    }
}
