//! The vector arithmetic of a Runge–Kutta step, written so the compiler can use vector
//! instructions: every element is computed by the same operations in the same order as the plain
//! loops, so results are bit-identical.

/// x = y + h * (c * k), element by element.
#[inline(always)]
fn stage_plain(x: &mut [f64], y: &[f64], h: f64, c: f64, k: &[f64]) {
    let n = x.len();
    let (y, k) = (&y[..n], &k[..n]);
    for i in 0..n { x[i] = y[i] + h * (c * k[i]); }
}

/// x = y + h * k, element by element.
#[inline(always)]
fn last_plain(x: &mut [f64], y: &[f64], h: f64, k: &[f64]) {
    let n = x.len();
    let (y, k) = (&y[..n], &k[..n]);
    for i in 0..n { x[i] = y[i] + h * k[i]; }
}

/// y += (h / 6) * (k0 + 2 k1 + 2 k2 + k3), element by element.
#[inline(always)]
fn combine_plain(y: &mut [f64], h: f64, k0: &[f64], k1: &[f64], k2: &[f64], k3: &[f64]) {
    let n = y.len();
    let (k0, k1, k2, k3) = (&k0[..n], &k1[..n], &k2[..n], &k3[..n]);
    let sixth = h / 6.0;
    for i in 0..n { y[i] += sixth * (k0[i] + 2.0 * k1[i] + 2.0 * k2[i] + k3[i]); }
}

/// x = y + h * (a[0] k[0] + a[1] k[1] + ...), the sum from the left, element by element: a stage of an
/// embedded pair (`sim::adaptive`).
#[inline(always)]
fn sum_plain<const M: usize>(x: &mut [f64], y: &[f64], h: f64, a: [f64; M], k: [&[f64]; M]) {
    let n = x.len();
    let (y, k) = (&y[..n], k.map(|k| &k[..n]));
    for i in 0..n {
        let mut s = a[0] * k[0][i];
        for j in 1..M { s += a[j] * k[j][i]; }
        x[i] = y[i] + h * s;
    }
}

/// The largest of |h (e[0] k[0] + ...)| / (atol + rtol max(|y|, |y1|)) over the elements, as `std::max` takes it:
/// the error ratio of an embedded pair's step.
#[inline(always)]
fn error_plain<const M: usize>(y: &[f64], y1: &[f64], h: f64, e: [f64; M], k: [&[f64]; M], atol: f64, rtol: f64) -> f64 {
    let n = y.len();
    let (y1, k) = (&y1[..n], k.map(|k| &k[..n]));
    let max = |a: f64, b: f64| if a < b { b } else { a };
    let mut error = 0.0;
    for i in 0..n {
        let mut s = e[0] * k[0][i];
        for j in 1..M { s += e[j] * k[j][i]; }
        error = max(error, (h * s).abs() / (atol + rtol * max(y[i].abs(), y1[i].abs())));
    }
    error
}

#[cfg(target_arch = "x86_64")]
mod wide {
    #[target_feature(enable = "avx2")]
    pub unsafe fn stage(x: &mut [f64], y: &[f64], h: f64, c: f64, k: &[f64]) { super::stage_plain(x, y, h, c, k) }
    #[target_feature(enable = "avx2")]
    pub unsafe fn last(x: &mut [f64], y: &[f64], h: f64, k: &[f64]) { super::last_plain(x, y, h, k) }
    #[target_feature(enable = "avx2")]
    pub unsafe fn combine(y: &mut [f64], h: f64, k0: &[f64], k1: &[f64], k2: &[f64], k3: &[f64]) { super::combine_plain(y, h, k0, k1, k2, k3) }
    #[target_feature(enable = "avx2")]
    pub unsafe fn sum<const M: usize>(x: &mut [f64], y: &[f64], h: f64, a: [f64; M], k: [&[f64]; M]) { super::sum_plain(x, y, h, a, k) }
}

/// Whether the wider vector instructions are available; ask once and pass the answer along.
pub fn wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    { std::is_x86_feature_detected!("avx2") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn stage(wide: bool, x: &mut [f64], y: &[f64], h: f64, c: f64, k: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if wide { return unsafe { wide::stage(x, y, h, c, k) }; }
    let _ = wide;
    stage_plain(x, y, h, c, k)
}

#[inline]
pub fn last(wide: bool, x: &mut [f64], y: &[f64], h: f64, k: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if wide { return unsafe { wide::last(x, y, h, k) }; }
    let _ = wide;
    last_plain(x, y, h, k)
}

#[inline]
pub fn combine(wide: bool, y: &mut [f64], h: f64, k0: &[f64], k1: &[f64], k2: &[f64], k3: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if wide { return unsafe { wide::combine(y, h, k0, k1, k2, k3) }; }
    let _ = wide;
    combine_plain(y, h, k0, k1, k2, k3)
}

#[inline]
pub fn sum<const M: usize>(wide: bool, x: &mut [f64], y: &[f64], h: f64, a: [f64; M], k: [&[f64]; M]) {
    #[cfg(target_arch = "x86_64")]
    if wide { return unsafe { wide::sum(x, y, h, a, k) }; }
    let _ = wide;
    sum_plain(x, y, h, a, k)
}

#[inline]
pub fn error<const M: usize>(y: &[f64], y1: &[f64], h: f64, e: [f64; M], k: [&[f64]; M], atol: f64, rtol: f64) -> f64 { error_plain(y, y1, h, e, k, atol, rtol) }

#[cfg(test)]
mod tests {
    use super::*;

    /// Every element, of vectors of every length up to a few vector widths, is what the formula
    /// says, operation for operation, on both paths: with and without the wide instructions.
    #[test]
    fn both_paths_are_the_formulas() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            // magnitudes across many binades, both signs
            let value = (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            value * [1e-9, 1e-3, 1.0, 7.0, 1e6][(seed % 5) as usize]
        };
        for n in 0..=17 {
            let mut vector = |_: usize| -> Vec<f64> { (0..n).map(|_| next()).collect() };
            let (y, k0, k1, k2, k3) = (vector(0), vector(1), vector(2), vector(3), vector(4));
            let h = 2.5e-5 * (1.0 + n as f64 / 7.0);
            for wide in [false, super::wide()] {
                let mut x = vec![0.0; n];
                stage(wide, &mut x, &y, h, 0.5, &k0);
                for i in 0..n { assert_eq!(x[i].to_bits(), (y[i] + h * (0.5 * k0[i])).to_bits(), "a stage, element {i} of {n}, wide {wide}"); }
                stage(wide, &mut x, &y, h, 1.0 / 3.0, &k0);
                for i in 0..n { assert_eq!(x[i].to_bits(), (y[i] + h * (1.0 / 3.0 * k0[i])).to_bits(), "a stage at a third, element {i} of {n}, wide {wide}"); }
                last(wide, &mut x, &y, h, &k2);
                for i in 0..n { assert_eq!(x[i].to_bits(), (y[i] + h * k2[i]).to_bits(), "the last stage, element {i} of {n}, wide {wide}"); }
                sum(wide, &mut x, &y, h, [0.9777777777777777, -3.7333333333333334, 3.5555555555555554], [&k0, &k1, &k2]);
                for i in 0..n { assert_eq!(x[i].to_bits(), (y[i] + h * (0.9777777777777777 * k0[i] + -3.7333333333333334 * k1[i] + 3.5555555555555554 * k2[i])).to_bits(), "a sum, element {i} of {n}, wide {wide}"); }
                let mut end = y.clone();
                combine(wide, &mut end, h, &k0, &k1, &k2, &k3);
                for i in 0..n {
                    let expected = y[i] + h / 6.0 * (k0[i] + 2.0 * k1[i] + 2.0 * k2[i] + k3[i]);
                    assert_eq!(end[i].to_bits(), expected.to_bits(), "the step, element {i} of {n}, wide {wide}");
                }
            }
        }
    }
}
