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

#[cfg(target_arch = "x86_64")]
mod wide {
    #[target_feature(enable = "avx2")]
    pub unsafe fn stage(x: &mut [f64], y: &[f64], h: f64, c: f64, k: &[f64]) { super::stage_plain(x, y, h, c, k) }
    #[target_feature(enable = "avx2")]
    pub unsafe fn last(x: &mut [f64], y: &[f64], h: f64, k: &[f64]) { super::last_plain(x, y, h, k) }
    #[target_feature(enable = "avx2")]
    pub unsafe fn combine(y: &mut [f64], h: f64, k0: &[f64], k1: &[f64], k2: &[f64], k3: &[f64]) { super::combine_plain(y, h, k0, k1, k2, k3) }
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
