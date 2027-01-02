//! Small dense linear algebra for analyses at a steady state: a linear solve that says which
//! unknowns the equations do not determine, and the eigenvalues and eigenvectors of a real matrix.
//! Matrices are row-major, `n × n`. Meant for tens to a few hundred unknowns.

/// The unit matrix less `m` (which may have no entries: the unit matrix itself).
pub fn unit_less(n: usize, m: &[f64]) -> Vec<f64> {
    (0..n * n).map(|k| (if k / n == k % n { 1.0 } else { 0.0 }) - m.get(k).copied().unwrap_or(0.0)).collect()
}

/// The largest of `values`, zero if there are none, and not a number if one of them is not.
pub fn largest(values: impl Iterator<Item = f64>) -> f64 { values.fold(0.0, |m, v| if v > m || v.is_nan() { v } else { m }) }

/// One rounding unit of a sum of terms, relative to their magnitudes: what is left of a sum that
/// is zero in exact arithmetic is a few units of 2⁻⁵³ of the terms, so twice the spacing of 1.
const CANCELLED: f64 = 2.0 * f64::EPSILON;

/// Solve `a x = b` in place (`b` becomes `x`) by elimination with row exchanges. Returns the
/// unknowns that the equations leave free: a pivot that is no more than the rounding of the terms
/// that formed it (its own entry and every product subtracted from it) is a zero, not a value.
/// A free unknown is set to zero and its equation is not used.
pub fn solve(n: usize, a: &mut [f64], b: &mut [f64]) -> Vec<usize> {
    // the magnitudes that formed each entry
    let mut formed: Vec<f64> = a[..n * n].iter().map(|v| v.abs()).collect();
    let mut row_of: Vec<usize> = (0..n).collect();
    let mut free = Vec::new();
    let mut is_free = vec![false; n];
    // rows in use so far: row_of[..rank] are the pivot rows of the columns taken
    let mut pivots: Vec<(usize, usize)> = Vec::new();
    let mut used = 0;
    for col in 0..n {
        // the largest entry of the column among the rows not yet used, as a fraction of what formed it
        let mut best = None;
        for k in used..n {
            let r = row_of[k];
            let value = a[r * n + col].abs();
            if value > CANCELLED * formed[r * n + col] && value.is_finite() && best.is_none_or(|(_, v)| value > v) { best = Some((k, value)); }
        }
        let Some((k, _)) = best else { free.push(col); is_free[col] = true; continue; };
        row_of.swap(used, k);
        let p = row_of[used];
        let pivot = a[p * n + col];
        for k in used + 1..n {
            let r = row_of[k];
            let l = a[r * n + col] / pivot;
            a[r * n + col] = 0.0;
            if l == 0.0 { continue; }
            for j in col + 1..n {
                let product = l * a[p * n + j];
                a[r * n + j] -= product;
                formed[r * n + j] += product.abs();
            }
            b[r] -= l * b[p];
        }
        pivots.push((p, col));
        used += 1;
    }
    let mut x = vec![0.0; n];
    for &(p, col) in pivots.iter().rev() {
        let mut sum = b[p];
        for j in col + 1..n { if !is_free[j] { sum -= a[p * n + j] * x[j]; } }
        x[col] = sum / a[p * n + col];
    }
    b[..n].copy_from_slice(&x);
    free
}

/// The distance from a number to the next larger one of its size.
pub fn spacing(value: f64) -> f64 {
    let v = value.abs();
    if !v.is_finite() || v == 0.0 { return f64::MIN_POSITIVE; }
    f64::from_bits(v.to_bits() + 1) - v
}

/// A complex number as (real, imaginary).
pub type Complex = (f64, f64);

fn mul(a: Complex, b: Complex) -> Complex { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
fn sub(a: Complex, b: Complex) -> Complex { (a.0 - b.0, a.1 - b.1) }
fn div(a: Complex, b: Complex) -> Complex {
    // Smith's division: no overflow of the squares
    if b.0.abs() >= b.1.abs() {
        let r = b.1 / b.0;
        let d = b.0 + b.1 * r;
        ((a.0 + a.1 * r) / d, (a.1 - a.0 * r) / d)
    } else {
        let r = b.0 / b.1;
        let d = b.0 * r + b.1;
        ((a.0 * r + a.1) / d, (a.1 * r - a.0) / d)
    }
}
pub fn modulus(a: Complex) -> f64 { libm::hypot(a.0, a.1) }

/// The balancing diagonal of a matrix (powers of two, so the similarity `D⁻¹ A D` is exact):
/// rows and columns are brought to like sizes, which is what the accuracy of eigenvalues of a
/// matrix in mixed units depends on.
pub fn balance(n: usize, a: &[f64]) -> Vec<f64> {
    let mut m = a[..n * n].to_vec();
    let mut d = vec![1.0; n];
    loop {
        let mut done = true;
        for i in 0..n {
            let (mut c, mut r) = (0.0f64, 0.0f64);
            for j in 0..n { if j != i { c += m[j * n + i].abs(); r += m[i * n + j].abs(); } }
            if c == 0.0 || r == 0.0 || !c.is_finite() || !r.is_finite() { continue; }
            let sum = c + r;
            let mut f = 1.0f64;
            while c < r / 2.0 { f *= 2.0; c *= 4.0; }
            while c >= r * 2.0 { f /= 2.0; c /= 4.0; }
            // a factor is taken only when it lowers the sum, so the loop ends
            if c + r < sum && f != 1.0 {
                done = false;
                d[i] *= f;
                for j in 0..n { m[i * n + j] /= f; m[j * n + i] *= f; }
            }
        }
        if done { break; }
    }
    d
}

/// Reduce to upper Hessenberg form by Householder reflections, in place.
fn hessenberg(n: usize, a: &mut [f64]) {
    let mut v = vec![0.0; n];
    for k in 0..n.saturating_sub(2) {
        let mut norm = 0.0f64;
        for i in k + 1..n { norm = libm::hypot(norm, a[i * n + k]); }
        if norm == 0.0 { continue; }
        let alpha = if a[(k + 1) * n + k] > 0.0 { -norm } else { norm };
        for i in 0..n { v[i] = if i > k { a[i * n + k] } else { 0.0 }; }
        v[k + 1] -= alpha;
        let vv: f64 = v[k + 1..].iter().map(|x| x * x).sum();
        if vv == 0.0 { continue; }
        // A <- (I - 2 v vᵀ / vᵀv) A (I - 2 v vᵀ / vᵀv)
        for j in 0..n {
            let dot: f64 = (k + 1..n).map(|i| v[i] * a[i * n + j]).sum();
            let f = 2.0 * dot / vv;
            for i in k + 1..n { a[i * n + j] -= f * v[i]; }
        }
        for i in 0..n {
            let dot: f64 = (k + 1..n).map(|j| a[i * n + j] * v[j]).sum();
            let f = 2.0 * dot / vv;
            for j in k + 1..n { a[i * n + j] -= f * v[j]; }
        }
        for i in k + 2..n { a[i * n + k] = 0.0; }
    }
}

/// The eigenvalues of an upper Hessenberg matrix (destroyed) by the QR algorithm with double
/// shifts. A subdiagonal entry is zero when adding it to its two diagonal neighbours does not
/// change them. `None` when an eigenvalue does not settle.
fn hqr(n: usize, a: &mut [f64]) -> Option<Vec<Complex>> {
    let at = |i: usize, j: usize| i * n + j;
    let mut values = vec![(0.0, 0.0); n];
    let mut norm = 0.0f64;
    for i in 0..n { for j in i.saturating_sub(1)..n { norm += a[at(i, j)].abs(); } }
    let mut nn = n as isize - 1;
    let mut shift = 0.0;
    while nn >= 0 {
        let mut its = 0;
        loop {
            let top = nn as usize;
            let mut l = top;
            while l > 0 {
                let mut s = a[at(l - 1, l - 1)].abs() + a[at(l, l)].abs();
                if s == 0.0 { s = norm; }
                if s + a[at(l, l - 1)].abs() == s { a[at(l, l - 1)] = 0.0; break; }
                l -= 1;
            }
            let mut x = a[at(top, top)];
            if l == top {
                values[top] = (x + shift, 0.0);
                nn -= 1;
                break;
            }
            let mut y = a[at(top - 1, top - 1)];
            let mut w = a[at(top, top - 1)] * a[at(top - 1, top)];
            if l == top - 1 {
                let p = 0.5 * (y - x);
                let q = p * p + w;
                let z = q.abs().sqrt();
                x += shift;
                if q >= 0.0 {
                    let z = p + if p >= 0.0 { z } else { -z };
                    values[top - 1] = (x + z, 0.0);
                    values[top] = if z != 0.0 { (x - w / z, 0.0) } else { (x + z, 0.0) };
                } else {
                    values[top - 1] = (x + p, z);
                    values[top] = (x + p, -z);
                }
                nn -= 2;
                break;
            }
            // Thirty sweeps for one eigenvalue is the customary limit of this algorithm, with a
            // shift out of the ordinary at the tenth and the twentieth for a matrix that cycles.
            if its == 30 { return None; }
            if its == 10 || its == 20 {
                shift += x;
                for i in 0..=top { a[at(i, i)] -= x; }
                let s = a[at(top, top - 1)].abs() + a[at(top - 1, top - 2)].abs();
                x = 0.75 * s;
                y = x;
                w = -0.4375 * s * s;
            }
            its += 1;
            // the start of the sweep: two consecutive small subdiagonal entries
            let (mut p, mut q, mut r);
            let mut m = top - 2;
            loop {
                let z = a[at(m, m)];
                let (rr, ss) = (x - z, y - z);
                p = (rr * ss - w) / a[at(m + 1, m)] + a[at(m, m + 1)];
                q = a[at(m + 1, m + 1)] - z - rr - ss;
                r = a[at(m + 2, m + 1)];
                let s = p.abs() + q.abs() + r.abs();
                p /= s;
                q /= s;
                r /= s;
                if m == l { break; }
                let u = a[at(m, m - 1)].abs() * (q.abs() + r.abs());
                let v = p.abs() * (a[at(m - 1, m - 1)].abs() + z.abs() + a[at(m + 1, m + 1)].abs());
                if v + u == v { break; }
                m -= 1;
            }
            for i in m..top - 1 {
                a[at(i + 2, i)] = 0.0;
                if i != m { a[at(i + 2, i - 1)] = 0.0; }
            }
            for k in m..top {
                if k != m {
                    p = a[at(k, k - 1)];
                    q = a[at(k + 1, k - 1)];
                    r = if k + 1 != top { a[at(k + 2, k - 1)] } else { 0.0 };
                    x = p.abs() + q.abs() + r.abs();
                    if x != 0.0 { p /= x; q /= x; r /= x; }
                }
                let length = (p * p + q * q + r * r).sqrt();
                let s = if p >= 0.0 { length } else { -length };
                if s == 0.0 { continue; }
                if k == m { if l != m { a[at(k, k - 1)] = -a[at(k, k - 1)]; } } else { a[at(k, k - 1)] = -s * x; }
                p += s;
                x = p / s;
                y = q / s;
                let z = r / s;
                q /= p;
                r /= p;
                for j in k..=top {
                    let mut t = a[at(k, j)] + q * a[at(k + 1, j)];
                    if k + 1 != top { t += r * a[at(k + 2, j)]; a[at(k + 2, j)] -= t * z; }
                    a[at(k + 1, j)] -= t * y;
                    a[at(k, j)] -= t * x;
                }
                let last = if top < k + 3 { top } else { k + 3 };
                for i in l..=last {
                    let mut t = x * a[at(i, k)] + y * a[at(i, k + 1)];
                    if k + 1 != top { t += z * a[at(i, k + 2)]; a[at(i, k + 2)] -= t * r; }
                    a[at(i, k + 1)] -= t * q;
                    a[at(i, k)] -= t;
                }
            }
        }
    }
    Some(values)
}

/// The eigenvalues of a real matrix, largest modulus first. `None` when the iteration fails.
pub fn eigenvalues(n: usize, a: &[f64]) -> Option<Vec<Complex>> {
    let d = balance(n, a);
    let mut h: Vec<f64> = (0..n * n).map(|p| { let (i, j) = (p / n, p % n); a[p] * d[j] / d[i] }).collect();
    hessenberg(n, &mut h);
    let mut values = hqr(n, &mut h)?;
    values.sort_by(|x, y| modulus(*y).total_cmp(&modulus(*x)).then(y.0.total_cmp(&x.0)).then(y.1.total_cmp(&x.1)));
    Some(values)
}

/// An eigenvector of `a` for the eigenvalue `value` by inverse iteration: right (`a v = λ v`), or
/// left (`uᵀ a = λ uᵀ`) with `transpose`. Scaled so that its largest component is 1.
pub fn eigenvector(n: usize, a: &[f64], value: Complex, transpose: bool) -> Vec<Complex> {
    // (a − λ) by rows, exchanged as it is eliminated; a pivot that is zero is replaced by the
    // rounding of the matrix: the eigenvalue is one to that accuracy, which is all that is needed
    let norm = (0..n).map(|i| (0..n).map(|j| a[i * n + j].abs()).sum::<f64>()).fold(0.0, f64::max).max(f64::MIN_POSITIVE);
    let tiny = f64::EPSILON * norm;
    let mut m: Vec<Complex> = (0..n * n).map(|p| {
        let (i, j) = (p / n, p % n);
        let entry = if transpose { a[j * n + i] } else { a[p] };
        if i == j { (entry - value.0, -value.1) } else { (entry, 0.0) }
    }).collect();
    let mut order: Vec<usize> = (0..n).collect();
    let mut factors = vec![(0.0, 0.0); n * n];
    for col in 0..n {
        let k = (col..n).max_by(|&x, &y| modulus(m[order[x] * n + col]).total_cmp(&modulus(m[order[y] * n + col]))).unwrap();
        order.swap(col, k);
        let p = order[col];
        if modulus(m[p * n + col]) < tiny { m[p * n + col] = (tiny, 0.0); }
        for k in col + 1..n {
            let r = order[k];
            let l = div(m[r * n + col], m[p * n + col]);
            factors[r * n + col] = l;
            if l == (0.0, 0.0) { continue; }
            for j in col + 1..n { m[r * n + j] = sub(m[r * n + j], mul(l, m[p * n + j])); }
        }
    }
    let mut v = vec![(1.0, 0.0); n];
    // two solves: the first brings the vector into the eigenspace, the second cleans it
    for _ in 0..2 {
        let mut b: Vec<Complex> = (0..n).map(|k| v[order[k]]).collect();
        for col in 0..n { for k in col + 1..n { let l = factors[order[k] * n + col]; b[k] = sub(b[k], mul(l, b[col])); } }
        for col in (0..n).rev() {
            let mut sum = b[col];
            for j in col + 1..n { sum = sub(sum, mul(m[order[col] * n + j], v[j])); }
            v[col] = div(sum, m[order[col] * n + col]);
        }
        let largest = v.iter().copied().max_by(|x, y| modulus(*x).total_cmp(&modulus(*y))).unwrap_or((1.0, 0.0));
        if largest != (0.0, 0.0) && modulus(largest).is_finite() { for value in v.iter_mut() { *value = div(*value, largest); } }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_finds_the_free_unknown() {
        // the third equation is the sum of the first two; the third column is theirs too
        let mut a = vec![2.0, 1.0, 3.0, 1.0, 3.0, 4.0, 3.0, 4.0, 7.0];
        let mut b = vec![3.0, 4.0, 7.0];
        let free = solve(3, &mut a, &mut b);
        assert_eq!(free, vec![2]);
        assert!((b[0] - 1.0).abs() < 1e-15 && (b[1] - 1.0).abs() < 1e-15 && b[2] == 0.0, "{b:?}");
        // a pivot of 1e-15 beside entries of 1e9 is a value when nothing cancelled to make it
        let mut a = vec![1e-15, 0.0, 0.0, 1e9];
        let mut b = vec![2e-15, 1e9];
        assert!(solve(2, &mut a, &mut b).is_empty());
        assert_eq!(b, vec![2.0, 1.0]);
        // an equation that says nothing: one unknown is free, the last without a pivot
        let mut a = vec![0.0, 0.0, 1.0, 1.0];
        let mut b = vec![0.0, 2.0];
        assert_eq!(solve(2, &mut a, &mut b), vec![1]);
        assert_eq!(b, vec![2.0, 0.0]);
    }

    #[test]
    fn eigenvalues_of_known_matrices() {
        // companion matrix of (x - 1)(x - 2)(x - 3)(x² + 4x + 13): roots 1, 2, 3, -2 ± 3i
        // coefficients of x⁵ + c4 x⁴ + ... : expand
        let roots: [Complex; 5] = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (-2.0, 3.0), (-2.0, -3.0)];
        let mut poly: Vec<Complex> = vec![(1.0, 0.0)];
        for r in roots {
            let mut next = vec![(0.0, 0.0); poly.len() + 1];
            for (k, c) in poly.iter().enumerate() {
                next[k + 1] = (next[k + 1].0 + c.0, next[k + 1].1 + c.1);
                let t = mul(*c, r);
                next[k] = sub(next[k], t);
            }
            poly = next;
        }
        let n = 5;
        let mut a = vec![0.0; n * n];
        for j in 0..n { a[j] = -poly[n - 1 - j].0; }
        for i in 1..n { a[i * n + i - 1] = 1.0; }
        let values = eigenvalues(n, &a).unwrap();
        for r in roots {
            let nearest = values.iter().map(|v| modulus(sub(*v, r))).fold(f64::INFINITY, f64::min);
            assert!(nearest < 1e-12, "root {r:?}: nearest eigenvalue is {nearest} away ({values:?})");
        }
        // badly scaled: a similarity of diag(1, 2, 3) with an upper part, in mixed units
        let s = [1e6, 1.0, 1e-6];
        let t = [1.0, 5.0, 7.0, 0.0, 2.0, 9.0, 0.0, 0.0, 3.0];
        let a: Vec<f64> = (0..9).map(|p| t[p] * s[p / 3] / s[p % 3]).collect();
        let values = eigenvalues(3, &a).unwrap();
        for (value, want) in values.iter().zip([3.0, 2.0, 1.0]) { assert!((value.0 - want).abs() < 1e-13 && value.1 == 0.0, "{values:?}"); }
    }

    #[test]
    fn eigenvectors_satisfy_their_equation() {
        let n = 4;
        let a: Vec<f64> = vec![0.2, -0.9, 0.1, 0.0, 0.9, 0.2, 0.0, 0.3, 0.0, 0.1, 0.5, 0.2, 0.3, 0.0, -0.2, -0.4];
        let values = eigenvalues(n, &a).unwrap();
        for &value in &values {
            let v = eigenvector(n, &a, value, false);
            let u = eigenvector(n, &a, value, true);
            for i in 0..n {
                let mut sum = (0.0, 0.0);
                let mut left = (0.0, 0.0);
                for j in 0..n {
                    sum = (sum.0 + a[i * n + j] * v[j].0, sum.1 + a[i * n + j] * v[j].1);
                    left = (left.0 + a[j * n + i] * u[j].0, left.1 + a[j * n + i] * u[j].1);
                }
                assert!(modulus(sub(sum, mul(value, v[i]))) < 1e-13, "right vector of {value:?}");
                assert!(modulus(sub(left, mul(value, u[i]))) < 1e-13, "left vector of {value:?}");
            }
        }
    }
}
