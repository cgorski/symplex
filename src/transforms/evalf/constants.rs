//! The Euler–Mascheroni constant `γ` and Catalan's constant `G` at arbitrary
//! precision (part of [`evalf`](super)), each with a proved error bound.
//!
//! # What "proved" rests on
//!
//! A derivation a reader can check, not a machine-checked proof.  It assumes
//! of astro-float that `+ − · / √` are correctly rounded (a relative error
//! of at most `u = 2^(−wp)` at `wp` bits) and that `ln` and `π` are within
//! two units in the last place (`4u`), as `accuracy::ulp2` does.  The bounds
//! are evaluated in integers.
//!
//! # `γ` ([`arb_euler_gamma`])
//!
//! With `b_k = (n^k/k!)²` and `h_k = H_k − ln n`, algorithm B1 of Brent and
//! McMillan ("Some new algorithms for high-precision computation of Euler's
//! constant", Math. Comp. 34 (1980)) is
//!
//! ```text
//! U/V = γ + K₀(2n)/I₀(2n),      U = Σ b_k·h_k,   V = Σ b_k = I₀(2n)
//! ```
//!
//! **The identity's error.**  `0 < K₀(x) < e^(−x)·√(π/(2x))` for `x > 0` and
//! `I₀(x) > e^x/√(2πx)` for `x ≥ 5` (Brent and Johansson, "A bound for the
//! error term in the Brent–McMillan algorithm", Math. Comp. 84 (2015), (8)
//! and (9)), so `0 < U/V − γ < π·e^(−4n)`; here `x = 2n ≥ 32`.  (The paper
//! states (9) for every `x > 0`, but it fails below `x = 0.258`.  From 5 on
//! it follows from the paper's Lemma 1 with `m = 2`: `I₀(x)·√(2πx)·e^(−x) ≥ 1
//! + 1/(8x) − 4/(ex)² − e^(−2x) > 1`.)  (Their Theorem 1, `24·e^(−8n)`, is about
//! algorithm B3, which subtracts an expansion of `K₀/I₀`; it is not used.)
//! [`brent_mcmillan_lg_n`] takes `n = 2^p` with `4n ≥ 2·wp·ln 2`, compared in
//! integers: the error is below `π·2^(−2wp)`.
//!
//! **The terms left out.**  The loop stops at the first `N` with `b_N` and
//! `|b_N·h_N|` below `2^(9−wp)`.  `b_k` rises to `k = n` and falls after it,
//! and `b_(2n) ≥ (e/2)^(4n)/(2e²n) > 1` for `n ≥ 8` (`k! ≤ e·k^(k+½)·e^(−k)`;
//! here `n ≥ 16`), so `b_k ≥ 1` up to `2n` and `N > 2n`.  Beyond `2n` the
//! ratio of consecutive `b_k` is below `¼` and that of `b_k·h_k` below `0.27`
//! (`h_k > ln 2`), so what is left out is below `0.4·2^(9−wp)` in `U` and in
//! `V`; divided by `V > 2^wp/(2√(πn))` it is below `2^(−2wp)·2^10·√(πn)`.
//!
//! **The rounding.**  `n²` is a power of two and `k²` is exact, so `b_k`
//! takes one rounding per step and is within `k·u` of itself.  The computed
//! `h_k` (the computed `b_k·h_k` over the exact `b_k`) obeys `h_k = ((1 +
//! δ₁)·h_(k−1) + (1 + k·δ)/k)(1 + δ₂)(1 + δ₃)`; with `M = ln n + 2 ≥ |h_k|`
//! (true while `N ≤ e·n²`: `N ≤ 10·wp`, `n ≥ 0.346·wp`, `wp ≥ 31`) its error
//! grows by at most `(3.01·M + 1.01)·u` per step from `5.01·u·ln n` (`ln n =
//! p·ln 2`).  Each partial sum of `U` is at most `M·V`, each of `V` at most
//! `V`.  Together, with `|U/V| < 0.6`,
//!
//! ```text
//! error of U/V < u·N·(4.2·ln n + 11.5) < u·N·(4p + 12)
//! ```
//!
//! [`euler_gamma_guard`] takes the guard bits `g` such that this is at most
//! `2^(−prec−4)` for the largest `N` the loop allows, `10·wp` (30 bits up to
//! 93,000 bits of precision).
//!
//! **Together** the value is within `½ + 2⁻³` units in the last place.
//!
//! # `G` ([`arb_catalan`])
//!
//! ```text
//! G = (π/8)·ln(2 + √3) + (3/8)·Σ_{n≥0} t_n,     t_n = 1/((2n+1)²·C(2n, n))
//! ```
//!
//! (Ramanujan).  Proof: `arcsin x/√(1 − x²) = Σ (2x)^(2n+1)/(2(2n+1)·C(2n,
//! n))` (both sides solve `(1 − x²)y′ = 1 + xy`, `y(0) = 0`) divided by `x` and integrated over
//! `[0, ½]` gives `½·Σ t_n = ∫_0^(π/6) θ/sin θ dθ`; by parts that is
//! `−(π/6)·ln(2 + √3) − 2·∫_0^(π/12) ln tan φ dφ`; and `−∫_0^x ln tan φ dφ =
//! Σ_{m odd} sin(2mx)/m²`, whose value at `π/12` is `½·G + (3/2)·G/9 = ⅔·G`
//! (`sin(mπ/6)` is `½·χ₄(m)`, plus `(3/2)·χ₄(m/3)` where `3 | m`).
//!
//! **The terms left out.**  `t_(n+1)/t_n = (2n+1)(2n+2)/(4(2n+3)²) < ¼`: the
//! tail after a term `t` is below `t/3`, and the loop stops at a term below
//! `2^(−wp)` of the sum, or after `wp/2 + 64` terms (`t_n ≤ 4^(−n)`).
//!
//! **The rounding.**  `1/C(2n, n)` takes two roundings per step, the term one
//! more, and each of the `N` partial sums (all terms are positive) one: the
//! sum is within `(1.01·N + 4)·u`; the first summand is within `10.2·u`.
//! With the values `0.518` and `0.399` of the two summands, the error is
//! below `u·(N/2 + 8) ≤ u·(wp/4 + 40)`, at most `2^(−prec−4)` with the guard
//! bits of [`catalan_guard`].
//!
//! **Together** the value is within `½ + 2⁻³` units in the last place.

use super::*;

// ═══════════════════════════════════════════════════════════════════════════
// Euler-Mascheroni constant at arbitrary precision (Brent-McMillan B1)
// ═══════════════════════════════════════════════════════════════════════════

/// The most terms the Brent–McMillan sum takes at `wp` bits before it
/// refuses (it needs about `2.5·wp`: `b_k < 2^(−wp)` from `k ≈ 3.6·n` on).
fn euler_gamma_max_terms(wp: usize) -> u64 {
    10 * wp as u64
}

/// `p` for the parameter `n = 2^p` at `wp` bits: twice the smallest power of
/// two with `4n ≥ wp·ln 2`, so `e^(−4n) ≤ 2^(−2wp)`.
fn brent_mcmillan_lg_n(wp: usize) -> u32 {
    // ln 2 < 0.693147181.
    let needed = 693_147_181 * wp as u128;
    let mut p = 0;
    while (4_000_000_000u128 << p) < needed {
        p += 1;
    }
    p + 1
}

/// The guard bits of [`arb_euler_gamma`]: at least 30, and enough for the
/// rounding bound `N·(4p + 12)·2^(−wp) ≤ 2^(−prec−4)` of the module
/// documentation at the largest number of terms.
fn euler_gamma_guard(prec: usize) -> usize {
    let mut guard = 30;
    loop {
        let wp = prec.saturating_add(guard);
        let units =
            u128::from(euler_gamma_max_terms(wp)) * u128::from(4 * brent_mcmillan_lg_n(wp) + 12);
        if units <= 1u128 << (guard - 4) {
            return guard;
        }
        guard += 1;
    }
}

/// `U = Σ b_k·(H_k − ln n)` and `V = Σ b_k`, `b_k = (n^k/k!)²`, `n = 2^p`, at
/// `wp` bits: the terms up to the first `k ≥ 1` for which `last(k, b_k·h_k,
/// b_k)` holds.
fn brent_mcmillan(
    p: u32,
    wp: usize,
    last: impl Fn(u64, &BigFloat, &BigFloat) -> bool,
    w: &mut Wp<'_>,
) -> Result<(BigFloat, BigFloat), SymplexError> {
    // (Small integers at 64 bits: astro-float builds an `i128` only at 128
    // bits or more, an `i32` at 32; up to 0.61 `γ` below 98 bits was NaN.)
    let ln2 = BigFloat::from_u64(2, 64).ln(wp, RM, w.cc);

    // A = U = −p·ln 2 = −ln n,  B = V = 1.
    let mut a = BigFloat::from_u64(u64::from(p), 64).mul(&ln2, wp, RM).neg();
    let mut u = a.clone();
    let mut b = BigFloat::from_u64(1, 64);
    let mut v = b.clone();

    let n = BigFloat::from_u64(1u64 << p, 64);
    let n_sq = n.mul(&n, 64, RM);

    let mut k: u64 = 1;
    loop {
        let k_bf = BigFloat::from_u64(k, 64);
        let k_sq = k_bf.mul(&k_bf, 128, RM);

        // B = B · n² / k²
        b = b.mul(&n_sq, wp, RM).div(&k_sq, wp, RM);

        // A = (A · n² / k + B) / k
        a = a.mul(&n_sq, wp, RM).div(&k_bf, wp, RM);
        a = a.add(&b, wp, RM).div(&k_bf, wp, RM);

        u = u.add(&a, wp, RM);
        v = v.add(&b, wp, RM);

        if last(k, &a, &b) {
            tracing::trace!(k, "arb_euler_gamma: converged");
            return Ok((u, v));
        }

        k += 1;
        if k > euler_gamma_max_terms(wp) {
            return Err(SymplexError::ComputationFailed {
                operation: "euler_gamma",
                reason: "Brent-McMillan did not converge".into(),
            });
        }
    }
}

/// Compute the Euler-Mascheroni constant γ at `prec` bits of precision
/// using the Brent-McMillan B1 algorithm.
///
/// It uses an identity between modified Bessel functions, summed term by
/// term with a convergence rate of O(e^{-4n}) where n = 2^p.
///
/// Reference: Brent & McMillan (1980), mpmath `euler_fixed`.
///
/// Bound: proved, `½ + 2⁻³` units in the last place at every precision
/// (Brent and Johansson 2015, (8) and (9), and the rounding of the sum; the
/// module documentation).
pub(super) fn arb_euler_gamma(w: &mut Wp<'_>) -> Result<BigFloat, SymplexError> {
    let prec = w.bits();
    let wp = prec + euler_gamma_guard(prec);
    let small = |x: &BigFloat| x.exponent().is_none_or(|e| i64::from(e) < 10 - wp as i64);
    let (u, v) = brent_mcmillan(
        brent_mcmillan_lg_n(wp),
        wp,
        |_, a, b| small(a) && small(b),
        w,
    )?;
    // γ = U / V
    Ok(u.div(&v, prec, RM))
}

// ═══════════════════════════════════════════════════════════════════════════
// Catalan's constant
// ═══════════════════════════════════════════════════════════════════════════

/// The guard bits of [`arb_catalan`]: `(wp/4 + 40)·2^(−wp) ≤ 2^(−prec−4)`
/// (32 below `2²⁸` bits, the length of `prec` and 4 more beyond).
fn catalan_guard(prec: usize) -> usize {
    let length = (usize::BITS - prec.leading_zeros()) as usize;
    (length + 4).max(32)
}

/// `Σ 1/((2n+1)²·C(2n, n))` at `wp` bits: the terms up to the first `n` for
/// which `last(n, term, sum)` holds, at most `wp/2 + 64`.
fn catalan_sum(wp: usize, last: impl Fn(u64, &BigFloat, &BigFloat) -> bool) -> BigFloat {
    // b_n = 1/C(2n,n), b_{n+1} = b_n·(n+1)/(2(2n+1)).
    let mut b = BigFloat::from_u64(1, 64);
    let mut sum = BigFloat::new(wp);
    for n in 0..(wp as u64 / 2 + 64) {
        let odd = BigFloat::from_u64(2 * n + 1, 64);
        let term = b.div(&odd.mul(&odd, 128, RM), wp, RM);
        sum = sum.add(&term, wp, RM);
        if last(n, &term, &sum) {
            break;
        }
        b = b.mul(&BigFloat::from_u64(n + 1, 64), wp, RM).div(
            &BigFloat::from_u64(2 * (2 * n + 1), 64),
            wp,
            RM,
        );
    }
    sum
}

/// Catalan's constant `G` at `prec` bits via Ramanujan's formula
///
/// ```text
/// G = (π/8)·ln(2 + √3) + (3/8)·Σ_{n≥0} 1 / ((2n+1)² · C(2n, n))
/// ```
///
/// The series gains ~2 bits per term (`1/C(2n,n) ~ 4^{-n}`), so about
/// `prec/2` terms are needed; every term is positive (no cancellation).
///
/// Bound: proved, `½ + 2⁻³` units in the last place at every precision (the
/// ratio of the terms and the rounding of the sum; the module
/// documentation).
pub(super) fn arb_catalan(w: &mut Wp<'_>) -> Result<BigFloat, SymplexError> {
    let prec = w.bits();
    let wp = prec + catalan_guard(prec);
    let two = BigFloat::from_u64(2, 64);
    let three = BigFloat::from_u64(3, 64);
    let eight = BigFloat::from_u64(8, 64);

    // (π/8)·ln(2 + √3)
    let sqrt3 = three.sqrt(wp, RM);
    let ln_term = two.add(&sqrt3, wp, RM).ln(wp, RM, w.cc);
    let pi = w.cc.pi(wp, RM).clone();
    let first = pi.div(&eight, wp, RM).mul(&ln_term, wp, RM);

    let sum = catalan_sum(wp, |_, term, sum| {
        matches!((term.exponent(), sum.exponent()),
            (Some(t), Some(s)) if i64::from(s) - i64::from(t) > wp as i64)
    });
    let second = three.div(&eight, wp, RM).mul(&sum, wp, RM);
    let mut g = first.add(&second, wp, RM);
    g.set_precision(prec, RM)
        .map_err(|e| SymplexError::ComputationFailed {
            operation: "catalan",
            reason: format!("precision adjustment failed: {e:?}"),
        })?;
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `γ` and `G`, mpmath 1.3 at 120 digits: `mp.dps = 120; +euler`,
    /// `+catalan`.
    const EULER_GAMMA: &str = "0.577215664901532860606512090082402431042159335939923598805767234884867726777664670936947063291746749514631447249807082481";
    const CATALAN: &str = "0.915965594177219015054603514932384110774149374281672134266498119621763019776254769479356512926115106248574422619196199579";

    fn parsed(s: &str, cc: &mut Consts) -> BigFloat {
        BigFloat::parse(s, astro_float::Radix::Dec, 448, RM, cc)
    }

    /// `log₂` of the distance of `x` from `y` (`−∞` when they are equal).
    fn lg_distance(x: &BigFloat, y: &BigFloat) -> f64 {
        accuracy::part_lg(&x.sub(y, 512, RM))
    }

    /// Both constants are within `½ + 2⁻³` units in the last place (both lie
    /// in `[½, 1)`: `0.625·2^(−prec)`) at every precision from one bit on.
    /// Up to 0.61 `γ` was NaN below 98 bits and `G` below 96 (`from_i128` at
    /// fewer than 128 bits); no evaluation asks for so few.
    ///
    /// Oracle: mpmath (the constants above).
    #[test]
    fn the_constants_are_within_their_bound() {
        let Ok(mut cc) = Consts::new() else {
            return;
        };
        let (gamma, catalan) = (parsed(EULER_GAMMA, &mut cc), parsed(CATALAN, &mut cc));
        for prec in 1..=384usize {
            // `log₂ 0.625`, and the error of the reference.
            let bound = -0.678 - prec as f64;
            let g = arb_euler_gamma(&mut Wp::new(prec, &mut cc)).unwrap();
            assert!(lg_distance(&g, &gamma) <= bound, "γ at {prec} bits: {g}");
            let c = arb_catalan(&mut Wp::new(prec, &mut cc)).unwrap();
            assert!(lg_distance(&c, &catalan) <= bound, "G at {prec} bits: {c}");
        }
    }

    /// The theorem, from both sides: with a parameter `n` that is too small
    /// for the precision, `U/V − γ = K₀(2n)/I₀(2n)` lies between `2·e^(−4n)`
    /// and the bound `π·e^(−4n)`; and with the sum cut at `n` terms (its
    /// largest term) the value is far outside its bound.
    ///
    /// Oracle: mpmath, `besselk(0, 2*n)/besseli(0, 2*n)*exp(4*n)` is `2.95`,
    /// `3.04`, `3.09` at `n = 2`, `4`, `8` (rising to `π`).
    #[test]
    fn a_wrong_parameter_or_term_count_of_brent_mcmillan_is_outside_the_bound() {
        let Ok(mut cc) = Consts::new() else {
            return;
        };
        let gamma = parsed(EULER_GAMMA, &mut cc);
        let prec = 256usize;
        let wp = prec + euler_gamma_guard(prec);
        let mut w = Wp::new(prec, &mut cc);
        let small = |x: &BigFloat| x.exponent().is_some_and(|e| i64::from(e) < 10 - wp as i64);
        for p in 1..=4u32 {
            let (u, v) = brent_mcmillan(p, wp, |_, a, b| small(a) && small(b), &mut w).unwrap();
            let lg = lg_distance(&u.div(&v, wp, RM), &gamma);
            let e4n = -f64::from(4u32 << p) * std::f64::consts::LOG2_E;
            assert!(lg > e4n + 1.0, "n = 2^{p}: {lg}");
            assert!(lg < e4n + std::f64::consts::PI.log2(), "n = 2^{p}: {lg}");
            assert!(lg > -0.678 - prec as f64, "n = 2^{p}: {lg}");
        }
        let p = brent_mcmillan_lg_n(wp);
        let (u, v) = brent_mcmillan(p, wp, |k, _, _| k == 1 << p, &mut w).unwrap();
        assert!(lg_distance(&u.div(&v, wp, RM), &gamma) > -20.0);
    }

    /// Catalan's series cut one term early or more is off by at least the
    /// first term left out and at most `4/3` of it, which is outside the
    /// bound of the value.
    ///
    /// Oracle: the sum with all its terms (checked against mpmath above).
    #[test]
    fn a_wrong_term_count_of_the_catalan_series_is_outside_the_bound() {
        let wp = 288usize;
        let full = catalan_sum(wp, |_, _, _| false);
        for cut in [0u64, 1, 5, 20, 60, 120] {
            let short = catalan_sum(wp, |n, _, _| n == cut);
            let kept_one_more = catalan_sum(wp, |n, _, _| n == cut + 1);
            let first_left_out = accuracy::part_lg(&kept_one_more.sub(&short, wp, RM));
            let off = lg_distance(&full, &short);
            assert!(off >= first_left_out - 1e-6, "{cut} terms: {off}");
            assert!(
                off <= first_left_out + (4.0f64 / 3.0).log2() + 1e-6,
                "{cut} terms: {off}"
            );
            assert!(off > -256.0, "{cut} terms: {off}");
        }
    }

    /// The guard bits satisfy the inequalities they are chosen by, beyond
    /// every precision an evaluation reaches, and are 30 and 32 (what they
    /// were up to 0.61) at the ordinary ones.
    #[test]
    fn the_guard_bits_cover_the_rounding() {
        for prec in [
            1usize,
            98,
            128,
            4096,
            50_000,
            93_000,
            100_000,
            1 << 24,
            1 << 31,
        ] {
            let g = euler_gamma_guard(prec);
            let wp = prec + g;
            let p = brent_mcmillan_lg_n(wp);
            // `4n ≥ 2·wp·ln 2`, and not more than twice that.
            let four_n = (4u128 << p) as f64;
            let two_wp_ln2 = 2.0 * wp as f64 * std::f64::consts::LN_2;
            assert!(four_n >= two_wp_ln2 && four_n < 2.0 * two_wp_ln2 + 8.0);
            let units = 10.0 * wp as f64 * f64::from(4 * p + 12);
            assert!(units.log2() <= g as f64 - 4.0, "{prec}: {g}");
            assert_eq!(g == 30, prec <= 93_000, "{prec}: {g}");
            let g = catalan_guard(prec);
            assert!(((prec + g) as f64 / 4.0 + 40.0).log2() <= g as f64 - 4.0);
            assert_eq!(g == 32, prec < 1 << 28, "{prec}: {g}");
        }
    }
}
