//! Trigonometric / exponential / logarithmic integrals (part of [`evalf`](super)).
//!
//! # The error of `Si` and `Ci` ([`arb_si_ci`])
//!
//! A derivation a reader can check, not a machine-checked proof.  It assumes
//! of astro-float that `+ − · /` are correctly rounded (`u = 2^(−wp)`
//! relative) and `π`, `ln`, `sin`, `cos` within two units in the last place
//! (`4u`), as `accuracy::ulp2` does; `γ` is within `1.3u` (`constants.rs`).
//! `x > 0` has at most `prec` bits, `wp₀ = prec + 32`.
//!
//! **Far out** (`x > wp₀·ln 2 > 22`; `t_k = (2k)!/x^(2k)`).  `f = (1/x)·Σ (−1)^k
//! t_k` and `g = (1/x²)·Σ (−1)^k (2k + 1)·t_k`, each ended before its `n`-th
//! term, leave out at most that term (DLMF 6.12(ii), real `x > 0`).  The loop
//! ends in one of two ways, always with `2n < x + 3`:
//!
//! * before the first term that grows: `N = 2n` lies in `(x, x + 3)`, and
//!   Stirling's bound gives `t_n ≤ √(2πN)·e^(1/(12N) + 9/x)·e^(−x) <
//!   1.6·√(2π(x + 3))·2^(−wp₀)`;
//! * after a term below `u` of the sum: the next one is at most `1.25` times
//!   it (`t_k ≤ t_(k−1)` means `2k(2k − 1) ≤ x²`).
//!
//! (The `2·wp₀ + 100` terms are never used up: beyond `x = 2·wp₀` the terms
//! are below `u` before `k = wp₀`.)  With `T` the larger of the two bounds, `f`
//! and `g` together miss at most `2.4·T/x`, below `2.1u`.  Each `t_k` is within
//! `5.1k·u` of itself, each partial sum is at most 1, so `f` and `g` are
//! within `(n + 4)·u` and `(n + 5)·u`.  Hence
//!
//! * `Si = π/2 − f·cos x − g·sin x` is within `13u` (`6.3u` of it from `π/2`);
//!   from `x = 2^(wp₀+2)` on `±π/2` alone is, since `f + g < 1.01/x`;
//! * `Ci = f·sin x − g·cos x` is within `(2·wp₀ + 114)·(f + g)·u + 2.4·T/x`: less
//!   than the charge, `2⁷·(2·wp₀ + 103)·(f + g)·u`, by a factor above 100.
//!
//! **The power series** (at `wp ≥ wp₀ + x·log₂e + 32`; `N ≤ 1.5x + wp + 40`
//! terms).  The `k`-th term is within `(3k + 1.1)·u` of itself.  The terms rise
//! to one peak and fall after it; before the peak none is below the first, and
//! the sum of all is at most `sinh x < 2^(wp−64)`, so the loop cannot end before
//! the peak, and after it an alternating sum leaves out less than its last
//! term, `u` of the sum.  (It ends: term `N` is below `2^(−2wp)` of the first.)
//!
//! * `Si`: the terms sum to `Shi x`, at most `1.12·Si x` up to `x = 1` and at most
//!   `½·e^x` with `Si x > 0.94` beyond; the error is below `1.2·(4N +
//!   2)·2^(−wp₀−32)` of the value.
//! * `Ci = γ + ln x − Cin x`: the error of the sum is the first charge
//!   ([`Summed`]: `3k + 1.1 < 100(k + 1)`), and that of the three summands and
//!   the part left out the second.  (`Cin x = ∫₀ˣ (1 − cos t)/t dt` rises from
//!   0: the sum the stopping rule compares with has no zero.)
//!
//! **Together** `Si` is within `½ + 2⁻⁸` units in the last place of `prec` bits
//! up to `10⁶` bits, and `Ci` within half a unit and what is charged.

use super::*;

// ═══════════════════════════════════════════════════════════════════════════
// Trigonometric / exponential / logarithmic integrals
// ═══════════════════════════════════════════════════════════════════════════

/// Number of guard bits needed to absorb the cancellation in an
/// alternating power series whose largest term is `~e^{|x|}`.
///
/// Saturating: `as usize` takes a huge or infinite `|x|·log₂e` to
/// `usize::MAX`, and the sum must stay there for the callers' cap to refuse
/// it.  Up to 0.46 the `+ 32` overflowed: a panic with overflow checks (the
/// CI fuzz builds: `besselj` of an argument near `2¹⁰⁰⁰` that the Hankel
/// expansion declined, met by `fuzz_roundtrip`), and in release builds a
/// wrap to 31 guard bits for a series that needed `10³⁰⁰`.
pub(super) fn cancellation_guard_bits(x_abs: f64) -> usize {
    ((x_abs * std::f64::consts::LOG2_E).ceil() as usize).saturating_add(32)
}

/// [`cancellation_guard_bits`] for the power series of `J_ν` and `Y_n` at
/// `|x|`, refused beyond [`cancellation_cap`]: the series also takes about
/// `|x|` terms.  Before 0.30 nothing bounded them — `besselj(5/2, 10²⁵)`
/// asked for `1.4·10²⁵` bits and printed garbage (`3.8·10¹⁰⁵²⁷`).
pub(super) fn series_guard_bits(x_abs: f64, prec: usize) -> Result<usize, SymplexError> {
    let guard = cancellation_guard_bits(x_abs);
    if !x_abs.is_finite() || guard > cancellation_cap(prec) {
        return Err(special_exhausted(prec));
    }
    Ok(guard)
}

/// Refuse a Bessel argument whose Hankel phase `x − νπ/2 − π/4` would
/// need more than [`cancellation_cap`] extra bits (`log₂|x|` of them, see
/// [`bessel_jy_hankel`]): `besselj(−5, erfi(1210))`, an argument of
/// `2^(2·10⁶)`, ran for minutes.
pub(super) fn refuse_bessel_argument(x: &BigFloat, prec: usize) -> Result<(), SymplexError> {
    let cap = i64::try_from(cancellation_cap(prec)).unwrap_or(i64::MAX);
    if x.is_inf() || x.exponent().is_some_and(|e| i64::from(e) > cap) {
        return Err(special_exhausted(prec));
    }
    Ok(())
}

/// Auxiliary functions `f(x)`, `g(x)` of the asymptotic expansions
///
/// ```text
/// Si(x) = π/2 − f(x) cos x − g(x) sin x,   Ci(x) = f(x) sin x − g(x) cos x
/// f(x) ~ (1/x) Σ (−1)^k (2k)!/x^{2k},   g(x) ~ (1/x²) Σ (−1)^k (2k+1)!/x^{2k}
/// ```
///
/// for `x > 0`.  Uses optimal truncation (stop when terms grow); the
/// caller guarantees `x` is large enough that the smallest term is below
/// the working precision.
fn si_ci_asymptotic_fg(x: &BigFloat, wp: usize) -> (BigFloat, BigFloat) {
    let one = BigFloat::from_i32(1, wp);
    let inv_x = one.div(x, wp, RM);
    let inv_x2 = inv_x.mul(&inv_x, wp, RM);

    let mut f_sum = BigFloat::new(wp);
    let mut g_sum = BigFloat::new(wp);
    // t_f = (2k)!/x^{2k}, t_g = (2k+1)!/x^{2k}
    let mut t_f = one.clone();
    let mut t_g = one.clone();
    let mut prev_f: Option<BigFloat> = None;
    let max_terms = wp * 2 + 100;
    for k in 0..max_terms {
        super::pace_on(k as u64, wp);
        if k > 0 {
            // (2k)! / (2k-2)! = (2k-1)(2k);  (2k+1)!/(2k-1)! = (2k)(2k+1)
            let a = BigFloat::from_i128((2 * k as i128 - 1) * (2 * k as i128), wp);
            let b = BigFloat::from_i128((2 * k as i128) * (2 * k as i128 + 1), wp);
            t_f = t_f.mul(&a, wp, RM).mul(&inv_x2, wp, RM);
            t_g = t_g.mul(&b, wp, RM).mul(&inv_x2, wp, RM);
        }
        // Optimal truncation: stop once terms start growing.
        if let Some(ref p) = prev_f
            && t_f.abs().cmp(p).is_some_and(|c| c > 0)
        {
            break;
        }
        if k % 2 == 0 {
            f_sum = f_sum.add(&t_f, wp, RM);
            g_sum = g_sum.add(&t_g, wp, RM);
        } else {
            f_sum = f_sum.sub(&t_f, wp, RM);
            g_sum = g_sum.sub(&t_g, wp, RM);
        }
        if let (Some(t_exp), Some(s_exp)) = (t_f.exponent(), f_sum.exponent())
            && (s_exp as i64 - t_exp as i64) > wp as i64
        {
            break;
        }
        prev_f = Some(t_f.abs());
    }
    (f_sum.mul(&inv_x, wp, RM), g_sum.mul(&inv_x2, wp, RM))
}

/// Sine and cosine integrals for real `x`.
///
/// * `want_si == true`: returns `(Si(x), 0)` — valid for all real `x`
///   (`Si` is odd).
/// * `want_si == false`: returns `(0, Ci(x))` — requires `x > 0`.
///
/// Power series for moderate `|x|` (with guard bits for the `e^{|x|}`
/// cancellation) and the Hankel-type asymptotic expansion when
/// `|x| > wp·ln 2` (where its optimal-truncation error `~e^{−x}` is below
/// the working precision).
///
/// Bound: proved, `½ + 2⁻⁸` units in the last place for `Si`, half a unit and
/// the charge for `Ci` (the module documentation).
pub(super) fn arb_si_ci(
    x: &BigFloat,
    want_si: bool,
    w: &mut Wp<'_>,
) -> Result<(BigFloat, BigFloat), SymplexError> {
    let prec = w.bits();
    if x.is_nan() || x.is_inf_pos() || x.is_inf_neg() {
        return Err(SymplexError::unevaluable("Si/Ci of special float value"));
    }
    let x_f64 = f64_of(x)?;
    let x_abs = x_f64.abs();
    let base_wp = prec + 32;

    if x.is_zero() {
        return if want_si {
            Ok((BigFloat::new(prec), BigFloat::new(prec)))
        } else {
            Err(infinite("Ci(0) is zoo"))
        };
    }
    if !want_si && x.is_negative() {
        return Err(SymplexError::unevaluable(
            "Ci requires a positive argument here",
        ));
    }

    // Far out `f`, `g` are below `2^−wp` next to π/2: `Si(x) = ±π/2`; `Ci(x)
    // ≈ sin(x)/x` needs `x` reduced modulo 2π, refused beyond
    // `cancellation_cap` bits (before 0.30 both reduced any `x`, and
    // `Si(erfi(765))`, `x ≈ 2^844000`, hung).
    let e = usize::try_from(x.exponent().map_or(0, i64::from).max(0)).unwrap_or(0);
    if e > base_wp + 2 {
        if !want_si {
            if e > cancellation_cap(prec) {
                return Err(special_exhausted(prec));
            }
        } else {
            let half_pi =
                w.cc.pi(base_wp, RM)
                    .div(&BigFloat::from_i32(2, base_wp), base_wp, RM);
            let si = if x.is_negative() {
                half_pi.neg()
            } else {
                half_pi
            };
            return Ok((round_to(si, prec), BigFloat::new(prec)));
        }
    }
    let switch = (base_wp as f64) * std::f64::consts::LN_2;
    if x_abs > switch {
        // ── Asymptotic expansion ──
        let wp = base_wp;
        let ax = x.abs();
        let (f, g) = si_ci_asymptotic_fg(&ax, wp);
        let sin_x = ax.sin(wp, RM, w.cc);
        let cos_x = ax.cos(wp, RM, w.cc);
        let pi = w.cc.pi(wp, RM).clone();
        let two = BigFloat::from_i32(2, wp);
        let half_pi = pi.div(&two, wp, RM);
        let mut si =
            half_pi
                .sub(&f.mul(&cos_x, wp, RM), wp, RM)
                .sub(&g.mul(&sin_x, wp, RM), wp, RM);
        if x.is_negative() {
            si = si.neg();
        }
        let ci = f.mul(&sin_x, wp, RM).sub(&g.mul(&cos_x, wp, RM), wp, RM);
        if !want_si {
            // `f sin x − g cos x` cancels next to a zero of `Ci`: its error is
            // a part of `|f| + |g|`, not of the value (`wp.rs`, "A route's own
            // error"; up to 0.59 `Ci(x)` for the 128-bit dyadic `x` nearest
            // the zero at 113.9 printed 11 correct digits of 16).  `f` and
            // `g` are sums of at most `2·wp + 100` terms, cut at their
            // smallest: the remainder is at most the first term left out
            // (DLMF 6.12(ii)), `√(2πx)·e^(−x)/x`, below `√(4.4·wp)·2^(−wp)` of
            // `f` from the switch on.
            w.charge(Summed::of(&[&f, &g]).steps(2 * wp + 100).error(wp, 0.0));
        }
        return Ok((round_to(si, prec), round_to(ci, prec)));
    }

    // ── Power series ──
    let wp = base_wp + cancellation_guard_bits(x_abs);
    let mut xw = x.clone();
    let _ = xw.set_precision(wp, RM);
    let x2 = xw.mul(&xw, wp, RM);
    // (Never used up: the module documentation.)
    let max_terms = (x_abs * 1.5) as usize + wp + 40;

    let si = if want_si {
        // Si(x) = Σ (−1)^k t_k/(2k+1),  t_k = x^{2k+1}/(2k+1)!
        let mut t = xw.clone();
        let mut sum = BigFloat::new(wp);
        for k in 0..max_terms {
            super::pace(k as u64, wp)?;
            if k > 0 {
                let d = BigFloat::from_i128((2 * k as i128) * (2 * k as i128 + 1), wp);
                t = t.mul(&x2, wp, RM).div(&d, wp, RM);
            }
            let term = t.div(&BigFloat::from_i128(2 * k as i128 + 1, wp), wp, RM);
            if k % 2 == 0 {
                sum = sum.add(&term, wp, RM);
            } else {
                sum = sum.sub(&term, wp, RM);
            }
            if let (Some(t_exp), Some(s_exp)) = (term.exponent(), sum.exponent())
                && (s_exp as i64 - t_exp as i64) > wp as i64
            {
                break;
            }
        }
        round_to(sum, prec)
    } else {
        BigFloat::new(prec)
    };

    let ci = if want_si {
        BigFloat::new(prec)
    } else {
        // Ci(x) = γ + ln x + Σ_{k≥1} (−1)^k u_k/(2k),  u_k = x^{2k}/(2k)!
        let gamma = arb_euler_gamma(&mut w.at(wp))?;
        let ln_x = xw.ln(wp, RM, w.cc);
        let mut sum = BigFloat::new(wp);
        let mut u = BigFloat::from_i32(1, wp);
        let mut seen = Summed::new();
        for k in 1..max_terms {
            super::pace(k as u64, wp)?;
            let d = BigFloat::from_i128((2 * k as i128 - 1) * (2 * k as i128), wp);
            u = u.mul(&x2, wp, RM).div(&d, wp, RM);
            let term = u.div(&BigFloat::from_i128(2 * k as i128, wp), wp, RM);
            seen.term(&term);
            if k % 2 == 0 {
                sum = sum.add(&term, wp, RM);
            } else {
                sum = sum.sub(&term, wp, RM);
            }
            if let (Some(t_exp), Some(s_exp)) = (term.exponent(), sum.exponent())
                && (s_exp as i64 - t_exp as i64) > wp as i64
            {
                break;
            }
        }
        // The series cancels within itself, and `γ + ln x` against it
        // (wholly, next to a zero of `Ci`): the error is a part of the
        // terms, not of the value (`wp.rs`, "A route's own error"; up to
        // 0.59 `Ci(x)` for the 166-bit dyadic `x` nearest the first zero was
        // wrong from the 25th digit of 30).
        w.charge(seen.error(wp, 0.0));
        w.charge(Summed::of(&[&gamma, &ln_x, &sum]).error(wp, 0.0));
        let ci = gamma.add(&ln_x, wp, RM).add(&sum, wp, RM);
        round_to(ci, prec)
    };

    Ok((si, ci))
}

/// Exponential integral `Ei(x)` for real `x ≠ 0`.
///
/// * `abs(x) > wp·ln 2`: the asymptotic expansion `Ei(x) ~ (eˣ/x) Σ k!/xᵏ`
///   with optimal truncation (relative error `~e^{−|x|}`);
/// * `x ≤ −max(1, wp/64)`: `Ei(x) = −E₁(−x)` by Legendre's continued
///   fraction ([`uppergamma_cf`] at `s = 0`), which does not cancel;
/// * otherwise `Ei(x) = γ + ln|x| + Σ_{k≥1} xᵏ/(k·k!)`, with guard bits for
///   the alternating cancellation when `x < 0`.
///
/// For `x < 0` the series cancels `2·abs(x)·log₂e` bits and takes about
/// `e·abs(x)` terms at that many more bits (and Euler's constant at them),
/// the fraction `(wp·ln 2)²/(16·abs(x))` steps at `wp` bits: measured, they
/// cost the same at `abs(x) ≈ wp/60` (3 at 16 digits, 8 at 100, 20 at 300, 45
/// at 1,000).  Up to 0.60 the series ran up to the asymptotic range:
/// `Ei(−691)` at 280 digits took 128 ms (the fraction: 0.5 ms), and
/// `li(sin(1 + 10⁻³⁰⁰) − sin 1)`, whose argument needs 1,152 bits, 145 ms at
/// 16 digits (found by `fuzz_evalf` as a slow unit).
pub(super) fn arb_ei(x: &BigFloat, w: &mut Wp<'_>) -> Result<BigFloat, SymplexError> {
    let prec = w.bits();
    if x.is_nan() || x.is_inf_pos() || x.is_inf_neg() || x.is_zero() {
        return Err(SymplexError::unevaluable(
            "Ei of zero or special float value",
        ));
    }
    let x_f64 = f64_of(x)?;
    let x_abs = x_f64.abs();
    let base_wp = prec + 32;
    let switch = (base_wp as f64) * std::f64::consts::LN_2;

    if x_abs > switch {
        // ── Asymptotic: Ei(x) ~ (e^x / x) Σ_{k≥0} k! / x^k ──
        let wp = base_wp;
        let (inv_x, sum) = ei_asymptotic_series(x, wp);
        let ex = x.exp(wp, RM, w.cc);
        let r = ex.mul(&inv_x, wp, RM).mul(&sum, wp, RM);
        return Ok(round_to(r, prec));
    }

    // ── Continued fraction: Ei(x) = −E₁(−x) = −Γ(0, −x) for x ≤ −1 ──
    if x.is_negative() && e1_by_fraction(x_abs, base_wp) {
        let e1 = uppergamma_cf(&BigFloat::new(base_wp), &x.neg(), &mut w.at(base_wp))?;
        return Ok(round_to(e1.neg(), prec));
    }

    // ── Power series ──
    // For x < 0 the terms reach `~e^{|x|}` and `Ei(x) ~ e^{−|x|}/|x|`: the
    // sum cancels about `2|x|·log₂e` bits, and the value near the zero
    // `x ≈ 0.3725` more.  The loss is measured (the largest term against
    // the value) and the series repeated with that many more bits, up to
    // `cancellation_cap`.  Before 0.30 the guard was `|x|·log₂e`, half
    // of it: `Ei(−196)` at 60 digits was wrong from its 24th digit.
    let cap = cancellation_cap(prec);
    let mut extra = if x.is_negative() {
        cancellation_guard_bits(2.0 * x_abs)
    } else {
        32
    };
    loop {
        let wp = prec + extra;
        let mut xw = x.clone();
        let _ = xw.set_precision(wp, RM);
        let gamma = arb_euler_gamma(&mut w.at(wp))?;
        let ln_abs_x = xw.abs().ln(wp, RM, w.cc);
        let mut largest = gamma.abs().max(&ln_abs_x.abs());
        let mut v = BigFloat::from_i32(1, wp); // x^k/k!
        let mut sum = BigFloat::new(wp);
        let max_terms = (x_abs * 3.0) as usize + wp + 40;
        for k in 1..max_terms {
            super::pace(k as u64, wp)?;
            let k_bf = BigFloat::from_i128(k as i128, wp);
            v = v.mul(&xw, wp, RM).div(&k_bf, wp, RM);
            let term = v.div(&k_bf, wp, RM);
            sum = sum.add(&term, wp, RM);
            largest = largest.max(&term.abs()).max(&sum.abs());
            if let (Some(t_exp), Some(s_exp)) = (term.exponent(), sum.exponent())
                && (s_exp as i64 - t_exp as i64) > wp as i64
                && (k as f64) > x_abs
            {
                break;
            }
        }
        let r = gamma.add(&ln_abs_x, wp, RM).add(&sum, wp, RM);
        let lost = match (largest.exponent(), r.exponent()) {
            (Some(l), Some(v)) if !r.is_zero() => (i64::from(l) - i64::from(v)).max(0) as usize,
            _ => wp,
        };
        if lost + 32 <= extra {
            return Ok(round_to(r, prec));
        }
        if extra >= cap {
            return Err(special_exhausted(prec));
        }
        extra = (lost + 64).min(cap).max(extra + 32);
    }
}

/// Is `E₁(x) = −Ei(−x)` for `x > 0` at `wp` bits cheaper by Legendre's
/// continued fraction than by the series of `Ei` (see [`arb_ei`])?  From
/// `x = max(1, wp/64)` on.
pub(super) fn e1_by_fraction(x: f64, wp: usize) -> bool {
    x >= 1.0 && x >= wp as f64 / 64.0
}

/// The asymptotic series of `Ei(x) ~ (e^x/x)·Σ_{k≥0} k!/x^k` at `wp` bits,
/// truncated at its smallest term: `(1/x, Σ)`.  [`arb_ei`] multiplies them
/// by `e^x`; `extended` by `e^x` at its own scale, below the exponent range.
pub(super) fn ei_asymptotic_series(x: &BigFloat, wp: usize) -> (BigFloat, BigFloat) {
    let one = BigFloat::from_i32(1, wp);
    let inv_x = one.div(x, wp, RM);
    let mut term = one.clone();
    let mut sum = BigFloat::new(wp);
    let mut prev: Option<BigFloat> = None;
    let max_terms = wp * 2 + 100;
    for k in 0..max_terms {
        super::pace_on(k as u64, wp);
        if k > 0 {
            term = term
                .mul(&BigFloat::from_i128(k as i128, wp), wp, RM)
                .mul(&inv_x, wp, RM);
        }
        if let Some(ref p) = prev
            && term.abs().cmp(p).is_some_and(|c| c > 0)
        {
            break;
        }
        sum = sum.add(&term, wp, RM);
        if let (Some(t_exp), Some(s_exp)) = (term.exponent(), sum.exponent())
            && (s_exp as i64 - t_exp as i64) > wp as i64
        {
            break;
        }
        prev = Some(term.abs());
    }
    (inv_x, sum)
}

/// Round a `BigFloat` down to `prec` bits (no-op on failure).
pub(super) fn round_to(mut v: BigFloat, prec: usize) -> BigFloat {
    let _ = v.set_precision(prec, RM);
    v
}

/// `b^e` for real `b > 0` (or integer `e`): [`crate::base::bigfloat::pow`],
/// which never calls the non-terminating `BigFloat::pow`.
pub(super) fn bf_pow(b: &BigFloat, e: &BigFloat, w: &mut Wp<'_>) -> BigFloat {
    let wp = w.bits();
    crate::base::bigfloat::pow(b, e, wp, RM, w.cc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(s: &str, cc: &mut Consts) -> BigFloat {
        BigFloat::parse(s, astro_float::Radix::Dec, 320, RM, cc)
    }

    /// `f`, `g` of the expansion against DLMF 6.12(ii) from both sides: cut at
    /// the smallest term they are within the bound of the module
    /// documentation, `1.6·√(2π(x + 3))·e^(−x)`, and not within a thousandth of
    /// it (the smallest term is what is left out, not its square).
    ///
    /// Oracle: mpmath 1.3 at 80 digits, `f = ci(x)*sin(x) + (pi/2 -
    /// si(x))*cos(x)`, `g = (pi/2 - si(x))*sin(x) - ci(x)*cos(x)`.
    #[test]
    fn the_expansion_is_within_its_first_term_left_out() {
        let Ok(mut cc) = Consts::new() else {
            return;
        };
        for (x, f, g) in [
            (
                24.5,
                "0.040682922814483833039941627867859841044867744334567655423228189754588794599403925",
                "0.0016498397332897549177097850527235353897395840908924885465407033302353584318757129",
            ),
            (
                40.25,
                "0.024814272302840712239842705255836596809178299825760758804521651054840236591676804",
                "0.00061500159683887227645186589906692840423078073416630053357106349915500998556491126",
            ),
            (
                60.0,
                "0.016657438018307677314350803576459747923267440144388341095543664690456069552906336",
                "0.00027731735740696813558407344485353492284161112888783813876795822296321966069577315",
            ),
        ] {
            let (want_f, want_g) = (parsed(f, &mut cc), parsed(g, &mut cc));
            let (f, g) = si_ci_asymptotic_fg(&BigFloat::from_f64(x, 64), 256);
            let t = (1.6 * (std::f64::consts::TAU * (x + 3.0)).sqrt()).log2()
                - x * std::f64::consts::LOG2_E;
            let df = accuracy::part_lg(&f.sub(&want_f, 320, RM));
            let dg = accuracy::part_lg(&g.sub(&want_g, 320, RM));
            let (bf, bg) = (t - x.log2(), t + (x + 4.0).log2() - 2.0 * x.log2());
            assert!(df < bf && df > bf - 10.0, "f({x}): 2^{df}, bound 2^{bf}");
            assert!(dg < bg && dg > bg - 10.0, "g({x}): 2^{dg}, bound 2^{bg}");
        }
    }

    /// `Ci` on both sides of the switch and next to its first zero: the
    /// error is within the charge and half a unit in the last place; `Si`
    /// within its bound.
    ///
    /// Oracle: mpmath 1.3 at 80 digits, `ci(x)`, `si(x)`.
    #[test]
    fn si_and_ci_are_within_their_bounds() {
        let Ok(mut cc) = Consts::new() else {
            return;
        };
        for (x, si, ci) in [
            (
                0.0078125,
                "0.0078124735090952728267998943757859776857497446779443833213810439450704057213905481",
                "-4.2748298577683417506712200395903029325032677373249132859372687048975785142739996",
            ),
            (
                0.6165054856207162,
                "0.60363514205673134737682515553319734061650213682770322733998351554779249564706859",
                "-0.000000000000000091215127989372719094612327414419725150837872031027435086209630077077201608659472",
            ),
            (
                3.5,
                "1.8331253986659970479396064332855207015038760966193006902329048216989614864036650",
                "-0.032128548512481115616694423404858529958686679977960862742068184965312883839221007",
            ),
            (
                60.0,
                "1.5867456162599474123264401323199104033175315038506427268611876285589681423501330",
                "-0.0048132433774432152888723438524511960646650354148283894618615025750621327119372581",
            ),
            (
                88.5,
                "1.5610155032393949661863607811178491163322900451549977621484509610813209002784696",
                "0.0056536626206176471244277634269317759397914061333783842245019206551103278830136673",
            ),
            (
                89.0,
                "1.5649569467662465401752333085937837838403076625562969343717913840084934245386793",
                "0.0095969053551888333573438222453857967472364057514458278912334861358284477123078754",
            ),
            (
                111.0,
                "1.5753931537152929112555322442434605436783420891756379967313837554208086493575086",
                "-0.0077467209185766788914991681575901150770993775167891338787309586455255912144175470",
            ),
            (
                113.5,
                "1.5626612745255099811288981379410911278553520765915593883480806789019207034861097",
                "0.0033806888113993181113040213379771071728278652960131542023967029947468428834081554",
            ),
            (
                1000000.0,
                "1.5707953900431190814622082011421285567250413727301752883753090646046500285193417",
                "-0.00000034999443892272049263759247416666463171021097818957702194045880241751088030963167",
            ),
        ] {
            let (si, ci) = (parsed(si, &mut cc), parsed(ci, &mut cc));
            let x = BigFloat::from_f64(x, 64);
            for prec in [96usize, 128, 200] {
                let mut w = Wp::new(prec, &mut cc);
                let v = arb_si_ci(&x, true, &mut w).unwrap().0;
                let half = |v: &BigFloat| accuracy::part_mag(v).unwrap() as f64 - prec as f64 - 1.0;
                let d = accuracy::part_lg(&v.sub(&si, 320, RM));
                assert!(d <= half(&si) + 0.01, "Si({x}) at {prec}: 2^{d}");
                w.clear_own();
                let v = arb_si_ci(&x, false, &mut w).unwrap().1;
                let bound = accuracy::lsum(w.take_own(), half(&ci));
                let d = accuracy::part_lg(&v.sub(&ci, 320, RM));
                assert!(d <= bound, "Ci({x}) at {prec}: 2^{d}, bound 2^{bound}");
            }
        }
    }
}
