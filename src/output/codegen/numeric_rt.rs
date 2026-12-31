//! Shared `f64` runtime for special functions.
//!
//! This module is used in **two** ways:
//!
//! 1. It is compiled into symplex and called by the stack VM behind
//!    [`Ex::compile`](crate::api::expr::Expr::compile).
//! 2. Its source text is embedded (via `include_str!`) into generated Rust
//!    code as a `mod symplex_rt { … }` preamble, so generated code and
//!    compiled closures use *identical* algorithms.
//!
//! Sections are delimited by `// @@begin NAME` / `// @@end NAME` markers.
//! The code generator extracts only the sections that are actually used
//! (plus their transitive dependencies).  The `prim` section is regenerated
//! per math backend (std / libm / cfg-gated); everything else is emitted
//! verbatim.  For that reason this file must stay free of crate-internal
//! imports, `std`-only APIs outside the `prim` section, heap allocation, and
//! recursion over data structures.
//!
//! Accuracy notes (relative error unless stated):
//!
//! | function | method | accuracy |
//! |----------|--------|----------|
//! | `gamma` | exact products (integers, half-integers), Lanczos (g=607/128, n=15), reflection | ≤ 2e-15 |
//! | `lgamma` | series about 2 with the recurrence for 0 < x < 20, Stirling for x ≥ 20, reflection (`ln\|Γ(x)\|` for x < 0) | ≤ 1e-15, relative also at the zeros x = 1, 2; x < 0: absolute |
//! | `loggamma` | `lgamma` for x > 0 and at the poles, NaN for other x < 0 (SymPy's `loggamma` is not real there) | as `lgamma` |
//! | `digamma` | recurrence to x ≥ 10, asymptotic series through x⁻¹⁴ | ≈ 1e-15 absolute |
//! | `erf`, `erfc` | W. J. Cody's rational Chebyshev approximations | ≈ 1e-16, `erfc` keeps relative accuracy for large x |
//! | `erfinv`, `erfcinv` | Maclaurin / Winitzki start + Halley on `erf`/`erfc`, Newton on `ln erfc` via erfcx in the deep tail | ≤ 3e-16 (relative accuracy kept down to subnormal `erfcinv` arguments) |
//! | `lambert_w0` | branch-point series + Halley iteration | ≈ 1e-15 (ill-conditioned near −1/e) |
//! | `lambert_wm1` | branch-point series / `ln(−x)` asymptotics + Halley iteration | ≈ 1e-15 (ill-conditioned near −1/e) |
//! | `bessel_j/y` | power series, Miller backward recurrence, Hankel asymptotics | ≈ 1e-14 (absolute near zeros) |
//! | `bessel_i` | power series / asymptotic expansion | ≈ 1e-14 |
//! | `bessel_k` | trapezoidal integral representation / asymptotic expansion | ≈ 1e-14 |
//! | orthogonal polynomials | three-term recurrences | a few ulps per step |
//! | `fibonacci`, `lucas` | integers: fast doubling (exact ≤ 2⁵³), Binet beyond; other reals: `(φˣ ∓ cos(πx)·φ⁻ˣ)` with `x·ln φ` in two parts | exact / ≈ 1e-15 (absolute, in units of the larger term, next to the zeros on the negative axis) |
//! | `harmonic` | direct sum (n ≤ 100), Maclaurin series (\|n\| ≤ ½), ψ(n+1)+γ beyond | ≈ 1e-15 |
//! | `exp_integral_ei` | power series, E₁ continued fraction (x < −1), asymptotic series (x ≥ 45), Taylor series about the zero | ≤ 1.9e-15, relative also at the zero |
//! | `log_integral` | Ei(ln x), scaled as x·e^{−L}Ei(L) for \|ln x\| ≥ 1; Taylor series about the zero μ | ≤ 2.1e-15, relative also at μ |
//! | `sinh_integral`, `cosh_integral` | power series (\|x\| ≤ 45), asymptotic series; Chi: Taylor series about its zero | ≤ 1.8e-15 |
//! | `sin_integral`, `cos_integral` | power series (x ≤ 2), continued fraction for f, g (x < 64), asymptotic f, g; Ci: Taylor series about its first zero | ≤ 8e-16; Ci absolute (≲ 3e-17) next to its later zeros |
//! | `erfi` | power series (\|x\| ≤ 6.5), asymptotic series with an exact e^{x²} | ≤ 1.8e-15 |
//! | `fresnel_s`, `fresnel_c` | power series (\|x\| ≤ 1.25), continued fraction for f, g (πx²/2 < 64), asymptotic f, g; exact reduction of x²/2 | ≤ 5e-16 |
//! | `elliptic_k`, `elliptic_e` | AGM (DLMF 19.8.5–6); E by the series about m = 1 (DLMF 19.12.2) for 1 − m < 1/10; m < 0 by DLMF 19.7.5 | ≤ 5 ulps (K), ≤ 6 ulps (E) |
//!
//! (The accuracies of the six rows before the last are the maxima over
//! ~44,000 points per function against mpmath at 30 digits, 0.48; the
//! last row's over 69,758 points, `m` from −10³⁰⁰ to 1, 0.50.)

#![allow(clippy::excessive_precision)]
#![allow(clippy::manual_range_contains)]

// @@begin prim
#[inline(always)]
fn p_exp(x: f64) -> f64 {
    x.exp()
}
#[inline(always)]
fn p_ln(x: f64) -> f64 {
    x.ln()
}
#[inline(always)]
fn p_ln1p(x: f64) -> f64 {
    x.ln_1p()
}
#[inline(always)]
fn p_sin(x: f64) -> f64 {
    x.sin()
}
#[inline(always)]
fn p_cos(x: f64) -> f64 {
    x.cos()
}
#[inline(always)]
fn p_sqrt(x: f64) -> f64 {
    x.sqrt()
}
#[inline(always)]
fn p_powf(x: f64, y: f64) -> f64 {
    x.powf(y)
}
#[inline(always)]
fn p_abs(x: f64) -> f64 {
    x.abs()
}
#[inline(always)]
fn p_floor(x: f64) -> f64 {
    x.floor()
}
// @@end prim

// @@begin consts
const PI: f64 = core::f64::consts::PI;
const E: f64 = core::f64::consts::E;
const LN_PI: f64 = 1.1447298858494002;
const LN_SQRT_2PI: f64 = 0.9189385332046727;
const SQRT_2PI: f64 = 2.5066282746310002;
const EULER_GAMMA: f64 = 0.5772156649015329;
const EPS: f64 = f64::EPSILON;
// @@end consts

// Named mathematical constants exposed to the code generators (outside the
// embeddable sections so they are not duplicated into generated code).
/// Euler–Mascheroni constant γ as an `f64`.
pub(crate) const EULER_GAMMA_F64: f64 = EULER_GAMMA;
/// Catalan's constant G as an `f64`.
pub(crate) const CATALAN_F64: f64 = 0.915_965_594_177_219_0;
/// Golden ratio φ = (1 + √5)/2 as an `f64`.
pub(crate) const GOLDEN_RATIO_F64: f64 = 1.618_033_988_749_895;

// @@begin util
/// True when `x` is a finite integer value.
fn is_int(x: f64) -> bool {
    x.is_finite() && x == p_floor(x)
}
/// True when the integer-valued `n` is even.
fn is_even(n: f64) -> bool {
    let h = n * 0.5;
    h == p_floor(h)
}
/// sin(πx) with exact argument reduction (accurate for large |x|).
fn sin_pi(x: f64) -> f64 {
    let n = p_floor(x + 0.5);
    let r = x - n;
    let s = p_sin(PI * r);
    if is_even(n) { s } else { -s }
}
/// cos(πx) with exact argument reduction.
fn cos_pi(x: f64) -> f64 {
    let n = p_floor(x + 0.5);
    let r = x - n;
    let c = p_cos(PI * r);
    if is_even(n) { c } else { -c }
}
/// Sign of Γ(x) for non-pole `x`: +1 for x > 0, alternating on negative unit intervals.
fn gamma_sign(x: f64) -> f64 {
    if x > 0.0 || is_even(p_floor(x)) {
        1.0
    } else {
        -1.0
    }
}
/// True when `x` is a pole of Γ (a non-positive integer).
fn is_gamma_pole(x: f64) -> bool {
    x <= 0.0 && is_int(x)
}
/// `(a + b) − s`, exactly, for the computed sum `s` (Knuth's TwoSum).
fn sum_error(a: f64, b: f64, s: f64) -> f64 {
    let bb = s - a;
    (a - (s - bb)) + (b - bb)
}
/// ψ(x) for x > 0 as far as a correction of one rounding needs it:
/// Γ(s + e) = Γ(s)·(1 + e·ψ(s)).
fn psi_about(x: f64) -> f64 {
    p_ln(x) - 0.5 / x
}
// @@end util

// @@begin gamma
/// Γ(x) for real x.
///
/// Integers and half-integers use exact products; otherwise the Lanczos
/// approximation (Godfrey's g = 607/128, n = 15 coefficients) with the
/// reflection formula for x < 0.5.
/// Poles (non-positive integers) return NaN; ±0 returns ±∞.
pub fn gamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if is_int(x) {
        if x < 0.0 {
            return f64::NAN;
        }
        if x > 171.0 {
            return f64::INFINITY;
        }
        let mut acc = 1.0;
        let mut k = 2.0;
        while k < x {
            acc *= k;
            k += 1.0;
        }
        return acc;
    }
    if is_int(2.0 * x) && p_abs(x) < 170.0 {
        // Half-integers: Γ(k + 1/2) = √π · ∏_{j<k} (j + 1/2), extended downwards by
        // Γ(x) = Γ(x + 1)/x.  Products of exactly representable factors.
        const SQRT_PI: f64 = 1.7724538509055159;
        let mut acc = SQRT_PI;
        if x > 0.0 {
            let mut j = 0.5;
            while j < x {
                acc *= j;
                j += 1.0;
            }
        } else {
            let mut j = x;
            while j < 0.0 {
                acc /= j;
                j += 1.0;
            }
        }
        return acc;
    }
    if x < 0.5 {
        return PI / (sin_pi(x) * lanczos_gamma(1.0 - x));
    }
    if x > 171.7 {
        return f64::INFINITY;
    }
    lanczos_gamma(x)
}
/// Lanczos approximation (Godfrey's g = 607/128, n = 15 coefficients),
/// valid for x ≥ 0.5 with relative error ≤ 2e-15 over the whole range.
fn lanczos_gamma(x: f64) -> f64 {
    const G: f64 = 607.0 / 128.0;
    const C: [f64; 15] = [
        0.99999999999999709182,
        57.156235665862923517,
        -59.597960355475491248,
        14.136097974741747174,
        -0.49191381609762019978,
        0.33994649984811888699e-4,
        0.46523628927048575665e-4,
        -0.98374475304879564677e-4,
        0.15808870322491248884e-3,
        -0.21026444172410488319e-3,
        0.21743961811521264320e-3,
        -0.16431810653676389022e-3,
        0.84418223983852743293e-4,
        -0.26190838401581408670e-4,
        0.36899182659531622704e-5,
    ];
    if x > 171.7 {
        return f64::INFINITY;
    }
    let z = x - 1.0;
    let mut a = C[0];
    let mut i = 1;
    while i < 15 {
        a += C[i] / (z + i as f64);
        i += 1;
    }
    let t = z + G + 0.5;
    let half = p_powf(t, (z + 0.5) * 0.5);
    SQRT_2PI * half * (half * p_exp(-t)) * a
}
// @@end gamma

// @@begin lgamma
/// ln|Γ(x)|.
///
/// Poles return +∞.  Uses the series of ln Γ about 2 and the recurrence for
/// 0 < x < 20 (relative accuracy also next to the zeros x = 1 and x = 2), the
/// Stirling series for x ≥ 20 and the reflection formula for x < 0 (absolute
/// accuracy next to the zeros there).
pub fn lgamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if is_gamma_pole(x) {
        return f64::INFINITY;
    }
    if x > 0.0 && x < 0.5 {
        return lgamma_two(x) - p_ln1p(x) - p_ln(x);
    }
    if x < 0.5 {
        return LN_PI - p_ln(p_abs(sin_pi(x))) - lgamma_pos(1.0 - x);
    }
    lgamma_pos(x)
}
/// `(−1)^k·(ζ(k) − 1)/k` for k = 2 … 28, the Maclaurin series of
/// `ln Γ(2 + w) − (1 − γ)·w` (DLMF 5.7.3).
const LGAMMA_TWO: [f64; 27] = [
    0.3224670334241132,
    -0.0673523010531981,
    0.020580808427784546,
    -0.007385551028673986,
    0.0028905103307415234,
    -0.001192753911703261,
    0.0005096695247430425,
    -0.00022315475845357939,
    9.945751278180853e-05,
    -4.492623673813314e-05,
    2.050721277567069e-05,
    -9.439488275268397e-06,
    4.374866789907488e-06,
    -2.039215753801366e-06,
    9.55141213040742e-07,
    -4.492469198764566e-07,
    2.1207184805554665e-07,
    -1.0043224823968099e-07,
    4.7698101693639804e-08,
    -2.2711094608943164e-08,
    1.0838659214896955e-08,
    -5.183475041970047e-09,
    2.4836745438024785e-09,
    -1.1921401405860912e-09,
    5.731367241678862e-10,
    -2.7595228851242334e-10,
    1.330476437424449e-10,
];
/// ln Γ(2 + w) for |w| ≤ ½ (terms below 4⁻ᵏ/k), exact in the first order: the
/// zero of ln Γ at 2 costs no digits.
fn lgamma_two(w: f64) -> f64 {
    let mut acc = 0.0;
    for c in LGAMMA_TWO.iter().rev() {
        acc = c + w * acc;
    }
    w * (0.42278433509846713 + w * acc)
}
/// ln Γ(x) for x ≥ 0.5.
fn lgamma_pos(x: f64) -> f64 {
    if x < 1.5 {
        // Γ(x) = Γ(x + 1)/x.
        return lgamma_two(x - 1.0) - p_ln1p(x - 1.0);
    }
    if x < 20.0 {
        // Γ(x) = (x − 1)(x − 2)···y·Γ(y), 3/2 ≤ y ≤ 5/2, each factor exact.
        // `ln(gamma(x))` lost all digits next to 1 and 2.
        let mut y = x;
        let mut product = 1.0;
        while y > 2.5 {
            y -= 1.0;
            product *= y;
        }
        return p_ln(product) + lgamma_two(y - 2.0);
    }
    (x - 0.5) * p_ln(x) - x + LN_SQRT_2PI + stirling_corr(x)
}
/// The Stirling correction ln Γ(x) − [(x − ½) ln x − x + ln √(2π)]
/// through x⁻⁹ (truncation error < 1e-17 for x ≥ 20).
fn stirling_corr(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0
        - inv2
            * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 * (1.0 / 1680.0 - inv2 * (1.0 / 1188.0)))))
}
// @@end lgamma

// @@begin loggamma
/// SymPy's `loggamma` (the analytic continuation of ln Γ from x > 0) on
/// the real line: [`lgamma`] for x > 0, +∞ at the poles x = 0, −1, −2, …
/// (SymPy's `loggamma(-3) = oo`), NaN for any other x < 0, where the value
/// ln|Γ(x)| − iπ⌈−x⌉ is not real.
pub fn loggamma(x: f64) -> f64 {
    if x > 0.0 || is_gamma_pole(x) {
        lgamma(x)
    } else {
        f64::NAN
    }
}
// @@end loggamma

// @@begin digamma
/// Digamma function ψ(x) = Γ'(x)/Γ(x).
///
/// Reflection for x < 0, recurrence up to x ≥ 10, then the asymptotic series
/// through x⁻¹⁴ (truncation error < 5e-17).  Poles return NaN.
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if is_gamma_pole(x) {
        return f64::NAN;
    }
    let mut result = 0.0;
    let mut x = x;
    if x < 0.0 {
        // ψ(x) = ψ(1 − x) − π cot(πx)
        result -= PI * cos_pi(x) / sin_pi(x);
        x = 1.0 - x;
    }
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let series = inv2
        * (1.0 / 12.0
            - inv2
                * (1.0 / 120.0
                    - inv2
                        * (1.0 / 252.0
                            - inv2
                                * (1.0 / 240.0
                                    - inv2
                                        * (1.0 / 132.0
                                            - inv2 * (691.0 / 32760.0 - inv2 * (1.0 / 12.0)))))));
    result + p_ln(x) - 0.5 * inv - series
}
// @@end digamma

// @@begin erf
/// Error function erf(x) (W. J. Cody's rational approximations, ≈ 1e-16).
pub fn erf(x: f64) -> f64 {
    calerf(x, false)
}
/// Complementary error function erfc(x) = 1 − erf(x).
///
/// Retains full relative accuracy for large x (down to the underflow
/// threshold near x ≈ 26.5).
pub fn erfc(x: f64) -> f64 {
    calerf(x, true)
}
/// Cody's asymptotic rational approximation for the scaled complementary
/// error function on |x| > 4 (shared by `calerf` and `erfcx_large`).
const ERFC_P: [f64; 6] = [
    3.05326634961232344e-1,
    3.60344899949804439e-1,
    1.25781726111229246e-1,
    1.60837851487422766e-2,
    6.58749161529837803e-4,
    1.63153871373020978e-2,
];
const ERFC_Q: [f64; 5] = [
    2.56852019228982242e00,
    1.87295284992346725e00,
    5.27905102951428412e-1,
    6.05183413124413191e-2,
    2.33520497626869185e-3,
];
/// 1/√π.
const INV_SQRT_PI: f64 = 5.6418958354775628695e-1;
/// Scaled complementary error function erfcx(x) = e^{x²}·erfc(x) for x > 4.
///
/// Does not underflow (erfcx(x) ~ 1/(x√π)), which is what the deep tail of
/// `erfcinv` needs where `erfc` itself is subnormal or zero.
fn erfcx_large(x: f64) -> f64 {
    let ysq = 1.0 / (x * x);
    let mut xnum = ERFC_P[5] * ysq;
    let mut xden = ysq;
    let mut i = 0;
    while i < 4 {
        xnum = (xnum + ERFC_P[i]) * ysq;
        xden = (xden + ERFC_Q[i]) * ysq;
        i += 1;
    }
    let result = ysq * (xnum + ERFC_P[4]) / (xden + ERFC_Q[4]);
    (INV_SQRT_PI - result) / x
}
/// Cody's CALERF: `complement == false` → erf, `true` → erfc.
fn calerf(x: f64, complement: bool) -> f64 {
    const A: [f64; 5] = [
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    const C: [f64; 9] = [
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    ];
    const THRESH: f64 = 0.46875;
    const XSMALL: f64 = 1.11e-16;
    const XBIG: f64 = 26.543;

    if x.is_nan() {
        return f64::NAN;
    }
    let y = p_abs(x);
    if y <= THRESH {
        let ysq = if y > XSMALL { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        let mut i = 0;
        while i < 3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
            i += 1;
        }
        let result = x * (xnum + A[3]) / (xden + B[3]);
        return if complement { 1.0 - result } else { result };
    }
    let mut result;
    if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        let mut i = 0;
        while i < 7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
            i += 1;
        }
        result = (xnum + C[7]) / (xden + D[7]);
        let ysq = p_floor(y * 16.0) / 16.0;
        let del = (y - ysq) * (y + ysq);
        result *= p_exp(-ysq * ysq) * p_exp(-del);
    } else {
        result = 0.0;
        if y < XBIG {
            result = erfcx_large(y);
            let ysq = p_floor(y * 16.0) / 16.0;
            let del = (y - ysq) * (y + ysq);
            result *= p_exp(-ysq * ysq) * p_exp(-del);
        } else if y < 27.3 {
            // erfc is subnormal here (it was flushed to 0): scale e^{−y²} by
            // e^{512} (the exponent −ysq² + 512 is exact) so only the last
            // product rounds into the subnormal range.
            let ysq = p_floor(y * 16.0) / 16.0;
            let del = (y - ysq) * (y + ysq);
            let scaled = erfcx_large(y) * p_exp(-del) * p_exp(512.0 - ysq * ysq);
            result = scaled * p_exp(-512.0);
        }
    }
    // `result` now holds erfc(|x|).
    if complement {
        if x < 0.0 { 2.0 - result } else { result }
    } else {
        let r = (0.5 - result) + 0.5;
        if x < 0.0 { -r } else { r }
    }
}
// @@end erf

// @@begin erfinv
/// √π/2.
const HALF_SQRT_PI: f64 = 0.88622692545275801365;
/// Maclaurin coefficients of erfinv: `erfinv(x) = Σ ERFINV_SERIES[k]·w^{2k+1}`
/// with w = (√π/2)·x (OEIS A092676/A092677: 1, 1/3, 7/30, 127/630, …).
const ERFINV_SERIES: [f64; 8] = [
    1.0,
    0.33333333333333333333,
    0.23333333333333333333,
    0.20158730158730158730,
    0.19263668430335097002,
    0.19532547699214365881,
    0.20593586454697565891,
    0.22320975741875211778,
];
/// Inverse error function: erf(erfinv(x)) = x for −1 < x < 1.
///
/// ±1 map to ±∞, |x| > 1 to NaN.  For |x| ≤ 1/2 an 8-term Maclaurin series
/// (relative error ≤ 7e-7) is polished by Halley iterations on
/// `erf(z) − x`; for |x| > 1/2 the problem is handed to the `erfc`-based
/// tail solver with the *exact* complement 1 − |x| (Sterbenz), so that the
/// accuracy near ±1 is set by `erfc`'s relative accuracy rather than by
/// cancellation in `erf(z) − x`.  Relative error ≤ 3e-16 across the range.
pub fn erfinv(x: f64) -> f64 {
    if x.is_nan() || x < -1.0 || x > 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    let a = p_abs(x);
    if a <= 0.5 {
        return erfinv_central(x);
    }
    let z = erfcinv_tail(1.0 - a);
    if x < 0.0 { -z } else { z }
}
/// Inverse complementary error function: erfc(erfcinv(y)) = y for 0 < y < 2.
///
/// 0 maps to +∞, 2 to −∞, values outside [0, 2] to NaN.  Keeps full relative
/// accuracy for tiny y (down to the smallest subnormal, erfcinv ≈ 27.2)
/// by iterating on `ln erfc(z)` with the scaled function erfcx.
pub fn erfcinv(y: f64) -> f64 {
    if y.is_nan() || y < 0.0 || y > 2.0 {
        return f64::NAN;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    if y == 2.0 {
        return f64::NEG_INFINITY;
    }
    if y > 1.5 {
        // 2 − y is exact for y ∈ [1, 2].
        return -erfcinv_tail(2.0 - y);
    }
    if y >= 0.5 {
        // 1 − y is exact for y ∈ [1/2, 3/2].
        return erfinv_central(1.0 - y);
    }
    erfcinv_tail(y)
}
/// erfinv(x) for |x| ≤ 1/2: Maclaurin start, then Halley on erf(z) − x.
fn erfinv_central(x: f64) -> f64 {
    let w = HALF_SQRT_PI * x;
    let w2 = w * w;
    let mut p = ERFINV_SERIES[7];
    let mut i = 7;
    while i > 0 {
        i -= 1;
        p = ERFINV_SERIES[i] + p * w2;
    }
    let mut z = w * p;
    // Halley: f = erf(z) − x, f' = (2/√π)e^{−z²}, f'' = −2z f'
    //   z ← z − d / (1 + z·d)  with  d = f / f'.
    let mut iter = 0;
    while iter < 8 {
        let f = erf(z) - x;
        let d = f * HALF_SQRT_PI * p_exp(z * z);
        let dz = d / (1.0 + z * d);
        z -= dz;
        if p_abs(dz) <= 2.0 * EPS * p_abs(z) {
            break;
        }
        iter += 1;
    }
    z
}
/// erfcinv(y) for 0 < y < 1/2 (so z > 0.47).
///
/// Starts from Winitzki's closed-form approximation (relative error ≤ 2e-3)
/// and refines with Halley on erfc(z) − y while z < 4; beyond that
/// (y < erfc(4) ≈ 1.5e-8) Newton on ln erfc(z) − ln y using erfcx, which
/// neither underflows nor cancels.
fn erfcinv_tail(y: f64) -> f64 {
    // Winitzki (2008): erfinv(x) ≈ sqrt(sqrt((2/(πa) + L/2)² − L/a) − (2/(πa) + L/2))
    // with L = ln(1 − x²) = ln y + ln(2 − y), a = 0.147.
    let l = p_ln(y) + p_ln(2.0 - y);
    let t = 2.0 / (PI * 0.147) + 0.5 * l;
    let mut z = p_sqrt(p_sqrt(t * t - l / 0.147) - t);
    if y > 1.5e-8 {
        // Halley on f = erfc(z) − y (f' = −(2/√π)e^{−z²}, f'' = −2z f').
        let mut iter = 0;
        while iter < 12 {
            let f = erfc(z) - y;
            let d = -f * HALF_SQRT_PI * p_exp(z * z);
            let dz = d / (1.0 + z * d);
            z -= dz;
            if p_abs(dz) <= 2.0 * EPS * p_abs(z) {
                break;
            }
            iter += 1;
        }
    } else {
        // Newton on g = ln erfcx(z) − z² − ln y,  g' = −(2/√π)/erfcx(z).
        let ln_y = p_ln(y);
        let mut iter = 0;
        while iter < 12 {
            let ex = erfcx_large(z);
            let g = p_ln(ex) - z * z - ln_y;
            let dz = -g * ex * HALF_SQRT_PI;
            z -= dz;
            if p_abs(dz) <= 4.0 * EPS * p_abs(z) {
                break;
            }
            iter += 1;
        }
    }
    z
}
// @@end erfinv

// @@begin lambert_w0
/// Principal branch of the Lambert W function, W₀(x)·exp(W₀(x)) = x.
///
/// Defined for x ≥ −1/e (NaN otherwise).  Uses the branch-point series near
/// −1/e and Halley iteration elsewhere.  Note that W₀ is ill-conditioned
/// near the branch point: the achievable accuracy there is limited by the
/// input rounding, not by this routine.
pub fn lambert_w0(x: f64) -> f64 {
    const NEG_INV_E: f64 = -0.36787944117144233;
    if x.is_nan() || x < NEG_INV_E {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    if x == NEG_INV_E {
        return -1.0;
    }
    let mut w;
    if x < -0.25 {
        // Branch-point series in p = sqrt(2(e·x + 1)).
        let p = p_sqrt(2.0 * (E * x + 1.0));
        w = -1.0
            + p * (1.0
                - p * (1.0 / 3.0
                    - p * (11.0 / 72.0
                        - p * (43.0 / 540.0
                            - p * (769.0 / 17280.0
                                - p * (221.0 / 8505.0
                                    - p * (680863.0 / 43545600.0 - p * (1963.0 / 204120.0))))))));
        if p < 0.02 {
            return w;
        }
    } else if x < E {
        w = p_ln(1.0 + x);
    } else {
        let l1 = p_ln(x);
        let l2 = p_ln(l1);
        w = l1 - l2 + l2 / l1;
    }
    let mut iter = 0;
    while iter < 40 {
        let ew = p_exp(w);
        let f = w * ew - x;
        let wp1 = w + 1.0;
        let denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        let dw = f / denom;
        w -= dw;
        if p_abs(dw) <= 2.0 * EPS * (p_abs(w) + 1e-300) {
            break;
        }
        iter += 1;
    }
    w
}
// @@end lambert_w0

// @@begin lambert_wm1
/// Lower real branch of the Lambert W function, W₋₁(x)·exp(W₋₁(x)) = x.
///
/// Defined for −1/e ≤ x < 0 (NaN otherwise; −∞ at x = 0, the limit from
/// the left).  Starting values after mpmath's `lambertw` (BSD): the
/// branch-point series in p = −√(2(e·x + 1)) for x < −0.25, and
/// `L₁ − L₂ + L₂/L₁` with `L₁ = ln(−x)`, `L₂ = ln(−L₁)` nearer 0; then
/// Halley iteration.  Ill-conditioned near −1/e, as `lambert_w0` is.
pub fn lambert_wm1(x: f64) -> f64 {
    const NEG_INV_E: f64 = -0.36787944117144233;
    if x.is_nan() || x < NEG_INV_E || x > 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == NEG_INV_E {
        return -1.0;
    }
    let mut w;
    if x < -0.25 {
        let p = -p_sqrt(2.0 * (E * x + 1.0));
        w = -1.0
            + p * (1.0
                - p * (1.0 / 3.0
                    - p * (11.0 / 72.0
                        - p * (43.0 / 540.0
                            - p * (769.0 / 17280.0
                                - p * (221.0 / 8505.0
                                    - p * (680863.0 / 43545600.0 - p * (1963.0 / 204120.0))))))));
        if p > -0.02 {
            return w;
        }
    } else {
        let l1 = p_ln(-x);
        let l2 = p_ln(-l1);
        w = l1 - l2 + l2 / l1;
    }
    let mut iter = 0;
    while iter < 40 {
        let ew = p_exp(w);
        let f = w * ew - x;
        let wp1 = w + 1.0;
        let denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        let dw = f / denom;
        w -= dw;
        if p_abs(dw) <= 2.0 * EPS * p_abs(w) {
            break;
        }
        iter += 1;
    }
    w
}
// @@end lambert_wm1

// @@begin beta
/// Beta function B(a, b) = Γ(a)Γ(b)/Γ(a+b).
///
/// Poles of Γ(a) or Γ(b) return NaN; a pole of Γ(a+b) alone returns 0.
/// Arguments and sums below 170 use Γ directly, others `beta_stirling`, which
/// also is the better one where the larger argument is ≥ 20, the other not.
pub fn beta(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let s = a + b;
    if is_gamma_pole(a) || is_gamma_pole(b) {
        return f64::NAN;
    }
    if is_gamma_pole(s) {
        return 0.0;
    }
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if hi >= 20.0 && s >= 20.0 && lo > -20.0 && (lo < 20.0 || s >= 170.0) {
        return beta_stirling(lo, hi);
    }
    if a > 0.0 && b > 0.0 && s < 171.0 {
        // Γ(a + b) at the exact sum (B(30, 100) was off by 112 units of the
        // last place through the exponential of a sum of logarithms).
        let both = gamma(a) * gamma(b);
        let v = if both.is_finite() {
            both / gamma(s)
        } else {
            gamma(hi) / gamma(s) * gamma(lo)
        };
        return v * (1.0 - sum_error(a, b, s) * psi_about(s));
    }
    if p_abs(a) < 170.0 && p_abs(b) < 170.0 && p_abs(s) < 170.0 {
        let v = gamma(a) * gamma(b) / gamma(s);
        if p_abs(v) >= f64::MIN_POSITIVE && v.is_finite() {
            return v;
        }
    }
    let sign = gamma_sign(a) * gamma_sign(b) * gamma_sign(s);
    sign * p_exp(lgamma(a) + lgamma(b) - lgamma(s))
}
/// B(a, b) for a ≤ b with b ≥ 20, a + b ≥ 20 and a > −20 (not a pole).
///
/// `exp(ln Γ(a) + ln Γ(b) − ln Γ(a + b))` cancels terms of size
/// `(a + b)·ln(a + b)`: a relative error of 1e-9 at B(e, 3·10⁶), of 3e-10
/// at B(−9.6e-15, 318464).  Stirling's series gives the difference
/// directly:
///
/// ln Γ(b) − ln Γ(s) = −(b − ½)·ln(1 + a/b) − a·ln s + a + c(b) − c(s),
///
/// `c` the Stirling correction.  For a < 20, B = Γ(a)·s⁻ᵃ·exp(t + a) with
/// t + a small (≈ a²/2b), good to a few ulps; for a ≥ 20,
/// ln B = a·ln(a/s) − ½ ln a − (b − ½)·ln(1 + a/b) + ln √(2π) + c(a) + c(b) − c(s),
/// leaving only the rounding of `exp` (≈ |ln B|·ε).
fn beta_stirling(a: f64, b: f64) -> f64 {
    let s = a + b;
    let tail = -(b - 0.5) * p_ln1p(a / b) + stirling_corr(b) - stirling_corr(s);
    if a < 20.0 {
        return gamma(a) * p_exp(tail + a) * p_powf(s, -a);
    }
    p_exp(-a * p_ln1p(b / a) - 0.5 * p_ln(a) + tail + LN_SQRT_2PI + stirling_corr(a))
}
// @@end beta

// @@begin gamma_above
/// Γ(x + 1) at the exact sum: rounded, 127.8 + 1 is off by 1e-14, and Γ takes
/// ψ = 4.9 times that (300 units of the last place).
fn gamma_above(x: f64) -> f64 {
    let s = x + 1.0;
    let error = sum_error(x, 1.0, s);
    let v = gamma(s);
    if s > 1.0 && s < 171.7 && v.is_finite() {
        v * (1.0 + error * psi_about(s))
    } else {
        v
    }
}
// @@end gamma_above

// @@begin factorial
/// Factorial x! = Γ(x + 1) (exact for integers ≤ 22, ≈ 1e-15 beyond).
pub fn factorial(x: f64) -> f64 {
    gamma_above(x)
}
// @@end factorial

// @@begin binomial
/// Generalised binomial coefficient C(n, k) = Γ(n+1)/(Γ(k+1)Γ(n−k+1)).
///
/// Integer k ≥ 0 uses the (exact for integer n) multiplicative formula,
/// negative integer k gives 0, other cases go through
/// C(n, k) = 1/((n + 1)·B(k + 1, n − k + 1)) (any signs), Γ or ln Γ;
/// a larger integer k with n < 0 through C(n, k) = (−1)ᵏ·C(k − n − 1, k).
pub fn binomial(n: f64, k: f64) -> f64 {
    if n.is_nan() || k.is_nan() {
        return f64::NAN;
    }
    let mut n = n;
    let mut sign = 1.0;
    let mut c = n - k + 1.0;
    // sin(πc); for a whole k it is ± sin(πn), where `n − k` has lost the last
    // digits of a small n (C(1e-9, 1e5) was off by 0.4 %, C(1/3, 1e5) by 1e-11).
    let mut sin_c = sin_pi(c);
    if is_int(k) {
        sin_c = if is_even(k) { -sin_pi(n) } else { sin_pi(n) };
        if k < 0.0 {
            return 0.0;
        }
        let mut kk = k;
        if is_int(n) && n >= 0.0 {
            if k > n {
                return 0.0;
            }
            if n - k < k {
                kk = n - k;
            }
        }
        if kk <= 2000.0 {
            // Factor n − (kk − i): the integer kk − i is exact, so each factor
            // rounds once (`n − kk + i` lost n near 0: C(1.7e-16, 3) was 0).
            let mut acc = 1.0;
            let mut i = 1.0;
            while i <= kk {
                acc = acc * (n - (kk - i)) / i;
                i += 1.0;
            }
            return acc;
        }
        if n < 0.0 {
            // All of k + 1, k − n, −n positive below (ln Γ cancelled 1.7e-11
            // of C(−3/2, 26656)).
            sign = if is_even(k) { 1.0 } else { -1.0 };
            c = -n;
            n = k - n - 1.0;
        }
    }
    let a = n + 1.0;
    let b = k + 1.0;
    // A whole k has its zeros above; here `n − k + 1` only rounds to a pole
    // (C(2e-12, 1e5) was 0, truly −2e-17).
    if is_gamma_pole(b) || (!is_int(k) && is_gamma_pole(c)) {
        return if is_gamma_pole(a) { f64::NAN } else { 0.0 };
    }
    if is_gamma_pole(a) {
        return f64::NAN;
    }
    if a > 0.0 && b > 0.0 && c > 0.0 && a < 20.0 {
        return sign * gamma(a) / (gamma(b) * gamma(c));
    }
    if a > 0.0 && a < 171.0 && b >= 20.0 && c < 0.0 {
        // A large k past a small positive n (series coefficients
        // C(1/2, k)): reflect Γ(c), 1/Γ(c) = Γ(1 − c)·sin(πc)/π, and take
        // Γ(k − n)/Γ(k + 1) = (k + 1)_{−(n+1)} by Stirling's difference
        // (ln Γ cancelled 5e-8 of C(1/2, 3.3·10⁷)).
        return sign * gamma(a) * (sin_c / PI) * rising_factorial(b, -a);
    }
    // C(n, k) = 1/((n + 1)·B(k + 1, n − k + 1)) wherever B takes its
    // Stirling form, without the ln Γ cancellation (see `beta`); a
    // subnormal B falls through.
    let (lo, hi) = if b <= c { (b, c) } else { (c, b) };
    if hi >= 20.0 && b + c >= 20.0 && lo > -20.0 {
        let bb = beta(b, c);
        if p_abs(bb) >= f64::MIN_POSITIVE && bb.is_finite() {
            return sign / (a * bb);
        }
    }
    if a > 0.0 && b > 0.0 && c > 0.0 && a < 171.0 {
        return sign * gamma(a) / (gamma(b) * gamma(c));
    }
    let s = sign * gamma_sign(a) * gamma_sign(b) * gamma_sign(c);
    s * p_exp(lgamma(a) - lgamma(b) - lgamma(c))
}
// @@end binomial

// @@begin bessel_core
/// Power series for J_n(x), n ≥ 0, x ≥ 0; terms decrease monotonically
/// (no cancellation) when x ≤ 2·sqrt(n+1).
fn bessel_j_series(n: i32, x: f64) -> f64 {
    let half = 0.5 * x;
    let mut term = 1.0;
    let mut i = 1;
    while i <= n {
        term *= half / i as f64;
        i += 1;
    }
    if term == 0.0 {
        return 0.0;
    }
    let h2 = half * half;
    let mut sum = term;
    let mut k = 1.0;
    while k < 500.0 {
        term *= -h2 / (k * (n as f64 + k));
        sum += term;
        if p_abs(term) <= EPS * p_abs(sum) {
            break;
        }
        k += 1.0;
    }
    sum
}
/// Miller's backward recurrence for x > 0.  Returns `(J_n, Y_0, Y_1)`, with
/// Y_0 and Y_1 obtained from the Neumann series over the same J values.
fn bessel_miller(n: i32, x: f64) -> (f64, f64, f64) {
    let nmax = if n as f64 > x { n } else { x as i32 };
    let mut m = nmax + 20 + p_sqrt(40.0 * nmax as f64) as i32;
    if m % 2 == 1 {
        m += 1;
    }
    let two_over_x = 2.0 / x;
    let mut bjp = 0.0; // J_{j+1}
    let mut bj = 1.0; // J_j
    let mut sum = 2.0; // J_0 + 2 Σ J_{2k}  (starts with 2·J_m)
    let mk = (m / 2) as f64;
    let mut s0 = if (m / 2) % 2 == 0 {
        1.0 / mk
    } else {
        -1.0 / mk
    }; // Σ (−1)^k J_{2k}/k
    let mut s1 = 0.0; // Σ (−1)^k (J_{2k−1} − J_{2k+1})/k
    let mut last_odd = 0.0; // J_{2k+1} (the previously seen odd order)
    let mut jn = if n == m { 1.0 } else { 0.0 };
    let mut j0 = 0.0;
    let mut j1 = 0.0;
    let mut j = m;
    while j >= 1 {
        let bjm = (j as f64 * two_over_x) * bj - bjp;
        bjp = bj;
        bj = bjm;
        if p_abs(bj) > 1e250 {
            let scale = 1e-250;
            bj *= scale;
            bjp *= scale;
            sum *= scale;
            s0 *= scale;
            s1 *= scale;
            last_odd *= scale;
            jn *= scale;
            j0 *= scale;
            j1 *= scale;
        }
        let order = j - 1;
        if order == n {
            jn = bj;
        }
        if order % 2 == 0 {
            if order == 0 {
                sum += bj;
                j0 = bj;
            } else {
                sum += 2.0 * bj;
                let k = (order / 2) as f64;
                if (order / 2) % 2 == 0 {
                    s0 += bj / k;
                } else {
                    s0 -= bj / k;
                }
            }
        } else {
            let kk = (order + 1) / 2;
            let k = kk as f64;
            if kk % 2 == 0 {
                s1 += (bj - last_odd) / k;
            } else {
                s1 -= (bj - last_odd) / k;
            }
            last_odd = bj;
            if order == 1 {
                j1 = bj;
            }
        }
        j -= 1;
    }
    let inv = 1.0 / sum;
    let jn = jn * inv;
    let j0 = j0 * inv;
    let j1 = j1 * inv;
    let s0 = s0 * inv;
    let s1 = s1 * inv;
    let lg = p_ln(0.5 * x) + EULER_GAMMA;
    let two_over_pi = 2.0 / PI;
    let y0 = two_over_pi * (lg * j0 - 2.0 * s0);
    let y1 = two_over_pi * (lg * j1 - j0 / x + s1);
    (jn, y0, y1)
}
/// Hankel asymptotic expansion for J_n(x), Y_n(x) with x ≥ 25.
/// Returns `None` when the series does not converge to ≈1e-16 (n too large).
fn bessel_hankel(n: i32, x: f64) -> Option<(f64, f64)> {
    let mu = 4.0 * (n as f64) * (n as f64);
    let mut p = 1.0;
    let mut q = 0.0;
    let mut term = 1.0;
    let mut prev = f64::INFINITY;
    let mut k = 1;
    let mut converged = false;
    while k < 80 {
        let kf = k as f64;
        term *= (mu - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (kf * 8.0 * x);
        if p_abs(term) >= prev {
            break;
        }
        prev = p_abs(term);
        if k % 2 == 1 {
            if (k / 2) % 2 == 0 {
                q += term;
            } else {
                q -= term;
            }
        } else if (k / 2) % 2 == 0 {
            p += term;
        } else {
            p -= term;
        }
        if prev < 1e-17 {
            converged = true;
            break;
        }
        k += 1;
    }
    if !converged && prev > 1e-15 {
        return None;
    }
    // cos and sin of χ = x − (2n + 1)π/4 from cos x and sin x (reduced
    // exactly by the math library) and cos, sin of (2n + 1)π/4 = ±√½:
    // rounding χ itself costs ulp(x) absolutely (1e-11 relative at 4e5).
    let (cx, sx) = (p_cos(x), p_sin(x));
    let (cphi, sphi) = match n.rem_euclid(4) {
        0 => (1.0, 1.0),
        1 => (-1.0, 1.0),
        2 => (-1.0, -1.0),
        _ => (1.0, -1.0),
    };
    let c = core::f64::consts::FRAC_1_SQRT_2 * (cx * cphi + sx * sphi);
    let s = core::f64::consts::FRAC_1_SQRT_2 * (sx * cphi - cx * sphi);
    let pref = p_sqrt(2.0 / (PI * x));
    Some((pref * (p * c - q * s), pref * (p * s + q * c)))
}
/// Power series for Y_0(x) and Y_1(x), 0 < x ≤ 2.
fn bessel_y01_series(x: f64) -> (f64, f64) {
    let half = 0.5 * x;
    let h2 = half * half;
    let lg = p_ln(half);
    let j0 = bessel_j_series(0, x);
    let j1 = bessel_j_series(1, x);
    // Y_0 = (2/π)[(ln(x/2)+γ) J_0 + Σ_{k≥1} (−1)^{k+1} H_k (x²/4)^k/(k!)²]
    let mut term = 1.0;
    let mut hk = 0.0;
    let mut s0 = 0.0;
    // Y_1 = −2/(πx) + (2/π) ln(x/2) J_1 − (1/π)(x/2) Σ_{k≥0} (−1)^k (H_k + H_{k+1} − 2γ)(x²/4)^k/(k!(k+1)!)
    let mut term1 = 1.0;
    let mut s1 = 0.0;
    let mut k = 0.0;
    while k < 200.0 {
        // Y_1 term for index k (H_k, H_{k+1} known)
        let hk1 = hk + 1.0 / (k + 1.0);
        let t1 = term1 * (hk + hk1 - 2.0 * EULER_GAMMA);
        s1 += t1;
        // advance to k+1
        let kn = k + 1.0;
        term *= h2 / (kn * kn);
        hk = hk1;
        let t0 = term * hk;
        s0 += t0;
        term1 *= -h2 / (kn * (kn + 1.0));
        if p_abs(t0) <= EPS * p_abs(s0) && p_abs(term1) <= EPS * p_abs(s1) {
            break;
        }
        // alternate the sign of the Y_0 series via `term` sign handling
        term = -term;
        k = kn;
    }
    let two_over_pi = 2.0 / PI;
    let y0 = two_over_pi * ((lg + EULER_GAMMA) * j0 + s0);
    let y1 = -two_over_pi / x + two_over_pi * lg * j1 - half * s1 / PI;
    (y0, y1)
}
// @@end bessel_core

// @@begin bessel_j
/// Bessel function of the first kind J_n(x) for integer order n.
pub fn bessel_j(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let mut sign = 1.0;
    let n = if n < 0 {
        if n % 2 != 0 {
            sign = -sign;
        }
        -n
    } else {
        n
    };
    let ax = if x < 0.0 {
        if n % 2 != 0 {
            sign = -sign;
        }
        -x
    } else {
        x
    };
    if ax == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    if ax.is_infinite() {
        return 0.0;
    }
    let v = if ax <= 2.0 * p_sqrt(n as f64 + 1.0) {
        bessel_j_series(n, ax)
    } else if ax < 25.0 {
        bessel_miller(n, ax).0
    } else if let Some((j, _)) = bessel_hankel(n, ax) {
        j
    } else {
        bessel_miller(n, ax).0
    };
    sign * v
}
// @@end bessel_j

// @@begin bessel_y
/// Bessel function of the second kind Y_n(x) for integer order n (x > 0).
pub fn bessel_y(n: i32, x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let mut sign = 1.0;
    let n = if n < 0 {
        if n % 2 != 0 {
            sign = -sign;
        }
        -n
    } else {
        n
    };
    if x < f64::MIN_POSITIVE {
        // As in `bessel_k`: −2/π times the leading terms.
        let k = if n == 0 {
            0.11593151565841245 - p_ln(x)
        } else if n == 1 {
            1.0 / x
        } else {
            f64::INFINITY
        };
        return -sign * k * (2.0 / PI);
    }
    let (y0, y1) = if x <= 2.0 {
        bessel_y01_series(x)
    } else if x < 25.0 {
        let (_, y0, y1) = bessel_miller(0, x);
        (y0, y1)
    } else {
        match (bessel_hankel(0, x), bessel_hankel(1, x)) {
            (Some((_, y0)), Some((_, y1))) => (y0, y1),
            _ => {
                let (_, y0, y1) = bessel_miller(0, x);
                (y0, y1)
            }
        }
    };
    if n == 0 {
        return sign * y0;
    }
    let mut ym = y0;
    let mut y = y1;
    let mut k = 1;
    while k < n {
        let yp = (2.0 * k as f64 / x) * y - ym;
        ym = y;
        y = yp;
        k += 1;
        if y.is_infinite() {
            // It stays so (∞ − ∞ in the next step but one was NaN).
            break;
        }
    }
    sign * y
}
// @@end bessel_y

// @@begin bessel_i
/// Modified Bessel function of the first kind I_n(x) for integer order n.
pub fn bessel_i(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let n = if n < 0 { -n } else { n };
    let mut sign = 1.0;
    let ax = if x < 0.0 {
        if n % 2 != 0 {
            sign = -1.0;
        }
        -x
    } else {
        x
    };
    if ax == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    if ax.is_infinite() {
        return sign * f64::INFINITY;
    }
    if ax > 30.0 {
        // Asymptotic expansion: e^x/sqrt(2πx) Σ (−1)^k a_k(n)/x^k
        let mu = 4.0 * (n as f64) * (n as f64);
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut prev = f64::INFINITY;
        let mut k = 1;
        let mut ok = false;
        while k < 80 {
            let kf = k as f64;
            term *= -(mu - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (kf * 8.0 * ax);
            if p_abs(term) >= prev {
                break;
            }
            prev = p_abs(term);
            sum += term;
            if prev < 1e-17 * p_abs(sum) {
                ok = true;
                break;
            }
            k += 1;
        }
        if ok {
            // In two halves: e^x alone overflows before the value does, and
            // `exp(x − ½ ln(2πx))` lost |x|·ε (365 units of the last place).
            let half = p_exp(0.5 * ax);
            return sign * half * (half / p_sqrt(2.0 * PI * ax)) * sum;
        }
    }
    // Power series (all terms positive).
    let half = 0.5 * ax;
    let mut term = 1.0;
    let mut i = 1;
    while i <= n {
        term *= half / i as f64;
        i += 1;
    }
    if term == 0.0 {
        return 0.0;
    }
    let h2 = half * half;
    let mut sum = term;
    let mut k = 1.0;
    while k < 2000.0 {
        term *= h2 / (k * (n as f64 + k));
        sum += term;
        if term <= EPS * sum {
            break;
        }
        k += 1.0;
    }
    sign * sum
}
// @@end bessel_i

// @@begin bessel_k
/// Modified Bessel function of the second kind K_n(x) for integer order n (x > 0).
///
/// Uses the power series of K₀ and K₁ with the upward recurrence for
/// x ≤ 1, the asymptotic expansion for x ≥ 20 (when it converges) and the
/// trapezoidal rule on K_n(x) = ∫₀^∞ e^{−x cosh t} cosh(nt) dt otherwise,
/// which is spectrally accurate for this integrand.  (For small x the
/// integrand stays near its peak up to t ≈ ln(2n/x), beyond the rule's
/// step budget: K₀(1.7·10⁻²¹⁰) was 85.7, truly 483.1.)
pub fn bessel_k(n: i32, x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let n = if n < 0 { -n } else { n };
    let nf = n as f64;
    if x < f64::MIN_POSITIVE {
        // x/2 has lost digits: the leading terms, ln 2 − γ − ln x, 1/x, ∞.
        return if n == 0 {
            0.11593151565841245 - p_ln(x)
        } else if n == 1 {
            1.0 / x
        } else {
            f64::INFINITY
        };
    }
    if x <= 1.0 {
        let (k0, k1) = bessel_k01_series(x);
        if n == 0 {
            return k0;
        }
        // K_{k+1} = K_{k−1} + (2k/x)·K_k (DLMF 10.29.1): all terms positive,
        // stable upwards; an overflow is the value's own.
        let (mut km, mut k) = (k0, k1);
        let mut j = 1;
        while j < n {
            let kp = km + (2.0 * j as f64 / x) * k;
            km = k;
            k = kp;
            j += 1;
        }
        return k;
    }
    if x >= 20.0 {
        let mu = 4.0 * nf * nf;
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut prev = f64::INFINITY;
        let mut k = 1;
        let mut ok = false;
        while k < 80 {
            let kf = k as f64;
            term *= (mu - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (kf * 8.0 * x);
            if p_abs(term) >= prev {
                break;
            }
            prev = p_abs(term);
            sum += term;
            if prev < 1e-17 * p_abs(sum) {
                ok = true;
                break;
            }
            k += 1;
        }
        if ok {
            return p_sqrt(PI / (2.0 * x)) * p_exp(-x) * sum;
        }
    }
    // Trapezoidal rule on ∫₀^∞ e^{−x cosh t} cosh(nt) dt.  The discretisation
    // error decays like exp(−π²/h) times a factor growing with x and n, so
    // start from a step tuned for sqrt(x² + n²) and halve it until two
    // successive results agree to working precision (a reliable stopping
    // rule because the error is exponentially small in 1/h).
    let scale = p_sqrt(x * x + nf * nf);
    let mut h = PI * PI / (scale + 45.0);
    let mut prev = bessel_k_trapezoid(nf, x, h);
    let mut refinements = 0;
    while refinements < 8 {
        h *= 0.5;
        let cur = bessel_k_trapezoid(nf, x, h);
        if p_abs(cur - prev) <= 4.0 * EPS * p_abs(cur) {
            return cur;
        }
        prev = cur;
        refinements += 1;
    }
    prev
}
/// K₀(x) and K₁(x) for 0 < x ≤ 1 from their power series (DLMF 10.31.2 and
/// 10.31.1 with n = 1), q = x²/4, H_k the harmonic numbers:
///
/// K₀ = −(ln(x/2) + γ)·Σ q^k/k!² + Σ H_k·q^k/k!²,
/// K₁ = 1/x + (x/2)·[(ln(x/2) + γ)·Σ c_k − ½·Σ (H_k + H_{k+1})·c_k],
/// c_k = q^k/(k!·(k+1)!).  No cancellation worth a bit for 0 < x ≤ 1.
fn bessel_k01_series(x: f64) -> (f64, f64) {
    let half = 0.5 * x;
    let q = half * half;
    let l = p_ln(half) + EULER_GAMMA;
    // k = 0 terms: H_0 = 0, H_1 = 1.
    let mut t0 = 1.0; // q^k/k!²
    let mut t1 = 1.0; // q^k/(k!(k+1)!)
    let mut h = 0.0; // H_k
    let mut i0 = 1.0;
    let mut s0 = 0.0;
    let mut c1 = 1.0;
    let mut s1 = 1.0; // Σ (H_k + H_{k+1}) c_k
    let mut k = 1.0;
    while k < 60.0 {
        t0 *= q / (k * k);
        t1 *= q / (k * (k + 1.0));
        h += 1.0 / k;
        i0 += t0;
        s0 += h * t0;
        c1 += t1;
        s1 += (2.0 * h + 1.0 / (k + 1.0)) * t1;
        if t0 <= 1e-17 * i0 && t1 <= 1e-17 * c1 {
            break;
        }
        k += 1.0;
    }
    let k0 = s0 - l * i0;
    let k1 = 1.0 / x + half * (l * c1 - 0.5 * s1);
    (k0, k1)
}
/// One trapezoidal-rule evaluation of ∫₀^∞ e^{−x cosh t} cosh(nt) dt with step `h`.
fn bessel_k_trapezoid(nf: f64, x: f64, h: f64) -> f64 {
    // Peak of e^{−x cosh t + n t} lies at sinh t = n/x.
    let r = nf / x;
    let t_peak = p_ln(r + p_sqrt(r * r + 1.0));
    let mut sum = 0.5 * p_exp(-x);
    let mut j = 1;
    while j < 100000 {
        let t = h * j as f64;
        let ch = 0.5 * (p_exp(t) + p_exp(-t));
        let a = -x * ch;
        let f = 0.5 * (p_exp(a + nf * t) + p_exp(a - nf * t));
        sum += f;
        if t > t_peak + 1.0 && f <= 1e-17 * sum {
            break;
        }
        j += 1;
    }
    h * sum
}
// @@end bessel_k

// @@begin orthopoly
/// 2⁵¹²: past it both terms of a recurrence are divided by it, which is exact,
/// so that no step subtracts ∞ from ∞ (`T₅(1e300)` was NaN, truly +∞).
const POLY_BIG: f64 = 1.3407807929942597e154;
/// `p·2^(512·shifts)`.
fn poly_unscaled(p: f64, shifts: i32) -> f64 {
    let mut p = p;
    let mut left = shifts;
    while left > 0 && p.is_finite() {
        p *= POLY_BIG;
        left -= 1;
    }
    p
}
/// The sign that `steps` more factors `x` give.  A step that leaves the range
/// from below 2⁵¹² has |x| > 2⁵⁰⁰: the leading term is all there is.
fn poly_sign(steps: i32, x: f64) -> f64 {
    if x < 0.0 && steps % 2 != 0 { -1.0 } else { 1.0 }
}
/// Legendre polynomial P_n(x) (P_{−n} = P_{n−1}).
pub fn legendre_p(n: i32, x: f64) -> f64 {
    let n = if n < 0 { -n - 1 } else { n };
    if n == 0 {
        return 1.0;
    }
    let mut pm = 1.0;
    let mut p = x;
    let mut k = 1;
    let mut shifts = 0;
    while k < n {
        let kf = k as f64;
        let pn = ((2.0 * kf + 1.0) * x * p - kf * pm) / (kf + 1.0);
        pm = p;
        p = pn;
        k += 1;
        if p_abs(p) > POLY_BIG {
            if p.is_infinite() {
                return p * poly_sign(n - k, x);
            }
            p *= 1.0 / POLY_BIG;
            pm *= 1.0 / POLY_BIG;
            shifts += 1;
        }
    }
    poly_unscaled(p, shifts)
}
/// Chebyshev polynomial of the first kind T_n(x) (T_{−n} = T_n).
pub fn chebyshev_t(n: i32, x: f64) -> f64 {
    let n = if n < 0 { -n } else { n };
    if n == 0 {
        return 1.0;
    }
    let mut tm = 1.0;
    let mut t = x;
    let mut k = 1;
    let mut shifts = 0;
    while k < n {
        let tn = 2.0 * x * t - tm;
        tm = t;
        t = tn;
        k += 1;
        if p_abs(t) > POLY_BIG {
            if t.is_infinite() {
                return t * poly_sign(n - k, x);
            }
            t *= 1.0 / POLY_BIG;
            tm *= 1.0 / POLY_BIG;
            shifts += 1;
        }
    }
    poly_unscaled(t, shifts)
}
/// Chebyshev polynomial of the second kind U_n(x) (U_{−n} = −U_{n−2}).
pub fn chebyshev_u(n: i32, x: f64) -> f64 {
    if n == -1 {
        return 0.0;
    }
    let (n, sign) = if n < 0 { (-n - 2, -1.0) } else { (n, 1.0) };
    if n == 0 {
        return sign;
    }
    let mut um = 1.0;
    let mut u = 2.0 * x;
    let mut k = 1;
    let mut shifts = 0;
    while k < n {
        let un = 2.0 * x * u - um;
        um = u;
        u = un;
        k += 1;
        if p_abs(u) > POLY_BIG {
            if u.is_infinite() {
                return sign * u * poly_sign(n - k, x);
            }
            u *= 1.0 / POLY_BIG;
            um *= 1.0 / POLY_BIG;
            shifts += 1;
        }
    }
    sign * poly_unscaled(u, shifts)
}
/// Physicists' Hermite polynomial H_n(x), n ≥ 0 (NaN for n < 0).
pub fn hermite_h(n: i32, x: f64) -> f64 {
    if n < 0 {
        return f64::NAN;
    }
    if n == 0 {
        return 1.0;
    }
    let mut hm = 1.0;
    let mut h = 2.0 * x;
    let mut k = 1;
    let mut shifts = 0;
    while k < n {
        let hn = 2.0 * x * h - 2.0 * k as f64 * hm;
        hm = h;
        h = hn;
        k += 1;
        if p_abs(h) > POLY_BIG {
            if h.is_infinite() {
                return h * poly_sign(n - k, x);
            }
            h *= 1.0 / POLY_BIG;
            hm *= 1.0 / POLY_BIG;
            shifts += 1;
        }
    }
    poly_unscaled(h, shifts)
}
/// Laguerre polynomial L_n(x), n ≥ 0 (NaN for n < 0).
pub fn laguerre_l(n: i32, x: f64) -> f64 {
    if n < 0 {
        return f64::NAN;
    }
    if n == 0 {
        return 1.0;
    }
    let mut lm = 1.0;
    let mut l = 1.0 - x;
    let mut k = 1;
    let mut shifts = 0;
    while k < n {
        let kf = k as f64;
        let ln = ((2.0 * kf + 1.0 - x) * l - kf * lm) / (kf + 1.0);
        lm = l;
        l = ln;
        k += 1;
        if p_abs(l) > POLY_BIG {
            if l.is_infinite() {
                return l * poly_sign(n - k, -x);
            }
            l *= 1.0 / POLY_BIG;
            lm *= 1.0 / POLY_BIG;
            shifts += 1;
        }
    }
    poly_unscaled(l, shifts)
}
// @@end orthopoly

// @@begin fibonacci
/// `(F_m, F_{m+1})` by fast doubling.
///
/// Exact 128-bit integer arithmetic for m ≤ 185 (F_186 < 2¹²⁸), then
/// correctly rounded to `f64`; `f64` doubling beyond that (O(log m) roundings).
fn fib_pair(m: u32) -> (f64, f64) {
    if m <= 185 {
        let mut a: u128 = 0;
        let mut b: u128 = 1;
        let mut bit = 31;
        while bit >= 0 {
            let d = a * (2 * b - a);
            let e = a * a + b * b;
            a = d;
            b = e;
            if (m >> bit) & 1 == 1 {
                let t = a + b;
                a = b;
                b = t;
            }
            bit -= 1;
        }
        return (a as f64, b as f64);
    }
    let mut a = 0.0;
    let mut b = 1.0;
    let mut bit = 31;
    while bit >= 0 {
        let d = a * (2.0 * b - a);
        let e = a * a + b * b;
        a = d;
        b = e;
        if (m >> bit) & 1 == 1 {
            let t = a + b;
            a = b;
            b = t;
        }
        bit -= 1;
    }
    (a, b)
}
/// `φˣ = e^(x·ln φ)` for a real `x`.  The product `x·ln φ` is formed in two
/// parts (Dekker's product with Veltkamp's split, `ln φ` in two doubles),
/// so the relative error stays near 1e-16 for large `|x|`, where the
/// rounded product alone costs `|x·ln φ|` units in the last place.
fn phi_pow(x: f64) -> f64 {
    let hi = 0.48121182505960347;
    let lo = -2.3257817013462736e-17;
    let p = x * hi;
    if p_abs(p) > 800.0 {
        // Beyond the exponent range either way (and no split of a huge `x`).
        return p_exp(p);
    }
    let c = 134217729.0 * x;
    let xh = c - (c - x);
    let xl = x - xh;
    let ch = 134217729.0 * hi;
    let hh = ch - (ch - hi);
    let hl = hi - hh;
    let e = ((xh * hh - p) + xh * hl + xl * hh) + xl * hl;
    let t = e + x * lo;
    let v = p_exp(p);
    if v == f64::INFINITY {
        // Beyond the range (`∞·t` with a negative `t` is no number).
        return v;
    }
    v + v * t
}
/// cos(πx) with exact argument reduction, and with relative accuracy next
/// to its zeros: at distance `g` from a half-integer it is `±sin(πg)` with
/// `g` formed exactly.
fn fib_cos_pi(x: f64) -> f64 {
    let n = p_floor(x + 0.5);
    let r = x - n;
    let g = 0.5 - p_abs(r);
    let c = p_sin(PI * g);
    if is_even(n) { c } else { -c }
}
/// The Fibonacci (`lucas = false`) or Lucas function of a finite real `x`
/// that is not an integer, as the evaluator continues them (SymPy, mpmath):
/// `F(x) = (φˣ − cos(πx)·φ⁻ˣ)/√5`, `L(x) = φˣ + cos(πx)·φ⁻ˣ`.
///
/// For `|x| < 1` the two terms of `F` are regrouped as
/// `2·sinh(x·ln φ) + 2·sin²(πx/2)·φ⁻ˣ`, which does not cancel next to the
/// zero at 0.  On the negative axis both functions oscillate and their
/// zeros (next to the half-integers) are reached by a true cancellation:
/// the error there is ≈ 1e-15 of the larger term, as for any `f64`
/// evaluation at a zero.  A half-integer has the cosine 0 exactly.
///
/// No intermediate leaves the range before the value does: `φ⁻ˣ` is formed
/// as a square (a small cosine times a `φ⁻ˣ` beyond the range is finite),
/// and `F` takes `1/√5` into the powers, `φˣ/√5 = φ^(x−2)·(φ²/√5)`.
fn fib_real(x: f64, lucas: bool) -> f64 {
    if !lucas && p_abs(x) < 1.0 {
        let t = x * 0.48121182505960347;
        let t2 = t * t;
        // sinh t, |t| < 0.49: the series through t¹⁵ (next term < 1e-19).
        let mut term = t;
        let mut sinh = t;
        let mut k = 1.0;
        while k < 8.0 {
            term = term * t2 / ((2.0 * k) * (2.0 * k + 1.0));
            sinh += term;
            k += 1.0;
        }
        let s = sin_pi(0.5 * x);
        return (2.0 * sinh + 2.0 * s * s * phi_pow(-x)) / 2.23606797749979;
    }
    // A half-integer has the cosine 0 exactly (and `0·∞` far down the
    // negative axis is 0).
    let half_integer = is_int(2.0 * x);
    if lucas {
        let h = phi_pow(-0.5 * x);
        let tail = if half_integer {
            0.0
        } else {
            fib_cos_pi(x) * h * h
        };
        return phi_pow(x) + tail;
    }
    // φ²/√5
    let k = 1.1708203932499368;
    let h = phi_pow(-0.5 * x - 1.0);
    let tail = if half_integer {
        0.0
    } else {
        fib_cos_pi(x) * k * h * h
    };
    phi_pow(x - 2.0) * k - tail
}
/// Fibonacci function `F(x)`: the Fibonacci number `F_n` at an integer `n`
/// (exact for |n| ≤ 185 by 128-bit doubling, ≈ 1e-15 beyond;
/// F_{−n} = (−1)^{n+1} F_n), and `(φˣ − cos(πx)·φ⁻ˣ)/√5` at any other real
/// `x`, the value the evaluator gives (NaN up to 0.60.0).
pub fn fibonacci(n: f64) -> f64 {
    if n == f64::INFINITY {
        return f64::INFINITY;
    }
    if !n.is_finite() {
        return f64::NAN;
    }
    if !is_int(n) {
        return fib_real(n, false);
    }
    let m = p_abs(n);
    // F_1477 and L_1476 are beyond the range; the doubling would subtract ∞.
    if m > 2000.0 {
        return if n < 0.0 && is_even(m) {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let v = fib_pair(m as u32).0;
    if n < 0.0 && is_even(m) { -v } else { v }
}
/// Lucas function `L(x)`: the Lucas number `L_n` at an integer `n`
/// (L_{−n} = (−1)^n L_n), and `φˣ + cos(πx)·φ⁻ˣ` at any other real `x`, the
/// value the evaluator gives (NaN up to 0.60.0).
pub fn lucas(n: f64) -> f64 {
    if n == f64::INFINITY {
        return f64::INFINITY;
    }
    if !n.is_finite() {
        return f64::NAN;
    }
    if !is_int(n) {
        return fib_real(n, true);
    }
    let m = p_abs(n);
    // F_1477 and L_1476 are beyond the range; the doubling would subtract ∞.
    if m > 2000.0 {
        return if n < 0.0 && !is_even(m) {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let (f, f1) = fib_pair(m as u32);
    // `L_n = 2·F_{n+1} − F_n`.  Beyond the range it is infinite as `F_{n+1}`
    // is (`∞ − ∞` was NaN up to 0.60.0, from n = 1476), and where only
    // `2·F_{n+1}` leaves the range it is `F_{n+1} + F_{n−1}`.
    let v = if f1 == f64::INFINITY {
        f1
    } else if 2.0 * f1 == f64::INFINITY {
        f1 + (f1 - f)
    } else {
        2.0 * f1 - f
    };
    if n < 0.0 && !is_even(m) { -v } else { v }
}
// @@end fibonacci

// @@begin harmonic
/// Harmonic number H_n = Σ_{k=1}^{n} 1/k, extended to real n as ψ(n+1) + γ.
///
/// Direct (reverse-order) summation for integer 0 ≤ n ≤ 100, the series
/// [`harmonic_small`] for |n| ≤ ½, digamma beyond.  Negative integers are
/// poles and return NaN.
pub fn harmonic(n: f64) -> f64 {
    if n.is_nan() {
        return f64::NAN;
    }
    if n == f64::INFINITY {
        return f64::INFINITY;
    }
    if is_int(n) {
        if n < 0.0 {
            return f64::NAN;
        }
        if n <= 100.0 {
            let mut sum = 0.0;
            let mut k = n;
            while k >= 1.0 {
                sum += 1.0 / k;
                k -= 1.0;
            }
            return sum;
        }
    }
    if p_abs(n) <= 0.5 {
        return harmonic_small(n);
    }
    digamma(n + 1.0) + EULER_GAMMA
}
/// ζ(k) − 1 for k = 2 … 33.
const ZETA_MINUS_ONE: [f64; 32] = [
    0.6449340668482264,
    0.2020569031595943,
    0.08232323371113819,
    0.03692775514336993,
    0.01734306198444914,
    0.008349277381922827,
    0.00407735619794434,
    0.0020083928260822143,
    0.0009945751278180853,
    0.0004941886041194645,
    0.0002460865533080483,
    0.00012271334757848915,
    6.124813505870483e-05,
    3.058823630702049e-05,
    1.528225940865187e-05,
    7.637197637899763e-06,
    3.81729326499984e-06,
    1.908212716553939e-06,
    9.539620338727962e-07,
    4.769329867878064e-07,
    2.38450502727733e-07,
    1.1921992596531106e-07,
    5.960818905125948e-08,
    2.980350351465228e-08,
    1.4901554828365043e-08,
    7.45071178983543e-09,
    3.725334024788457e-09,
    1.862659723513049e-09,
    9.313274324196682e-10,
    4.656629065033784e-10,
    2.3283118336765053e-10,
    1.164155017270052e-10,
];
/// H(x) for |x| ≤ ½: the Maclaurin series of ψ(1 + x) + γ,
/// Σ_{k≥1} (−1)^{k+1} ζ(k+1) x^k, as x/(1 + x) + Σ (−1)^{k+1} (ζ(k+1) − 1) x^k
/// (terms below 4⁻ᵏ), accurate relative to H(x) ≈ ζ(2)x.  ψ(1 + x) + γ
/// cancels there: `harmonic(10⁻⁹)` was off by 6·10⁻⁸, and `harmonic` of a
/// number below 10⁻¹⁶ was 4.4·10⁻¹⁶ (one ulp of γ).
fn harmonic_small(x: f64) -> f64 {
    let mut acc = 0.0;
    let mut k = ZETA_MINUS_ONE.len();
    while k > 0 {
        k -= 1;
        acc = ZETA_MINUS_ONE[k] - x * acc;
    }
    x / (1.0 + x) + x * acc
}
// @@end harmonic

// @@begin factorial2
/// Double factorial n!! for integer n ≥ −1 (odd negative n via
/// n!! = (n+2)!!/(n+2); even negative n return NaN), and for a non-integer
/// n its continuation 2^(n/2)·(π/2)^((cos πn − 1)/4)·Γ(n/2 + 1), as
/// `evalf` (mpmath's `fac2`; NaN before 0.54).
pub fn factorial2(n: f64) -> f64 {
    if n.is_nan() {
        return f64::NAN;
    }
    if n == f64::INFINITY {
        return n;
    }
    if !is_int(n) {
        let e = (cos_pi(n) - 1.0) / 4.0;
        return p_powf(2.0, n / 2.0) * p_powf(PI / 2.0, e) * gamma_above(n / 2.0);
    }
    if n > 300.0 {
        // 301!! is beyond the range; the loop below never ended at 1e300.
        return f64::INFINITY;
    }
    if n >= -1.0 {
        let mut acc = 1.0;
        let mut k = n;
        while k > 1.0 {
            acc *= k;
            k -= 2.0;
        }
        return acc;
    }
    if is_even(n) {
        return f64::NAN;
    }
    if n < -400.0 {
        // Below the smallest number from n = −313 on.
        return 0.0;
    }
    // n odd, n ≤ −3: n!! = 1 / ((n+2)(n+4)···(−1))
    let mut acc = 1.0;
    let mut k = n + 2.0;
    while k <= -1.0 {
        acc *= k;
        k += 2.0;
    }
    1.0 / acc
}
// @@end factorial2

// @@begin pochhammer
/// Rising factorial (Pochhammer symbol) (x)_n = Γ(x+n)/Γ(x).
///
/// Integer |n| ≤ 1000 uses a direct product; otherwise Γ/ln Γ with sign
/// handling.  Poles of Γ(x+n) not cancelled by a pole of Γ(x) return NaN.
pub fn rising_factorial(x: f64, n: f64) -> f64 {
    if x.is_nan() || n.is_nan() {
        return f64::NAN;
    }
    if is_int(n) && p_abs(n) <= 1000.0 {
        let mut acc = 1.0;
        if n >= 0.0 {
            // A factor x + i is zero: the product is 0 even where the
            // factors before it overflow (inf·0 was NaN: (−949)₅₅₀).
            if is_int(x) && x <= 0.0 && x + n - 1.0 >= 0.0 {
                return 0.0;
            }
            let mut i = 0.0;
            while i < n {
                acc *= x + i;
                i += 1.0;
            }
            return acc;
        }
        let mut i = 1.0;
        while i <= -n {
            acc *= x - i;
            i += 1.0;
        }
        return 1.0 / acc;
    }
    let top = x + n;
    if is_gamma_pole(x) {
        // A non-integer n keeps x + n off the poles (rounding may land the
        // computed `top` on an integer: (−6.1·10¹⁵)_{1/2} was NaN, truly 0).
        return if is_int(n) && is_gamma_pole(top) {
            f64::NAN
        } else {
            0.0
        };
    }
    if is_gamma_pole(top) {
        return f64::NAN;
    }
    if x >= 20.0 && top >= 20.0 && top < 170.0 && x < 170.0 {
        return gamma(top) / gamma(x) * (1.0 + sum_error(x, n, top) * psi_about(top));
    }
    if x >= 20.0 && top >= 20.0 && top.is_finite() {
        // ln Γ(x + n) − ln Γ(x) by Stirling's series, the difference formed
        // without cancellation: `lgamma(top) − lgamma(x)` lost `|ln Γ|·ε`,
        // 3e-11 relative at (2628 − 15.6)₍₁₅.₆₎.
        return p_exp(
            (x - 0.5) * p_ln1p(n / x) + n * p_ln(top) - n + stirling_corr(top) - stirling_corr(x),
        );
    }
    if p_abs(x) < 170.0 && p_abs(top) < 170.0 {
        // Both Γ values in range: their quotient keeps the relative accuracy
        // that exp(ln Γ − ln Γ) loses to |ln Γ|·ε (450 ulps at
        // (6.1·10⁻²⁸⁰)_{1/2}).
        let (gt, gx) = (gamma(top), gamma(x));
        if gt.is_finite() && gx.is_finite() && gx != 0.0 {
            return gt / gx;
        }
    }
    let sign = gamma_sign(top) * gamma_sign(x);
    sign * p_exp(lgamma(top) - lgamma(x))
}
/// Falling factorial x^(n) = x(x−1)···(x−n+1) = Γ(x+1)/Γ(x−n+1).
///
/// For `u = x + 1 ≥ 20` and `u − n ≥ 20` (and a non-integer or large `n`)
/// `ln Γ(u) − ln Γ(u − n) = n ln u − (u − n − ½)·ln(1 − n/u) − n + c(u) −
/// c(u − n)`, where `u − n` only enters a coefficient: forming `x − n + 1`
/// first rounded it away for `x ≫ n` (`falling_factorial(2.7·10¹⁷, 11.7)`
/// was 1, truly 2.2·10²⁰⁴).
pub fn falling_factorial(x: f64, n: f64) -> f64 {
    if x.is_nan() || n.is_nan() {
        return f64::NAN;
    }
    if !is_int(n) && is_gamma_pole(x + 1.0) {
        // Γ(x + 1) has a pole and Γ(x − n + 1) does not.
        return f64::NAN;
    }
    if is_int(n) {
        // The product passes through the factor 0 (Γ(x+1)/Γ(x−n+1) with a
        // pole below): forming x − n + 1 first could round it away
        // (falling_factorial(3, 6.1·10¹⁶) was NaN).
        if is_int(x) && x >= 0.0 && n > x {
            return 0.0;
        }
        if p_abs(n) <= 1000.0 {
            // Direct product of the factors x − i (n ≥ 0) or 1/(x + i)
            // (n < 0), each rounded once: going through x − n + 1 lost x
            // near 0 (falling_factorial(1.7e-16, 3) was 0, truly 3.4e-16).
            let mut acc = 1.0;
            let mut i = 0.0;
            if n >= 0.0 {
                while i < n {
                    acc *= x - i;
                    i += 1.0;
                }
                return acc;
            }
            while i < -n {
                i += 1.0;
                acc *= x + i;
            }
            return 1.0 / acc;
        }
    }
    let u = x + 1.0;
    let v = u - n;
    if u >= 20.0 && v >= 20.0 && u < 170.0 && v < 170.0 {
        let up = sum_error(x, 1.0, u);
        let down = up + sum_error(u, -n, v);
        return gamma(u) / gamma(v) * (1.0 + up * psi_about(u) - down * psi_about(v));
    }
    if !(is_int(n) && p_abs(n) <= 1000.0) && u >= 20.0 && u - n >= 20.0 && u.is_finite() {
        return p_exp(
            n * p_ln(u) - (u - n - 0.5) * p_ln1p(-n / u) - n + stirling_corr(u)
                - stirling_corr(u - n),
        );
    }
    if is_int(n) && n > x {
        // (−1)ⁿ·(−x)₍ₙ₎: in `x − n + 1` a small x is lost
        // (falling_factorial(1.6e-12, 1e5) was 0, truly −4.5e456556).
        let v = rising_factorial(-x, n);
        return if is_even(n) { v } else { -v };
    }
    rising_factorial(x - n + 1.0, n)
}
// @@end pochhammer

// @@begin expint_core
/// Where Ei, Shi and Chi switch from their power series to the asymptotic
/// expansion DLMF 6.12.2: its smallest term is ~e^{−x}·√(2πx) and its
/// remainder at most 1 + χ(n+1) ≈ 9 times that (DLMF 6.12(i)), below 2⁻⁵⁶
/// from x = 45 on.
const EI_ASYM: f64 = 45.0;
/// The positive zero x₀ of Ei, as `EI_ZERO_HI + EI_ZERO_LO` (mpmath
/// `findroot(ei, 0.37)` at 50 digits: 0.37250741078136663446199186658…).
const EI_ZERO_HI: f64 = 0.3725074107813666;
const EI_ZERO_LO: f64 = 1.3140183414386028e-17;
/// e^{x₀} (which is the zero μ of li, since li(x) = Ei(ln x)).
const EI_ZERO_EXP: f64 = 1.451369234883381;
/// Ei(x) = γ + ln|x| + Σ_{k≥1} x^k/(k·k!) (DLMF 6.6.1; for x < 0 it is
/// −E₁(−x) by DLMF 6.6.2 and 6.2.6).  Every term is positive for x > 0;
/// used for −1 ≤ x < 45 away from the zero of Ei.
fn ei_series(x: f64) -> f64 {
    let mut t = 1.0;
    let mut s = 0.0;
    let mut k = 1.0;
    while k < 400.0 {
        t *= x / k;
        let term = t / k;
        s += term;
        if p_abs(term) <= 1e-17 * p_abs(s) {
            break;
        }
        k += 1.0;
    }
    EULER_GAMMA + p_ln(p_abs(x)) + s
}
/// e^t·E₁(t) for real t ≥ 1: the continued fraction DLMF 6.9.1 (the case
/// a = 0 of DLMF 8.9.2) in its even contraction
/// 1/(t + 1 − 1²/(t + 3 − 2²/(t + 5 − …))), evaluated backwards from a
/// depth fixed by t (a few ulps for t ≥ 1; backward evaluation does not
/// accumulate the rounding errors of the forward Lentz products).
fn e1_scaled_cf(t: f64) -> f64 {
    let mut k = p_floor(12.0 + 95.0 / t);
    let mut v = 0.0;
    while k >= 1.0 {
        v = -(k * k) / (t + 2.0 * k + 1.0 + v);
        k -= 1.0;
    }
    1.0 / (t + 1.0 + v)
}
/// x·e^{−x}·Ei(x) for x ≥ 45: the asymptotic expansion DLMF 6.12.2,
/// Σ k!/x^k, summed until its terms drop below 1e-17 (or start to grow).
fn ei_asym_scaled(x: f64) -> f64 {
    let mut t = 1.0;
    let mut s = 1.0;
    let mut k = 1.0;
    while k < 200.0 {
        let next = t * k / x;
        if next > t {
            break;
        }
        t = next;
        s += t;
        if t <= 1e-17 * s {
            break;
        }
        k += 1.0;
    }
    s
}
/// e^x·s/x for x > 0 without overflowing in e^x first (the product is
/// finite up to x ≈ 716 when s ≈ 1).
fn exp_times_over(x: f64, s: f64) -> f64 {
    if x > 700.0 {
        let h = p_exp(0.5 * x);
        h * (h * (s / x))
    } else {
        p_exp(x) * (s / x)
    }
}
/// F(x₀ + h) for a function F with F(x₀) = 0 and F′(t) = N(t)/t, where
/// N^{(k)}(x₀) = n0·σ^{k/2} for even k and n1·σ^{(k−1)/2} for odd k:
/// Ei, Chi and Ci with N = exp, cosh, cos (DLMF 6.2.5, 6.2.16, 6.2.11).
/// The Taylor coefficients of N(x₀+s)/(x₀+s) = Σ a_k s^k satisfy
/// x₀·a_k + a_{k−1} = N^{(k)}(x₀)/k!, so F(x₀+h) = Σ a_k h^{k+1}/(k+1),
/// convergent for |h| < x₀.  Near the zero this keeps the relative
/// accuracy that cancellation in the defining power series loses.
fn zero_taylor(h: f64, x0: f64, n0: f64, n1: f64, sigma: f64) -> f64 {
    let mut a = 0.0;
    let mut sum = 0.0;
    let mut hp = h;
    let mut inv_fact = 1.0;
    let mut sk = 1.0;
    let mut k = 0.0;
    while k < 80.0 {
        let even = is_even(k);
        let d = if even { n0 } else { n1 } * sk * inv_fact;
        a = (d - a) / x0;
        let term = a * hp / (k + 1.0);
        sum += term;
        if k >= 2.0 && p_abs(term) <= 1e-17 * p_abs(sum) {
            break;
        }
        if !even {
            sk *= sigma;
        }
        k += 1.0;
        inv_fact /= k;
        hp *= h;
    }
    sum
}
/// Ei(x₀ + h) near the zero x₀ of Ei (|h| ≤ 0.1).
fn ei_near_zero(h: f64) -> f64 {
    zero_taylor(h, EI_ZERO_HI, EI_ZERO_EXP, EI_ZERO_EXP, 1.0)
}
// @@end expint_core

// @@begin exp_integral_ei
/// Exponential integral Ei(x) (the principal value DLMF 6.2.5): real for
/// every real x ≠ 0, Ei(0) = −∞, Ei(−∞) = 0, Ei(+∞) = +∞.
pub fn exp_integral_ei(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let h = (x - EI_ZERO_HI) - EI_ZERO_LO;
    if p_abs(h) <= 0.1 {
        return ei_near_zero(h);
    }
    if x < -1.0 {
        // Ei(x) = −E₁(−x) (DLMF 6.2.6).
        return -p_exp(x) * e1_scaled_cf(-x);
    }
    if x < EI_ASYM {
        return ei_series(x);
    }
    exp_times_over(x, ei_asym_scaled(x))
}
// @@end exp_integral_ei

// @@begin log_integral
/// The zero μ of li (the Ramanujan–Soldner constant) as
/// `LI_ZERO_HI + LI_ZERO_LO` (mpmath: 1.4513692348833810502839684858920…).
const LI_ZERO_HI: f64 = 1.451369234883381;
const LI_ZERO_LO: f64 = -4.82713642696033e-17;
/// Logarithmic integral li(x) = Ei(ln x) (DLMF 6.2.8): real for x ≥ 0,
/// NaN for x < 0 (where li is not real), li(0) = 0, li(1) = −∞.
///
/// For |ln x| ≥ 1 the value is computed as x·(e^{−L}·Ei(L)) with L = ln x:
/// the scaled function e^{−L}·Ei(L) has relative condition number ≈ 1, so
/// the rounding of L costs one ulp, where Ei(L) itself would amplify it by
/// L (up to 709).
pub fn log_integral(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == 1.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    // Near μ: ln x − ln μ = ln(1 + (x − μ)/μ), and ln μ is the zero of Ei.
    let r = ((x - LI_ZERO_HI) - LI_ZERO_LO) / LI_ZERO_HI;
    if p_abs(r) <= 0.1 {
        return ei_near_zero(p_ln1p(r));
    }
    let l = p_ln(x);
    if p_abs(l) < 1.0 {
        return ei_series(l);
    }
    if l < 0.0 {
        // Ei(L) = −E₁(−L) = −e^{L}·(e^{−L}E₁(−L)) and e^{L} = x.
        return -x * e1_scaled_cf(-l);
    }
    if l < EI_ASYM {
        return x * (p_exp(-l) * ei_series(l));
    }
    x * (ei_asym_scaled(l) / l)
}
// @@end log_integral

// @@begin hyperbolic_integrals
/// The zero of Chi as `CHI_ZERO_HI + CHI_ZERO_LO` (mpmath
/// `findroot(chi, 0.52)`: 0.52382257138986440645095829438…).
const CHI_ZERO_HI: f64 = 0.5238225713898644;
const CHI_ZERO_LO: f64 = -2.6671382575502846e-17;
/// cosh and sinh at the zero of Chi.
const CHI_ZERO_COSH: f64 = 1.1403609569334683;
const CHI_ZERO_SINH: f64 = 0.5481086681473077;
/// Hyperbolic sine integral Shi(x) = ∫₀ˣ sinh(t)/t dt (DLMF 6.2.15): odd,
/// real on the whole real line.
pub fn sinh_integral(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let s = p_abs(x);
    let v = if s == f64::INFINITY {
        f64::INFINITY
    } else if s <= EI_ASYM {
        // Σ x^{2n+1}/((2n+1)·(2n+1)!) (DLMF 6.6.5 with Shi(x) = −i·Si(ix),
        // DLMF 6.5.3): every term positive.  Multiplying by x twice (not by
        // a rounded x²) keeps the rounding of x² from being amplified.
        let mut t = s;
        let mut sum = s;
        let mut n = 1.0;
        while n < 100.0 {
            t = t * s * s / ((2.0 * n) * (2.0 * n + 1.0));
            let term = t / (2.0 * n + 1.0);
            sum += term;
            if term <= 1e-17 * sum {
                break;
            }
            n += 1.0;
        }
        sum
    } else {
        // Shi = (Ei + E₁)/2 (DLMF 6.5.3); E₁(x) < e^{−45} is negligible.
        exp_times_over(s, 0.5 * ei_asym_scaled(s))
    };
    if x < 0.0 { -v } else { v }
}
/// Hyperbolic cosine integral Chi(x) = γ + ln x + ∫₀ˣ (cosh t − 1)/t dt
/// (DLMF 6.2.16): real for x > 0, NaN for x < 0 (Chi(−x) = Chi(x) + iπ),
/// Chi(0) = −∞.
pub fn cosh_integral(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let h = (x - CHI_ZERO_HI) - CHI_ZERO_LO;
    if p_abs(h) <= 0.15 {
        return zero_taylor(h, CHI_ZERO_HI, CHI_ZERO_COSH, CHI_ZERO_SINH, 1.0);
    }
    if x > EI_ASYM {
        // Chi = (Ei − E₁)/2 (DLMF 6.5.4).
        return exp_times_over(x, 0.5 * ei_asym_scaled(x));
    }
    // γ + ln x + Σ_{n≥1} x^{2n}/(2n·(2n)!) (DLMF 6.6.6 with
    // Chi(x) = Ci(ix) − iπ/2, DLMF 6.5.4): every term of the sum positive.
    let mut t = 1.0;
    let mut sum = 0.0;
    let mut n = 1.0;
    while n < 100.0 {
        t = t * x * x / ((2.0 * n - 1.0) * (2.0 * n));
        let term = t / (2.0 * n);
        sum += term;
        if term <= 1e-17 * sum {
            break;
        }
        n += 1.0;
    }
    EULER_GAMMA + p_ln(x) + sum
}
// @@end hyperbolic_integrals

// @@begin gamma_cf_imag
/// The continued fraction K(a, z) = e^z·z^{−a}·Γ(a, z) of DLMF 8.9.2 at
/// z = −iw (w > 0), in its even contraction
/// K = 1/(z + 1 − a − 1·(1 − a)/(z + 3 − a − 2·(2 − a)/(z + 5 − a − …))),
/// evaluated backwards from a depth fixed by w (relative error ≲ 4e-16
/// for 1.5 ≤ w ≤ 64 and a ∈ {0, ½}, checked against mpmath).
/// Returns (Re K, Im K).
fn gamma_cf_imag(a: f64, w: f64) -> (f64, f64) {
    let mut k = p_floor(16.0 + 170.0 / w);
    let mut vr = 0.0;
    let mut vi = 0.0;
    while k >= 1.0 {
        let dr = 2.0 * k + 1.0 - a + vr;
        let di = vi - w;
        let c = -k * (k - a) / (dr * dr + di * di);
        vr = c * dr;
        vi = -c * di;
        k -= 1.0;
    }
    let dr = 1.0 - a + vr;
    let di = vi - w;
    let m = dr * dr + di * di;
    (dr / m, -di / m)
}
// @@end gamma_cf_imag

// @@begin trig_integrals
/// The first positive zero of Ci as `CI_ZERO_HI + CI_ZERO_LO` (mpmath
/// `findroot(ci, 0.6)`: 0.61650548562071623379711040410…).
const CI_ZERO_HI: f64 = 0.6165054856207163;
const CI_ZERO_LO: f64 = -4.209920321433186e-17;
/// cos and sin at that zero.
const CI_ZERO_COS: f64 = 0.8159039188668792;
const CI_ZERO_SIN: f64 = 0.5781875086662364;
/// The auxiliary functions (f(x), g(x)) of the sine and cosine integrals
/// (DLMF 6.2.17–6.2.18) for x > 2: g + i·f = e^{−ix}·E₁(−ix) (DLMF 6.5.7)
/// = K(0, −ix), from the continued fraction for x < 64 and from the
/// asymptotic expansions DLMF 6.12.3–6.12.4 beyond (remainder bounded by
/// the first neglected term, DLMF 6.12(ii)).
fn sici_fg(x: f64) -> (f64, f64) {
    if x < 64.0 {
        let (re, im) = gamma_cf_imag(0.0, x);
        return (im, re);
    }
    let y = 1.0 / (x * x);
    let mut tf = 1.0;
    let mut tg = 1.0;
    let mut sf = 1.0;
    let mut sg = 1.0;
    let mut m = 1.0;
    while m < 40.0 {
        tf *= -(2.0 * m - 1.0) * (2.0 * m) * y;
        tg *= -(2.0 * m) * (2.0 * m + 1.0) * y;
        sf += tf;
        sg += tg;
        if p_abs(tg) <= 1e-17 {
            break;
        }
        m += 1.0;
    }
    (sf / x, sg * y)
}
/// Sine integral Si(x) = ∫₀ˣ sin(t)/t dt (DLMF 6.2.9): odd, real on the
/// whole real line, Si(±∞) = ±π/2.
pub fn sin_integral(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let s = p_abs(x);
    let v = if s <= 2.0 {
        // Σ (−1)^n x^{2n+1}/((2n+1)·(2n+1)!) (DLMF 6.6.5).
        let mut t = s;
        let mut sum = s;
        let mut n = 1.0;
        while n < 30.0 {
            t = -t * s * s / ((2.0 * n) * (2.0 * n + 1.0));
            let term = t / (2.0 * n + 1.0);
            sum += term;
            if p_abs(term) <= 1e-17 * p_abs(sum) {
                break;
            }
            n += 1.0;
        }
        sum
    } else if s == f64::INFINITY {
        0.5 * PI
    } else {
        // Si = π/2 − f·cos x − g·sin x (DLMF 6.2.19).
        let (f, g) = sici_fg(s);
        0.5 * PI - (f * p_cos(s) + g * p_sin(s))
    };
    if x < 0.0 { -v } else { v }
}
/// Cosine integral Ci(x) = −∫ₓ^∞ cos(t)/t dt (DLMF 6.2.11): real for x > 0,
/// NaN for x < 0 (Ci(−x) = Ci(x) + iπ), Ci(0) = −∞, Ci(+∞) = 0.
///
/// Relative accuracy everywhere except near the zeros of Ci beyond the
/// first, where the error is absolute (≲ 1e-16 next to f, g ≲ 1/x).
pub fn cos_integral(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    let h = (x - CI_ZERO_HI) - CI_ZERO_LO;
    if p_abs(h) <= 0.15 {
        return zero_taylor(h, CI_ZERO_HI, CI_ZERO_COS, -CI_ZERO_SIN, -1.0);
    }
    if x <= 2.0 {
        // γ + ln x + Σ_{n≥1} (−1)^n x^{2n}/(2n·(2n)!) (DLMF 6.6.6).
        let mut t = 1.0;
        let mut sum = 0.0;
        let mut n = 1.0;
        while n < 30.0 {
            t = -t * x * x / ((2.0 * n - 1.0) * (2.0 * n));
            let term = t / (2.0 * n);
            sum += term;
            if p_abs(term) <= 1e-17 * p_abs(sum) {
                break;
            }
            n += 1.0;
        }
        return EULER_GAMMA + p_ln(x) + sum;
    }
    // Ci = f·sin x − g·cos x (DLMF 6.2.20).
    let (f, g) = sici_fg(x);
    f * p_sin(x) - g * p_cos(x)
}
// @@end trig_integrals

// @@begin erfi
/// Imaginary error function erfi(x) = −i·erf(ix) = (2/√π)·e^{x²}·F(x),
/// F Dawson's integral (DLMF 7.2.5, 7.5.1): odd, real on the whole real
/// line, +∞ beyond x ≈ 26.7 (overflow).
pub fn erfi(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let s = p_abs(x);
    let v = if s <= 6.5 {
        // (2/√π)·Σ x^{2n+1}/(n!·(2n+1)) (DLMF 7.6.1 at z = ix): every term
        // positive; multiplying by x twice keeps the rounding of x² from
        // being amplified (the sum grows like e^{x²}).
        let mut t = s;
        let mut sum = s;
        let mut n = 1.0;
        while n < 200.0 {
            t = t * s * s / n;
            let term = t / (2.0 * n + 1.0);
            sum += term;
            if term <= 1e-17 * sum {
                break;
            }
            n += 1.0;
        }
        core::f64::consts::FRAC_2_SQRT_PI * sum
    } else if s >= 27.0 {
        f64::INFINITY
    } else {
        // erfi(x) ~ e^{x²}/(√π·x)·Σ (½)_m/x^{2m}: DLMF 7.12.1 at z = ix
        // (|ph z| < 3π/4); the smallest term is ~√2·e^{−x²} < 1e-18 here.
        let y = 1.0 / (s * s);
        let mut t = 1.0;
        let mut sum = 1.0;
        let mut m = 1.0;
        while m < 100.0 {
            let next = t * (m - 0.5) * y;
            if next > t {
                break;
            }
            t = next;
            sum += t;
            if t <= 1e-17 * sum {
                break;
            }
            m += 1.0;
        }
        let a = sum * (0.5 * core::f64::consts::FRAC_2_SQRT_PI) / s;
        // e^{x²} = e^{r²}·e^{(x−r)(x+r)} with r = ⌊16x⌋/16, r² exact, so the
        // rounding of x² (relative error ~x²·2⁻⁵³ in e^{x²}) is avoided.
        let r = p_floor(16.0 * s) / 16.0;
        let rr = r * r;
        let e2 = p_exp((s - r) * (s + r));
        if rr > 700.0 {
            // e^{r²} alone overflows before the product does.
            p_exp(rr - 64.0) * (e2 * a) * p_exp(64.0)
        } else {
            p_exp(rr) * (e2 * a)
        }
    };
    if x < 0.0 { -v } else { v }
}
// @@end erfi

// @@begin fresnel
/// (sin(πx²/2), cos(πx²/2)) for 0 ≤ x ≤ 1e17 with x²/2 reduced modulo 2
/// exactly: x² = p + e exactly (Dekker's product with Veltkamp's split),
/// so the trigonometric argument keeps full accuracy for large x, where
/// the rounded π·x²/2 would carry an absolute error ~x²·2⁻⁵³.
fn sincos_half_pi_sq(x: f64) -> (f64, f64) {
    let p = x * x;
    let c = 134217729.0 * x;
    let xh = c - (c - x);
    let xl = x - xh;
    let e = ((xh * xh - p) + 2.0 * xh * xl) + xl * xl;
    let hi = 0.5 * p;
    let n = p_floor(hi + 0.5);
    let r = (hi - n) + 0.5 * e;
    let s = p_sin(PI * r);
    let co = p_cos(PI * r);
    if is_even(n) { (s, co) } else { (-s, -co) }
}
/// The auxiliary functions (f(x), g(x)) of the Fresnel integrals
/// (DLMF 7.2.10–7.2.11) for x > 1.25: g + i·f = ½(1 + i)·e^{ζ²}·erfc ζ with
/// ζ = ½√π(1 − i)x (DLMF 7.5.10), and erfc ζ = Γ(½, ζ²)/√π (DLMF 7.11.2),
/// so g + i·f = (x/2)·K(½, −iπx²/2) with the continued fraction of
/// DLMF 8.9.2 for πx²/2 < 64, the asymptotic expansions DLMF 7.12.2–7.12.3
/// beyond.
fn fresnel_fg(x: f64) -> (f64, f64) {
    let w = 0.5 * PI * x * x;
    if w < 64.0 {
        let (re, im) = gamma_cf_imag(0.5, w);
        let h = 0.5 * x;
        return (h * im, h * re);
    }
    // u_k = (½)_k/w^k: f takes the even k, g the odd k, with signs
    // (−1)^{⌊k/2⌋}.
    let mut u = 1.0;
    let mut sf = 1.0;
    let mut sg = 0.0;
    let mut k = 1.0;
    while k < 200.0 {
        u *= (k - 0.5) / w;
        let sign = if is_even(p_floor(0.5 * k)) { 1.0 } else { -1.0 };
        if is_even(k) {
            sf += sign * u;
        } else {
            sg += sign * u;
        }
        if u <= 1e-17 {
            break;
        }
        k += 1.0;
    }
    let c = 1.0 / (PI * x);
    (c * sf, c * sg)
}
/// Fresnel sine integral S(x) = ∫₀ˣ sin(πt²/2) dt (DLMF 7.2.8): odd,
/// S(±∞) = ±½.
pub fn fresnel_s(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let s = p_abs(x);
    let v = if s <= 1.25 {
        // Σ (−1)^n (π/2)^{2n+1} x^{4n+3}/((2n+1)!·(4n+3)) (DLMF 7.6.6).
        let q = 0.5 * PI * s * s;
        let mut t = s * q;
        let mut sum = t / 3.0;
        let mut n = 1.0;
        while n < 40.0 {
            t = -t * q * q / ((2.0 * n) * (2.0 * n + 1.0));
            let term = t / (4.0 * n + 3.0);
            sum += term;
            if p_abs(term) <= 1e-17 * p_abs(sum) {
                break;
            }
            n += 1.0;
        }
        sum
    } else if s > 1e17 {
        // |S(x) − ½| ≤ 1/(πx) < 2⁻⁵⁸.
        0.5
    } else {
        // S = ½ − f·cos(πx²/2) − g·sin(πx²/2) (DLMF 7.5.4).
        let (f, g) = fresnel_fg(s);
        let (sn, cs) = sincos_half_pi_sq(s);
        0.5 - (f * cs + g * sn)
    };
    if x < 0.0 { -v } else { v }
}
/// Fresnel cosine integral C(x) = ∫₀ˣ cos(πt²/2) dt (DLMF 7.2.7): odd,
/// C(±∞) = ±½.
pub fn fresnel_c(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let s = p_abs(x);
    let v = if s <= 1.25 {
        // Σ (−1)^n (π/2)^{2n} x^{4n+1}/((2n)!·(4n+1)) (DLMF 7.6.4).
        let q = 0.5 * PI * s * s;
        let mut t = s;
        let mut sum = s;
        let mut n = 1.0;
        while n < 40.0 {
            t = -t * q * q / ((2.0 * n - 1.0) * (2.0 * n));
            let term = t / (4.0 * n + 1.0);
            sum += term;
            if p_abs(term) <= 1e-17 * p_abs(sum) {
                break;
            }
            n += 1.0;
        }
        sum
    } else if s > 1e17 {
        0.5
    } else {
        // C = ½ + f·sin(πx²/2) − g·cos(πx²/2) (DLMF 7.5.3).
        let (f, g) = fresnel_fg(s);
        let (sn, cs) = sincos_half_pi_sq(s);
        0.5 + (f * sn - g * cs)
    };
    if x < 0.0 { -v } else { v }
}
// @@end fresnel

// @@begin elliptic
/// The complete elliptic integrals `(K(m), E(m))` of a parameter `m` in
/// [0, 1), given with `mc = 1 − m` (exact, or computed by the caller to
/// full relative accuracy); `E` only when `want_e`.
///
/// K by the arithmetic-geometric mean, `K = π/(2·M(1, √mc))` (DLMF 19.8.5).
/// E by the AGM sum `E = K·(1 − Σ 2^{n−1} c_n²)`, `c_0² = m` (DLMF 19.8.6),
/// for `mc ≥ 1/10`, and below by the series about `m = 1` (DLMF 19.12.2),
/// whose terms are all positive there: the AGM sum cancels as `E/K → 0`.
fn elliptic_ke(m: f64, mc: f64, want_e: bool) -> (f64, f64) {
    let mut a = 1.0;
    let mut g = p_sqrt(mc);
    let mut p = 0.5;
    let mut sum = 0.5 * m;
    let mut n = 0;
    while n < 64 && a - g > 2.2e-16 * a {
        let c = 0.5 * (a - g);
        let a1 = 0.5 * (a + g);
        g = p_sqrt(a * g);
        a = a1;
        p *= 2.0;
        sum += p * c * c;
        n += 1;
    }
    let k = core::f64::consts::FRAC_PI_2 / a;
    if !want_e {
        return (k, 0.0);
    }
    if mc >= 0.1 {
        return (k, k * (1.0 - sum));
    }
    // E = 1 + ½·Σ t_j·mc^{j+1}·(ln(1/k′) + d(j) − 1/((2j+1)(2j+2))), with
    // t_j = (½)_j(3/2)_j/((2)_j·j!), d(0) = ln 4, d(j) = d(j−1) − 2/((2j−1)·2j).
    let l = -0.5 * p_ln(mc);
    let mut d = 2.0 * core::f64::consts::LN_2;
    let mut t = 1.0;
    let mut q = mc;
    let mut s = 0.0;
    let mut j = 0.0;
    while j < 80.0 {
        let term = t * q * (l + d - 1.0 / ((2.0 * j + 1.0) * (2.0 * j + 2.0)));
        s += term;
        if term <= 1e-18 {
            break;
        }
        j += 1.0;
        t = t * (j - 0.5) * (j + 0.5) / ((j + 1.0) * j);
        d -= 2.0 / ((2.0 * j - 1.0) * (2.0 * j));
        q *= mc;
    }
    (k, 1.0 + 0.5 * s)
}

/// Complete elliptic integral of the first kind `K(m)` of the parameter
/// `m` (SymPy's `elliptic_k`, mpmath's `ellipk`): real for `m < 1`, `+∞`
/// at `m = 1`, NaN beyond (the value is not real) but `0` at `m = +∞`
/// (the limit, as `evalf` and mpmath give it).  A negative `m` is mapped
/// into (0, 1) by `K(m) = K(−m/(1 − m))/√(1 − m)` (DLMF 19.7.5).
pub fn elliptic_k(m: f64) -> f64 {
    if m == f64::INFINITY {
        return 0.0;
    }
    if m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if m == 1.0 {
        return f64::INFINITY;
    }
    if m == f64::NEG_INFINITY {
        return 0.0;
    }
    if m < 0.0 {
        let w = 1.0 - m;
        return elliptic_ke(-m / w, 1.0 / w, false).0 / p_sqrt(w);
    }
    elliptic_ke(m, 1.0 - m, false).0
}

/// Complete elliptic integral of the second kind `E(m)` of the parameter
/// `m` (SymPy's `elliptic_e` of one argument, mpmath's `ellipe`): real for
/// `m ≤ 1` (`E(1) = 1`), NaN beyond.  A negative `m` is mapped into (0, 1)
/// by `E(m) = √(1 − m)·E(−m/(1 − m))` (DLMF 19.7.5).
pub fn elliptic_e(m: f64) -> f64 {
    if m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if m == 1.0 {
        return 1.0;
    }
    if m == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if m < 0.0 {
        let w = 1.0 - m;
        return p_sqrt(w) * elliptic_ke(-m / w, 1.0 / w, true).1;
    }
    elliptic_ke(m, 1.0 - m, true).1
}
// @@end elliptic

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f64, b: f64) -> f64 {
        if b == 0.0 {
            a.abs()
        } else {
            ((a - b) / b).abs()
        }
    }

    fn assert_rel(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            rel(got, want) <= tol,
            "{what}: got {got:.17e}, want {want:.17e}, rel err {:.3e} > {tol:.0e}",
            rel(got, want)
        );
    }

    /// mpmath 1.3 `ellipk`, `ellipe` at 30 digits, on both sides of the
    /// AGM / series switch (`m = 0.9`), next to `m = 1` and for huge
    /// negative `m` (DLMF 19.7.5).
    #[test]
    fn elliptic_known_values() {
        let cases = [
            (0.5, 1.854_074_677_301_371_9, 1.350_643_881_047_675_5),
            (-1.0, 1.311_028_777_146_059_9, 1.910_098_894_513_856),
            (0.99, 3.695_637_362_989_874_2, 1.015_993_545_025_224),
            (0.9, 2.578_092_113_348_173_3, 1.104_774_732_704_073_3),
            (
                1.0 - 2f64.powi(-40),
                15.249_237_972_322_037,
                1.000_000_000_006_707_2,
            ),
            (-1e10, 1.289_921_982_579_263_9e-4, 100_000.000_066_996_1),
            (
                -1e300,
                3.467_740_583_102_267_3e-148,
                1.000_000_000_000_000_03e150,
            ),
            (
                1e-20,
                core::f64::consts::FRAC_PI_2,
                core::f64::consts::FRAC_PI_2,
            ),
        ];
        for (m, k, e) in cases {
            assert_rel(elliptic_k(m), k, 2e-15, &format!("K({m})"));
            assert_rel(elliptic_e(m), e, 2e-15, &format!("E({m})"));
        }
        assert_eq!(elliptic_k(1.0), f64::INFINITY);
        assert_eq!(elliptic_e(1.0), 1.0);
        assert!(elliptic_k(1.5).is_nan() && elliptic_e(1.5).is_nan());
        assert_eq!(elliptic_k(f64::NEG_INFINITY), 0.0);
        assert_eq!(elliptic_k(f64::INFINITY), 0.0);
        assert!(elliptic_e(f64::INFINITY).is_nan());
        assert!(elliptic_k(f64::NAN).is_nan());
    }

    #[test]
    fn gamma_known_values() {
        assert_rel(gamma(0.5), 1.7724538509055160273, 1e-15, "Γ(1/2)");
        assert_rel(gamma(1.5), 0.88622692545275801365, 1e-15, "Γ(3/2)");
        assert_rel(gamma(-0.5), -3.5449077018110320546, 1e-15, "Γ(-1/2)");
        assert_rel(gamma(-1.5), 2.3632718012073547031, 1e-15, "Γ(-3/2)");
        assert_rel(gamma(-10.5), -2.6401218205477163162e-7, 1e-15, "Γ(-21/2)");
        assert_rel(gamma(0.75), 1.2254167024651776451, 2e-15, "Γ(3/4)");
        assert_rel(gamma(-0.75), -4.8341465442958777492, 2e-15, "Γ(-3/4)");
        assert_rel(gamma(1.0 / 3.0), 2.6789385347077476337, 1e-15, "Γ(1/3)");
        assert_rel(gamma(10.5), 1133278.3889487855673, 2e-15, "Γ(10.5)");
        assert_rel(gamma(170.5), 5.5620924145599996107e305, 2e-15, "Γ(170.5)");
        // Reference computed at the exact double nearest 170.3.
        assert_rel(gamma(170.3), 1.9915875572358899762e305, 3e-15, "Γ(170.3)");
        assert_rel(gamma(55.25), 6.275774141473366285e71, 3e-15, "Γ(55.25)");
        assert_eq!(gamma(5.0), 24.0);
        assert_eq!(gamma(1.0), 1.0);
        assert_eq!(gamma(21.0), 2432902008176640000.0);
        assert!(gamma(-2.0).is_nan());
        assert!(gamma(0.0).is_infinite() && gamma(0.0) > 0.0);
        assert!(gamma(-0.0).is_infinite() && gamma(-0.0) < 0.0);
        assert_eq!(gamma(200.0), f64::INFINITY);
        assert_rel(
            gamma(-100.5),
            -3.3536908198076786422e-159,
            5e-14,
            "Γ(-100.5)",
        );
    }

    #[test]
    fn lgamma_known_values() {
        assert_rel(lgamma(100.0), 359.13420536957539878, 1e-15, "lnΓ(100)");
        assert_rel(lgamma(0.5), 0.57236494292470008707, 1e-14, "lnΓ(1/2)");
        assert_rel(lgamma(1000.5), 5908.6741758486774887, 1e-15, "lnΓ(1000.5)");
        assert_rel(lgamma(-0.5), 1.2655121234846453965, 1e-14, "ln|Γ(-1/2)|");
        assert_eq!(lgamma(1.0), 0.0);
        assert_eq!(lgamma(2.0), 0.0);
        assert!(lgamma(-3.0).is_infinite());
        assert_rel(lgamma(1e-300), 690.77552789821370521, 1e-14, "lnΓ(1e-300)");
        // SymPy's `loggamma`: real right of 0, +∞ at the poles, NaN elsewhere
        // left of 0 (mpmath: loggamma(-0.5) = 1.2655 - 3.1416j).
        assert_eq!(loggamma(100.0), lgamma(100.0));
        assert_eq!(loggamma(f64::INFINITY), f64::INFINITY);
        assert!(loggamma(-0.5).is_nan());
        assert!(loggamma(-1e-300).is_nan());
        assert!(loggamma(f64::NEG_INFINITY).is_nan());
        assert!(loggamma(f64::NAN).is_nan());
        assert_eq!(loggamma(0.0), f64::INFINITY);
        assert_eq!(loggamma(-0.0), f64::INFINITY);
        assert_eq!(loggamma(-3.0), f64::INFINITY);
    }

    #[test]
    fn digamma_known_values() {
        assert_rel(digamma(1.0), -0.57721566490153286061, 1e-14, "ψ(1)");
        assert_rel(digamma(0.5), -1.9635100260214234794, 1e-14, "ψ(1/2)");
        assert_rel(digamma(2.0), 0.42278433509846713939, 1e-14, "ψ(2)");
        assert_rel(digamma(10.0), 2.2517525890667211076, 1e-15, "ψ(10)");
        assert_rel(digamma(-0.5), 0.036489973978576520559, 1e-12, "ψ(-1/2)");
        assert_rel(digamma(1000.0), 6.9072551956488120521, 1e-15, "ψ(1000)");
        assert_rel(digamma(-2.5), 1.1031566406452431872, 1e-14, "ψ(-5/2)");
        assert!(digamma(-1.0).is_nan());
    }

    #[test]
    fn erf_known_values() {
        assert_rel(erf(0.1), 0.11246291601828489220, 1e-15, "erf(0.1)");
        assert_rel(erf(0.5), 0.52049987781304653768, 1e-15, "erf(0.5)");
        assert_rel(erf(1.0), 0.84270079294971486934, 1e-15, "erf(1)");
        assert_rel(erf(2.0), 0.99532226501895273416, 1e-15, "erf(2)");
        assert_rel(erf(-1.0), -0.84270079294971486934, 1e-15, "erf(-1)");
        assert_eq!(erf(0.0), 0.0);
        assert_eq!(erf(30.0), 1.0);
        assert_rel(erfc(0.5), 0.47950012218695346232, 1e-15, "erfc(0.5)");
        assert_rel(erfc(3.0), 2.2090496998585441373e-5, 1e-15, "erfc(3)");
        assert_rel(erfc(5.0), 1.5374597944280348502e-12, 1e-15, "erfc(5)");
        assert_rel(erfc(10.0), 2.0884875837625447570e-45, 1e-15, "erfc(10)");
        assert_rel(erfc(20.0), 5.3958656116079009289e-176, 1e-15, "erfc(20)");
        assert_rel(erfc(-1.0), 1.8427007929497148693, 1e-15, "erfc(-1)");
        assert_eq!(erfc(30.0), 0.0);
    }

    #[test]
    fn erfinv_known_values() {
        // mpmath 1.3 (dps 60), evaluated at the exact double nearest each
        // literal: erfinv(mpf(x)).
        let cases: [(f64, f64); 15] = [
            (0.1, 0.088855990494257691974),
            (0.3, 0.27246271472675434502),
            (0.46875, 0.44271885732435436322),
            (0.47, 0.4440673114347423053),
            (0.5, 0.47693627620446987338),
            (0.6, 0.59511608144999482198),
            (0.75, 0.81341984759761854169),
            (0.9, 1.1630871536766741628),
            (0.99, 1.8213863677184494559),
            (0.999, 2.3267537655135244939),
            (0.99999, 3.123413274341570864),
            (1.0 - 1e-9, 4.3200053881053620459),
            (1.0 - 1e-12, 5.0420318985726961301),
            (1.0 - 1e-15, 5.6759157397447131788),
            (1.0 - f64::EPSILON, 5.8050186831934533002),
        ];
        for &(x, want) in &cases {
            assert_rel(erfinv(x), want, 1e-15, &format!("erfinv({x})"));
            assert_rel(erfinv(-x), -want, 1e-15, &format!("erfinv(-{x})"));
        }
        // Tiny arguments: erfinv(x) ≈ (√π/2)x.
        assert_rel(
            erfinv(1e-300),
            8.8622692545275803586e-301,
            1e-15,
            "erfinv(1e-300)",
        );
        assert_rel(
            erfinv(1e-10),
            8.8622692545275804594e-11,
            1e-15,
            "erfinv(1e-10)",
        );
        assert_eq!(erfinv(0.0), 0.0);
        assert_eq!(erfinv(1.0), f64::INFINITY);
        assert_eq!(erfinv(-1.0), f64::NEG_INFINITY);
        assert!(erfinv(1.0000001).is_nan());
        assert!(erfinv(-2.0).is_nan());
        assert!(erfinv(f64::NAN).is_nan());
        // Round trip through the runtime's own erf.
        for &x in &[0.001, 0.25, 0.5, 0.7, 0.95, 0.9999, 1.0 - 1e-13] {
            assert_rel(erf(erfinv(x)), x, 4e-16, &format!("erf(erfinv({x}))"));
        }
    }

    #[test]
    fn erfcinv_known_values() {
        // mpmath 1.3 (dps 60): erfcinv(y) solved from erfc(z) = y at the
        // exact double nearest each literal.
        let cases: [(f64, f64); 11] = [
            (0.5, 0.47693627620446987338),
            (1.5, -0.47693627620446987338),
            (0.1, 1.1630871536766740677),
            (1.9, -1.1630871536766737823),
            (0.999, 0.00088622715746655289169),
            (1e-5, 3.1234132743408750177),
            (1e-10, 4.5728249673894852748),
            (1e-20, 6.6015806223551425656),
            (1e-100, 15.065574702592645704),
            (1e-300, 26.209469960516123886),
            (1.9999999999, -4.5728249585449249378),
        ];
        for &(y, want) in &cases {
            assert_rel(erfcinv(y), want, 1e-15, &format!("erfcinv({y})"));
        }
        // Subnormal arguments keep relative accuracy (erfc underflows here).
        assert_rel(
            erfcinv(2e-308),
            26.545265807344898846,
            1e-15,
            "erfcinv(2e-308)",
        );
        assert_rel(
            erfcinv(5e-324),
            27.213293210812948815,
            1e-15,
            "erfcinv(5e-324)",
        );
        assert_eq!(erfcinv(1.0), 0.0);
        assert_eq!(erfcinv(0.0), f64::INFINITY);
        assert_eq!(erfcinv(2.0), f64::NEG_INFINITY);
        assert!(erfcinv(-0.1).is_nan());
        assert!(erfcinv(2.5).is_nan());
        // erfcinv(y) = erfinv(1 − y) where 1 − y is exact.
        assert_eq!(erfcinv(0.75), erfinv(0.25));
        assert_eq!(erfcinv(0.5), erfinv(0.5));
    }

    #[test]
    fn lambert_w_known_values() {
        assert_rel(lambert_w0(1.0), 0.56714329040978387300, 1e-15, "W(1)");
        assert_rel(lambert_w0(E), 1.0, 1e-15, "W(e)");
        assert_rel(lambert_w0(10.0), 1.7455280027406993831, 1e-15, "W(10)");
        assert_rel(lambert_w0(1e10), 20.028685413304950781, 1e-15, "W(1e10)");
        assert_eq!(lambert_w0(-1.0 / E), -1.0);
        assert!(lambert_w0(-0.5).is_nan());
        for &x in &[-0.36, -0.3, -0.1, -1e-3, 1e-3, 0.3, 2.5, 100.0, 1e100] {
            let w = lambert_w0(x);
            assert_rel(w * w.exp(), x, 1e-14, &format!("W({x}) e^W"));
        }
        // Branch-point series region.
        let x = -0.3678;
        let w = lambert_w0(x);
        assert_rel(w * w.exp(), x, 1e-12, "W(-0.3678) e^W");
    }

    #[test]
    fn lambert_wm1_known_values() {
        // mpmath: lambertw(mpf(x), -1) at 30 digits.
        assert_rel(
            lambert_wm1(-0.2),
            -2.54264135777352642429,
            1e-15,
            "W-1(-0.2)",
        );
        assert_rel(
            lambert_wm1(-0.3),
            -1.78133702342162761197,
            1e-15,
            "W-1(-0.3)",
        );
        assert_rel(
            lambert_wm1(-0.25),
            -2.15329236411034964917,
            1e-15,
            "W-1(-0.25)",
        );
        assert_rel(
            lambert_wm1(-0.36),
            -1.22277013397850595314,
            1e-14,
            "W-1(-0.36)",
        );
        assert_rel(
            lambert_wm1(-1e-3),
            -9.11800647040274012126,
            1e-15,
            "W-1(-1e-3)",
        );
        assert_rel(
            lambert_wm1(-1e-300),
            -697.322776295460160995,
            1e-15,
            "W-1(-1e-300)",
        );
        assert_rel(
            lambert_wm1(-0.3678),
            -1.02092723940942755374,
            1e-9,
            "W-1(-0.3678)",
        );
        assert_eq!(lambert_wm1(-1.0 / E), -1.0);
        assert_eq!(lambert_wm1(0.0), f64::NEG_INFINITY);
        assert!(lambert_wm1(-0.5).is_nan());
        assert!(lambert_wm1(0.1).is_nan());
        for &x in &[-0.367, -0.3, -0.1, -1e-3, -1e-100] {
            let w = lambert_wm1(x);
            assert!(w <= -1.0, "W-1({x}) = {w}");
            assert_rel(w * w.exp(), x, 1e-13, &format!("W-1({x}) e^W"));
        }
    }

    #[test]
    fn beta_binomial_factorial() {
        assert_rel(beta(2.0, 3.0), 1.0 / 12.0, 1e-15, "B(2,3)");
        assert_rel(beta(0.5, 0.5), PI, 1e-15, "B(1/2,1/2)");
        assert_rel(beta(2.5, 1.5), PI / 16.0, 4e-15, "B(2.5,1.5)");
        assert_rel(beta(-0.5, 1.5), -PI, 1e-14, "B(-1/2,3/2)");
        assert!(beta(0.0, 1.0).is_nan());
        assert_eq!(beta(0.5, -0.5), 0.0);
        assert_eq!(factorial(5.0), 120.0);
        assert_eq!(factorial(0.0), 1.0);
        assert_rel(factorial(0.5), 0.88622692545275801365, 1e-15, "0.5!");
        assert_eq!(binomial(10.0, 3.0), 120.0);
        assert_eq!(binomial(50.0, 25.0), 126410606437752.0);
        assert_eq!(binomial(5.0, 7.0), 0.0);
        assert_eq!(binomial(5.0, -1.0), 0.0);
        assert_eq!(binomial(0.5, 2.0), -0.125);
        assert_eq!(binomial(-3.0, 2.0), 6.0);
        assert_rel(
            binomial(0.5, 0.25),
            1.0787052023767587133,
            1e-14,
            "C(1/2,1/4)",
        );
        assert_rel(
            binomial(200.0, 100.0),
            9.0548514656103281165e58,
            1e-13,
            "C(200,100)",
        );
    }

    #[test]
    fn bessel_j_known_values() {
        assert_rel(bessel_j(0, 1.0), 0.76519768655796655145, 1e-15, "J0(1)");
        assert_rel(bessel_j(1, 1.0), 0.44005058574493351596, 1e-15, "J1(1)");
        assert_rel(bessel_j(0, 5.0), -0.17759677131433830435, 1e-14, "J0(5)");
        assert_rel(bessel_j(2, 10.0), 0.25463031368512062253, 1e-14, "J2(10)");
        assert_rel(bessel_j(5, 3.0), 0.043028434877047583925, 1e-14, "J5(3)");
        assert_rel(bessel_j(0, 30.0), -0.086367983581040211336, 1e-13, "J0(30)");
        assert_rel(
            bessel_j(0, 100.0),
            0.019985850304223122424,
            1e-13,
            "J0(100)",
        );
        assert_rel(bessel_j(10, 1.0), 2.630615123687453207e-10, 1e-14, "J10(1)");
        assert_rel(bessel_j(1, 24.0), -0.15403806518312122128, 1e-13, "J1(24)");
        assert_rel(bessel_j(3, 40.0), -0.12614481550582080316, 1e-13, "J3(40)");
        assert_rel(
            bessel_j(20, 30.0),
            0.0048310199934040645386,
            1e-12,
            "J20(30)",
        );
        assert_eq!(bessel_j(0, 0.0), 1.0);
        assert_eq!(bessel_j(3, 0.0), 0.0);
        assert_rel(bessel_j(1, -1.0), -0.44005058574493351596, 1e-15, "J1(-1)");
        assert_rel(bessel_j(-1, 1.0), -0.44005058574493351596, 1e-15, "J-1(1)");
    }

    #[test]
    fn bessel_y_known_values() {
        assert_rel(bessel_y(0, 1.0), 0.088256964215676957983, 1e-14, "Y0(1)");
        assert_rel(bessel_y(1, 1.0), -0.78121282130028871655, 1e-14, "Y1(1)");
        assert_rel(bessel_y(0, 10.0), 0.055671167283599391424, 1e-13, "Y0(10)");
        assert_rel(bessel_y(1, 10.0), 0.24901542420695388392, 1e-13, "Y1(10)");
        assert_rel(bessel_y(0, 0.1), -1.5342386513503668083, 1e-14, "Y0(0.1)");
        assert_rel(bessel_y(1, 0.1), -6.4589510947020266377, 1e-14, "Y1(0.1)");
        assert_rel(bessel_y(2, 5.0), 0.36766288260552451799, 1e-13, "Y2(5)");
        assert_rel(bessel_y(0, 30.0), -0.11729573168666402525, 1e-13, "Y0(30)");
        assert_rel(bessel_y(3, 2.5), -0.75605549675367099684, 1e-13, "Y3(2.5)");
        assert!(bessel_y(0, -1.0).is_nan());
        assert_eq!(bessel_y(0, 0.0), f64::NEG_INFINITY);
    }

    #[test]
    fn bessel_i_k_known_values() {
        assert_rel(bessel_i(0, 1.0), 1.2660658777520083356, 1e-15, "I0(1)");
        assert_rel(bessel_i(1, 1.0), 0.56515910399248502721, 1e-15, "I1(1)");
        assert_rel(bessel_i(0, 10.0), 2815.7166284662544715, 1e-14, "I0(10)");
        assert_rel(bessel_i(2, 3.0), 2.2452124409299511546, 1e-14, "I2(3)");
        assert_rel(bessel_i(0, 50.0), 2.9325537838493363267e20, 1e-14, "I0(50)");
        assert_rel(bessel_i(1, -1.0), -0.56515910399248502721, 1e-15, "I1(-1)");
        assert_rel(
            bessel_i(0, 700.0),
            1.5295933476718737363e302,
            1e-13,
            "I0(700)",
        );
        assert_rel(bessel_k(0, 1.0), 0.42102443824070833334, 1e-14, "K0(1)");
        assert_rel(bessel_k(1, 1.0), 0.60190723019723457474, 1e-14, "K1(1)");
        assert_rel(bessel_k(0, 10.0), 1.7780062316167651811e-5, 1e-14, "K0(10)");
        assert_rel(bessel_k(2, 3.0), 0.061510458471742037657, 1e-14, "K2(3)");
        assert_rel(bessel_k(0, 0.1), 2.4270690247020165578, 1e-14, "K0(0.1)");
        assert_rel(
            bessel_k(1, 25.0),
            3.5327780731999337702e-12,
            1e-14,
            "K1(25)",
        );
        assert_rel(bessel_k(5, 2.0), 9.4310491005964674428, 1e-13, "K5(2)");
        assert_rel(
            bessel_k(10, 30.0),
            1.0842816942222973911e-13,
            1e-13,
            "K10(30)",
        );
        assert!(bessel_k(0, -1.0).is_nan());
    }

    #[test]
    fn orthogonal_polynomials() {
        assert_eq!(legendre_p(3, 0.5), -0.4375);
        assert_eq!(legendre_p(0, 0.3), 1.0);
        assert_eq!(legendre_p(-3, 0.5), legendre_p(2, 0.5));
        assert_rel(chebyshev_t(4, 0.3), 0.3448, 1e-15, "T4(0.3)");
        assert_eq!(chebyshev_t(-4, 0.3), chebyshev_t(4, 0.3));
        assert_eq!(chebyshev_u(2, 0.5), 0.0);
        assert_eq!(chebyshev_u(3, 0.5), -1.0);
        assert_eq!(chebyshev_u(-1, 0.5), 0.0);
        assert_eq!(chebyshev_u(-3, 0.5), -chebyshev_u(1, 0.5));
        assert_eq!(hermite_h(3, 2.0), 40.0);
        assert_eq!(hermite_h(0, 2.0), 1.0);
        assert!(hermite_h(-1, 2.0).is_nan());
        assert_eq!(laguerre_l(2, 1.0), -0.5);
        assert_eq!(laguerre_l(1, 3.0), -2.0);
    }

    #[test]
    fn integer_sequences() {
        assert_eq!(fibonacci(0.0), 0.0);
        assert_eq!(fibonacci(1.0), 1.0);
        assert_eq!(fibonacci(10.0), 55.0);
        assert_eq!(fibonacci(50.0), 12586269025.0);
        assert_eq!(fibonacci(78.0), 8944394323791464.0);
        assert_rel(fibonacci(100.0), 3.5422484817926191508e20, 1e-15, "F100");
        assert_rel(fibonacci(185.0), 2.05697230343233228174e38, 1e-15, "F185");
        assert_rel(
            fibonacci(300.0),
            2.2223224462942044552973989e62,
            5e-15,
            "F300",
        );
        assert_eq!(fibonacci(-5.0), 5.0);
        assert_eq!(fibonacci(-6.0), -8.0);
        // mpmath `fibonacci(mpf("2.5"))`, `fibonacci(mpf("-0.5"))`, `lucas(mpf("2.5"))` (30 digits).
        assert_rel(fibonacci(2.5), 1.4893065462657091, 2e-15, "F(2.5)");
        assert_rel(fibonacci(-0.5), 0.3515775842541429, 2e-15, "F(-0.5)");
        assert_rel(lucas(2.5), 3.3301906767855614, 2e-15, "L(2.5)");
        assert!(fibonacci(f64::NEG_INFINITY).is_nan());
        assert!(fibonacci(f64::NAN).is_nan());
        assert_eq!(lucas(0.0), 2.0);
        assert_eq!(lucas(10.0), 123.0);
        assert_eq!(lucas(-3.0), -4.0);
        assert_rel(lucas(100.0), 7.9207083984837225313e20, 1e-15, "L100");
        // Beyond the range: the limit, as `fibonacci` (NaN up to 0.60.0).
        assert_eq!(lucas(1504.0), f64::INFINITY);
        assert_eq!(lucas(-1531.0), f64::NEG_INFINITY);
        assert_eq!(fibonacci(1504.0), f64::INFINITY);
        assert_eq!(harmonic(0.0), 0.0);
        assert_eq!(harmonic(1.0), 1.0);
        assert_rel(harmonic(5.0), 137.0 / 60.0, 1e-15, "H5");
        assert_rel(harmonic(100.0), 5.1873775176396202608, 1e-15, "H100");
        assert_rel(harmonic(1000.0), 7.4854708605503449127, 1e-15, "H1000");
        assert_rel(harmonic(0.5), 0.61370563888010938117, 1e-14, "H(1/2)");
        // Small arguments, relative to H(x) ≈ ζ(2)x (ψ(1 + x) + γ cancels).
        // mpmath (dps 40): harmonic(mpf(10)**-9), harmonic(-mpf(1)/4),
        // harmonic(mpf(1)/1000); zeta(2)*mpf(10)**-300 (harmonic itself
        // cancels to noise there at that precision).
        assert_rel(harmonic(1e-9), 1.6449340656461695e-9, 1e-15, "H(1e-9)");
        assert_rel(
            harmonic(1e-300),
            1.6449340668482264e-300,
            1e-15,
            "H(1e-300)",
        );
        assert_rel(harmonic(-0.25), -0.5086452148849393, 2e-15, "H(-1/4)");
        assert_rel(harmonic(0.001), 0.0016437330912323891, 1e-15, "H(1/1000)");
        assert_eq!(factorial2(7.0), 105.0);
        assert_eq!(factorial2(8.0), 384.0);
        assert_eq!(factorial2(0.0), 1.0);
        assert_eq!(factorial2(-1.0), 1.0);
        assert_eq!(factorial2(-3.0), -1.0);
        assert_rel(factorial2(-5.0), 1.0 / 3.0, 1e-15, "(-5)!!");
        assert!(factorial2(-2.0).is_nan());
        assert_eq!(rising_factorial(3.0, 4.0), 360.0);
        assert_eq!(rising_factorial(0.5, 3.0), 1.875);
        assert_eq!(rising_factorial(5.0, -2.0), 1.0 / 12.0);
        assert_rel(
            rising_factorial(2.5, 1.5),
            4.5135166683820502956,
            1e-14,
            "(2.5)_{1.5}",
        );
        assert_eq!(falling_factorial(5.0, 2.0), 20.0);
        assert_eq!(falling_factorial(0.5, 2.0), -0.25);
    }

    /// mpmath 1.3 (dps 40) at the exact double of each literal: `si`, `ci`,
    /// `ei`, `li`, `shi`, `chi`, `erfi`, `fresnels`, `fresnelc`.  The points
    /// straddle every switch between series, continued fraction and
    /// asymptotic expansion, and include the zeros of Ei, li, Chi and the
    /// first zero of Ci, where the results keep their relative accuracy.
    #[test]
    fn exponential_and_trigonometric_integrals_known_values() {
        type Case = (f64, f64);
        type Table = (&'static str, fn(f64) -> f64, &'static [Case]);
        let tables: [Table; 9] = [
            (
                "Si",
                sin_integral,
                &[
                    (1e-300, 1.0000000000000000251e-300),
                    (1e-08, 1.0000000000000000154e-8),
                    (0.5, 0.49310741804306668916),
                    (2.0, 1.6054129768026948486),
                    (2.5, 1.7785201734438266421),
                    (10.0, 1.6583475942188740493),
                    (63.9, 1.5630466030285787596),
                    (64.5, 1.5720636445392780209),
                    (1000.0, 1.5702331219687712181),
                    (1e10, 1.570796326707584657),
                    (-3.0, -1.8486525279994682564),
                ],
            ),
            (
                "Ci",
                cos_integral,
                &[
                    (1e-300, -690.19831223331217232),
                    (0.5, -0.17778407880661290134),
                    (0.6165054856207163, 5.5715489456128631287e-17),
                    (0.62, 0.0046059848815549665688),
                    (2.0, 0.4229808287748649957),
                    (2.5, 0.28587119636538349539),
                    (10.0, -0.045456433004455372635),
                    (64.5, 0.015446400671808082775),
                    (1e10, -4.8750602517482265379e-11),
                ],
            ),
            (
                "Ei",
                exp_integral_ei,
                &[
                    (-700.0, -1.4065187662340329228e-307),
                    (-50.0, -3.7832640295504590187e-24),
                    (-1.5, -0.1000195824066326519),
                    (-0.5, -0.55977359477616081175),
                    (1e-300, -690.19831223331217232),
                    (0.3725074107813666, -5.1196989365556847021e-17),
                    (0.38, 0.029011221419283038485),
                    (1.0, 1.8951178163559367555),
                    (30.0, 3.6897320940727419706e11),
                    (44.9, 7.2043442487032991969e17),
                    (45.1, 8.7594549739949086921e17),
                    (700.0, 1.4509787360525608526e301),
                    (716.0, 1.2605029106040893555e308),
                ],
            ),
            (
                "li",
                log_integral,
                &[
                    (1e-300, -1.4455586289196509272e-303),
                    (0.2, -0.085126486728794060606),
                    (0.5, -0.37867104306108797673),
                    (1.0000001, -15.540879935472920138),
                    (1.451369234883381, 1.2958497702998692421e-16),
                    (1.5, 0.12506498631529635599),
                    (2.0, 1.0451637801174927848),
                    (1e6, 78627.54915946218192),
                    (1e20, 2.2208196027836634835e18),
                    (1e300, 1.4497500526693363651e297),
                ],
            ),
            (
                "Shi",
                sinh_integral,
                &[
                    (1e-300, 1.0000000000000000251e-300),
                    (0.5, 0.50699674981966719583),
                    (10.0, 1246.1144901994233444),
                    (44.9, 3.6021721243516495985e17),
                    (45.1, 4.3797274869974543461e17),
                    (700.0, 7.2548936802628042631e300),
                    (-3.0, -4.9734404758598067977),
                ],
            ),
            (
                "Chi",
                cosh_integral,
                &[
                    (1e-300, -690.19831223331217232),
                    (0.5238225713898644, 5.8063560101731740179e-17),
                    (0.53, 0.01338946755889949865),
                    (1.0, 0.83786694098020824089),
                    (10.0, 1246.1144860424544147),
                    (44.9, 3.6021721243516495985e17),
                    (45.1, 4.3797274869974543461e17),
                    (700.0, 7.2548936802628042631e300),
                ],
            ),
            (
                "erfi",
                erfi,
                &[
                    (1e-300, 1.1283791670955126022e-300),
                    (0.5, 0.61495209469651098084),
                    (3.0, 1629.9946226015656511),
                    (6.4, 5.488087260890454295e16),
                    (6.6, 7.1595491037404315298e17),
                    (20.0, 1.4747975396287862024e172),
                    (26.7, 8.4998672612689850586e307),
                    (-2.0, -18.564802414575552599),
                ],
            ),
            (
                "S",
                fresnel_s,
                &[
                    (1e-100, 5.2359877559829890448e-301),
                    (0.5, 0.064732432859999277611),
                    (1.5, 0.69750496008209301308),
                    (1.7, 0.5491959403215685448),
                    (3.0, 0.4963129989673750361),
                    (6.3, 0.4555454305043984958),
                    (6.5, 0.54537645524323358023),
                    (1000.0, 0.49968169011381630608),
                    (1e8, 0.49999999681690113816),
                    (-2.0, -0.3434156783636982422),
                ],
            ),
            (
                "C",
                fresnel_c,
                &[
                    (1e-300, 1.0000000000000000251e-300),
                    (0.5, 0.49234422587144639288),
                    (1.5, 0.44526117603982153506),
                    (1.7, 0.32382687600390026138),
                    (3.0, 0.60572078929768562956),
                    (6.3, 0.47600445535306793248),
                    (6.5, 0.48160345989096403456),
                    (1000.0, 0.49999999989867881636),
                    (1e8, 0.5),
                    (-2.0, -0.4882534060753407545),
                ],
            ),
        ];
        for (name, f, cases) in tables {
            for &(x, want) in cases {
                assert_rel(f(x), want, 4e-15, &format!("{name}({x:e})"));
            }
        }
        // The second zero of Ci (3.3841804225511862…): absolute accuracy.
        assert!((cos_integral(3.384180422551186) - 1.8395124042672971097e-16).abs() < 1e-16);
    }

    /// NaN where the value is not real (`compile`'s rule), the limits at
    /// 0 and ±∞, and overflow to ±∞.
    #[test]
    fn exponential_and_trigonometric_integrals_special_points() {
        for f in [cos_integral, cosh_integral, log_integral] {
            assert!(f(-1.0).is_nan() && f(-1e-300).is_nan() && f(f64::NEG_INFINITY).is_nan());
        }
        for f in [
            sin_integral,
            cos_integral,
            exp_integral_ei,
            log_integral,
            sinh_integral,
            cosh_integral,
            erfi,
            fresnel_s,
            fresnel_c,
        ] {
            assert!(f(f64::NAN).is_nan());
        }
        assert_eq!(cos_integral(0.0), f64::NEG_INFINITY);
        assert_eq!(cosh_integral(0.0), f64::NEG_INFINITY);
        assert_eq!(exp_integral_ei(0.0), f64::NEG_INFINITY);
        assert_eq!(exp_integral_ei(-0.0), f64::NEG_INFINITY);
        assert_eq!(log_integral(1.0), f64::NEG_INFINITY);
        assert_eq!(log_integral(0.0), 0.0);
        assert_eq!(sin_integral(0.0), 0.0);
        assert_eq!(sin_integral(f64::INFINITY), 0.5 * PI);
        assert_eq!(sin_integral(f64::NEG_INFINITY), -0.5 * PI);
        assert_eq!(cos_integral(f64::INFINITY), 0.0);
        assert_eq!(exp_integral_ei(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_integral_ei(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_integral_ei(720.0), f64::INFINITY);
        assert_eq!(log_integral(f64::INFINITY), f64::INFINITY);
        assert_eq!(sinh_integral(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(sinh_integral(-720.0), f64::NEG_INFINITY);
        assert_eq!(cosh_integral(f64::INFINITY), f64::INFINITY);
        assert_eq!(erfi(27.0), f64::INFINITY);
        assert_eq!(erfi(-1e300), f64::NEG_INFINITY);
        assert_eq!(fresnel_s(f64::INFINITY), 0.5);
        assert_eq!(fresnel_c(-1e300), -0.5);
        assert_eq!(fresnel_s(0.0), 0.0);
        assert_eq!(erfi(0.0), 0.0);
    }
}
