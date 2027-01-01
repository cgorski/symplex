//! Number theory: primality testing, integer factorization, divisors,
//! modular arithmetic, quadratic residues, discrete logarithms, prime
//! counting, continued fractions and classical integer sequences.
//!
//! **Unified API** — every function accepts arbitrary-precision integers via
//! `impl Into<Integer>`.  Small values that fit in `i64`/`u64` automatically
//! take an optimised machine-word fast path; larger values use `Integer`
//! arithmetic.
//!
//! # Primality
//!
//! [`isprime`] is **deterministic** for `n < 3.3·10²⁴` (Miller–Rabin with
//! the first 13 prime bases) and uses the Baillie–PSW test (strong Fermat
//! base 2 + strong Lucas) beyond that.  BPSW has **no known
//! counterexamples** and none exist below 2⁶⁴ (exhaustively verified), but
//! it is not proven deterministic for arbitrary `n`.  [`is_probable_prime`]
//! exposes a plain randomized Miller–Rabin test with a caller-chosen round
//! count.
//!
//! # Factorization
//!
//! [`factorint`] combines trial division by all primes below 2¹⁶, a
//! perfect-power check, Pollard–Brent rho (machine words for `n < 2⁶⁴`),
//! and Lenstra's elliptic-curve method (Montgomery curves, stage 1 and
//! Montgomery's standard continuation as stage 2) for larger composites.
//! Every factor returned is prime (verified with
//! [`isprime`]); the algorithm never returns a composite as a "prime" —
//! for pathological inputs it may simply take a long time.
//!
//! # Examples
//!
//! ```
//! use symplex::ntheory::{factorint, isprime, gcd, nextprime};
//! use symplex::num::Integer;
//!
//! // Same function works for i64 …
//! assert!(isprime(104729));
//!
//! // … and for Integer
//! let m61 = Integer::from(2u64.pow(61) - 1);
//! assert!(isprime(m61));
//!
//! // 2^64 + 1 = 274177 × 67280421310721
//! let f = factorint(Integer::from(2u128.pow(64) + 1));
//! assert_eq!(f[0].0, Integer::from(274177u64));
//! assert_eq!(f[1].0, Integer::from(67280421310721u64));
//! ```

use std::sync::OnceLock;

use num_integer::Roots;
use rustc_hash::FxHashMap;

use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::base::errors::SymplexError;

// Combinatorial sequences live in `combinatorics`; re-export the classical
// ones here so that `ntheory::bell(5)` etc. work as users expect.
pub use crate::domains::combinatorics::{
    PartitionIter, bell, binomial, catalan, derangements, npartitions, partitions,
};

// ═══════════════════════════════════════════════════════════════════════════
// Internal modular arithmetic helpers (u64 fast path)
// ═══════════════════════════════════════════════════════════════════════════

/// Modular multiplication using 128-bit intermediates to avoid overflow.
#[inline]
fn mod_mul_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

/// Modular addition without overflow.
#[inline]
fn mod_add_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 + b as u128) % m as u128) as u64
}

/// Modular exponentiation: `base^exp mod modulus` via binary method (u64).
fn mod_pow_u64(base: u64, mut exp: u64, modulus: u64) -> u64 {
    if modulus == 1 {
        return 0;
    }
    let mut result: u128 = 1;
    let m = modulus as u128;
    let mut b = (base % modulus) as u128;
    while exp > 0 {
        if exp % 2 == 1 {
            result = (result * b) % m;
        }
        exp /= 2;
        b = (b * b) % m;
    }
    result as u64
}

use crate::base::numeric::{Q, gcd_u64, gcd_u128};
/// The deterministic generator of the randomised algorithms here
/// (Miller–Rabin witnesses, Pollard–Brent), so that results are
/// reproducible run-to-run.  Root finding modulo `p` draws from the same
/// generator inside `PolyIn::roots`.
use crate::base::rng::XorShift64Star as XorShift;
use crate::num::{ExtendedGcd, Integer, Rational};
use crate::poly::modpoly::PolyIn;

// ═══════════════════════════════════════════════════════════════════════════
// Small prime table
// ═══════════════════════════════════════════════════════════════════════════

/// Trial-division bound used by [`factorint`].
const TRIAL_DIVISION_LIMIT: u32 = 1 << 16;

/// Primes below [`TRIAL_DIVISION_LIMIT`] (6542 of them), computed once.
fn small_primes() -> &'static [u32] {
    static TABLE: OnceLock<Vec<u32>> = OnceLock::new();
    TABLE.get_or_init(|| sieve_u32(TRIAL_DIVISION_LIMIT))
}

/// Sieve of Eratosthenes returning all primes `< limit`.
fn sieve_u32(limit: u32) -> Vec<u32> {
    if limit < 3 {
        return if limit > 2 { vec![2] } else { vec![] };
    }
    let n = limit as usize;
    // Odd-only sieve: index i represents 2i + 1.
    let half = n / 2;
    let mut composite = vec![false; half];
    let mut primes = vec![2u32];
    let mut i = 1usize;
    while (2 * i + 1) * (2 * i + 1) < n {
        if !composite[i] {
            let p = 2 * i + 1;
            let mut j = (p * p) / 2;
            while j < half {
                composite[j] = true;
                j += p;
            }
        }
        i += 1;
    }
    for (i, &c) in composite.iter().enumerate().skip(1) {
        if !c {
            primes.push((2 * i + 1) as u32);
        }
    }
    primes
}

/// Odd-only bit-packed sieve of `[0, limit]`; returns `is_prime(k)` as a
/// closure-friendly bitset.
struct BitSieve {
    limit: u64,
    bits: Vec<u64>, // bit i set ⇒ 2i+1 is composite
}

impl BitSieve {
    fn new(limit: u64) -> Self {
        let half = (limit / 2 + 1) as usize;
        let mut bits = vec![0u64; half.div_ceil(64)];
        let mut i = 1u64;
        while (2 * i + 1) * (2 * i + 1) <= limit {
            if bits[(i / 64) as usize] & (1 << (i % 64)) == 0 {
                let p = 2 * i + 1;
                let mut j = (p * p) / 2;
                while j < half as u64 {
                    bits[(j / 64) as usize] |= 1 << (j % 64);
                    j += p;
                }
            }
            i += 1;
        }
        BitSieve { limit, bits }
    }

    fn is_prime(&self, k: u64) -> bool {
        if k < 2 || k > self.limit {
            return false;
        }
        if k == 2 {
            return true;
        }
        if k.is_multiple_of(2) {
            return false;
        }
        let i = k / 2;
        self.bits[(i / 64) as usize] & (1 << (i % 64)) == 0
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Internal Miller-Rabin helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Deterministic Miller–Rabin witnesses: the first 13 primes suffice for
/// all `n < 3.3 × 10²⁴` (Sorenson–Webster 2015).
const DETERMINISTIC_WITNESSES: [u64; 13] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];

/// Miller-Rabin primality test with the given witnesses (u64).
///
/// With [`DETERMINISTIC_WITNESSES`] the result is exact for every `u64`.
fn miller_rabin(n: u64, witnesses: &[u64]) -> bool {
    if n < 2 {
        return false;
    }
    if n < 4 {
        return true;
    }
    if n.is_multiple_of(2) {
        return false;
    }

    // Write n-1 as 2^r · d where d is odd
    let mut d = n - 1;
    let mut r = 0u32;
    while d.is_multiple_of(2) {
        d /= 2;
        r += 1;
    }

    'outer: for &a in witnesses {
        let a = a % n;
        if a == 0 {
            continue;
        }
        let mut x = mod_pow_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 0..r - 1 {
            x = mod_mul_u64(x, x, n);
            if x == n - 1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

/// Strong Fermat probable-prime test to the given base (Integer).
fn strong_fermat_big(n: &Integer, base: &Integer) -> bool {
    let one = Integer::one();
    let two = Integer::from(2);
    let n_minus_1 = n - &one;
    let mut d = n_minus_1.clone();
    let mut r = 0u32;
    while d.is_even() {
        d /= &two;
        r += 1;
    }
    let a = base.mod_floor(n);
    if a.is_zero() {
        return true;
    }
    let mut x = a.modpow(&d, n);
    if x.is_one() || x == n_minus_1 {
        return true;
    }
    for _ in 1..r {
        x = (&x * &x) % n;
        if x == n_minus_1 {
            return true;
        }
    }
    false
}

/// Miller-Rabin primality test on Integer with fixed witnesses.
fn miller_rabin_big(n: &Integer, witnesses: &[u64]) -> bool {
    for &a in witnesses {
        let a_big = Integer::from(a);
        if &a_big >= n {
            continue;
        }
        if !strong_fermat_big(n, &a_big) {
            return false;
        }
    }
    true
}

/// Strong Lucas probable-prime test with Selfridge's parameters
/// (method A): `D` is the first of `5, −7, 9, −11, …` with
/// `jacobi(D, n) = −1`, `P = 1`, `Q = (1 − D)/4`.
///
/// `n` must be odd, `> 2`, and not a perfect square.
fn strong_lucas_big(n: &Integer) -> bool {
    // Choose D.
    let mut d_i: i64 = 5;
    let d = loop {
        let d_big = Integer::from(d_i);
        match jacobi_big(&d_big, n) {
            -1 => break d_big,
            0 => {
                // gcd(D, n) > 1: composite unless n == |D|.
                return n.abs() == d_big.abs();
            }
            _ => {}
        }
        d_i = if d_i > 0 { -(d_i + 2) } else { -(d_i - 2) };
        if d_i.abs() > 1_000_000 {
            // Only possible for perfect squares, which callers exclude.
            return false;
        }
    };
    let p = Integer::one();
    let q = (Integer::one() - &d) / Integer::from(4);
    let q = q.mod_floor(n);

    // n + 1 = k · 2^s with k odd.
    let n_plus_1 = n + Integer::one();
    let mut k = n_plus_1.clone();
    let mut s = 0u32;
    while k.is_even() {
        k /= 2;
        s += 1;
    }

    // Compute U_k, V_k, Q^k mod n by the binary method.
    let half = |x: Integer| -> Integer {
        // x / 2 mod n for odd n
        let x = x.mod_floor(n);
        if x.is_even() { x / 2 } else { (x + n) / 2 }
    };
    let mut u = Integer::one();
    let mut v = p.clone();
    let mut qk = q.clone();
    let bits = k.bits();
    for i in (0..bits - 1).rev() {
        // Double: U_{2m} = U_m V_m ; V_{2m} = V_m² − 2Q^m ; Q^{2m} = (Q^m)²
        u = (&u * &v).mod_floor(n);
        v = (&v * &v - Integer::from(2) * &qk).mod_floor(n);
        qk = (&qk * &qk).mod_floor(n);
        if k.bit(i) {
            // Add one: U_{2m+1} = (P U + V)/2 ; V_{2m+1} = (D U + P V)/2
            let u_new = half(&p * &u + &v);
            let v_new = half(&d * &u + &p * &v);
            u = u_new;
            v = v_new;
            qk = (&qk * &q).mod_floor(n);
        }
    }

    if u.is_zero() || v.is_zero() {
        return true;
    }
    for _ in 1..s {
        v = (&v * &v - Integer::from(2) * &qk).mod_floor(n);
        qk = (&qk * &qk).mod_floor(n);
        if v.is_zero() {
            return true;
        }
    }
    false
}

/// Baillie–PSW: strong Fermat base 2 + strong Lucas.  `n` odd, `> 2`.
fn bpsw_big(n: &Integer) -> bool {
    if !strong_fermat_big(n, &Integer::from(2)) {
        return false;
    }
    if is_square_big(n) {
        return false;
    }
    strong_lucas_big(n)
}

// ═══════════════════════════════════════════════════════════════════════════
// Internal extended Euclidean algorithm
// ═══════════════════════════════════════════════════════════════════════════

/// Returns `(gcd, x, y)` such that `a*x + b*y = gcd` (Integer, iterative).
fn extended_gcd_big(a: &Integer, b: &Integer) -> (Integer, Integer, Integer) {
    let (mut old_r, mut r) = (a.clone(), b.clone());
    let (mut old_s, mut s) = (Integer::one(), Integer::zero());
    let (mut old_t, mut t) = (Integer::zero(), Integer::one());
    while !r.is_zero() {
        let q = &old_r / &r;
        let new_r = &old_r - &q * &r;
        old_r = std::mem::replace(&mut r, new_r);
        let new_s = &old_s - &q * &s;
        old_s = std::mem::replace(&mut s, new_s);
        let new_t = &old_t - &q * &t;
        old_t = std::mem::replace(&mut t, new_t);
    }
    if old_r.is_negative() {
        (-old_r, -old_s, -old_t)
    } else {
        (old_r, old_s, old_t)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Internal i64 / u64 fast-path implementations
// ═══════════════════════════════════════════════════════════════════════════

/// Deterministic primality test (u64).
fn isprime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47] {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    miller_rabin(n, &DETERMINISTIC_WITNESSES)
}

/// Deterministic primality test (i64 fast path).
fn isprime_i64(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    isprime_u64(n as u64)
}

/// Primality test for Integer values that do NOT fit in u64.
fn isprime_big_internal(n: &Integer) -> bool {
    if *n < 2 {
        return false;
    }
    if let Some(u) = n.to_u64() {
        return isprime_u64(u);
    }
    if n.is_even() {
        return false;
    }
    for &p in small_primes().iter().take(200) {
        if (n % p).is_zero() {
            return false;
        }
    }
    if n < deterministic_prime_bound() {
        return miller_rabin_big(n, &DETERMINISTIC_WITNESSES);
    }
    bpsw_big(n)
}

/// `3.3·10²⁴`: below it the Miller–Rabin test with the 13 bases of
/// [`DETERMINISTIC_WITNESSES`] is a proof (the first composite that passes
/// is 3317044064679887385961981, Sorenson and Webster 2015).
fn deterministic_prime_bound() -> &'static Integer {
    static BOUND: OnceLock<Integer> = OnceLock::new();
    BOUND.get_or_init(|| Integer::from(33u64) * Integer::from(10u64).pow(23))
}

/// Pollard–Brent rho on a `u64` composite.  Returns a non-trivial factor,
/// or `None` if this seed failed (caller retries with another seed).
fn pollard_brent_u64(n: u64, seed: u64) -> Option<u64> {
    if n.is_multiple_of(2) {
        return Some(2);
    }
    let c = 1 + seed % (n - 1);
    let f = |x: u64| mod_add_u64(mod_mul_u64(x, x, n), c, n);
    let mut y = (seed.wrapping_mul(6364136223846793005).wrapping_add(1)) % n;
    let mut x = y;
    let mut ys = y;
    let mut g = 1u64;
    let mut q = 1u64;
    let mut r = 1u64;
    let m = 128u64;
    while g == 1 {
        x = y;
        for _ in 0..r {
            y = f(y);
        }
        let mut k = 0u64;
        while k < r && g == 1 {
            ys = y;
            let lim = m.min(r - k);
            for _ in 0..lim {
                y = f(y);
                q = mod_mul_u64(q, x.abs_diff(y), n);
            }
            g = gcd_u64(q, n);
            k += lim;
        }
        r *= 2;
        if r > (1u64 << 40) {
            return None;
        }
    }
    if g == n {
        loop {
            ys = f(ys);
            g = gcd_u64(x.abs_diff(ys), n);
            if g > 1 {
                break;
            }
        }
    }
    if g == n { None } else { Some(g) }
}

/// Factor a `u64` with no prime factor below [`TRIAL_DIVISION_LIMIT`].
fn factor_u64_no_small(n: u64, out: &mut Vec<u64>) {
    let mut stack = vec![n];
    while let Some(m) = stack.pop() {
        if m == 1 {
            continue;
        }
        if isprime_u64(m) {
            out.push(m);
            continue;
        }
        // Perfect square shortcut (rho struggles with squares).
        let s = m.sqrt();
        if s * s == m {
            stack.push(s);
            stack.push(s);
            continue;
        }
        let mut seed = 1u64;
        let d = loop {
            if let Some(d) = pollard_brent_u64(m, seed) {
                break d;
            }
            seed += 1;
        };
        stack.push(d);
        stack.push(m / d);
    }
}

/// Factorize an i64 into `(prime, exponent)` pairs (i64 fast path).
fn factorint_i64(n: i64) -> Vec<(i64, u32)> {
    if n == 0 {
        return vec![];
    }
    let mut n = n.unsigned_abs();
    let mut factors: Vec<(i64, u32)> = Vec::new();

    for &p in small_primes() {
        let p = p as u64;
        if p * p > n {
            break;
        }
        if n.is_multiple_of(p) {
            let mut count = 0u32;
            while n.is_multiple_of(p) {
                n /= p;
                count += 1;
            }
            factors.push((p as i64, count));
        }
    }
    if n > 1 {
        if n < (TRIAL_DIVISION_LIMIT as u64) * (TRIAL_DIVISION_LIMIT as u64) {
            // Any remaining cofactor below 2^32 is prime.
            factors.push((n as i64, 1));
        } else {
            let mut rest = Vec::new();
            factor_u64_no_small(n, &mut rest);
            rest.sort_unstable();
            for p in rest {
                match factors.last_mut() {
                    Some((q, e)) if *q as u64 == p => *e += 1,
                    _ => factors.push((p as i64, 1)),
                }
            }
        }
    }
    factors.sort_by_key(|(p, _)| *p);
    factors
}

// ═══════════════════════════════════════════════════════════════════════════
// Modular rings for rho / ECM: Montgomery u128 fast path + Integer fallback
// ═══════════════════════════════════════════════════════════════════════════

/// Arithmetic modulo a fixed odd `n`, abstracted so that Pollard rho and
/// ECM can run on machine words when `n < 2¹²⁷` and on `Integer` otherwise.
///
/// Elements may be stored in any internal representation (e.g. Montgomery
/// form); only `gcd_with_n` needs to map back, and it is insensitive to
/// multiplication by units.
trait ModRing {
    /// Element representation.
    type El: Clone + PartialEq;
    fn embed(&self, x: &Integer) -> Self::El;
    fn add(&self, a: &Self::El, b: &Self::El) -> Self::El;
    fn sub(&self, a: &Self::El, b: &Self::El) -> Self::El;
    fn mul(&self, a: &Self::El, b: &Self::El) -> Self::El;
    fn is_zero(&self, a: &Self::El) -> bool;
    /// `gcd(representative(a), n)` — the same for every representation
    /// that differs from the canonical one by a unit factor.
    fn gcd_with_n(&self, a: &Self::El) -> Integer;
}

/// Plain `Integer` arithmetic modulo `n`.
struct BigRing {
    n: Integer,
}

impl ModRing for BigRing {
    type El = Integer;
    fn embed(&self, x: &Integer) -> Integer {
        x.mod_floor(&self.n)
    }
    fn add(&self, a: &Integer, b: &Integer) -> Integer {
        let s = a + b;
        if s >= self.n { s - &self.n } else { s }
    }
    fn sub(&self, a: &Integer, b: &Integer) -> Integer {
        if a >= b { a - b } else { a + &self.n - b }
    }
    fn mul(&self, a: &Integer, b: &Integer) -> Integer {
        (a * b) % &self.n
    }
    fn is_zero(&self, a: &Integer) -> bool {
        a.is_zero()
    }
    fn gcd_with_n(&self, a: &Integer) -> Integer {
        a.gcd(&self.n)
    }
}

/// Montgomery arithmetic modulo an odd `n < 2¹²⁷` with `R = 2¹²⁸`.
struct Mont128 {
    n: u128,
    /// `−n⁻¹ mod 2¹²⁸`
    n_inv_neg: u128,
    /// `R² mod n` (for conversion into Montgomery form)
    r2: u128,
}

/// Full 256-bit product of two `u128`s as `(hi, lo)`.
#[inline]
fn mul_wide_u128(a: u128, b: u128) -> (u128, u128) {
    const M64: u128 = (1u128 << 64) - 1;
    let (a1, a0) = (a >> 64, a & M64);
    let (b1, b0) = (b >> 64, b & M64);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let (mid, mid_carry) = p01.overflowing_add(p10);
    let (lo, lo_carry) = p00.overflowing_add(mid << 64);
    let hi = p11 + (mid >> 64) + ((mid_carry as u128) << 64) + (lo_carry as u128);
    (hi, lo)
}

impl Mont128 {
    /// `n` must be odd and `< 2¹²⁷`.
    fn new(n: u128) -> Self {
        debug_assert!(n % 2 == 1 && n < (1u128 << 127));
        // Newton iteration for n⁻¹ mod 2¹²⁸ (7 steps double the precision
        // from the 1 correct bit of `inv = 1`).
        let mut inv: u128 = 1;
        for _ in 0..7 {
            inv = inv.wrapping_mul(2u128.wrapping_sub(n.wrapping_mul(inv)));
        }
        let n_inv_neg = 0u128.wrapping_sub(inv);
        // R² mod n via Integer (done once).
        let nb = Integer::from(n);
        let r2 = ((Integer::one() << 256usize) % &nb).to_u128().unwrap_or(0);
        Mont128 { n, n_inv_neg, r2 }
    }

    /// Montgomery reduction of the 256-bit value `(hi, lo)`: returns
    /// `(hi·2¹²⁸ + lo) · R⁻¹ mod n`.
    #[inline]
    fn redc(&self, hi: u128, lo: u128) -> u128 {
        let m = lo.wrapping_mul(self.n_inv_neg);
        let (mn_hi, mn_lo) = mul_wide_u128(m, self.n);
        let (_, carry) = lo.overflowing_add(mn_lo);
        // hi + mn_hi + carry < 2n < 2^128 because n < 2^127.
        let t = hi + mn_hi + carry as u128;
        if t >= self.n { t - self.n } else { t }
    }

    #[inline]
    fn mont_mul(&self, a: u128, b: u128) -> u128 {
        let (hi, lo) = mul_wide_u128(a, b);
        self.redc(hi, lo)
    }

    fn to_mont(&self, x: u128) -> u128 {
        self.mont_mul(x % self.n, self.r2)
    }

    fn mont_to_plain(&self, x: u128) -> u128 {
        self.redc(0, x)
    }
}

impl ModRing for Mont128 {
    type El = u128;
    fn embed(&self, x: &Integer) -> u128 {
        let r = x.mod_floor(&Integer::from(self.n)).to_u128().unwrap_or(0);
        self.to_mont(r)
    }
    #[inline]
    fn add(&self, a: &u128, b: &u128) -> u128 {
        let s = a + b;
        if s >= self.n { s - self.n } else { s }
    }
    #[inline]
    fn sub(&self, a: &u128, b: &u128) -> u128 {
        if a >= b { a - b } else { a + self.n - b }
    }
    #[inline]
    fn mul(&self, a: &u128, b: &u128) -> u128 {
        self.mont_mul(*a, *b)
    }
    fn is_zero(&self, a: &u128) -> bool {
        *a == 0
    }
    fn gcd_with_n(&self, a: &u128) -> Integer {
        Integer::from(gcd_u128(self.mont_to_plain(*a), self.n))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Integer factorization: rho + ECM
// ═══════════════════════════════════════════════════════════════════════════

/// Pollard–Brent rho with an iteration budget, over an abstract ring.
fn pollard_brent_ring<R: ModRing>(
    ring: &R,
    n: &Integer,
    seed: u64,
    max_iters: u64,
) -> Option<Integer> {
    let c = ring.embed(&Integer::from(1 + seed));
    let f = |x: &R::El| -> R::El { ring.add(&ring.mul(x, x), &c) };
    let mut rng = XorShift::new(seed.wrapping_mul(0x1234_5678_9ABC_DEF1));
    let mut y = ring.embed(&rng.next_big_below(n));
    let mut x = y.clone();
    let mut ys = y.clone();
    let one = ring.embed(&Integer::one());
    let mut g = Integer::one();
    let mut q = one.clone();
    let mut r = 1u64;
    let m = 256u64;
    let mut iters = 0u64;
    while g.is_one() {
        x = y.clone();
        for _ in 0..r {
            y = f(&y);
        }
        let mut k = 0u64;
        while k < r && g.is_one() {
            ys = y.clone();
            let lim = m.min(r - k);
            for _ in 0..lim {
                y = f(&y);
                q = ring.mul(&q, &ring.sub(&x, &y));
            }
            g = ring.gcd_with_n(&q);
            k += lim;
            iters += lim;
        }
        r *= 2;
        if iters > max_iters {
            return None;
        }
    }
    if &g == n {
        // Backtrack one step at a time.
        let mut extra = 0u64;
        loop {
            ys = f(&ys);
            g = ring.gcd_with_n(&ring.sub(&x, &ys));
            if g > Integer::one() {
                break;
            }
            extra += 1;
            if extra > max_iters {
                return None;
            }
        }
    }
    if &g == n || g.is_one() { None } else { Some(g) }
}

/// The curve-independent part of ECM stage 2 (the improved standard
/// continuation of P. L. Montgomery, "Speeding the Pollard and elliptic
/// curve methods of factorization", Math. Comp. 48, 1987; Crandall and
/// Pomerance, *Prime Numbers*, 2nd ed., §7.4.2), laid out as in SymPy's
/// `_ecm_one_factor` (`sympy/ntheory/ecm.py`, BSD-3).
///
/// Every prime `q ∈ [B1, B2]` is written `q = r ± (2δ + 1)` with `r` on the
/// giant-step grid `B1 + 2D, B1 + 6D, …` and `0 ≤ δ < D`; the curve then
/// tests `x(r·Q) = x((2δ+1)·Q)`, one multiplication per `(r, δ)`, since
/// `x(P) = x(−P)` serves both signs at once.
struct EcmStage2 {
    /// Half-width `D` of the baby steps: `(2δ + 1)·Q` for `δ < D`.
    half_width: u64,
    /// `B1`, the stage-1 bound this plan continues.
    b1: u64,
    /// Per giant step `r`, the `δ` with `r + (2δ + 1)` or `r − (2δ + 1)` prime.
    deltas: Vec<Vec<u32>>,
}

impl EcmStage2 {
    /// The plan for the primes in `[b1, b2]`; `b1` even and at least 8.
    fn new(b1: u64, b2: u64) -> Self {
        let d = b2.isqrt().min(b1 / 2 - 1);
        // `d ≤ √B2` from the fixed schedule; a plan beyond the cap would be
        // stage 1 only (no giant steps).
        let Some(width) = crate::base::cast::bounded_len(d, crate::base::cast::MAX_TERMS) else {
            return EcmStage2 {
                half_width: d,
                b1,
                deltas: Vec::new(),
            };
        };
        let sieve = BitSieve::new(b2 + 2 * d);
        let mut deltas = Vec::new();
        let mut seen = vec![false; width];
        let mut r = b1 + 2 * d;
        while r < b2 + 2 * d {
            let mut step: Vec<u32> = Vec::new();
            seen.iter_mut().for_each(|s| *s = false);
            // r is even, so every prime in (r − 2D, r + 2D) is r ± (2δ + 1).
            let mut q = r - 2 * d + 1;
            while q < r + 2 * d {
                if sieve.is_prime(q) {
                    let delta = q.abs_diff(r) >> 1;
                    if let Some(s) = seen.get_mut(delta as usize)
                        && !*s
                    {
                        *s = true;
                        step.push(delta as u32);
                    }
                }
                q += 2;
            }
            deltas.push(step);
            r += 4 * d;
        }
        EcmStage2 {
            half_width: d,
            b1,
            deltas,
        }
    }
}

/// One ECM attempt on a Montgomery curve chosen by Suyama's
/// parametrization with parameter `sigma`, over an abstract ring: stage 1
/// to `plan.b1`, then stage 2 by `plan`.  Returns a non-trivial factor of
/// `n` on success.
fn ecm_curve_ring<R: ModRing>(
    ring: &R,
    n: &Integer,
    sigma: u64,
    plan: &EcmStage2,
) -> Option<Integer> {
    let b1 = plan.b1;
    // Curve parameters computed once in Integer, then moved into the ring.
    let sigma = Integer::from(sigma);
    let u = (&sigma * &sigma - Integer::from(5)).mod_floor(n);
    let v = (Integer::from(4) * &sigma).mod_floor(n);
    let u3 = (&u * &u * &u).mod_floor(n);
    let v3 = (&v * &v * &v).mod_floor(n);
    // a24 = (A + 2)/4 = (v − u)³ (3u + v) / (16 u³ v)
    let vmu = (&v - &u).mod_floor(n);
    let numer = (&vmu * &vmu * &vmu * (Integer::from(3) * &u + &v)).mod_floor(n);
    let denom = (Integer::from(16) * &u3 * &v).mod_floor(n);
    let g = denom.gcd(n);
    if !g.is_one() {
        return if &g == n { None } else { Some(g) };
    }
    let (_, inv, _) = extended_gcd_big(&denom, n);
    let a24 = ring.embed(&(numer * inv).mod_floor(n));

    let mut x = ring.embed(&u3);
    let mut z = ring.embed(&v3);

    let dbl = |x: &R::El, z: &R::El| -> (R::El, R::El) {
        let s = ring.add(x, z);
        let d = ring.sub(x, z);
        let t1 = ring.mul(&s, &s);
        let t2 = ring.mul(&d, &d);
        let diff = ring.sub(&t1, &t2);
        let x2 = ring.mul(&t1, &t2);
        let z2 = ring.mul(&diff, &ring.add(&t2, &ring.mul(&a24, &diff)));
        (x2, z2)
    };
    let dadd = |x1: &R::El, z1: &R::El, x2: &R::El, z2: &R::El, x0: &R::El, z0: &R::El| {
        let a = ring.mul(&ring.sub(x1, z1), &ring.add(x2, z2));
        let b = ring.mul(&ring.add(x1, z1), &ring.sub(x2, z2));
        let s = ring.add(&a, &b);
        let d = ring.sub(&a, &b);
        let x3 = ring.mul(z0, &ring.mul(&s, &s));
        let z3 = ring.mul(x0, &ring.mul(&d, &d));
        (x3, z3)
    };
    let ladder = |k: u64, x: &R::El, z: &R::El| -> (R::El, R::El) {
        let (mut x1, mut z1) = (x.clone(), z.clone());
        let (mut x2, mut z2) = dbl(x, z);
        let bits = 64 - k.leading_zeros();
        for i in (0..bits - 1).rev() {
            if (k >> i) & 1 == 1 {
                let (nx1, nz1) = dadd(&x1, &z1, &x2, &z2, x, z);
                let (nx2, nz2) = dbl(&x2, &z2);
                x1 = nx1;
                z1 = nz1;
                x2 = nx2;
                z2 = nz2;
            } else {
                let (nx2, nz2) = dadd(&x1, &z1, &x2, &z2, x, z);
                let (nx1, nz1) = dbl(&x1, &z1);
                x1 = nx1;
                z1 = nz1;
                x2 = nx2;
                z2 = nz2;
            }
        }
        (x1, z1)
    };

    for &p in small_primes() {
        let p = p as u64;
        if p > b1 {
            break;
        }
        // Largest power of p not exceeding b1.
        let mut pk = p;
        while pk * p <= b1 {
            pk *= p;
        }
        let (nx, nz) = ladder(pk, &x, &z);
        x = nx;
        z = nz;
        if ring.is_zero(&z) {
            return None;
        }
    }
    // Primes between 2^16 and b1 (if b1 is that large) via a temporary sieve.
    if b1 > TRIAL_DIVISION_LIMIT as u64 {
        let sieve = BitSieve::new(b1);
        let mut p = TRIAL_DIVISION_LIMIT as u64 + 1;
        while p <= b1 {
            if sieve.is_prime(p) {
                let (nx, nz) = ladder(p, &x, &z);
                x = nx;
                z = nz;
            }
            p += 2;
        }
    }
    let g = ring.gcd_with_n(&z);
    if !g.is_one() {
        return if &g == n { None } else { Some(g) };
    }

    // Stage 2: baby steps S[δ] = (2δ + 1)·Q with β[δ] = X·Z.
    let d = plan.half_width;
    let (x2, z2) = dbl(&x, &z);
    let mut sx: Vec<R::El> = vec![x.clone()];
    let mut sz: Vec<R::El> = vec![z.clone()];
    let (x3, z3) = dadd(&x2, &z2, &x, &z, &x, &z);
    sx.push(x3);
    sz.push(z3);
    for i in 2..d as usize {
        let (nx, nz) = dadd(&sx[i - 1], &sz[i - 1], &x2, &z2, &sx[i - 2], &sz[i - 2]);
        sx.push(nx);
        sz.push(nz);
    }
    let beta: Vec<R::El> = sx.iter().zip(&sz).map(|(a, b)| ring.mul(a, b)).collect();
    // Giant steps R = r·Q, r = B1 + 2D + 4D·i, advanced by W = 4D·Q (T = R − W).
    let (wx, wz) = ladder(4 * d, &x, &z);
    let (mut tx, mut tz) = ladder(b1 - 2 * d, &x, &z);
    let (mut rx, mut rz) = ladder(b1 + 2 * d, &x, &z);
    let mut acc = ring.embed(&Integer::one());
    for step in &plan.deltas {
        let alpha = ring.mul(&rx, &rz);
        for &delta in step {
            let i = delta as usize;
            // X_R·Z_S − X_S·Z_R = (X_R − X_S)(Z_R + Z_S) − X_R·Z_R + X_S·Z_S
            let f = ring.mul(&ring.sub(&rx, &sx[i]), &ring.add(&rz, &sz[i]));
            let f = ring.add(&ring.sub(&f, &alpha), &beta[i]);
            acc = ring.mul(&acc, &f);
        }
        let (nx, nz) = dadd(&rx, &rz, &wx, &wz, &tx, &tz);
        tx = std::mem::replace(&mut rx, nx);
        tz = std::mem::replace(&mut rz, nz);
    }
    let g = ring.gcd_with_n(&acc);
    if g.is_one() || &g == n { None } else { Some(g) }
}

/// ECM `B1` schedule: `(B1, number of curves)` tuned for roughly
/// 15 / 20 / 25 / 30-digit factors.  Each curve continues to
/// `B2 = ECM_B2_FACTOR · B1` in stage 2.
const ECM_SCHEDULE: [(u64, u64); 4] = [(2_000, 40), (11_000, 120), (50_000, 400), (250_000, 1_000)];

/// `B2 / B1` for ECM stage 2.  Stage 2 costs about two multiplications per
/// prime in `[B1, B2]`, stage 1 about sixteen per unit of `B1`; on 66- to
/// 84-bit semiprimes (debug build, 40 per size) 50 beat 100 and 200.
const ECM_B2_FACTOR: u64 = 50;

/// Iteration budget of the rho pass that precedes ECM: a factor below
/// about `2²⁴` is found within it (`~√p` steps); for larger ones a curve
/// with stage 2 is cheaper.  Up to 0.28.0 three passes of `2¹⁴` steps
/// each ran first: ~20 ms (debug build) spent in vain on every 65- to
/// 84-bit semiprime whose factors exceed `2³⁰`.
const RHO_PASS_BUDGET: u64 = 1 << 13;

/// rho + ECM driver over a concrete ring: one budgeted Pollard–Brent rho
/// pass (J. M. Pollard, BIT 15, 1975; R. P. Brent, BIT 20, 1980), then
/// ECM curves with both stages along [`ECM_SCHEDULE`].
fn split_with_ring<R: ModRing>(ring: &R, n: &Integer) -> Integer {
    // Cheap rho pass for small factors.
    if let Some(d) = pollard_brent_ring(ring, n, 1, RHO_PASS_BUDGET) {
        return d;
    }
    let mut sigma = 6u64;
    for (b1, curves) in ECM_SCHEDULE {
        let plan = EcmStage2::new(b1, ECM_B2_FACTOR * b1);
        for _ in 0..curves {
            if let Some(d) = ecm_curve_ring(ring, n, sigma, &plan) {
                return d;
            }
            sigma += 1;
        }
    }
    // Last resort: unbounded rho (always terminates for composite n).
    let mut seed = 10u64;
    loop {
        if let Some(d) = pollard_brent_ring(ring, n, seed, u64::MAX) {
            return d;
        }
        seed += 1;
    }
}

/// Find a non-trivial factor of a Integer composite that has no prime
/// factor below [`TRIAL_DIVISION_LIMIT`] and does not fit in `u64`.
fn split_big_composite(n: &Integer) -> Integer {
    if let Some((base, _)) = perfect_power_rough(n) {
        return base;
    }
    if n.is_even() {
        return Integer::from(2);
    }
    match n.to_u128() {
        Some(nu) if nu < (1u128 << 127) => split_with_ring(&Mont128::new(nu), n),
        _ => split_with_ring(&BigRing { n: n.clone() }, n),
    }
}
/// Factorize a Integer that may exceed i64 range.
fn factorint_big_internal(n: &Integer) -> Vec<(Integer, u32)> {
    if n.is_zero() {
        return vec![];
    }
    let mut n = n.abs();
    if n <= Integer::one() {
        return vec![];
    }

    let mut factors: Vec<(Integer, u32)> = Vec::new();

    // Trial division by all primes below 2^16.
    for &p in small_primes() {
        let pb = Integer::from(p);
        if &pb * &pb > n {
            break;
        }
        if (&n % p).is_zero() {
            let mut count = 0u32;
            while (&n % p).is_zero() {
                n /= p;
                count += 1;
            }
            factors.push((pb, count));
        }
    }

    // Remaining cofactors on a work stack.
    let mut primes_found: Vec<Integer> = Vec::new();
    let mut stack: Vec<Integer> = vec![n];
    while let Some(m) = stack.pop() {
        if m.is_one() {
            continue;
        }
        if let Some(u) = m.to_u64() {
            if u < (TRIAL_DIVISION_LIMIT as u64) * (TRIAL_DIVISION_LIMIT as u64) {
                primes_found.push(m);
            } else {
                let mut out = Vec::new();
                factor_u64_no_small(u, &mut out);
                primes_found.extend(out.into_iter().map(Integer::from));
            }
            continue;
        }
        if isprime_big_internal(&m) {
            primes_found.push(m);
            continue;
        }
        let d = split_big_composite(&m);
        let q = &m / &d;
        stack.push(d);
        stack.push(q);
    }

    primes_found.sort();
    for p in primes_found {
        match factors.last_mut() {
            Some((q, e)) if *q == p => *e += 1,
            _ => factors.push((p, 1)),
        }
    }
    factors.sort_by(|a, b| a.0.cmp(&b.0));
    factors
}

/// Next prime after `n` (i64 fast path).
fn nextprime_i64(n: i64) -> Option<i64> {
    if n < 2 {
        return Some(2);
    }
    let mut candidate = if n % 2 == 0 {
        n.checked_add(1)?
    } else {
        n.checked_add(2)?
    };
    while !isprime_i64(candidate) {
        candidate = candidate.checked_add(2)?;
    }
    Some(candidate)
}

/// Previous prime before `n` (i64 fast path).
fn prevprime_i64(n: i64) -> Option<i64> {
    if n <= 2 {
        return None;
    }
    if n == 3 {
        return Some(2);
    }
    let mut candidate = if n % 2 == 0 { n - 1 } else { n - 2 };
    while candidate >= 2 && !isprime_i64(candidate) {
        candidate -= 2;
    }
    if candidate >= 2 {
        Some(candidate)
    } else {
        None
    }
}

/// Integer square root (i64 fast path).
fn isqrt_i64(n: i64) -> Option<i64> {
    if n < 0 {
        return None;
    }
    Some((n as u64).sqrt() as i64)
}

/// Integer square root for Integer.
fn isqrt_big(n: &Integer) -> Option<Integer> {
    if n.is_negative() {
        return None;
    }
    Some(n.floor_sqrt())
}

fn is_square_big(n: &Integer) -> bool {
    if n.is_negative() {
        return false;
    }
    let s = n.floor_sqrt();
    &s * &s == *n
}

/// Perfect power detection on `|n| ≥ 2`: returns `(base, exponent)` with
/// the exponent maximal.
fn perfect_power_big(n: &Integer) -> Option<(Integer, u32)> {
    perfect_power_base_above(n, 1)
}

/// [`perfect_power_big`] of an `n` with no prime factor below
/// [`TRIAL_DIVISION_LIMIT`] `= 2¹⁶` (a remainder of trial division): a
/// `q`-th root of it exceeds `2¹⁶`, so `q < bits/16` and only those prime
/// exponents are tried.  Each costs a pass over `n` (the residue filter of
/// [`may_be_qth_power`]); at 5,000 digits that is 174 primes instead of
/// the 1,930 below the bit length.
fn perfect_power_rough(n: &Integer) -> Option<(Integer, u32)> {
    perfect_power_base_above(n, 16)
}

/// [`perfect_power_big`] when every root of `|n|` is known to exceed
/// `2^base_bits` (`base_bits ≥ 1`), so that a `q`-th power has more than
/// `q·base_bits` bits.
fn perfect_power_base_above(n: &Integer, base_bits: u64) -> Option<(Integer, u32)> {
    let negative = n.is_negative();
    let m = n.abs();
    if m < 2 {
        return None;
    }
    // 2^bits > m ≥ (2^base_bits)^q.
    let max_exp_for =
        |base_bits: u64| u32::try_from(m.bits() / base_bits.max(1)).unwrap_or(u32::MAX);
    let mut max_exp = max_exp_for(base_bits);
    // An exponent beyond the prime table: `q` divides the exponent of every
    // prime of `m`, so one small prime factor leaves only its divisors, and
    // without one the base has more than 16 bits.
    let mut valuation: Option<u32> = None;
    if max_exp >= TRIAL_DIVISION_LIMIT {
        match small_primes().iter().find(|&&p| (&m % p).is_zero()) {
            Some(&p) => {
                let (v, _) = split_valuation(&m, &Integer::from(p));
                max_exp = max_exp.min(v);
                valuation = Some(v);
            }
            None => max_exp = max_exp_for(base_bits.max(16)),
        }
    }
    let beyond_table = (TRIAL_DIVISION_LIMIT + 1..=max_exp)
        .step_by(2)
        .filter(|&q| valuation.is_none_or(|v| v.is_multiple_of(q)) && isprime_u64(u64::from(q)));
    let mut result: Option<(Integer, u32)> = None;
    // Test prime exponents from small to large; recurse on the base.
    for q in small_primes().iter().copied().chain(beyond_table) {
        if q > max_exp {
            break;
        }
        if negative && q == 2 {
            continue;
        }
        if valuation.is_some_and(|v| !v.is_multiple_of(q)) {
            continue;
        }
        if !may_be_qth_power(&m, q) {
            continue;
        }
        let r = m.trunc_root(q);
        if r.pow(q) == m {
            let base = if negative { -r } else { r };
            let (b, e) = perfect_power_base_above(&base, base_bits).unwrap_or((base, 1));
            result = Some((b, e * q));
            break;
        }
    }
    result
}

/// `false` when the integer `m ≥ 2` is certainly not a perfect `k`-th
/// power (`k ≥ 2`): it fails the residue filter [`may_be_qth_power`] for
/// a prime `q` dividing `k` (a `k`-th power is a `q`-th power).  Lets a
/// caller skip the exact root, a Newton iteration of full-size divisions,
/// for all but a few non-powers.  `true` (no information) for `m < 2`.
pub(crate) fn may_be_kth_power(m: &Integer, k: u32) -> bool {
    if *m < 2 {
        return true;
    }
    let mut rest = k;
    let mut q = 2u32;
    while rest > 1 {
        if q.saturating_mul(q) > rest {
            q = rest; // the last prime factor
        }
        if rest.is_multiple_of(q) {
            if !may_be_qth_power(m, q) {
                return false;
            }
            while rest.is_multiple_of(q) {
                rest /= q;
            }
        }
        q += 1;
    }
    true
}

/// Residue filter for [`perfect_power_big`]: `false` when `m > 0` is
/// certainly not a perfect `q`-th power (`q` prime), because modulo some
/// prime `ℓ = 2kq + 1` it is not a `q`-th power residue — by Euler's
/// criterion in the cyclic group `(ℤ/ℓ)ˣ`, `m^((ℓ−1)/q) ≢ 1`.  Up to
/// [`QTH_POWER_FILTER_PRIMES`] such `ℓ` are tried; a non-power survives
/// each with probability about `1/q`, and survivors get the exact root.
/// (The exact `q`-th root of a 10,000-bit number for every prime `q` up to
/// its bit length took 0.24 s; radicals of such numbers are split during
/// canonicalisation, and `fuzz_roundtrip` timed out on them.)
fn may_be_qth_power(m: &Integer, q: u32) -> bool {
    if m.bits() <= 64 {
        return true; // the exact root is cheap
    }
    let q64 = u64::from(q);
    let mut found = 0usize;
    let mut k = 1u64;
    while found < QTH_POWER_FILTER_PRIMES && k <= QTH_POWER_FILTER_MAX_K {
        let ell = 2 * k * q64 + 1;
        k += 1;
        if !isprime_u64(ell) {
            continue;
        }
        found += 1;
        let r = (m % ell).to_u64().unwrap_or(0);
        if r != 0 && mod_pow_u64(r, (ell - 1) / q64, ell) != 1 {
            return false;
        }
    }
    true
}

/// Primes `ℓ ≡ 1 (mod q)` tried by [`may_be_qth_power`].
const QTH_POWER_FILTER_PRIMES: usize = 4;

/// Bound on `k` in `ℓ = 2kq + 1` searched by [`may_be_qth_power`].
const QTH_POWER_FILTER_MAX_K: u64 = 64;

/// Jacobi symbol `(a/n)` for odd positive `n`.
fn jacobi_big(a: &Integer, n: &Integer) -> i8 {
    debug_assert!(n.is_positive() && n.is_odd());
    let mut a = a.mod_floor(n);
    let mut n = n.clone();
    let mut result: i8 = 1;
    let three = Integer::from(3);
    let five = Integer::from(5);
    let eight = Integer::from(8);
    let four = Integer::from(4);
    while !a.is_zero() {
        let twos = a.trailing_zeros().unwrap_or(0);
        a >>= twos;
        let r = n.mod_floor(&eight);
        if twos % 2 == 1 && (r == three || r == five) {
            result = -result;
        }
        std::mem::swap(&mut a, &mut n);
        if a.mod_floor(&four) == three && n.mod_floor(&four) == three {
            result = -result;
        }
        a = a.mod_floor(&n);
    }
    if n.is_one() { result } else { 0 }
}

// ═══════════════════════════════════════════════════════════════════════════
// Public unified API — primality & factorization
// ═══════════════════════════════════════════════════════════════════════════

/// Primality test for any integer.
///
/// Deterministic (Miller–Rabin with the first 13 prime bases) for
/// `n < 3.3·10²⁴`; Baillie–PSW beyond that.  BPSW has no known
/// counterexamples but is not proven deterministic — see the module docs.
///
/// Accepts any integer type (`i64`, `i32`, `u64`, `Integer`, etc.) via
/// `impl Into<Integer>`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::isprime;
/// use symplex::num::Integer;
///
/// assert!(isprime(2));
/// assert!(isprime(104729));
/// assert!(!isprime(104730));
///
/// // Same function for Integer
/// let m61 = Integer::from(2u64.pow(61) - 1);
/// assert!(isprime(m61));
/// // Mersenne prime M127 = 2^127 − 1 (BPSW range)
/// let m127 = (Integer::from(1) << 127) - 1;
/// assert!(isprime(m127));
/// ```
pub fn isprime(n: impl Into<Integer>) -> bool {
    let n: Integer = n.into();
    // Fast path: if fits in i64, use optimized version
    if let Some(n_i64) = n.to_i64() {
        return isprime_i64(n_i64);
    }
    isprime_big_internal(&n)
}

/// Randomized Miller–Rabin probable-prime test with `rounds` random bases
/// (plus base 2).
///
/// A composite passes each round with probability at most `1/4`, so the
/// error probability is bounded by `4^(−rounds)`.  Bases are drawn from a
/// deterministic generator seeded by `n`, so results are reproducible.
/// For values below `3.3·10²⁴` this simply defers to the deterministic
/// [`isprime`].
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_probable_prime;
/// use symplex::num::Integer;
///
/// let p = Integer::from_str_radix("170141183460469231731687303715884105727", 10).unwrap(); // 2^127 − 1
/// assert!(is_probable_prime(p.clone(), 20));
/// assert!(!is_probable_prime(&p * 3, 20));
/// ```
pub fn is_probable_prime(n: impl Into<Integer>, rounds: u32) -> bool {
    let n: Integer = n.into();
    if n < 2 {
        return false;
    }
    if n < *deterministic_prime_bound() {
        return isprime(n);
    }
    if n.is_even() {
        return false;
    }
    if !strong_fermat_big(&n, &Integer::from(2)) {
        return false;
    }
    let seed = n.iter_u64_digits().next().unwrap_or(1);
    let mut rng = XorShift::new(seed);
    let n_minus_2 = &n - Integer::from(2);
    for _ in 0..rounds {
        let a = rng.next_big_below(&n_minus_2) + Integer::from(2);
        if !strong_fermat_big(&n, &a) {
            return false;
        }
    }
    true
}

/// Factorize an integer into prime factors.
///
/// Accepts any integer type (`i64`, `i32`, `u64`, `Integer`, etc.).
/// Returns `(prime, exponent)` pairs in ascending order of prime.
/// Returns an empty vector for `n ∈ {-1, 0, 1}`. Negative inputs are
/// factored by absolute value.
///
/// Algorithm: trial division by all primes below 2¹⁶, perfect-power
/// detection, Pollard–Brent rho (machine-word arithmetic below 2⁶⁴), then
/// ECM stage 1 on Montgomery curves for larger composites.  Every reported
/// factor is verified prime with [`isprime`].
///
/// # Examples
///
/// ```
/// use symplex::ntheory::factorint;
/// use symplex::num::Integer;
///
/// assert_eq!(
///     factorint(60),
///     vec![(Integer::from(2), 2), (Integer::from(3), 1), (Integer::from(5), 1)]
/// );
/// assert_eq!(factorint(1), vec![]);
/// assert_eq!(factorint(-12), vec![(Integer::from(2), 2), (Integer::from(3), 1)]);
///
/// // 10^18 + 9: factors multiply back exactly and are all prime
/// let f = factorint(1_000_000_000_000_000_009i64);
/// let back: Integer = f.iter().map(|(p, e)| p.pow(*e)).product();
/// assert_eq!(back, Integer::from(1_000_000_000_000_000_009i64));
/// ```
pub fn factorint(n: impl Into<Integer>) -> Vec<(Integer, u32)> {
    let n: Integer = n.into();
    // Fast path: if fits in i64, use optimized version
    if let Some(n_i64) = n.to_i64() {
        return factorint_i64(n_i64)
            .into_iter()
            .map(|(p, e)| (Integer::from(p), e))
            .collect();
    }
    factorint_big_internal(&n)
}

/// Bounded partial factorisation for radical extraction.
///
/// Returns `(factors, cofactor)` with `|n| = ∏ pᵢ^{eᵢ} · cofactor`.  The
/// work is bounded so the function is safe to call from hot construction
/// paths (`√n` canonicalisation): trial division by the primes below 2¹⁶,
/// then — for whatever remains — a primality test and a perfect-power
/// check, and a full [`factorint`] only when the remaining composite has
/// at most `max_bits` bits (Pollard rho on a `b`-bit semiprime costs
/// `~2^{b/4}` steps).  A larger composite is returned unfactored as
/// `cofactor` (which is then `> 1`); otherwise `cofactor == 1`.
///
/// The primality test (BPSW, a modular exponentiation at full size) is
/// made only up to 2,048 bits, where it costs a few milliseconds; its
/// cost grows with the cube of the size (0.2 s at 1,500 digits, a minute
/// at 10,000), so a larger remainder that is not a perfect power is the
/// `cofactor` whether it is prime or not.  (Up to 0.39 it was tested at
/// any size.)  Every listed factor is prime either way.
///
/// Returns `(vec![], 1)` for `n ∈ {-1, 0, 1}`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::factorint_bounded;
/// use symplex::num::Integer;
///
/// let (f, c) = factorint_bounded(&Integer::from(3_912_608_155_036_063i64), 64);
/// assert_eq!(f, vec![(Integer::from(7), 1), (Integer::from(23_641_997), 2)]);
/// assert_eq!(c, Integer::from(1));
///
/// // 2^127 − 1 is prime: recognised without any factoring effort.
/// let m127 = (Integer::from(1) << 127) - 1;
/// let (f, c) = factorint_bounded(&m127, 64);
/// assert_eq!(f, vec![(m127, 1)]);
/// assert_eq!(c, Integer::from(1));
///
/// // A 40-digit semiprime with 20-digit prime factors is left alone.
/// let p = Integer::from_str_radix("18446744073709551629", 10).unwrap(); // > 2^64, prime
/// let q = Integer::from_str_radix("18446744073709551653", 10).unwrap(); // prime
/// let (f, c) = factorint_bounded(&(&p * &q * 4), 64);
/// assert_eq!(f, vec![(Integer::from(2), 2)]);
/// assert_eq!(c, &p * &q);
/// ```
pub fn factorint_bounded(n: &Integer, max_bits: u64) -> (Vec<(Integer, u32)>, Integer) {
    let n = n.abs();
    if n <= Integer::one() {
        return (vec![], Integer::one());
    }
    let (mut factors, n) = strip_small_primes(n);

    if n.is_one() {
        return (factors, n);
    }

    // Any remainder below 2^32 has no prime factor below 2^16, so it is prime.
    if n < two_pow_32() {
        merge_factors(&mut factors, vec![(n, 1)]);
        return (factors, Integer::one());
    }
    // Known-cheap to factor: finish the job.
    if n.bits() <= max_bits {
        merge_factors(&mut factors, factorint(n));
        return (factors, Integer::one());
    }

    // Large remainder: only the cheap structural checks.
    if n.bits() <= PERFECT_POWER_PRIME_TEST_MAX_BITS && isprime_big_internal(&n) {
        merge_factors(&mut factors, vec![(n, 1)]);
        return (factors, Integer::one());
    }
    // `n` is a remainder of trial division below 2¹⁶ (or prime).
    if let Some((base, e)) = perfect_power_rough(&n) {
        let (inner, cof) = factorint_bounded(&base, max_bits);
        merge_factors(
            &mut factors,
            inner.into_iter().map(|(p, k)| (p, k * e)).collect(),
        );
        // An unfactored cofactor of the base contributes `cof^e`.
        return (factors, cof.pow(e));
    }
    (factors, n)
}

/// `2³²` — below it an integer with no prime factor under
/// [`TRIAL_DIVISION_LIMIT`] `= 2¹⁶` is `1` or prime.
fn two_pow_32() -> Integer {
    Integer::from((TRIAL_DIVISION_LIMIT as u64) * (TRIAL_DIVISION_LIMIT as u64))
}

/// Trial division of `n > 1` by the primes below [`TRIAL_DIVISION_LIMIT`]:
/// `(factors, rest)` with `n = ∏ pᵢ^{eᵢ} · rest`, the `pᵢ` ascending.
///
/// `rest` is `1`, a prime below `2³²`, or has no prime factor below `2¹⁶`
/// (on machine words the division stops once `p² > rest`, which leaves
/// `rest` prime or `1`).
fn strip_small_primes(mut n: Integer) -> (Vec<(Integer, u32)>, Integer) {
    let mut factors: Vec<(Integer, u32)> = Vec::new();
    if let Some(mut small) = n.to_u64() {
        for &p in small_primes() {
            let p = p as u64;
            if p * p > small {
                break;
            }
            if small.is_multiple_of(p) {
                let mut count = 0u32;
                while small.is_multiple_of(p) {
                    small /= p;
                    count += 1;
                }
                factors.push((Integer::from(p), count));
            }
        }
        n = Integer::from(small);
    } else {
        // One pass over `n` per batch of primes whose product fits in a
        // word (four or more of them), not one per prime: `n mod p` is read
        // off `n mod ∏ p`, and dividing out one prime of a batch does not
        // change whether `n` is divisible by another.
        let primes = small_primes();
        let mut i = 0;
        while i < primes.len() {
            let mut modulus = 1u64;
            let mut j = i;
            while let Some(&p) = primes.get(j)
                && let Some(m) = modulus.checked_mul(u64::from(p))
            {
                modulus = m;
                j += 1;
            }
            let residue = (&n % modulus).to_u64().unwrap_or(0);
            for &p in &primes[i..j] {
                if !residue.is_multiple_of(u64::from(p)) {
                    continue;
                }
                let mut count = 0u32;
                while (&n % p).is_zero() {
                    n /= p;
                    count += 1;
                }
                factors.push((Integer::from(p), count));
            }
            i = j.max(i + 1);
        }
    }
    (factors, n)
}

/// The squarefree decomposition behind radical extraction: the same
/// bounded work as [`factorint_bounded`], except that a piece is split
/// only as far as its square part requires.
///
/// Returns `(parts, cofactor)` with `|n| = ∏ dᵢ^{eᵢ} · cofactor`, where the
/// `dᵢ > 1` are pairwise coprime and coprime to `cofactor`, and squarefree
/// except for the base of a perfect power over
/// `PERFECT_POWER_PRIME_TEST_MAX_BITS` (below).
/// Replacing every `dᵢ` by its prime factors gives the factors of
/// `factorint_bounded(n, max_bits)` (and the same `cofactor`), except that
/// a remainder over the bound that is not a perfect power is never tested
/// for primality: it is the cofactor here, while `factorint_bounded`
/// lists it as a prime factor when it is one of at most
/// `PERFECT_POWER_PRIME_TEST_MAX_BITS` bits.  Its exponent is 1 either
/// way, so the exponent of each prime is the `eᵢ` of its piece and
/// `n^{1/k}` loses the same `k`-th powers.  (A BPSW test of a 1,000-digit
/// remainder costs ~0.1 s, and radicals are split at construction time:
/// `fuzz_roundtrip` timed out on a few such radicals, 2026-10-01.)  The
/// base `b` of a remainder `bᵉ` that is a perfect power is tested only up
/// to `PERFECT_POWER_PRIME_TEST_MAX_BITS`; a larger one is the piece
/// `(b, e)` prime or not, where `factorint_bounded` leaves `bᵉ` in the
/// cofactor (it tests no remainder of that size either).
///
/// What is saved is the splitting of pieces that are provably squarefree:
/// every prime left after trial division exceeds `2¹⁶`, so a composite
/// piece of at most 48 bits has exactly two prime factors, distinct unless
/// the piece is a perfect square.  A piece is otherwise split with the
/// machinery of [`factorint`] (Pollard–Brent rho, then ECM).
///
/// Returns `(vec![], 1)` for `n ∈ {-1, 0, 1}`.
pub(crate) fn squarefree_parts_bounded(
    n: &Integer,
    max_bits: u64,
) -> (Vec<(Integer, u32)>, Integer) {
    let n = n.abs();
    if n <= Integer::one() {
        return (vec![], Integer::one());
    }
    let (mut parts, rest) = strip_small_primes(n);
    if rest.is_one() {
        return (parts, rest);
    }
    let (more, cofactor) = rough_squarefree_parts_bounded(rest, max_bits);
    parts.extend(more);
    (parts, cofactor)
}

/// Bases of perfect powers with more bits than this are pieces of
/// [`squarefree_parts_bounded`] without a primality test (about 600 digits,
/// where a BPSW test takes some milliseconds; it grows with the cube of
/// the size).
const PERFECT_POWER_PRIME_TEST_MAX_BITS: u64 = 2048;

/// [`squarefree_parts_bounded`] of `r > 1` with no prime factor below
/// `2¹⁶` (the tail of [`factorint_bounded`], case by case).
fn rough_squarefree_parts_bounded(r: Integer, max_bits: u64) -> (Vec<(Integer, u32)>, Integer) {
    if r < two_pow_32() || r.bits() <= max_bits {
        return (rough_squarefree_parts(r), Integer::one());
    }
    // Large remainder: only the perfect-power check, which decides whether
    // it has an exponent above 1.  No primality test: a remainder that is
    // not a perfect power has exponent 1, prime or not.
    if let Some((base, e)) = perfect_power_rough(&r) {
        // The base of a perfect power over the bound is a piece when it is
        // prime (as in `factorint_bounded`).  Over
        // `PERFECT_POWER_PRIME_TEST_MAX_BITS` it is a piece without the
        // test, as SymPy's `factorint(n, limit)` lists it (`sqrt(3·(p·q)⁴)`
        // is `(p·q)²·√3` there): its exponent is right whether it is prime
        // or not, and a BPSW test costs a modular exponentiation at its full
        // size (`(v²)^(3/5)` for a 13,000-digit `v` hung in the test).
        if base.bits() > PERFECT_POWER_PRIME_TEST_MAX_BITS {
            return (vec![(base, e)], Integer::one());
        }
        if base.bits() > max_bits && base >= two_pow_32() && isprime_big_internal(&base) {
            return (vec![(base, e)], Integer::one());
        }
        let (inner, cof) = rough_squarefree_parts_bounded(base, max_bits);
        // An unfactored cofactor of the base contributes `cof^e`.
        return (
            inner.into_iter().map(|(d, k)| (d, k * e)).collect(),
            cof.pow(e),
        );
    }
    (vec![], r)
}

/// Pairwise coprime squarefree `(dᵢ, eᵢ)` with `r = ∏ dᵢ^{eᵢ}`, for `r > 1`
/// with no prime factor below `2¹⁶`; see [`squarefree_parts_bounded`].
fn rough_squarefree_parts(r: Integer) -> Vec<(Integer, u32)> {
    let two32 = two_pow_32();
    // Invariant: all pieces in `todo` and `done` are pairwise coprime and
    // their product (with multiplicity) is `r`.
    let mut todo: Vec<(Integer, u32)> = vec![(r, 1)];
    let mut done: Vec<(Integer, u32)> = Vec::new();
    while let Some((d, e)) = todo.pop() {
        if d.is_one() {
            continue;
        }
        if d < two32 || isprime_big_internal(&d) {
            done.push((d, e));
            continue;
        }
        if let Some((base, k)) = perfect_power_rough(&d) {
            todo.push((base, e * k));
            continue;
        }
        // Composite, not a perfect square, every prime factor > 2^16: at
        // most 48 bits leaves room for two of them, so `d = p·q`, p ≠ q.
        if d.bits() <= 48 {
            done.push((d, e));
            continue;
        }
        let g = split_rough_composite(&d);
        let h = &d / &g;
        todo.extend(coprime_base(g, h).into_iter().map(|(c, k)| (c, e * k)));
    }
    done
}

/// A non-trivial factor of `d`: composite, not a perfect power, no prime
/// factor below `2¹⁶`.
fn split_rough_composite(d: &Integer) -> Integer {
    if let Some(u) = d.to_u64() {
        let mut seed = 1u64;
        loop {
            if let Some(g) = pollard_brent_u64(u, seed) {
                return Integer::from(g);
            }
            seed += 1;
        }
    }
    match d.to_u128() {
        Some(du) if du < (1u128 << 127) => split_with_ring(&Mont128::new(du), d),
        _ => split_with_ring(&BigRing { n: d.clone() }, d),
    }
}

/// Factor refinement of `a·b` (Bach, Driscoll and Shallit, "Factor
/// refinement", J. Algorithms 15, 1993): pairwise coprime `cᵢ > 1` with
/// `a·b = ∏ cᵢ^{kᵢ}`.
fn coprime_base(a: Integer, b: Integer) -> Vec<(Integer, u32)> {
    let mut pieces: Vec<(Integer, u32)> = vec![(a, 1), (b, 1)];
    'refine: loop {
        pieces.retain(|(c, _)| !c.is_one());
        for i in 0..pieces.len() {
            for j in i + 1..pieces.len() {
                let g = pieces[i].0.gcd(&pieces[j].0);
                if g.is_one() {
                    continue;
                }
                let (ki, kj) = (pieces[i].1, pieces[j].1);
                pieces[i].0 /= &g;
                pieces[j].0 /= &g;
                pieces.push((g, ki + kj));
                continue 'refine;
            }
        }
        return pieces;
    }
}

/// Merge `more` (sorted or not) into the sorted `(prime, exponent)` list.
fn merge_factors(factors: &mut Vec<(Integer, u32)>, more: Vec<(Integer, u32)>) {
    for (p, e) in more {
        match factors.iter_mut().find(|(q, _)| *q == p) {
            Some((_, k)) => *k += e,
            None => factors.push((p, e)),
        }
    }
    factors.sort_by(|a, b| a.0.cmp(&b.0));
}

/// Returns the smallest prime strictly greater than `n`.
///
/// Accepts any integer type.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::nextprime;
/// use symplex::num::Integer;
///
/// assert_eq!(nextprime(10), Integer::from(11));
/// assert_eq!(nextprime(11), Integer::from(13));
/// assert_eq!(nextprime(-5), Integer::from(2));
/// ```
pub fn nextprime(n: impl Into<Integer>) -> Integer {
    let n: Integer = n.into();
    if let Some(n_i64) = n.to_i64() {
        // Guard: skip i64 fast path near i64::MAX to avoid overflow in
        // candidate arithmetic (n+1, n+2, candidate+=2 can all wrap).
        if n_i64 <= i64::MAX - 1000
            && let Some(result) = nextprime_i64(n_i64)
        {
            return Integer::from(result);
        }
    }
    // Integer path
    let two = Integer::from(2);
    if n < two {
        return two;
    }
    let mut candidate = if n.is_even() { &n + 1 } else { &n + 2 };
    while !isprime_big_internal(&candidate) {
        candidate += &two;
    }
    candidate
}

/// Returns the largest prime strictly less than `n`, or `None` if no
/// such prime exists (i.e. `n ≤ 2`).
///
/// Accepts any integer type.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::prevprime;
/// use symplex::num::Integer;
///
/// assert_eq!(prevprime(10), Some(Integer::from(7)));
/// assert_eq!(prevprime(3), Some(Integer::from(2)));
/// assert_eq!(prevprime(2), None);
/// ```
pub fn prevprime(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    if let Some(n_i64) = n.to_i64() {
        return prevprime_i64(n_i64).map(Integer::from);
    }
    // Integer path (n > i64::MAX, so definitely > 2)
    let two = Integer::from(2);
    let mut candidate = if n.is_even() { &n - 1 } else { &n - 2 };
    while candidate >= two && !isprime_big_internal(&candidate) {
        candidate -= &two;
    }
    if candidate >= two {
        Some(candidate)
    } else {
        None
    }
}

/// The `n`-th prime (1-indexed: `prime(1) = 2`).
///
/// Up to `n = 10⁷` a sieve with the Rosser–Schoenfeld upper bound; beyond,
/// [`primepi`] at Cipolla's estimate `n·(ln n + ln ln n − 1 + (ln ln n −
/// 2)/ln n)` of the prime and a segmented sieve from there to the `n`-th
/// (SymPy's `prime` counts the same way).  Returns `None` for `n = 0` or
/// `n > π(10¹²) = 37,607,912,018`, [`primepi`]'s cap (up to 0.39 every
/// `n > 10⁷` was refused; SymPy 1.14: `prime(10**8) = 2038074743`).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::prime;
/// use symplex::num::Integer;
///
/// assert_eq!(prime(1), Some(Integer::from(2)));
/// assert_eq!(prime(100), Some(Integer::from(541)));
/// assert_eq!(prime(10_000), Some(Integer::from(104_729)));
/// assert_eq!(prime(100_000_000), Some(Integer::from(2_038_074_743u64)));
/// assert_eq!(prime(0), None);
/// ```
pub fn prime(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    let n = n.to_u64()?;
    if n == 0 || n > MAX_PRIME_INDEX {
        return None;
    }
    if n > 10_000_000 {
        return Some(Integer::from(nth_prime_by_counting(n)));
    }
    if n < 6 {
        return Some(Integer::from([2u64, 3, 5, 7, 11][n as usize - 1]));
    }
    let nf = n as f64;
    let bound = (nf * (nf.ln() + nf.ln().ln())).ceil() as u64 + 10;
    let sieve = BitSieve::new(bound);
    let mut count = 0u64;
    let mut k = 2u64;
    while k <= bound {
        if sieve.is_prime(k) {
            count += 1;
            if count == n {
                return Some(Integer::from(k));
            }
        }
        k += if k == 2 { 1 } else { 2 };
    }
    None
}

/// `π(10¹²)`: the largest index [`prime`] answers.
const MAX_PRIME_INDEX: u64 = 37_607_912_018;

/// The `n`-th prime for `n > 10⁷`: `π(x)` at Cipolla's estimate `x`, then
/// primes counted up from `x` (or down from it) in sieved segments.
fn nth_prime_by_counting(n: u64) -> u64 {
    const SEGMENT: u64 = 1 << 20;
    let nf = n as f64;
    let (l, ll) = (nf.ln(), nf.ln().ln());
    let estimate = (nf * (l + ll - 1.0 + (ll - 2.0) / l)) as u64;
    let mut count = primepi_u64(estimate);
    if count < n {
        // The primes above the estimate, in increasing order.
        let mut lo = estimate + 1;
        loop {
            let hi = lo + SEGMENT;
            for p in segmented_sieve(lo, hi) {
                count += 1;
                if count == n {
                    return p;
                }
            }
            lo = hi;
        }
    }
    // The largest prime ≤ estimate is the count-th; walk down to the n-th.
    let mut hi = estimate + 1;
    while hi > 2 {
        let lo = hi.saturating_sub(SEGMENT).max(2);
        for p in segmented_sieve(lo, hi).into_iter().rev() {
            if count == n {
                return p;
            }
            count -= 1;
        }
        hi = lo;
    }
    2
}

/// Prime-counting function `π(n)`: the number of primes `≤ n`.
///
/// Uses the Lucy_Hedgehog `O(n^{3/4})` algorithm.  Returns `None` for
/// `n > 10¹²` (time cap); negative `n` gives `Some(0)`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primepi;
///
/// assert_eq!(primepi(10), Some(4));
/// assert_eq!(primepi(100), Some(25));
/// assert_eq!(primepi(1_000_000), Some(78_498));
/// assert_eq!(primepi(-5), Some(0));
/// ```
pub fn primepi(n: impl Into<Integer>) -> Option<u64> {
    let n: Integer = n.into();
    if n < 2 {
        return Some(0);
    }
    let n = n.to_u64()?;
    if n > 1_000_000_000_000 {
        return None;
    }
    Some(primepi_u64(n))
}

/// Lucy_Hedgehog prime counting.
fn primepi_u64(n: u64) -> u64 {
    if n < 2 {
        return 0;
    }
    let r = n.sqrt();
    // lo[v] = S(v) for v ≤ r ; hi[i] = S(n / i) for 1 ≤ i ≤ r
    let rs = r as usize;
    let mut lo: Vec<u64> = (0..=rs).map(|v| v.saturating_sub(1) as u64).collect();
    let mut hi: Vec<u64> = (0..=rs)
        .map(|i| if i == 0 { 0 } else { n / i as u64 - 1 })
        .collect();
    for p in 2..=rs {
        if lo[p] == lo[p - 1] {
            continue; // p is not prime
        }
        let sp = lo[p - 1];
        let p2 = (p * p) as u64;
        let pu = p as u64;
        // Update hi[i] for n/i ≥ p²  ⇔  i ≤ n / p²
        let i_max = (n / p2).min(r) as usize;
        for i in 1..=i_max {
            let ip = i as u64 * pu;
            let sub = if ip <= r {
                hi[ip as usize]
            } else {
                lo[(n / ip) as usize]
            };
            hi[i] -= sub - sp;
        }
        // Update lo[v] for v ≥ p², descending
        let mut v = rs;
        while v as u64 >= p2 {
            lo[v] -= lo[v / p] - sp;
            v -= 1;
        }
    }
    hi[1]
}

/// All primes in the half-open range `[a, b)`, in increasing order.
///
/// Uses a segmented sieve when `b ≤ 10¹⁴` and `b − a ≤ 10⁷`; otherwise
/// walks with [`nextprime`] (correct for any size, but slow for wide
/// ranges of huge numbers).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primerange;
/// use symplex::num::Integer;
///
/// let ps: Vec<i64> = primerange(10, 30).iter().map(|p| p.try_into().unwrap()).collect();
/// assert_eq!(ps, vec![11, 13, 17, 19, 23, 29]);
/// assert!(primerange(5, 5).is_empty());
/// ```
pub fn primerange(a: impl Into<Integer>, b: impl Into<Integer>) -> Vec<Integer> {
    let a: Integer = a.into();
    let b: Integer = b.into();
    let a = if a < 2 { Integer::from(2) } else { a };
    if a >= b {
        return vec![];
    }
    let mut out = Vec::new();
    if let (Some(mut lo), Some(hi)) = (a.to_u64(), b.to_u64())
        && hi <= 100_000_000_000_000
    {
        // Segments of 10⁷ (a table of 10 MB each), whatever the width.  (Up
        // to 0.66 a wider range tested its numbers one by one.)
        while lo < hi {
            let end = hi.min(lo + 10_000_000);
            out.extend(segmented_sieve(lo, end).into_iter().map(Integer::from));
            lo = end;
        }
        return out;
    }
    let mut p = if isprime_big_internal(&a) {
        a.clone()
    } else {
        nextprime(a)
    };
    while p < b {
        out.push(p.clone());
        p = nextprime(p);
    }
    out
}

/// Primes in `[lo, hi)` by segmented sieving.
fn segmented_sieve(lo: u64, hi: u64) -> Vec<u64> {
    if hi <= 2 || lo >= hi {
        return vec![];
    }
    let root = (hi - 1).sqrt() + 1;
    let base_primes: Vec<u64> = sieve_u32((root + 1).min(u32::MAX as u64) as u32)
        .into_iter()
        .map(u64::from)
        .collect();
    let len = (hi - lo) as usize;
    let mut composite = vec![false; len];
    for &p in &base_primes {
        if p * p >= hi {
            break;
        }
        let mut start = lo.div_ceil(p) * p;
        if start < p * p {
            start = p * p;
        }
        let mut m = start;
        while m < hi {
            composite[(m - lo) as usize] = true;
            m += p;
        }
    }
    (0..len)
        .filter(|&i| {
            let v = lo + i as u64;
            v >= 2 && !composite[i]
        })
        .map(|i| lo + i as u64)
        .collect()
}

/// Returns all positive divisors of `|n|` in ascending order.
///
/// Returns an empty vector for `n = 0`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::divisors;
/// use symplex::num::Integer;
///
/// assert_eq!(
///     divisors(12),
///     vec![1, 2, 3, 4, 6, 12].into_iter().map(Integer::from).collect::<Vec<_>>()
/// );
/// ```
pub fn divisors(n: impl Into<Integer>) -> Vec<Integer> {
    let n: Integer = n.into();
    if n.is_zero() {
        return vec![];
    }
    // Use the unified factorint (which already dispatches to the fast path)
    let n_abs = n.abs();
    let factors = factorint(n_abs);
    let mut divs = vec![Integer::one()];
    for (p, e) in factors {
        let current_len = divs.len();
        let mut power = Integer::one();
        for _ in 0..e {
            power *= &p;
            for j in 0..current_len {
                divs.push(&divs[j] * &power);
            }
        }
    }
    divs.sort();
    divs
}

/// Returns the number of positive divisors of `|n|` (`0` for `n = 0`).
///
/// A count beyond `usize::MAX` (`|n|` with more than 64 distinct prime
/// factors, say) saturates at `usize::MAX`; [`divisor_sigma`]`(n, 0)` is
/// the exact count as an `Integer`.  (Up to 0.39 the product overflowed: a
/// panic in a debug build, a wrapped value in a release build — `0` for
/// the product of the first 64 primes.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::{divisor_count, divisor_sigma, primorial};
/// use symplex::num::Integer;
/// assert_eq!(divisor_count(12), 6);
/// assert_eq!(divisor_count(1), 1);
/// // 2⁷⁰ divisors
/// assert_eq!(divisor_count(primorial(70)), usize::MAX);
/// assert_eq!(divisor_sigma(primorial(70), 0), Integer::from(1) << 70);
/// ```
pub fn divisor_count(n: impl Into<Integer>) -> usize {
    let n: Integer = n.into();
    if n.is_zero() {
        return 0;
    }
    factorint(n.abs()).iter().fold(1usize, |acc, (_, e)| {
        acc.saturating_mul(usize::try_from(*e).unwrap_or(usize::MAX).saturating_add(1))
    })
}

/// Returns the sum of all positive divisors of `|n|`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::divisor_sum;
/// use symplex::num::Integer;
///
/// assert_eq!(divisor_sum(12), Integer::from(28));
/// assert_eq!(divisor_sum(1), Integer::from(1));
/// ```
pub fn divisor_sum(n: impl Into<Integer>) -> Integer {
    divisor_sigma(n, 1)
}

/// Divisor function `σₖ(n) = Σ_{d | n} dᵏ` over the positive divisors of
/// `|n|`.  `σ₀` counts divisors, `σ₁` sums them.  Returns `0` for `n = 0`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::divisor_sigma;
/// use symplex::num::Integer;
///
/// assert_eq!(divisor_sigma(12, 0), Integer::from(6));
/// assert_eq!(divisor_sigma(12, 1), Integer::from(28));
/// assert_eq!(divisor_sigma(12, 2), Integer::from(210));  // 1+4+9+16+36+144
/// ```
pub fn divisor_sigma(n: impl Into<Integer>, k: u32) -> Integer {
    let n: Integer = n.into();
    if n.is_zero() {
        return Integer::zero();
    }
    let mut result = Integer::one();
    for (p, e) in factorint(n.abs()) {
        // Σ_{i=0}^{e} p^{ik}
        let pk = p.pow(k);
        let mut term = Integer::one();
        let mut acc = Integer::one();
        for _ in 0..e {
            acc *= &pk;
            term += &acc;
        }
        result *= term;
    }
    result
}

/// Is `n` perfect (`σ(n) = 2n`)?  Requires `n ≥ 1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_perfect;
/// assert!(is_perfect(6));
/// assert!(is_perfect(28));
/// assert!(!is_perfect(12));
/// ```
pub fn is_perfect(n: impl Into<Integer>) -> bool {
    let n: Integer = n.into();
    n.is_positive() && divisor_sigma(n.clone(), 1) == &n * 2
}

/// Is `n` abundant (`σ(n) > 2n`)?  Requires `n ≥ 1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_abundant;
/// assert!(is_abundant(12));
/// assert!(!is_abundant(6));
/// ```
pub fn is_abundant(n: impl Into<Integer>) -> bool {
    let n: Integer = n.into();
    n.is_positive() && divisor_sigma(n.clone(), 1) > &n * 2
}

/// Is `n` deficient (`σ(n) < 2n`)?  Requires `n ≥ 1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_deficient;
/// assert!(is_deficient(8));
/// assert!(!is_deficient(12));
/// ```
pub fn is_deficient(n: impl Into<Integer>) -> bool {
    let n: Integer = n.into();
    n.is_positive() && divisor_sigma(n.clone(), 1) < &n * 2
}

/// Euler's totient function φ(n).
///
/// Returns the count of integers in `[1, n]` coprime to `n`.
/// Returns 0 for `n ≤ 0`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::totient;
/// use symplex::num::Integer;
///
/// assert_eq!(totient(12), Integer::from(4));
/// assert_eq!(totient(13), Integer::from(12));  // prime ⟹ φ(p) = p − 1
/// ```
pub fn totient(n: impl Into<Integer>) -> Integer {
    let n: Integer = n.into();
    if n <= Integer::zero() {
        return Integer::zero();
    }
    let factors = factorint(n.clone());
    let mut result = n;
    for (p, _) in factors {
        result = &result / &p * (&p - Integer::one());
    }
    result
}

/// Carmichael's function λ(n): the exponent of the multiplicative group
/// `(ℤ/nℤ)×`, i.e. the smallest `m` with `aᵐ ≡ 1 (mod n)` for all `a`
/// coprime to `n`.  Returns 0 for `n ≤ 0`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::carmichael_lambda;
/// use symplex::num::Integer;
///
/// assert_eq!(carmichael_lambda(1), Integer::from(1));
/// assert_eq!(carmichael_lambda(8), Integer::from(2));
/// assert_eq!(carmichael_lambda(15), Integer::from(4));
/// assert_eq!(carmichael_lambda(561), Integer::from(80));  // Carmichael number
/// ```
pub fn carmichael_lambda(n: impl Into<Integer>) -> Integer {
    let n: Integer = n.into();
    if n <= Integer::zero() {
        return Integer::zero();
    }
    let mut result = Integer::one();
    for (p, e) in factorint(n) {
        let lam = if p == 2 {
            match e {
                1 => Integer::one(),
                2 => Integer::from(2),
                _ => Integer::one() << (e - 2) as usize,
            }
        } else {
            p.pow(e - 1) * (&p - Integer::one())
        };
        result = result.lcm(&lam);
    }
    result
}

/// Möbius function μ(n).
///
/// - μ(1) = 1
/// - μ(n) = 0 if n has a squared prime factor
/// - μ(n) = (−1)^k if n is a product of k distinct primes
///
/// Returns 0 for `n ≤ 0`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::mobius;
/// assert_eq!(mobius(1), 1);
/// assert_eq!(mobius(6), 1);    // 6 = 2·3 → (−1)² = 1
/// assert_eq!(mobius(30), -1);  // 30 = 2·3·5 → (−1)³ = −1
/// assert_eq!(mobius(4), 0);    // 4 = 2² → squared factor
/// ```
pub fn mobius(n: impl Into<Integer>) -> i8 {
    let n: Integer = n.into();
    if n <= Integer::zero() {
        return 0;
    }
    let factors = factorint(n);
    for (_, e) in &factors {
        if *e > 1 {
            return 0;
        }
    }
    if factors.len().is_multiple_of(2) {
        1
    } else {
        -1
    }
}

/// Perfect-power decomposition: `Some((b, k))` with `bᵏ = n`, `k ≥ 2`
/// maximal and `b` not itself a perfect power.  Negative `n` are handled
/// with odd `k`.  Returns `None` for `|n| < 2` and for non-powers.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::perfect_power;
/// use symplex::num::Integer;
///
/// assert_eq!(perfect_power(64), Some((Integer::from(2), 6)));
/// assert_eq!(perfect_power(36), Some((Integer::from(6), 2)));
/// assert_eq!(perfect_power(-27), Some((Integer::from(-3), 3)));
/// assert_eq!(perfect_power(10), None);
/// ```
pub fn perfect_power(n: impl Into<Integer>) -> Option<(Integer, u32)> {
    let n: Integer = n.into();
    perfect_power_big(&n)
}

/// Is `n` a perfect power `bᵏ` with `k ≥ 2`?  `0`, `1` and `−1` are
/// (`0²`, `1²`, `(−1)³`), although [`perfect_power`] has no largest
/// exponent to report for them.  (Up to 0.65 they gave `false`.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_perfect_power;
/// assert!(is_perfect_power(1024));
/// assert!(!is_perfect_power(1000_i64 + 1));
/// ```
pub fn is_perfect_power(n: impl Into<Integer>) -> bool {
    let n: Integer = n.into();
    n == 0 || n == 1 || n == -1 || perfect_power(n).is_some()
}

/// The exponents `p` of the known Mersenne primes `2ᵖ − 1` (SymPy's
/// `MERSENNE_PRIME_EXPONENTS`, from GIMPS).
const MERSENNE_PRIME_EXPONENTS: [u64; 52] = [
    2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279, 2203, 2281, 3217, 4253, 4423,
    9689, 9941, 11213, 19937, 21701, 23209, 44497, 86243, 110503, 132049, 216091, 756839, 859433,
    1257787, 1398269, 2976221, 3021377, 6972593, 13466917, 20996011, 24036583, 25964951, 30402457,
    32582657, 37156667, 42643801, 43112609, 57885161, 74207281, 77232917, 82589933, 136279841,
];

/// Every exponent below this has been tested and double-checked by GIMPS
/// (completed 19 September 2023, as SymPy's `is_mersenne_prime` records):
/// below it [`MERSENNE_PRIME_EXPONENTS`] is complete.
const MERSENNE_VERIFIED_BELOW: u64 = 65_000_000;

/// Is the Mersenne number `2ᵖ − 1` prime?
///
/// Returns `false` for composite or non-positive `p` (a necessary
/// condition).  Below `p = 6.5·10⁷`, where GIMPS has checked every
/// exponent, the answer is read from the list of known Mersenne prime
/// exponents; above it a known exponent is `true` and any other prime `p`
/// runs the exact Lucas–Lehmer iteration, `p` squarings of `p`-bit
/// numbers (days at that size).  Up to 0.39 every `p` ran the iteration:
/// `is_mersenne_prime(44497)` took 18 s and `is_mersenne_prime(1000003)`
/// did not finish.  `p` beyond `u64` gives `false`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_mersenne_prime;
/// assert!(is_mersenne_prime(2));
/// assert!(is_mersenne_prime(31));   // 2^31 − 1
/// assert!(is_mersenne_prime(127));  // 2^127 − 1
/// assert!(!is_mersenne_prime(11));  // 2047 = 23 · 89
/// assert!(!is_mersenne_prime(4));
/// ```
pub fn is_mersenne_prime(p: impl Into<Integer>) -> bool {
    let p: Integer = p.into();
    let Some(p) = p.to_u64() else {
        return false;
    };
    if MERSENNE_PRIME_EXPONENTS.contains(&p) {
        return true;
    }
    if p < MERSENNE_VERIFIED_BELOW || !isprime_u64(p) {
        return false;
    }
    let m = (Integer::one() << p as usize) - Integer::one();
    let mut s = Integer::from(4);
    for _ in 0..(p - 2) {
        s = (&s * &s - Integer::from(2)) % &m;
    }
    s.is_zero()
}

// ═══════════════════════════════════════════════════════════════════════════
// Modular arithmetic
// ═══════════════════════════════════════════════════════════════════════════

/// Modular inverse of `a` modulo `n`, if it exists.
///
/// Returns `Some(x)` where `0 ≤ x < n` and `a·x ≡ 1 (mod n)`,
/// or `None` if `gcd(a, n) ≠ 1` or `n ≤ 0`.  Modulo `1` every residue is
/// `0`, and `0` is its own inverse, as in [`mod_pow`]`(a, −1, 1)` (up to
/// 0.65 this gave `None`).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::mod_inverse;
/// use symplex::num::Integer;
///
/// assert_eq!(mod_inverse(3, 7), Some(Integer::from(5)));  // 3·5 = 15 ≡ 1 (mod 7)
/// assert_eq!(mod_inverse(2, 4), None);                   // gcd(2,4) = 2 ≠ 1
/// ```
pub fn mod_inverse(a: impl Into<Integer>, n: impl Into<Integer>) -> Option<Integer> {
    let a: Integer = a.into();
    let n: Integer = n.into();
    if !n.is_positive() {
        return None;
    }
    let (g, x, _) = extended_gcd_big(&a, &n);
    if !g.is_one() {
        return None;
    }
    Some(x.mod_floor(&n))
}

/// Chinese Remainder Theorem (Integer version).
///
/// Given a system of congruences `x ≡ remainders[i] (mod moduli[i])`,
/// returns the unique solution modulo the LCM of the moduli, or `None`
/// if no solution exists or the inputs are invalid.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::crt;
/// use symplex::num::Integer;
///
/// let r: Vec<Integer> = vec![2.into(), 3.into(), 2.into()];
/// let m: Vec<Integer> = vec![3.into(), 5.into(), 7.into()];
/// assert_eq!(crt(&r, &m), Some(Integer::from(23)));
/// ```
pub fn crt(remainders: &[Integer], moduli: &[Integer]) -> Option<Integer> {
    if remainders.len() != moduli.len() || remainders.is_empty() {
        return None;
    }
    if moduli.iter().any(|m| !m.is_positive()) {
        return None;
    }
    let mut result = remainders[0].mod_floor(&moduli[0]);
    let mut modulus = moduli[0].clone();
    for i in 1..remainders.len() {
        let (g, p, _) = extended_gcd_big(&modulus, &moduli[i]);
        let diff = &remainders[i] - &result;
        if !(&diff % &g).is_zero() {
            return None;
        }
        let step = &modulus * ((&diff / &g).mod_floor(&(&moduli[i] / &g))) * &p;
        result = &result + &step;
        modulus = &modulus / &g * &moduli[i];
        result = result.mod_floor(&modulus);
    }
    Some(result)
}

/// Chinese Remainder Theorem — convenience wrapper for `i64` slices.
///
/// `None` as [`crt`], **and when the least solution is above `i64::MAX`**
/// (the moduli may multiply to more): [`crt`] has it.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::crt_i64;
/// assert_eq!(crt_i64(&[2, 3, 2], &[3, 5, 7]), Some(23));
/// ```
pub fn crt_i64(remainders: &[i64], moduli: &[i64]) -> Option<i64> {
    // Delegate to the arbitrary-precision Integer implementation, which is
    // proven correct for all input sizes.  The i64 wrapper only converts
    // at the boundaries — no native-width intermediate arithmetic that
    // could overflow.
    let r: Vec<Integer> = remainders.iter().map(|&r| Integer::from(r)).collect();
    let m: Vec<Integer> = moduli.iter().map(|&m| Integer::from(m)).collect();
    crt(&r, &m).and_then(|x| (&x).try_into().ok())
}

/// Greatest common divisor of two integers.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::gcd;
/// use symplex::num::Integer;
///
/// assert_eq!(gcd(12, 8), Integer::from(4));
/// assert_eq!(gcd(0, 5), Integer::from(5));
/// ```
pub fn gcd(a: impl Into<Integer>, b: impl Into<Integer>) -> Integer {
    let a: Integer = a.into();
    let b: Integer = b.into();
    a.gcd(&b)
}

/// Extended GCD: [`ExtendedGcd`]` { gcd, x, y }` with
/// `a·x + b·y = gcd = gcd(a, b) ≥ 0`.
///
/// This is [`num_integer::Integer::extended_gcd`] on `Integer` — the same
/// iterative Euclidean algorithm and sign normalisation the crate always
/// used — behind the `impl Into<Integer>` convenience of this module.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::gcdex;
/// use symplex::num::Integer;
///
/// let g = gcdex(240, 46);
/// assert_eq!(g.gcd, Integer::from(2));
/// assert_eq!(Integer::from(240) * &g.x + Integer::from(46) * &g.y, g.gcd);
/// ```
pub fn gcdex(a: impl Into<Integer>, b: impl Into<Integer>) -> ExtendedGcd<Integer> {
    let a: Integer = a.into();
    let b: Integer = b.into();
    Integer::extended_gcd(&a, &b)
}

/// Least common multiple of two integers.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::lcm;
/// use symplex::num::Integer;
///
/// assert_eq!(lcm(4, 6), Integer::from(12));
/// assert_eq!(lcm(0, 5), Integer::from(0));
/// ```
pub fn lcm(a: impl Into<Integer>, b: impl Into<Integer>) -> Integer {
    let a: Integer = a.into();
    let b: Integer = b.into();
    a.lcm(&b)
}

/// Returns `true` if `a` and `b` are coprime (gcd = 1).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_coprime;
/// assert!(is_coprime(8, 15));
/// assert!(!is_coprime(8, 12));
/// ```
pub fn is_coprime(a: impl Into<Integer>, b: impl Into<Integer>) -> bool {
    gcd(a, b).is_one()
}

/// Modular exponentiation: `base^exp mod modulus`, in `[0, modulus)`.
///
/// A negative exponent is a power of the modular inverse:
/// `base^(−k) = (base⁻¹)^k (mod modulus)`, which exists exactly when
/// `gcd(base, modulus) = 1` (Python `pow(2, -1, 7)` is `4`).  Up to 0.60.0
/// every negative exponent gave the stand-in `0`.
///
/// # Refusal
///
/// Returns 0 if `modulus ≤ 0`, and if `exp < 0` while `base` has no
/// inverse modulo `modulus` (`mod_pow(2, -1, 4)`; for a modulus above 1
/// the value 0 is not a unit, so it is no power of an inverse).  There is
/// no `try_` form yet.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::mod_pow;
/// use symplex::num::Integer;
///
/// assert_eq!(mod_pow(2, 10, 1000), Integer::from(24));  // 1024 mod 1000
/// assert_eq!(mod_pow(3, 4, 17), Integer::from(13));     // 81 mod 17
/// assert_eq!(mod_pow(2, -1, 7), Integer::from(4));      // 2·4 = 8 ≡ 1 (mod 7)
/// assert_eq!(mod_pow(3, -2, 7), Integer::from(4));      // (3⁻¹)² = 5² = 25 ≡ 4
/// assert_eq!(mod_pow(2, -1, 4), Integer::from(0));      // 2 has no inverse modulo 4
/// ```
pub fn mod_pow(
    base: impl Into<Integer>,
    exp: impl Into<Integer>,
    modulus: impl Into<Integer>,
) -> Integer {
    let base: Integer = base.into();
    let exp: Integer = exp.into();
    let modulus: Integer = modulus.into();
    if modulus <= Integer::zero() {
        return Integer::zero();
    }
    if exp.is_negative() {
        // Modulo 1 every residue is 0 (and `mod_inverse` has no modulus 1).
        if modulus.is_one() {
            return Integer::zero();
        }
        return match mod_inverse(base, modulus.clone()) {
            Some(inverse) => inverse.modpow(&(-exp), &modulus),
            None => Integer::zero(),
        };
    }
    let base_mod = base.mod_floor(&modulus);
    base_mod.modpow(&exp, &modulus)
}

/// Returns `true` if `n` is a perfect square.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_square;
/// assert!(is_square(0));
/// assert!(is_square(1));
/// assert!(is_square(144));
/// assert!(!is_square(145));
/// ```
pub fn is_square(n: impl Into<Integer>) -> bool {
    let n: Integer = n.into();
    is_square_big(&n)
}

/// Integer square root: the largest `s` such that `s² ≤ n`.
///
/// Returns `None` for negative inputs.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::isqrt;
/// use symplex::num::Integer;
///
/// assert_eq!(isqrt(0), Some(Integer::from(0)));
/// assert_eq!(isqrt(9), Some(Integer::from(3)));
/// assert_eq!(isqrt(10), Some(Integer::from(3)));
/// assert_eq!(isqrt(-1i64), None);
/// ```
pub fn isqrt(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    isqrt_dispatch(&n)
}

/// Internal dispatch for isqrt.
fn isqrt_dispatch(n: &Integer) -> Option<Integer> {
    if let Some(n_i64) = n.to_i64() {
        return isqrt_i64(n_i64).map(Integer::from);
    }
    isqrt_big(n)
}

/// Integer `k`-th root: the largest `r` with `rᵏ ≤ n`.
///
/// Returns `None` for `k = 0`, or for negative `n` with even `k`.
/// Negative `n` with odd `k` gives the negative root (rounded toward `−∞`
/// in magnitude, i.e. `−⌈|n|^{1/k}⌉`… precisely: the largest `r` with
/// `rᵏ ≤ n`).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::iroot;
/// use symplex::num::Integer;
///
/// assert_eq!(iroot(1000, 3), Some(Integer::from(10)));
/// assert_eq!(iroot(1001, 3), Some(Integer::from(10)));
/// assert_eq!(iroot(-8, 3), Some(Integer::from(-2)));
/// assert_eq!(iroot(-8, 2), None);
/// ```
pub fn iroot(n: impl Into<Integer>, k: u32) -> Option<Integer> {
    let n: Integer = n.into();
    if k == 0 {
        return None;
    }
    if n.is_negative() {
        if k.is_multiple_of(2) {
            return None;
        }
        let r = n.abs().trunc_root(k);
        // Largest r' with r'^k ≤ n (n negative): −r if r^k == |n|, else −(r+1).
        return if r.pow(k) == n.abs() {
            Some(-r)
        } else {
            Some(-(r + Integer::one()))
        };
    }
    Some(n.trunc_root(k))
}

/// Returns all primes up to (and including) `limit` using the Sieve of
/// Eratosthenes.
///
/// # Refusal
///
/// A `limit` of `2³² − 1` or more is not sieved (the list alone has
/// 203,280,221 entries below `2³²`): the vector is then **empty although
/// primes exist**.  Callers that may pass such limits use
/// [`try_primes_up_to`], which reports the refusal as an `Err`;
/// [`primerange`] lists the primes of a window.  (Up to 0.57 the sieve
/// beyond `2³²` took a byte per number: `primes_up_to(2³² + 1)` asked for
/// 4 GB, `primes_up_to(2⁵³)` for 9 PB, and the process aborted.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primes_up_to;
/// assert_eq!(primes_up_to(20), vec![2, 3, 5, 7, 11, 13, 17, 19]);
/// ```
pub fn primes_up_to(limit: i64) -> Vec<i64> {
    try_primes_up_to(limit).unwrap_or_default()
}

/// [`primes_up_to`] with the oversized case reported: every prime up to
/// (and including) `limit` (empty for `limit < 2`).
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] for `limit ≥ 2³² − 1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_primes_up_to;
/// assert_eq!(try_primes_up_to(10).unwrap(), vec![2, 3, 5, 7]);
/// assert!(try_primes_up_to(1 << 40).is_err());
/// ```
pub fn try_primes_up_to(limit: i64) -> Result<Vec<i64>, SymplexError> {
    if limit < 2 {
        return Ok(vec![]);
    }
    // `u32::MAX` bounds the sieve: `limit + 1` fits it.
    let Some(n) =
        crate::base::cast::bounded_len(limit, u32::MAX - 1).and_then(|n| u32::try_from(n + 1).ok())
    else {
        return Err(list_too_long("primes_up_to", "primes up to", &limit));
    };
    Ok(sieve_u32(n).into_iter().map(i64::from).collect())
}

/// The refusal of a function whose list would exceed its documented bound.
fn list_too_long(operation: &'static str, what: &str, n: &dyn std::fmt::Display) -> SymplexError {
    SymplexError::computation_failed(operation, format!("the {what} {n} are too many to list"))
}

// ═══════════════════════════════════════════════════════════════════════════
// Quadratic residues
// ═══════════════════════════════════════════════════════════════════════════

/// Legendre symbol `(a/p)` for odd prime `p`.
///
/// Returns:
/// - `1` if `a` is a quadratic residue mod `p` and `a ≢ 0`,
/// - `-1` if `a` is a non-residue mod `p`,
/// - `0` if `a ≡ 0 (mod p)`.
///
/// # Errors
///
/// `InvalidArgument` if `p` is not an odd prime.  [`jacobi_symbol`]
/// generalises to odd composite moduli.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::legendre_symbol;
/// assert_eq!(legendre_symbol(2, 7).unwrap(), 1);
/// assert_eq!(legendre_symbol(3, 7).unwrap(), -1);
/// assert_eq!(legendre_symbol(7, 7).unwrap(), 0);
/// assert!(legendre_symbol(2, 9).is_err()); // 9 is not prime
/// assert!(legendre_symbol(1, 2).is_err()); // 2 is not odd
/// ```
pub fn legendre_symbol(a: impl Into<Integer>, p: impl Into<Integer>) -> Result<i8, SymplexError> {
    let a: Integer = a.into();
    let p: Integer = p.into();
    if p <= 2 || !isprime_big_internal(&p) {
        return Err(SymplexError::invalid_argument(
            "legendre_symbol",
            format!("modulus {p} must be an odd prime"),
        ));
    }
    Ok(jacobi_big(&a, &p))
}

/// Jacobi symbol `(a/n)` for odd positive `n`.
///
/// Generalises the Legendre symbol to composite odd moduli.  Note that
/// `(a/n) = 1` does **not** imply `a` is a quadratic residue when `n` is
/// composite.
///
/// # Errors
///
/// `InvalidArgument` if `n` is not a positive odd integer.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::jacobi_symbol;
/// assert_eq!(jacobi_symbol(1001, 9907).unwrap(), -1);
/// assert_eq!(jacobi_symbol(2, 15).unwrap(), 1);   // yet 2 is not a QR mod 15
/// assert_eq!(jacobi_symbol(6, 15).unwrap(), 0);
/// assert!(jacobi_symbol(3, 8).is_err());
/// ```
pub fn jacobi_symbol(a: impl Into<Integer>, n: impl Into<Integer>) -> Result<i8, SymplexError> {
    let a: Integer = a.into();
    let n: Integer = n.into();
    if !n.is_positive() || n.is_even() {
        return Err(SymplexError::invalid_argument(
            "jacobi_symbol",
            format!("modulus {n} must be a positive odd integer"),
        ));
    }
    Ok(jacobi_big(&a, &n))
}

/// Kronecker symbol `(a/n)`, defined for all integers `n`.
///
/// Extends the Jacobi symbol with `(a/2) = 0, 1, −1` for `a` even,
/// `a ≡ ±1 (mod 8)`, `a ≡ ±3 (mod 8)` respectively, `(a/−1) = sign(a)`,
/// and `(a/0) = 1` iff `a = ±1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::kronecker_symbol;
/// assert_eq!(kronecker_symbol(3, 8), -1);
/// assert_eq!(kronecker_symbol(7, 8), 1);
/// assert_eq!(kronecker_symbol(2, 8), 0);
/// assert_eq!(kronecker_symbol(-5, -1), -1);
/// assert_eq!(kronecker_symbol(1001, 9907), -1);
/// ```
pub fn kronecker_symbol(a: impl Into<Integer>, n: impl Into<Integer>) -> i8 {
    let a: Integer = a.into();
    let n: Integer = n.into();
    if n.is_zero() {
        return i8::from(a.abs().is_one());
    }
    let mut result: i8 = 1;
    let mut n = n;
    if n.is_negative() {
        n = -n;
        if a.is_negative() {
            result = -result;
        }
    }
    // Factor out powers of two from n.
    let twos = n.trailing_zeros().unwrap_or(0);
    n >>= twos;
    if twos > 0 {
        if a.is_even() {
            return 0;
        }
        let r = a.mod_floor(&Integer::from(8)).to_u32().unwrap_or(0);
        let k2: i8 = if r == 1 || r == 7 { 1 } else { -1 };
        if twos % 2 == 1 {
            result *= k2;
        }
    }
    if n.is_one() {
        return result;
    }
    result * jacobi_big(&a, &n)
}

/// Is `a` a quadratic residue modulo `n` (i.e. does `x² ≡ a (mod n)` have
/// a solution)?  Works for any modulus `n ≥ 1` by solving the congruence.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_quad_residue;
/// assert!(is_quad_residue(2, 7));
/// assert!(!is_quad_residue(3, 7));
/// assert!(!is_quad_residue(2, 15));  // Jacobi symbol is 1, but no root exists
/// assert!(is_quad_residue(4, 15));
/// ```
pub fn is_quad_residue(a: impl Into<Integer>, n: impl Into<Integer>) -> bool {
    let a: Integer = a.into();
    let n: Integer = n.into();
    if n < Integer::one() {
        return false;
    }
    if n.is_one() {
        return true;
    }
    // Fast path for odd primes: Euler's criterion.
    if n.is_odd() && isprime_big_internal(&n) {
        let am = a.mod_floor(&n);
        return am.is_zero() || jacobi_big(&am, &n) == 1;
    }
    // `(a/m) = −1` for the odd part `m` of `n` settles a "no" without the
    // factors of `n`.
    let odd_part = &n >> n.trailing_zeros().unwrap_or(0);
    if jacobi_big(&a.mod_floor(&odd_part), &odd_part) == -1 {
        return false;
    }
    // Solvable modulo every prime power; the roots are never listed.
    sqrt_mod_parts(&a, &n)
        .iter()
        .all(|part| !part.classes.is_empty())
}

/// Tonelli–Shanks: a square root of `a` modulo an odd prime `p` (or `p = 2`).
fn sqrt_mod_prime(a: &Integer, p: &Integer) -> Option<Integer> {
    let a = a.mod_floor(p);
    if a.is_zero() {
        return Some(Integer::zero());
    }
    if *p == 2 {
        return Some(a);
    }
    if jacobi_big(&a, p) != 1 {
        return None;
    }
    let one = Integer::one();
    let two = Integer::from(2);
    // p ≡ 3 (mod 4): direct formula.
    if p.mod_floor(&Integer::from(4)) == 3 {
        let r = a.modpow(&((p + &one) / 4), p);
        return Some(r);
    }
    // p − 1 = q · 2^s
    let mut q = p - &one;
    let mut s = 0u32;
    while q.is_even() {
        q /= 2;
        s += 1;
    }
    // Find a non-residue z.
    let mut z = two.clone();
    while jacobi_big(&z, p) != -1 {
        z += &one;
    }
    let mut m = s;
    let mut c = z.modpow(&q, p);
    let mut t = a.modpow(&q, p);
    let mut r = a.modpow(&((&q + &one) / 2), p);
    while !t.is_one() {
        // Find least i with t^(2^i) = 1.
        let mut i = 0u32;
        let mut tt = t.clone();
        while !tt.is_one() {
            tt = (&tt * &tt) % p;
            i += 1;
            if i == m {
                return None;
            }
        }
        let mut b = c.clone();
        for _ in 0..(m - i - 1) {
            b = (&b * &b) % p;
        }
        m = i;
        c = (&b * &b) % p;
        t = (&t * &c) % p;
        r = (&r * &b) % p;
    }
    Some(r)
}

// ═══════════════════════════════════════════════════════════════════════════
// Solution sets of congruences as residue classes
// ═══════════════════════════════════════════════════════════════════════════

/// The residue class `x ≡ residue (mod modulus)`, `0 ≤ residue < modulus`:
/// a block of solutions of a congruence modulo a prime power `pᵏ`, with
/// `modulus = pʲ`, `0 ≤ j ≤ k`.
///
/// Solution sets are kept as classes because they can be huge: `x² ≡ 0
/// (mod 2¹⁰⁰)` has `2⁵⁰` solutions, the single class `x ≡ 0 (mod 2⁵⁰)`.
/// Up to 0.39 every solution was listed: `sqrt_mod(0, 2¹⁰⁰)` aborted the
/// process on the allocation, `is_quad_residue(0, p⁴⁰)` was `false` once
/// the count passed `u64`, and `nthroot_mod(0, 5, 2³⁷, false)` hung.
#[derive(Clone, Debug)]
struct ResidueClass {
    residue: Integer,
    modulus: Integer,
}

/// Every solution modulo `pᵏ` of a congruence, as disjoint residue classes.
#[derive(Clone, Debug)]
struct PrimePowerRoots {
    /// `pᵏ`.
    pk: Integer,
    /// Disjoint classes, each with a modulus dividing `pk`.
    classes: Vec<ResidueClass>,
}

impl PrimePowerRoots {
    /// The number of solutions modulo `pk`.
    fn count(&self) -> Integer {
        self.classes.iter().map(|c| &self.pk / &c.modulus).sum()
    }
}

/// Most solutions the functions returning *every* root list; a larger
/// solution set is refused (`None` / `Err`), since it cannot be held in
/// memory in reasonable time (`2²²` roots are a few hundred megabytes).
const MAX_LISTED_ROOTS: u64 = 1 << 22;

/// Most CRT combinations of classes examined for the smallest root, per half
/// of the meet-in-the-middle search of [`smallest_root`].
const MAX_CLASS_COMBINATIONS: u64 = 1 << 20;

/// The smallest solution, if any, or a refusal ([`smallest_root`]).
enum SmallestRoot {
    NoRoot,
    Root(Integer),
    Refused,
}

/// `x ≡ r₁ (mod m₁)`, `x ≡ r₂ (mod m₂)` for coprime moduli: the class of `x`
/// modulo `m₁·m₂`, given `inv = m₁⁻¹ mod m₂`.
fn crt_coprime(a: &ResidueClass, b: &ResidueClass, inv: &Integer) -> ResidueClass {
    let modulus = &a.modulus * &b.modulus;
    // x = r₁ + m₁·t with t ≡ (r₂ − r₁)·m₁⁻¹ (mod m₂).
    let t = ((&b.residue - &a.residue) * inv).mod_floor(&b.modulus);
    ResidueClass {
        residue: (&a.residue + &a.modulus * t).mod_floor(&modulus),
        modulus,
    }
}

/// The classes modulo `∏ pk` of every choice of one class per part (the
/// caller bounds their number).
fn combine_classes(parts: &[PrimePowerRoots]) -> Vec<ResidueClass> {
    let mut acc = vec![ResidueClass {
        residue: Integer::zero(),
        modulus: Integer::one(),
    }];
    for part in parts {
        let mut next = Vec::with_capacity(acc.len().saturating_mul(part.classes.len()));
        // Class moduli repeat: one inverse per pair of moduli met in a row.
        let mut cached: Option<(Integer, Integer, Integer)> = None;
        for a in &acc {
            for c in &part.classes {
                let inv = match &cached {
                    Some((ma, mc, inv)) if *ma == a.modulus && *mc == c.modulus => inv.clone(),
                    _ => {
                        let inv = if c.modulus.is_one() {
                            Integer::zero()
                        } else {
                            mod_inverse(a.modulus.clone(), c.modulus.clone()).unwrap_or_default()
                        };
                        cached = Some((a.modulus.clone(), c.modulus.clone(), inv.clone()));
                        inv
                    }
                };
                next.push(crt_coprime(a, c, &inv));
            }
        }
        acc = next;
    }
    acc
}

/// The number of solutions modulo `∏ pk`.
fn roots_count(parts: &[PrimePowerRoots]) -> Integer {
    parts.iter().map(PrimePowerRoots::count).product()
}

/// Every solution modulo `∏ pk`, sorted, or `None` when there are more than
/// [`MAX_LISTED_ROOTS`].
fn list_roots(parts: &[PrimePowerRoots]) -> Option<Vec<Integer>> {
    let total = roots_count(parts);
    let len = crate::base::cast::bounded_len(&total, MAX_LISTED_ROOTS)?;
    if len == 0 {
        // Some part is empty; the others' combinations are never formed.
        return Some(vec![]);
    }
    let n: Integer = parts.iter().map(|p| &p.pk).product();
    let mut out = Vec::with_capacity(len);
    for class in combine_classes(parts) {
        let reps = (&n / &class.modulus).to_u64()?;
        let mut x = class.residue;
        for _ in 0..reps {
            out.push(x.clone());
            x += &class.modulus;
        }
    }
    out.sort();
    Some(out)
}

/// The smallest solution modulo `∏ pk`.
///
/// The smallest member of a class `R (mod M)` is `R`, so this is the
/// smallest CRT combination of one class per part.  Up to
/// [`MAX_CLASS_COMBINATIONS`] combinations are tried directly; beyond that
/// (`x² ≡ 1` modulo a product of 21 or more odd primes has `2²¹`) the parts
/// are split in two halves whose combinations `A`, `B` are listed
/// separately, mapped to `a·e_A`, `b·e_B` with the CRT idempotents, and the
/// least `(a·e_A + b·e_B) mod M` is found by a binary search over the sorted
/// `B` side for each `a` (meet in the middle).  Refused when a half has too
/// many combinations, or a part's classes have unequal moduli.
fn smallest_root(parts: &[PrimePowerRoots]) -> SmallestRoot {
    if parts.iter().any(|p| p.classes.is_empty()) {
        return SmallestRoot::NoRoot;
    }
    let limit = Integer::from(MAX_CLASS_COMBINATIONS);
    let combinations: Integer = parts
        .iter()
        .map(|p| Integer::from(p.classes.len()))
        .product();
    if combinations <= limit {
        return match combine_classes(parts).into_iter().map(|c| c.residue).min() {
            Some(x) => SmallestRoot::Root(x),
            None => SmallestRoot::NoRoot,
        };
    }
    // Meet in the middle: every part needs one common class modulus.
    let mut moduli = Vec::with_capacity(parts.len());
    for part in parts {
        let m = &part.classes[0].modulus;
        if part.classes.iter().any(|c| &c.modulus != m) {
            return SmallestRoot::Refused;
        }
        moduli.push(m.clone());
    }
    // Split where the larger half has the fewest combinations.
    let count = |ps: &[PrimePowerRoots]| -> Integer {
        ps.iter().map(|p| Integer::from(p.classes.len())).product()
    };
    let Some(split) = (0..=parts.len()).min_by_key(|&i| count(&parts[..i]).max(count(&parts[i..])))
    else {
        return SmallestRoot::Refused;
    };
    let (lo, hi) = parts.split_at(split);
    if count(lo) > limit || count(hi) > limit {
        return SmallestRoot::Refused;
    }
    let m_lo: Integer = moduli[..split].iter().product();
    let m_hi: Integer = moduli[split..].iter().product();
    let m = &m_lo * &m_hi;
    // e_lo ≡ 1 (mod m_lo), ≡ 0 (mod m_hi); e_hi the other way round.
    let idem = |a: &Integer, b: &Integer| -> Integer {
        if a.is_one() {
            return Integer::zero();
        }
        b * mod_inverse(b.clone(), a.clone()).unwrap_or_default()
    };
    let (e_lo, e_hi) = (idem(&m_lo, &m_hi), idem(&m_hi, &m_lo));
    let mut side_hi: Vec<Integer> = combine_classes(hi)
        .into_iter()
        .map(|c| (c.residue * &e_hi).mod_floor(&m))
        .collect();
    side_hi.sort();
    let Some(hi_min) = side_hi.first().cloned() else {
        return SmallestRoot::NoRoot;
    };
    let mut best: Option<Integer> = None;
    for c in combine_classes(lo) {
        let a = (c.residue * &e_lo).mod_floor(&m);
        // The least b with a + b ≥ m wraps around below a; otherwise a + min b.
        let threshold = &m - &a;
        let i = side_hi.partition_point(|b| *b < threshold);
        let candidate = match side_hi.get(i) {
            Some(b) => &a + b - &m,
            None => &a + &hi_min,
        };
        if best.as_ref().is_none_or(|x| candidate < *x) {
            best = Some(candidate);
        }
    }
    match best {
        Some(x) => SmallestRoot::Root(x),
        None => SmallestRoot::NoRoot,
    }
}

/// `(t, b)` with `a = pᵗ·b`, `p ∤ b`, for `a ≠ 0` and `|p| ≥ 2`.
///
/// Divides by `p, p², p⁴, …` while that is exact and then by the same powers
/// downwards: `O(log t)` divisions.  (One division per factor is quadratic:
/// `multiplicity(2, 2^(10⁶))` had no answer after 20 s up to 0.65.)
fn split_valuation(a: &Integer, p: &Integer) -> (u32, Integer) {
    let mut t = 0u32;
    let mut b = a.clone();
    let mut powers = vec![p.clone()]; // powers[i] = p^(2^i)
    while let Some(power) = powers.last() {
        let (q, r) = b.div_rem(power);
        if !r.is_zero() {
            break;
        }
        b = q;
        t += 1 << (powers.len() - 1);
        let square = power * power;
        if square.bits() > b.bits() + 1 {
            break;
        }
        powers.push(square);
    }
    // What is left is below twice the last power tried.
    for (i, power) in powers.iter().enumerate().rev() {
        loop {
            let (q, r) = b.div_rem(power);
            if !r.is_zero() {
                break;
            }
            b = q;
            t += 1 << i;
        }
    }
    (t, b)
}

/// The square roots of a unit `b` modulo `pᵐ` (`m ≥ 1`), sorted.
fn unit_square_roots(b: &Integer, p: &Integer, m: u32) -> Vec<Integer> {
    let pm = p.pow(m);
    if *p == 2 {
        let b = b.mod_floor(&pm);
        return match m {
            1 => vec![Integer::one()],
            2 if (&b % 4u32).is_one() => vec![Integer::one(), Integer::from(3)],
            2 => vec![],
            _ if !(&b % 8u32).is_one() => vec![],
            _ => {
                // Lift the root 1 modulo 8: if r² ≢ b modulo 2^{j+1}, then
                // r + 2^{j−1} works.  The four roots are ±r and ±r + 2^{m−1}.
                let mut r = Integer::one();
                for j in 3..m {
                    let next = Integer::one() << (j + 1) as usize;
                    if !(&r * &r - &b).mod_floor(&next).is_zero() {
                        r += Integer::one() << (j - 1) as usize;
                    }
                }
                let half = Integer::one() << (m - 1) as usize;
                let mut roots = vec![
                    r.mod_floor(&pm),
                    (-&r).mod_floor(&pm),
                    (&r + &half).mod_floor(&pm),
                    (&half - &r).mod_floor(&pm),
                ];
                roots.sort();
                roots.dedup();
                roots
            }
        };
    }
    // Odd p: Tonelli–Shanks, then the unique Hensel lift of each of ±r.
    let Some(mut r) = sqrt_mod_prime(b, p) else {
        return vec![];
    };
    let mut modulus = p.clone();
    for _ in 1..m {
        let next = &modulus * p;
        // r ← r − (r² − b)·(2r)⁻¹  (mod next)
        let two_r = (Integer::from(2) * &r).mod_floor(&next);
        let (_, inv, _) = extended_gcd_big(&two_r, &next);
        let corr = ((&r * &r - b) * inv).mod_floor(&next);
        r = (&r - corr).mod_floor(&next);
        modulus = next;
    }
    let mut out = vec![r.clone(), (-&r).mod_floor(&pm)];
    out.sort();
    out.dedup();
    out
}

/// The solutions of `x² ≡ a (mod pᵏ)` (`p` prime, `k ≥ 1`) as classes.
///
/// `a ≡ 0`: `x ≡ 0 (mod p^⌈k/2⌉)`.  Otherwise `a = pᵗ·b` with `p ∤ b`, `t`
/// must be even, and `x = p^{t/2}·y` with `y² ≡ b (mod p^{k−t})`: each such
/// unit root `y` gives the class `p^{t/2}·y (mod p^{k−t/2})`.
fn sqrt_prime_power_classes(a: &Integer, p: &Integer, k: u32) -> PrimePowerRoots {
    let pk = p.pow(k);
    let a = a.mod_floor(&pk);
    if a.is_zero() {
        let modulus = p.pow(k.div_ceil(2));
        return PrimePowerRoots {
            pk,
            classes: vec![ResidueClass {
                residue: Integer::zero(),
                modulus,
            }],
        };
    }
    let (t, b) = split_valuation(&a, p);
    if t % 2 == 1 {
        return PrimePowerRoots {
            pk,
            classes: vec![],
        };
    }
    let scale = p.pow(t / 2);
    let modulus = p.pow(k - t / 2);
    let classes = unit_square_roots(&b, p, k - t)
        .into_iter()
        .map(|y| ResidueClass {
            residue: &scale * y,
            modulus: modulus.clone(),
        })
        .collect();
    PrimePowerRoots { pk, classes }
}

/// The solutions of `x² ≡ a (mod n)`, `n ≥ 2`, per prime power of `n`.
fn sqrt_mod_parts(a: &Integer, n: &Integer) -> Vec<PrimePowerRoots> {
    factorint(n.clone())
        .into_iter()
        .map(|(p, k)| sqrt_prime_power_classes(a, &p, k))
        .collect()
}

/// All solutions `x ∈ [0, n)` of `x² ≡ a (mod n)`, sorted.
///
/// Works for any modulus `n ≥ 1` by factoring `n`, solving modulo each
/// prime power (Tonelli–Shanks plus Hensel lifting; explicit casework for
/// powers of two and for `a` divisible by `p`), and combining with the
/// Chinese Remainder Theorem.  Returns an empty vector when there is no
/// solution.
///
/// # Refusal
///
/// A solution set of more than `2²²` elements is not listed (`x² ≡ 0`
/// modulo a high prime power `pᵏ` has `p^⌊k/2⌋` roots): the vector is then
/// **empty although roots exist**, which this signature cannot tell from
/// "no solution".  Callers that may meet such moduli use
/// [`try_sqrt_mod_all`], which reports the refusal as an `Err`;
/// [`sqrt_mod`] and [`is_quad_residue`] answer for any size.  (Up to 0.39
/// every root was listed — `sqrt_mod_all(0, 2¹⁰⁰)` aborted the process on
/// the allocation — and a set of more than `u64::MAX` came back empty.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::sqrt_mod_all;
/// use symplex::num::Integer;
///
/// let b = |v: i64| Integer::from(v);
/// assert_eq!(sqrt_mod_all(4, 15), vec![b(2), b(7), b(8), b(13)]);
/// assert_eq!(sqrt_mod_all(2, 7), vec![b(3), b(4)]);
/// assert!(sqrt_mod_all(3, 7).is_empty());
/// assert_eq!(sqrt_mod_all(1, 8), vec![b(1), b(3), b(5), b(7)]);
/// ```
pub fn sqrt_mod_all(a: impl Into<Integer>, n: impl Into<Integer>) -> Vec<Integer> {
    try_sqrt_mod_all(a, n).unwrap_or_default()
}

/// [`sqrt_mod_all`] with the oversized case reported: every solution
/// `x ∈ [0, n)` of `x² ≡ a (mod n)`, sorted (empty when there is none, or
/// for `n < 1`).
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] when there are more than `2²²`
/// solutions (`x² ≡ 0 (mod 2¹⁰⁰)` has `2⁵⁰`), which are not listed.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_sqrt_mod_all;
/// use symplex::num::Integer;
///
/// let b = |v: i64| Integer::from(v);
/// assert_eq!(try_sqrt_mod_all(0, 16).unwrap(), vec![b(0), b(4), b(8), b(12)]);
/// assert!(try_sqrt_mod_all(3, 7).unwrap().is_empty());
/// assert!(try_sqrt_mod_all(0, Integer::from(1) << 100).is_err()); // 2⁵⁰ roots
/// ```
pub fn try_sqrt_mod_all(
    a: impl Into<Integer>,
    n: impl Into<Integer>,
) -> Result<Vec<Integer>, SymplexError> {
    let a: Integer = a.into();
    let n: Integer = n.into();
    if n < Integer::one() {
        return Ok(vec![]);
    }
    if n.is_one() {
        return Ok(vec![Integer::zero()]);
    }
    let parts = sqrt_mod_parts(&a, &n);
    list_roots(&parts).ok_or_else(|| too_many_roots("sqrt_mod_all", &parts))
}

/// The refusal of a function listing more than [`MAX_LISTED_ROOTS`] roots.
fn too_many_roots(operation: &'static str, parts: &[PrimePowerRoots]) -> SymplexError {
    SymplexError::computation_failed(
        operation,
        format!(
            "{} solutions, more than the {MAX_LISTED_ROOTS} that are listed",
            roots_count(parts)
        ),
    )
}

/// A square root of `a` modulo `n`, if one exists: the smallest
/// non-negative solution of `x² ≡ a (mod n)`.
///
/// For prime `n` this is Tonelli–Shanks; for composite `n` the congruence
/// is solved modulo each prime power (see [`sqrt_mod_all`]) and the
/// smallest CRT combination is taken, without listing the other roots.
/// (SymPy's `sqrt_mod` returns some root for a composite modulus, not
/// always the smallest: `sqrt_mod(4, 3·5·…·83)` is a 32-digit root.)
/// `None` when there is no root, and also in the one case where the
/// smallest root is not found: a modulus with more than about 40 distinct
/// prime factors at which `a` is a non-zero residue (each doubles the
/// number of candidate combinations), where only `x < 2²⁰` are tried;
/// [`is_quad_residue`] decides existence for every modulus.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::sqrt_mod;
/// use symplex::num::Integer;
///
/// assert_eq!(sqrt_mod(2, 7), Some(Integer::from(3)));      // 3² = 9 ≡ 2
/// assert_eq!(sqrt_mod(3, 7), None);
/// assert_eq!(sqrt_mod(10, 13), Some(Integer::from(6)));    // 6² = 36 ≡ 10
/// assert_eq!(sqrt_mod(4, 15), Some(Integer::from(2)));
/// // 2⁵⁰ roots, none listed
/// assert_eq!(sqrt_mod(0, Integer::from(1) << 100), Some(Integer::from(0)));
/// // 2⁴⁴ candidate combinations modulo the odd primes below 200
/// let n: Integer = (3..200u32).filter(|&p| (2..p).all(|d| p % d != 0)).map(Integer::from).product();
/// assert_eq!(sqrt_mod(49, n), Some(Integer::from(7)));
/// ```
pub fn sqrt_mod(a: impl Into<Integer>, n: impl Into<Integer>) -> Option<Integer> {
    let a: Integer = a.into();
    let n: Integer = n.into();
    if n < Integer::one() {
        return None;
    }
    if n.is_one() {
        return Some(Integer::zero());
    }
    if n.is_odd() && isprime_big_internal(&n) {
        let r = sqrt_mod_prime(&a, &n)?;
        let other = (-&r).mod_floor(&n);
        return Some(r.min(other));
    }
    match smallest_root(&sqrt_mod_parts(&a, &n)) {
        SmallestRoot::Root(x) => Some(x),
        SmallestRoot::NoRoot => None,
        SmallestRoot::Refused => {
            // x² mod n by (x + 1)² = x² + 2x + 1.
            let target = a.mod_floor(&n);
            let mut square = Integer::zero();
            let mut x = Integer::zero();
            for _ in 0..TRIAL_ROOT_STEPS {
                if square == target {
                    return Some(x);
                }
                square = (square + &x * 2u32 + 1u32).mod_floor(&n);
                x += 1u32;
            }
            None
        }
    }
}

/// Candidates `x = 0, 1, 2, …` [`sqrt_mod`] and [`nthroot_mod`] try when the
/// smallest root is beyond the combination search: the first hit is the
/// smallest root.
const TRIAL_ROOT_STEPS: u64 = 1 << 20;

// ═══════════════════════════════════════════════════════════════════════════
// Multiplicative order, primitive roots, discrete logarithms
// ═══════════════════════════════════════════════════════════════════════════

/// Multiplicative order of `a` modulo `n`: the smallest `k ≥ 1` with
/// `aᵏ ≡ 1 (mod n)`.  Returns `None` if `n < 1` or `gcd(a, n) ≠ 1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::n_order;
/// use symplex::num::Integer;
///
/// assert_eq!(n_order(2, 7), Some(Integer::from(3)));   // 2³ = 8 ≡ 1
/// assert_eq!(n_order(3, 7), Some(Integer::from(6)));   // 3 is a primitive root
/// assert_eq!(n_order(2, 8), None);                    // not coprime
/// ```
pub fn n_order(a: impl Into<Integer>, n: impl Into<Integer>) -> Option<Integer> {
    let a: Integer = a.into();
    let n: Integer = n.into();
    if n < Integer::one() {
        return None;
    }
    if n.is_one() {
        return Some(Integer::one());
    }
    let a = a.mod_floor(&n);
    if !a.gcd(&n).is_one() {
        return None;
    }
    Some(order_with_factors(&a, &n).0)
}

/// `φ(n)` with its factorisation, from that of `n ≥ 1`:
/// `φ = ∏ p^{k−1}·(p − 1)`, every `p − 1` factored on its own (SymPy's
/// `n_order` and `discrete_log` compose it the same way).  Up to 0.39
/// `φ` was computed and then factored whole, losing that structure:
/// for `n = p²` with a 28-digit prime `p`, `φ = p·(p − 1)` holds `p` times
/// another 27-digit prime, a hard semiprime — `n_order(−1, n)` hung.
fn totient_with_factors(n: &Integer) -> (Integer, Vec<(Integer, u32)>) {
    let mut factors: Vec<(Integer, u32)> = Vec::new();
    for (p, k) in factorint(n.clone()) {
        let mut more = factorint(&p - 1u32);
        if k > 1 {
            more.push((p, k - 1));
        }
        merge_factors(&mut factors, more);
    }
    let phi = factors.iter().map(|(q, e)| q.pow(*e)).product();
    (phi, factors)
}

/// The multiplicative order of a unit `a` modulo `n ≥ 2` with its
/// factorisation: `φ(n)` stripped of every prime power that `a` does not
/// need.
fn order_with_factors(a: &Integer, n: &Integer) -> (Integer, Vec<(Integer, u32)>) {
    let (mut order, phi_factors) = totient_with_factors(n);
    let mut factors = Vec::with_capacity(phi_factors.len());
    for (q, e) in phi_factors {
        let mut kept = e;
        while kept > 0 && a.modpow(&(&order / &q), n).is_one() {
            order /= &q;
            kept -= 1;
        }
        if kept > 0 {
            factors.push((q, kept));
        }
    }
    (order, factors)
}

/// Alias for [`n_order`].
pub fn multiplicative_order(a: impl Into<Integer>, n: impl Into<Integer>) -> Option<Integer> {
    n_order(a, n)
}

/// Does the multiplicative group `(ℤ/nℤ)×` have a generator?  True for
/// `n ∈ {1, 2, 4, pᵏ, 2pᵏ}` with `p` an odd prime.
fn has_primitive_root(n: &Integer) -> bool {
    if *n <= 4 {
        return n.is_positive();
    }
    let mut m = n.clone();
    if m.is_even() {
        m /= 2;
        if m.is_even() {
            return false;
        }
    }
    let f = factorint(m);
    f.len() == 1
}

/// Is `g` a primitive root modulo `n` (a generator of `(ℤ/nℤ)×`)?
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_primitive_root;
/// assert!(is_primitive_root(3, 7));
/// assert!(!is_primitive_root(2, 7));
/// assert!(is_primitive_root(2, 9));
/// assert!(!is_primitive_root(3, 8));  // (ℤ/8ℤ)× is not cyclic
/// ```
pub fn is_primitive_root(g: impl Into<Integer>, n: impl Into<Integer>) -> bool {
    let g: Integer = g.into();
    let n: Integer = n.into();
    if n < Integer::one() || !has_primitive_root(&n) {
        return false;
    }
    if n.is_one() {
        return true;
    }
    let g = g.mod_floor(&n);
    if !g.gcd(&n).is_one() {
        return false;
    }
    let (phi, phi_factors) = totient_with_factors(&n);
    phi_factors
        .iter()
        .all(|(q, _)| !g.modpow(&(&phi / q), &n).is_one())
}

/// Smallest primitive root modulo `n`, if the group `(ℤ/nℤ)×` is cyclic
/// (`n ∈ {1, 2, 4, pᵏ, 2pᵏ}`); `None` otherwise.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primitive_root;
/// use symplex::num::Integer;
///
/// assert_eq!(primitive_root(7), Some(Integer::from(3)));
/// assert_eq!(primitive_root(2), Some(Integer::from(1)));
/// assert_eq!(primitive_root(8), None);
/// assert_eq!(primitive_root(191), Some(Integer::from(19)));
/// ```
pub fn primitive_root(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    if n < Integer::one() || !has_primitive_root(&n) {
        return None;
    }
    if n.is_one() {
        return Some(Integer::zero());
    }
    if n == 2 {
        return Some(Integer::one());
    }
    let (phi, phi_factors) = totient_with_factors(&n);
    let mut g = Integer::from(2);
    while g < n {
        if g.gcd(&n).is_one()
            && phi_factors
                .iter()
                .all(|(q, _)| !g.modpow(&(&phi / q), &n).is_one())
        {
            return Some(g);
        }
        g += 1;
    }
    None
}

/// Discrete logarithm: the smallest `x ≥ 0` with `aˣ ≡ b (mod n)`.
///
/// Uses Pohlig–Hellman over the factorization of the order of `a`, with
/// baby-step giant-step inside each prime-power subgroup.  When
/// `gcd(a, n) > 1`, `n = n₁·n₂` with `n₁` made of the primes dividing `a`
/// and `gcd(a, n₂) = 1`: the exponents `x ≤ log₂ n` are tried directly,
/// and beyond them `aˣ ≡ 0 (mod n₁)`, so `b ≡ 0 (mod n₁)` is needed and
/// `x` is the least solution `> log₂ n` of the coprime problem modulo
/// `n₂` (up to 0.39 only `n ≤ 10⁶` was searched, by brute force, and a
/// solvable `4ˣ ≡ 96896453306 (mod 107546929490)` gave `None`).
///
/// Returns `None` when no solution exists, and also — a refusal — when the
/// order of `a` has a prime factor above about `4·10¹²` (the baby-step
/// table would need more than `2²¹` entries) and no solution below `2²⁰`
/// exists, which is then searched by trial multiplication.  The order is
/// found by factoring `φ(n)`, so `n` must be factorable.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::discrete_log;
///
/// // 3^x ≡ 13 (mod 17) → x = 4  (3^4 = 81 = 4·17 + 13)
/// assert_eq!(discrete_log(3, 13, 17), Some(Integer::from(4)));
/// // 2 has order 3 mod 7, so 2^x ≡ 3 is impossible
/// assert_eq!(discrete_log(2, 3, 7), None);
/// // Large prime modulus: round-trip through mod_pow
/// use symplex::ntheory::mod_pow;
/// use symplex::num::Integer;
/// let p = 1_000_003;
/// let b = mod_pow(5, 12345, p);
/// let x = discrete_log(5, b.clone(), p).unwrap();
/// assert_eq!(mod_pow(5, x, p), b);
/// ```
pub fn discrete_log(
    a: impl Into<Integer>,
    b: impl Into<Integer>,
    n: impl Into<Integer>,
) -> Option<Integer> {
    let n: Integer = n.into();
    if n < Integer::one() {
        return None;
    }
    let a: Integer = a.into();
    let b: Integer = b.into();
    let a = a.mod_floor(&n);
    let b = b.mod_floor(&n);
    if n.is_one() {
        return Some(Integer::zero());
    }
    if b.is_one() {
        return Some(Integer::zero());
    }
    if !a.gcd(&n).is_one() {
        return discrete_log_non_coprime(&a, &b, &n);
    }
    discrete_log_coprime(&a, &b, &n)
}

/// [`discrete_log`] for `gcd(a, n) > 1` (`a`, `b` reduced, `n ≥ 2`, `b ≠ 1`).
///
/// With `L = bitlen(n)`: `aˣ` for `x ≤ L` is tried directly.  Every prime
/// `p | gcd(a, n)` has `p^L > n`, so `aˣ ≡ 0 (mod n₁)` for `x ≥ L`, where
/// `n₁` is the part of `n` made of those primes; a larger solution needs
/// `b ≡ 0 (mod n₁)` and solves `aˣ ≡ b (mod n₂)`, `n₂ = n/n₁` coprime to
/// `a`, whose solutions are `x₀ + t·ord(a mod n₂)`.
fn discrete_log_non_coprime(a: &Integer, b: &Integer, n: &Integer) -> Option<Integer> {
    let limit = n.bits();
    let mut cur = Integer::one();
    for x in 0..=limit {
        if cur == *b {
            return Some(Integer::from(x));
        }
        cur = (&cur * a) % n;
    }
    // n₂: n without the primes of gcd(a, n), found by repeated gcds.
    let mut n2 = n.clone();
    loop {
        let g = n2.gcd(a);
        if g.is_one() {
            break;
        }
        n2 /= g;
    }
    let n1 = n / &n2;
    if !(b % &n1).is_zero() || n2.is_one() {
        // (With n₂ = 1 every x ≥ L gives 0, already tried at x = L.)
        return None;
    }
    let a2 = a.mod_floor(&n2);
    let b2 = b.mod_floor(&n2);
    let x0 = if b2.is_one() {
        Integer::zero()
    } else {
        discrete_log_coprime(&a2, &b2, &n2)?
    };
    let (order, _) = order_with_factors(&a2, &n2);
    // The least x > limit with x ≡ x0 (mod order).
    let first = Integer::from(limit + 1);
    if x0 >= first {
        return Some(x0);
    }
    let steps = (&first - &x0 + &order - 1u32) / &order;
    Some(x0 + steps * order)
}

/// [`discrete_log`] for `gcd(a, n) = 1` (`a`, `b` reduced, `n ≥ 2`).
fn discrete_log_coprime(a: &Integer, b: &Integer, n: &Integer) -> Option<Integer> {
    let (a, b, n) = (a.clone(), b.clone(), n.clone());
    let (order, order_factors) = order_with_factors(&a, &n);
    // b must lie in the subgroup generated by a.
    if !b.modpow(&order, &n).is_one() {
        return None;
    }
    let table_max = Integer::from(BSGS_MAX_TABLE);
    if order_factors
        .iter()
        .any(|(q, _)| q.floor_sqrt() + Integer::one() > table_max)
    {
        // Pohlig–Hellman would need a baby-step table beyond the bound:
        // trial multiplication still finds a smallest x below 2²⁰.
        let mut cur = Integer::one();
        let steps = order
            .to_u64()
            .map_or(DLOG_TRIAL_STEPS, |o| o.min(DLOG_TRIAL_STEPS));
        for x in 0..steps {
            if cur == b {
                return Some(Integer::from(x));
            }
            cur = (&cur * &a) % &n;
        }
        return None;
    }
    // Pohlig–Hellman.
    let mut residues: Vec<Integer> = Vec::new();
    let mut moduli: Vec<Integer> = Vec::new();
    for (q, e) in order_factors {
        let qe = q.pow(e);
        let cof = &order / &qe;
        let a_sub = a.modpow(&cof, &n); // order q^e
        let b_sub = b.modpow(&cof, &n);
        // Solve a_sub^x = b_sub in the q^e-subgroup digit by digit.
        let gamma = a_sub.modpow(&q.pow(e - 1), &n); // element of order q
        let a_inv = mod_inverse(a_sub.clone(), n.clone())?;
        let mut x = Integer::zero();
        let mut qk = Integer::one(); // q^k
        for k in 0..e {
            // h = (b_sub · a_sub^{−x})^{q^{e−1−k}}
            let h = (&b_sub * a_inv.modpow(&x, &n)).mod_floor(&n);
            let h = h.modpow(&q.pow(e - 1 - k), &n);
            let d = bsgs(&gamma, &h, &n, &q)?;
            x += &d * &qk;
            qk *= &q;
        }
        residues.push(x);
        moduli.push(qe);
    }
    let x = crt(&residues, &moduli)?;
    // Verify (also normalizes to the smallest solution because crt returns
    // the least non-negative residue mod the order).
    if a.modpow(&x, &n) == b { Some(x) } else { None }
}

/// Most entries of the baby-step table of [`bsgs`] (about 150 MB): prime
/// subgroup orders up to `2⁴² ≈ 4.4·10¹²`.  Up to 0.39 the bound was
/// `5·10⁷` entries, gigabytes of `Integer` keys and tens of seconds of
/// work before the answer.
const BSGS_MAX_TABLE: u64 = 1 << 21;

/// Exponents tried by [`discrete_log`]'s trial multiplication when the
/// baby-step table is out of reach.
const DLOG_TRIAL_STEPS: u64 = 1 << 20;

/// Baby-step giant-step: smallest `x ∈ [0, order)` with `gˣ ≡ h (mod n)`,
/// where `g` has order `order`.
fn bsgs(g: &Integer, h: &Integer, n: &Integer, order: &Integer) -> Option<Integer> {
    let m = order.floor_sqrt() + Integer::one();
    let m_u = m.to_u64()?;
    if m_u > BSGS_MAX_TABLE {
        return None; // would need too much memory
    }
    let mut table: FxHashMap<Integer, u64> = FxHashMap::default();
    let mut cur = Integer::one();
    for j in 0..m_u {
        table.entry(cur.clone()).or_insert(j);
        cur = (&cur * g) % n;
    }
    // giant step factor g^{-m}
    let g_inv = mod_inverse(g.clone(), n.clone())?;
    let factor = g_inv.modpow(&m, n);
    let mut gamma = h.mod_floor(n);
    for i in 0..=m_u {
        if let Some(&j) = table.get(&gamma) {
            let x = Integer::from(i) * &m + Integer::from(j);
            if &x < order {
                return Some(x);
            }
        }
        gamma = (&gamma * &factor) % n;
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// Digits and continued fractions
// ═══════════════════════════════════════════════════════════════════════════

/// Digits of `|n|` in the given base, most significant first.
/// `digits(0, b)` is `[0]`.
///
/// # Errors
///
/// `InvalidArgument` if `base < 2`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::digits;
/// assert_eq!(digits(1234, 10).unwrap(), vec![1, 2, 3, 4]);
/// assert_eq!(digits(10, 2).unwrap(), vec![1, 0, 1, 0]);
/// assert_eq!(digits(-255, 16).unwrap(), vec![15, 15]);
/// assert!(digits(5, 1).is_err());
/// ```
pub fn digits(n: impl Into<Integer>, base: u32) -> Result<Vec<u32>, SymplexError> {
    if base < 2 {
        return Err(SymplexError::invalid_argument(
            "digits",
            format!("base must be ≥ 2, got {base}"),
        ));
    }
    let n: Integer = n.into();
    let mut m = n.abs();
    if m.is_zero() {
        return Ok(vec![0]);
    }
    let b = Integer::from(base);
    let mut out = Vec::new();
    while !m.is_zero() {
        let (q, r) = m.div_rem(&b);
        out.push(r.to_u32().unwrap_or(0));
        m = q;
    }
    out.reverse();
    Ok(out)
}

/// Is `|n|` a palindrome in the given base?  Bases below 2 return `false`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_palindromic;
/// assert!(is_palindromic(12321, 10));
/// assert!(!is_palindromic(12345, 10));
/// assert!(is_palindromic(9, 2));  // 1001
/// ```
pub fn is_palindromic(n: impl Into<Integer>, base: u32) -> bool {
    match digits(n, base) {
        Ok(d) => d.iter().eq(d.iter().rev()),
        Err(_) => false,
    }
}

/// Simple continued fraction `[a₀; a₁, a₂, …]` of a rational number.
///
/// Terminates (rationals have finite expansions); the last term is `> 1`
/// unless the number is an integer, which makes the representation
/// canonical.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::continued_fraction;
/// use symplex::num::{Integer, Rational};
///
/// let r = Rational::new(415, 93).unwrap();
/// let cf: Vec<i64> = continued_fraction(&r).iter().map(|t| t.try_into().unwrap()).collect();
/// assert_eq!(cf, vec![4, 2, 6, 7]);
/// let neg = Rational::new(-7, 3).unwrap();
/// let cf: Vec<i64> = continued_fraction(&neg).iter().map(|t| t.try_into().unwrap()).collect();
/// assert_eq!(cf, vec![-3, 1, 2]);
/// ```
pub fn continued_fraction(r: &Q) -> Vec<Integer> {
    let mut out = Vec::new();
    let mut num = r.numer().clone();
    let mut den = r.denom().clone();
    while !den.is_zero() {
        let a = num.div_floor(&den);
        let rem = &num - &a * &den;
        out.push(a);
        num = den;
        den = rem;
    }
    out
}

/// A periodic continued fraction
/// `[pre₀; pre₁, …, (period₀, …, periodₖ) repeating]` — the expansion of a
/// quadratic irrational.
///
/// Produced by [`continued_fraction_periodic`] and consumed by
/// [`continued_fraction_reduce_periodic`] /
/// [`continued_fraction_reduce_periodic_ex`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeriodicContinuedFraction {
    /// The non-repeating head `[a₀; a₁, …]` (for `√d` this is `[⌊√d⌋]`).
    pub pre_period: Vec<Integer>,
    /// The repeating block; empty when the value is rational.
    pub period: Vec<Integer>,
}

/// Periodic continued fraction of `√d` for a non-negative integer `d`:
/// returns `pre_period` and `period` so that
/// `√d = [a₀; (a₁, …, aₖ) repeating]`.
///
/// Perfect squares return `pre_period = [√d]` with an empty `period`.
/// Negative `d` returns `None`, and so does — a refusal — a `d` whose
/// period is longer than `2²¹` terms (the period of `√d` grows like
/// `√d·log d`: about a million terms at `d ≈ 10¹²`; up to 0.39 the
/// expansion ran on for any `d`).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::continued_fraction_periodic;
/// use symplex::num::Integer;
///
/// let to_i = |v: Vec<Integer>| -> Vec<i64> { v.iter().map(|t| t.try_into().unwrap()).collect() };
/// let cf = continued_fraction_periodic(2).unwrap();
/// assert_eq!((to_i(cf.pre_period), to_i(cf.period)), (vec![1], vec![2]));          // √2 = [1; 2̄]
/// let cf = continued_fraction_periodic(7).unwrap();
/// assert_eq!((to_i(cf.pre_period), to_i(cf.period)), (vec![2], vec![1, 1, 1, 4])); // √7 = [2; 1,1,1,4]
/// let cf = continued_fraction_periodic(9).unwrap();
/// assert_eq!((to_i(cf.pre_period), to_i(cf.period)), (vec![3], vec![]));
/// ```
pub fn continued_fraction_periodic(d: impl Into<Integer>) -> Option<PeriodicContinuedFraction> {
    let d: Integer = d.into();
    if d.is_negative() {
        return None;
    }
    let a0 = d.floor_sqrt();
    if &a0 * &a0 == d {
        return Some(PeriodicContinuedFraction {
            pre_period: vec![a0],
            period: vec![],
        });
    }
    // Standard algorithm: m₀ = 0, d₀ = 1, a₀ = ⌊√d⌋;
    // mₖ₊₁ = dₖ aₖ − mₖ ; dₖ₊₁ = (d − mₖ₊₁²)/dₖ ; aₖ₊₁ = ⌊(a₀ + mₖ₊₁)/dₖ₊₁⌋
    // The period ends when aₖ = 2a₀.
    let mut m = Integer::zero();
    let mut dd = Integer::one();
    let mut a = a0.clone();
    let two_a0 = &a0 * 2;
    let mut period = Vec::new();
    loop {
        if period.len() >= MAX_CF_PERIOD {
            return None;
        }
        m = &dd * &a - &m;
        dd = (&d - &m * &m) / &dd;
        a = (&a0 + &m) / &dd;
        period.push(a.clone());
        if a == two_a0 {
            break;
        }
    }
    Some(PeriodicContinuedFraction {
        pre_period: vec![a0],
        period,
    })
}

/// Longest period [`continued_fraction_periodic`] expands.
const MAX_CF_PERIOD: usize = 1 << 21;

/// Convergents `hₙ/kₙ` of a continued fraction `[a₀; a₁, a₂, …]`.
///
/// A convergent with `kₙ = 0` has no value and **is left out**, so that the
/// list is shorter than `terms`: `[1; 0, 2]` has `1, 1/0, 3` and gives
/// `[1, 3]`.  Terms `a₁, a₂, … ≥ 1` never do that.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::continued_fraction_convergents;
/// use symplex::num::{Integer, Rational};
///
/// let cf: Vec<Integer> = [3, 7, 15, 1].iter().map(|&t| Integer::from(t)).collect();
/// let conv = continued_fraction_convergents(&cf);
/// let last = &conv[3];
/// assert_eq!(*last.numer(), Integer::from(355));
/// assert_eq!(*last.denom(), Integer::from(113));
/// ```
pub fn continued_fraction_convergents(terms: &[Integer]) -> Vec<Q> {
    let mut out = Vec::with_capacity(terms.len());
    let (mut h_prev, mut h) = (Integer::zero(), Integer::one()); // h_{-2}, h_{-1}
    let (mut k_prev, mut k) = (Integer::one(), Integer::zero()); // k_{-2}, k_{-1}
    for a in terms {
        let h_next = a * &h + &h_prev;
        let k_next = a * &k + &k_prev;
        h_prev = std::mem::replace(&mut h, h_next);
        k_prev = std::mem::replace(&mut k, k_next);
        // `hₙ·kₙ₋₁ − hₙ₋₁·kₙ = ±1`: nothing to reduce, only the sign.
        if k.is_positive() {
            out.push(Rational::new_raw_reduced(h.clone(), k.clone()));
        } else if k.is_negative() {
            out.push(Rational::new_raw_reduced(-&h, -&k));
        }
    }
    out
}

/// Greedy (Fibonacci–Sylvester) Egyptian fraction: denominators
/// `d₁ < d₂ < …` of distinct unit fractions summing to `r`.
///
/// Requires `0 < r ≤ 1`; returns `None` otherwise.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::egyptian_fraction;
/// use symplex::num::{Integer, Rational};
///
/// let r = Rational::new(4, 13).unwrap();
/// let d: Vec<i64> = egyptian_fraction(&r).unwrap().iter().map(|t| t.try_into().unwrap()).collect();
/// assert_eq!(d, vec![4, 18, 468]);   // 4/13 = 1/4 + 1/18 + 1/468
/// assert!(egyptian_fraction(&Rational::from(2)).is_none());
/// ```
pub fn egyptian_fraction(r: &Q) -> Option<Vec<Integer>> {
    if !r.is_positive() || *r > Rational::one() {
        return None;
    }
    let mut out = Vec::new();
    let mut rem = r.clone();
    while !rem.is_zero() {
        // smallest d with 1/d ≤ rem  ⇔  d = ⌈1/rem⌉
        let d = rem.denom().div_ceil(rem.numer());
        out.push(d.clone());
        rem -= Rational::from_parts(Integer::one(), d);
    }
    Some(out)
}

// ═══════════════════════════════════════════════════════════════════════════
// Classical sequences
// ═══════════════════════════════════════════════════════════════════════════

/// Fibonacci number `Fₙ` (`F₀ = 0, F₁ = 1`), extended to negative indices
/// by `F₋ₙ = (−1)ⁿ⁺¹ Fₙ`.  Fast doubling, `O(log n)` big-integer
/// multiplications.  The value has about `0.694·|n|` bits.
///
/// # Refusal
///
/// An index beyond `±2²⁷` (a value of 93 million bits, 17 s) is not
/// computed: the result is then **`0`, which is not the value** (`Fₙ ≠ 0`
/// for `n ≠ 0`).  Callers that may pass such indices use
/// [`try_fibonacci`], which reports the refusal as an `Err`.  (Up to 0.58
/// the caller had to bound `n`: `fibonacci(2⁴⁰)`, a value of 95 GB, ran
/// until the memory was exhausted.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::fibonacci;
/// use symplex::num::Integer;
///
/// assert_eq!(fibonacci(10), Integer::from(55));
/// assert_eq!(fibonacci(-8), Integer::from(-21));
/// assert_eq!(fibonacci(100).to_string(), "354224848179261915075");
/// ```
pub fn fibonacci(n: impl Into<Integer>) -> Integer {
    try_fibonacci(n).unwrap_or_default()
}

/// [`fibonacci`] with the oversized case reported.
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] for `|n| > 2²⁷`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_fibonacci;
/// use symplex::num::Integer;
///
/// assert_eq!(try_fibonacci(10).unwrap(), Integer::from(55));
/// assert!(try_fibonacci(1i64 << 40).is_err());
/// ```
pub fn try_fibonacci(n: impl Into<Integer>) -> Result<Integer, SymplexError> {
    let n = sequence_index("fibonacci", &n.into())?;
    Ok(crate::base::combinatorics::fibonacci(n))
}

/// The largest `|n|` for which [`fibonacci`] and [`lucas`] are computed:
/// `2²⁷` (a value of 93 million bits, 28 million digits).
const MAX_FIBONACCI_INDEX: u64 = 1 << 27;

/// The index of [`fibonacci`] / [`lucas`] within [`MAX_FIBONACCI_INDEX`], or
/// the refusal.
fn sequence_index(operation: &'static str, n: &Integer) -> Result<i128, SymplexError> {
    n.to_i64()
        .filter(|k| k.unsigned_abs() <= MAX_FIBONACCI_INDEX)
        .map(i128::from)
        .ok_or_else(|| SymplexError::computation_failed(
            operation,
            format!(
                "an index of {} bits is beyond ±2^27: the value would have more than 93 million bits",
                n.bits()
            ),
        ))
}

/// Lucas number `Lₙ` (`L₀ = 2, L₁ = 1`), extended to negative indices by
/// `L₋ₙ = (−1)ⁿ Lₙ`.
///
/// # Refusal
///
/// As [`fibonacci`]: beyond `±2²⁷` the result is **`0`, which is not the
/// value** (no Lucas number is 0); [`try_lucas`] reports the refusal.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::lucas;
/// use symplex::num::Integer;
///
/// assert_eq!(lucas(0), Integer::from(2));
/// assert_eq!(lucas(10), Integer::from(123));
/// assert_eq!(lucas(-3), Integer::from(-4));
/// ```
pub fn lucas(n: impl Into<Integer>) -> Integer {
    try_lucas(n).unwrap_or_default()
}

/// [`lucas`] with the oversized case reported.
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] for `|n| > 2²⁷`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_lucas;
/// use symplex::num::Integer;
///
/// assert_eq!(try_lucas(10).unwrap(), Integer::from(123));
/// assert!(try_lucas(1i64 << 40).is_err());
/// ```
pub fn try_lucas(n: impl Into<Integer>) -> Result<Integer, SymplexError> {
    let n = sequence_index("lucas", &n.into())?;
    Ok(crate::base::combinatorics::lucas(n))
}

/// Bernoulli number `Bₙ` as an exact rational, with the convention
/// `B₁ = +1/2` (`Bₙ = Bₙ(1) = −n·ζ(1 − n)`, SymPy's since 1.12, the one of
/// the crate's `bernoulli(n)`; up to 0.49 it was `−1/2`, DLMF's).  Returns `None` for negative `n`, and — a work bound —
/// for an even `n > 30000`.  Below `B₅₁₂` the numbers come from the
/// tangent numbers (cached); from there, each from `2·n!·ζ(n)/(2π)ⁿ` to
/// the precision that fixes its numerator, with the denominator of von
/// Staudt–Clausen, as mpmath's `bernfrac` computes it.  Up to 0.43 an
/// `n > 4096` was refused (the table costs `O(n³)` bit operations).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::bernoulli;
/// use symplex::num::{Integer, Rational};
///
/// let r = |p: i64, q: i64| Rational::new(Integer::from(p), Integer::from(q)).unwrap();
/// assert_eq!(bernoulli(0), Some(r(1, 1)));
/// assert_eq!(bernoulli(1), Some(r(1, 2)));
/// assert_eq!(bernoulli(2), Some(r(1, 6)));
/// assert_eq!(bernoulli(12), Some(r(-691, 2730)));
/// assert_eq!(bernoulli(3), Some(r(0, 1)));
/// ```
pub fn bernoulli(n: impl Into<Integer>) -> Option<Q> {
    let n: Integer = n.into();
    if n.is_negative() {
        return None;
    }
    let n: usize = n.to_usize()?;
    if n > MAX_BERNOULLI_EULER_N && n.is_multiple_of(2) {
        return None;
    }
    Some(crate::base::bernoulli::bernoulli_single(n))
}

/// Largest even index for which [`bernoulli`] and [`euler_number`]
/// compute the value (a numerator of about 330,000 bits; see
/// `v35_evalf_sums` for the times).
const MAX_BERNOULLI_EULER_N: usize = 30_000;

/// Euler (secant) number `Eₙ`: `E₀ = 1, E₂ = −1, E₄ = 5, E₆ = −61, …`;
/// odd indices are zero.  Returns `None` for negative `n`, and — a work
/// bound, as for [`bernoulli`] — for an even `n > 30000`.  Beyond `E₅₁₂`
/// the value is `2·n!·(2/π)^(n+1)·β(n + 1)` (Dirichlet's `β`) to the
/// precision that fixes the integer; up to 0.43 an `n > 4096` was refused.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::euler_number;
/// use symplex::num::Integer;
///
/// assert_eq!(euler_number(0), Some(Integer::from(1)));
/// assert_eq!(euler_number(4), Some(Integer::from(5)));
/// assert_eq!(euler_number(6), Some(Integer::from(-61)));
/// assert_eq!(euler_number(10), Some(Integer::from(-50521)));
/// assert_eq!(euler_number(7), Some(Integer::from(0)));
/// ```
pub fn euler_number(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    if n.is_negative() {
        return None;
    }
    let n = n.to_usize()?;
    if n % 2 == 1 {
        return Some(Integer::zero());
    }
    if n > MAX_BERNOULLI_EULER_N {
        return None;
    }
    // Up to 0.39 this summed `−Σ C(2m, 2k)·E₂ₖ` with every binomial built
    // from scratch (`euler_number(1000)`: 1.5 s).
    if n > crate::base::bernoulli::EXACT_EULER_N {
        return crate::base::bernoulli::euler_by_beta(n);
    }
    Some(crate::base::combinatorics::euler_even(n / 2))
}

/// Harmonic number `Hₙ = 1 + 1/2 + … + 1/n` as an exact rational
/// (`H₀ = 0`).  Negative `n` returns `None`, and so does `n > 2¹⁸` (a
/// work bound: the value has about `1.44·n` bits).
///
/// The sum `P/Q = Σ 1/k`, `Q = n!`, is formed by binary splitting; the
/// numerator over `L = lcm(1, …, n) = ∏ p^⌊log_p n⌋` is then the exact
/// quotient `L·P/Q`, reduced once by the primes of `L` dividing it.  Up to
/// 0.39 the terms were added one by one with a gcd each (`harmonic(10⁴)`:
/// 3.5 s).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::harmonic;
/// use symplex::num::{Integer, Rational};
///
/// assert_eq!(harmonic(4), Some(Rational::new(25, 12).unwrap()));
/// assert_eq!(harmonic(0), Some(Rational::from(0)));
/// ```
pub fn harmonic(n: impl Into<Integer>) -> Option<Q> {
    let n: Integer = n.into();
    if n.is_negative() {
        return None;
    }
    let n = n.to_u64().filter(|&n| n <= MAX_HARMONIC_N)?;
    if n == 0 {
        return Some(Rational::zero());
    }
    let n_i64 = i64::try_from(n).ok()?;
    let primes = primes_up_to(n_i64);
    let powers: Vec<Integer> = primes
        .iter()
        .map(|&p| {
            let mut q = p;
            while q <= n_i64 / p {
                q *= p;
            }
            Integer::from(q)
        })
        .collect();
    let mut lcm = product_tree(powers);
    // Σ_{k=a}^{b} 1/k = P/Q with Q = a·(a+1)⋯b, pairs merged level by level:
    // P/Q + P'/Q' = (P·Q' + P'·Q)/(Q·Q').
    let mut level: Vec<(Integer, Integer)> = (1..=n)
        .map(|k| (Integer::one(), Integer::from(k)))
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut it = level.into_iter();
        while let Some((p, q)) = it.next() {
            next.push(match it.next() {
                Some((p2, q2)) => (&p * &q2 + &p2 * &q, q * q2),
                None => (p, q),
            });
        }
        level = next;
    }
    let (p, q) = level.pop()?;
    // Every L/k is an integer, so Q divides L·P.
    let mut numer = &lcm * p / q;
    // gcd(numer, L) divides L = ∏ p^e: strip the primes one at a time.
    for p in primes {
        let p = Integer::from(p);
        while (&numer % &p).is_zero() && (&lcm % &p).is_zero() {
            numer /= &p;
            lcm /= &p;
        }
    }
    Some(Rational::new_raw_reduced(numer, lcm))
}

/// Largest `n` for which [`harmonic`] computes `Hₙ` (about 1.5 s; the
/// exact division at the end is quadratic in the size of `n!`).
const MAX_HARMONIC_N: u64 = 1 << 18;

// ═══════════════════════════════════════════════════════════════════════════
// Multi-argument gcd / lcm and denominator clearing
// ═══════════════════════════════════════════════════════════════════════════

/// Greatest common divisor of a list of integers (always `≥ 0`).
///
/// The empty list has gcd `0`, matching `gcd(0, 0) = 0`; a single element
/// gives its absolute value.  Stops early once the running gcd reaches `1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::gcd_many;
/// use symplex::num::Integer;
///
/// let v: Vec<Integer> = [12, 18, 30].iter().map(|&n| Integer::from(n)).collect();
/// assert_eq!(gcd_many(&v), Integer::from(6));
/// assert_eq!(gcd_many(&[]), Integer::from(0));
/// assert_eq!(gcd_many(&[Integer::from(-8)]), Integer::from(8));
/// ```
pub fn gcd_many(values: &[Integer]) -> Integer {
    let mut g = Integer::zero();
    for v in values {
        g = g.gcd(v);
        if g.is_one() {
            break;
        }
    }
    g
}

/// Least common multiple of a list of integers (always `≥ 0`).
///
/// The empty list has lcm `1` (the empty product); any zero entry makes
/// the result `0`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::lcm_many;
/// use symplex::num::Integer;
///
/// let v: Vec<Integer> = [4, 6, 10].iter().map(|&n| Integer::from(n)).collect();
/// assert_eq!(lcm_many(&v), Integer::from(60));
/// assert_eq!(lcm_many(&[]), Integer::from(1));
/// assert_eq!(lcm_many(&[Integer::from(3), Integer::from(0)]), Integer::from(0));
/// ```
pub fn lcm_many(values: &[Integer]) -> Integer {
    let mut l = Integer::one();
    for v in values {
        if v.is_zero() {
            return Integer::zero();
        }
        // The gcd with the short remainder: `gcd(l, v)` itself is quadratic
        // in the length of `l` (10,000 values of 64 bits: over a minute).
        let g = (&l % v).gcd(v);
        l *= (v / g).abs();
    }
    l
}

/// [`gcd_many`] for any integer type convertible to [`Integer`]
/// (`i64`, `u64`, `i128`, `Integer`, …).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::igcd;
/// use symplex::num::Integer;
///
/// assert_eq!(igcd(&[12i64, 18, 30]), Integer::from(6));
/// assert_eq!(igcd(&[-4i64, 6]), Integer::from(2));
/// assert_eq!(igcd::<i64>(&[]), Integer::from(0));
/// ```
pub fn igcd<I: Into<Integer> + Clone>(values: &[I]) -> Integer {
    let big: Vec<Integer> = values.iter().cloned().map(Into::into).collect();
    gcd_many(&big)
}

/// [`lcm_many`] for any integer type convertible to [`Integer`].
///
/// # Examples
///
/// ```
/// use symplex::ntheory::ilcm;
/// use symplex::num::Integer;
///
/// assert_eq!(ilcm(&[4i64, 6, 10]), Integer::from(60));
/// assert_eq!(ilcm::<i64>(&[]), Integer::from(1));
/// ```
pub fn ilcm<I: Into<Integer> + Clone>(values: &[I]) -> Integer {
    let big: Vec<Integer> = values.iter().cloned().map(Into::into).collect();
    lcm_many(&big)
}

/// Least common multiple of the denominators of a list of rationals — the
/// factor that clears all denominators at once.
///
/// Multiplying every entry by the result yields integers.  The empty list
/// gives `1`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::rational_lcm_of_denominators;
/// use symplex::num::{Integer, Rational};
///
/// let q = |n: i64, d: i64| Rational::new(Integer::from(n), Integer::from(d)).unwrap();
/// let v = [q(1, 2), q(2, 3), q(5, 4)];
/// let l = rational_lcm_of_denominators(&v);
/// assert_eq!(l, Integer::from(12));
/// for r in &v {
///     assert!((r * Rational::from(l.clone())).is_integer());
/// }
/// ```
pub fn rational_lcm_of_denominators(values: &[Q]) -> Integer {
    let denoms: Vec<Integer> = values.iter().map(|r| r.denom().clone()).collect();
    lcm_many(&denoms)
}

// ═══════════════════════════════════════════════════════════════════════════
// Higher power residues and polynomial congruences (0.9.1)
// ═══════════════════════════════════════════════════════════════════════════

/// Every solution `x ∈ [0, m)` of `xⁿ ≡ a (mod m)` (SymPy `nthroot_mod`).
///
/// Returns `None` when the congruence has no solution (and for `n < 1` or
/// `m < 1`); otherwise `Some(roots)` sorted ascending — every root when
/// `all_roots` is `true`, only the smallest one otherwise.
///
/// The modulus is factored.  Modulo each prime `p` the roots are found
/// with Johnston's generalised `q`-th root algorithm: the congruence is
/// first reduced to `x^d ≡ a′` with `d = gcd(n, p − 1)` (a Euclidean
/// reduction of `gcd(xⁿ − a, x^{p−1} − 1)`), then a primitive root and
/// discrete logarithms *inside the `q`-Sylow subgroups for the primes
/// `q | d`* produce one root, and multiplication by the `d`-th roots of
/// unity produces the rest.  `p` may therefore be large as long as the
/// prime factors of `gcd(n, p − 1)` are moderate (baby-step giant-step of
/// size `√q`).  Roots are lifted to `pᵏ` by Hensel's lemma (uniquely when
/// `p ∤ n·x`, branching otherwise) and kept as residue classes — `x³ ≡ 0
/// (mod 2⁶⁰)` is the one class `x ≡ 0 (mod 2²⁰)` — combined with the
/// Chinese Remainder Theorem.  `n = 2` is [`sqrt_mod_all`]'s computation.
///
/// `None` also stands for a refusal beyond the work bounds: more than
/// `2²²` roots to list (with `all_roots`), more than `2²⁰` roots modulo a
/// single prime, a Hensel lift through more than `2²⁰` candidates (a
/// large prime `p` dividing both `n` and the modulus), or a smallest root
/// among more than `2⁴⁰` combinations.  In the last two cases, without
/// `all_roots`, the candidates `x < 2²⁰` (fewer for an `n` of many bits)
/// are tried in turn before giving up.  [`is_nthpow_residue`] decides
/// solvability for every input.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::nthroot_mod;
/// use symplex::num::Integer;
///
/// let b = |v: i64| Integer::from(v);
/// // SymPy: nthroot_mod(11, 4, 19, True) == [8, 11]
/// assert_eq!(nthroot_mod(11, 4, 19, true), Some(vec![b(8), b(11)]));
/// assert_eq!(nthroot_mod(11, 4, 19, false), Some(vec![b(8)]));
/// // SymPy: nthroot_mod(68, 3, 109, True) == [23, 32, 54]
/// assert_eq!(nthroot_mod(68, 3, 109, true), Some(vec![b(23), b(32), b(54)]));
/// // 2 is not a cube modulo 7
/// assert_eq!(nthroot_mod(2, 3, 7, true), None);
/// // composite modulus: x⁴ ≡ 16 (mod 35)
/// assert_eq!(
///     nthroot_mod(16, 4, 35, true),
///     Some([2, 9, 12, 16, 19, 23, 26, 33].iter().map(|&v| b(v)).collect())
/// );
/// // x⁵ ≡ 0 (mod 2³⁷) has 2²⁹ roots; the smallest is found without them
/// assert_eq!(nthroot_mod(0, 5, 1u64 << 37, false), Some(vec![b(0)]));
/// ```
pub fn nthroot_mod(
    a: impl Into<Integer>,
    n: impl Into<Integer>,
    m: impl Into<Integer>,
    all_roots: bool,
) -> Option<Vec<Integer>> {
    let n: Integer = n.into();
    let m: Integer = m.into();
    if n < Integer::one() || m < Integer::one() {
        return None;
    }
    let a: Integer = a.into().mod_floor(&m);
    if m.is_one() {
        return Some(vec![Integer::zero()]);
    }
    if n.is_one() {
        return Some(vec![a]);
    }
    let parts = nthroot_mod_parts(&a, &n, &m);
    if all_roots {
        let roots = list_roots(&parts?)?;
        (!roots.is_empty()).then_some(roots)
    } else {
        match parts.as_deref().map(smallest_root) {
            Some(SmallestRoot::Root(x)) => Some(vec![x]),
            Some(SmallestRoot::NoRoot) => None,
            Some(SmallestRoot::Refused) | None => {
                // The first hit of x = 0, 1, 2, … is the smallest root.
                let steps = TRIAL_ROOT_STEPS / n.bits().max(1);
                let mut x = Integer::zero();
                for _ in 0..steps {
                    if x >= m {
                        break;
                    }
                    if x.modpow(&n, &m) == a {
                        return Some(vec![x]);
                    }
                    x += 1u32;
                }
                None
            }
        }
    }
}

/// The solutions of `xⁿ ≡ a (mod m)` (`n, m ≥ 2`) per prime power of `m`;
/// `None` beyond the work bound of the lifts.  Stops at the first prime
/// power without a solution.
fn nthroot_mod_parts(a: &Integer, n: &Integer, m: &Integer) -> Option<Vec<PrimePowerRoots>> {
    let mut budget = NTHROOT_LIFT_BUDGET;
    let mut parts = Vec::new();
    for (p, k) in factorint(m.clone()) {
        let part = if *n == 2 {
            sqrt_prime_power_classes(a, &p, k)
        } else {
            nthroot_prime_power_classes(a, n, &p, k, &mut budget)?
        };
        let empty = part.classes.is_empty();
        parts.push(part);
        if empty {
            break;
        }
    }
    Some(parts)
}

/// Does `xⁿ ≡ a (mod pᵏ)` have a solution?  (`p` prime, `k ≥ 1`, any
/// `n ≥ 1`.)  Generalised Euler criterion for odd `p`; the `a ≡ 1
/// (mod 2^{min(ν₂(n)+2, k)})` test for `p = 2`.
fn is_nthpow_residue_prime_power(a: &Integer, n: &Integer, p: &Integer, k: u32) -> bool {
    let pk = p.pow(k);
    let mut a = a.mod_floor(&pk);
    if a.is_zero() {
        return true;
    }
    let mut k = k;
    if (&a % p).is_zero() {
        // a = p^μ · a′ with p ∤ a′: need n | μ, then solve mod p^{k−μ}.
        let mut mu = 0u32;
        while (&a % p).is_zero() {
            a /= p;
            mu += 1;
        }
        if !(Integer::from(mu) % n).is_zero() {
            return false;
        }
        // μ < k because a ≢ 0 (mod pᵏ).
        k = k.saturating_sub(mu).max(1);
    }
    if *p != 2 {
        let phi = p.pow(k - 1) * (p - Integer::one());
        let e = &phi / phi.gcd(n);
        return a.modpow(&e, &p.pow(k)).is_one();
    }
    if n.is_odd() {
        return true;
    }
    let v = n.trailing_zeros().unwrap_or(0);
    let c = (v + 2).min(u64::from(k));
    a.mod_floor(&(Integer::one() << c)).is_one()
}

/// Work bound of the Hensel lifts behind [`nthroot_mod`]: candidates
/// examined over all prime powers of the modulus.
const NTHROOT_LIFT_BUDGET: u64 = 1 << 20;

/// Most roots modulo a single prime that [`nthroot_mod`] lists: `xⁿ ≡ a
/// (mod p)` has `gcd(n, p − 1)` of them when it has any.
const MAX_ROOTS_MOD_PRIME: u64 = 1 << 20;

/// The solutions of `xⁿ ≡ a (mod pᵏ)` (`p` prime, `k ≥ 1`, `n ≥ 2`) as
/// classes, or `None` beyond the work bound.
///
/// `a ≡ 0`: `x ≡ 0 (mod p^⌈k/n⌉)`.  `a = p^μ·b` with `0 < μ < k`, `p ∤ b`:
/// `n | μ` is necessary, and `x = p^{μ/n}·y` with `yⁿ ≡ b (mod p^{k−μ})`
/// (a unit `y`); a class `y₀ (mod pʲ)` of those gives the class
/// `p^{μ/n}·y₀ (mod p^{μ/n+j})`.
fn nthroot_prime_power_classes(
    a: &Integer,
    n: &Integer,
    p: &Integer,
    k: u32,
    budget: &mut u64,
) -> Option<PrimePowerRoots> {
    let pk = p.pow(k);
    let a = a.mod_floor(&pk);
    if a.is_zero() {
        let e = match n.to_u32() {
            Some(nu) if nu < k => k.div_ceil(nu),
            _ => 1,
        };
        let modulus = p.pow(e);
        return Some(PrimePowerRoots {
            pk,
            classes: vec![ResidueClass {
                residue: Integer::zero(),
                modulus,
            }],
        });
    }
    let (mu, b) = split_valuation(&a, p);
    if mu == 0 {
        let classes = unit_nthroot_classes(&a, n, p, k, budget)?;
        return Some(PrimePowerRoots { pk, classes });
    }
    let Some(s) = n
        .to_u32()
        .filter(|nu| mu.is_multiple_of(*nu))
        .map(|nu| mu / nu)
    else {
        return Some(PrimePowerRoots {
            pk,
            classes: vec![],
        });
    };
    let scale = p.pow(s);
    let classes = unit_nthroot_classes(&b, n, p, k - mu, budget)?
        .into_iter()
        .map(|c| ResidueClass {
            residue: &scale * c.residue,
            modulus: &scale * c.modulus,
        })
        .collect();
    Some(PrimePowerRoots { pk, classes })
}

/// The solutions of `yⁿ ≡ b (mod pᵏ)` for a unit `b` (`k ≥ 1`, `n ≥ 2`) as
/// classes sorted by residue, or `None` beyond the work bound.
///
/// The roots modulo `p` ([`nthroot_mod_prime`]) are lifted: uniquely when
/// `p ∤ n` (`f′ = n·yⁿ⁻¹` is a unit); otherwise `f′ ≡ 0`, so either every
/// lift of a root modulo `pˢ` is a root modulo `pˢ⁺¹` or none is.  Once
/// `s + ν_p(n) ≥ k` the value modulo `pᵏ` depends on `y mod pˢ` only —
/// `(y + t·pˢ)ⁿ − yⁿ` is a sum of `C(n, j)·y^{n−j}·(t·pˢ)ʲ` with
/// `ν_p(C(n, j)) ≥ ν_p(n) − ν_p(j)` and `s·j − ν_p(j) ≥ s` — and the
/// branching ends with the class `y (mod pˢ)`.
fn unit_nthroot_classes(
    b: &Integer,
    n: &Integer,
    p: &Integer,
    k: u32,
    budget: &mut u64,
) -> Option<Vec<ResidueClass>> {
    if !is_nthpow_residue_prime_power(b, n, p, k) {
        return Some(vec![]);
    }
    let pk = p.pow(k);
    let b = b.mod_floor(&pk);
    let base = if *p == 2 {
        vec![Integer::one()]
    } else {
        nthroot_mod_prime(&b.mod_floor(p), n, p)?
    };
    let f = |y: &Integer, m: &Integer| (y.modpow(n, m) - &b).mod_floor(m);
    let (v, _) = split_valuation(n, p);
    let mut out = Vec::new();
    if v == 0 {
        let n_minus_1 = n - 1u32;
        for mut y in base {
            let mut ps = p.clone();
            for _ in 1..k {
                *budget = budget.checked_sub(1)?;
                let next = &ps * p;
                // y ← y + v·pˢ with v ≡ −(f(y)/pˢ)·f′(y)⁻¹ (mod p).
                let alpha = (n * y.modpow(&n_minus_1, p)).mod_floor(p);
                let inv = mod_inverse(alpha, p.clone())?;
                let beta = (-(f(&y, &next) / &ps)).mod_floor(p);
                y = (&y + (inv * beta).mod_floor(p) * &ps).mod_floor(&next);
                ps = next;
            }
            out.push(ResidueClass {
                residue: y,
                modulus: pk.clone(),
            });
        }
    } else {
        let mut stack: Vec<(Integer, u32)> = base.into_iter().map(|y| (y, 1)).collect();
        while let Some((y, s)) = stack.pop() {
            *budget = budget.checked_sub(1)?;
            if u64::from(s) + u64::from(v) >= u64::from(k) {
                if f(&y, &pk).is_zero() {
                    let modulus = p.pow(s);
                    out.push(ResidueClass {
                        residue: y.mod_floor(&modulus),
                        modulus,
                    });
                }
                continue;
            }
            let ps = p.pow(s);
            if !f(&y, &(&ps * p)).is_zero() {
                continue;
            }
            let count = p.to_u64()?;
            *budget = budget.checked_sub(count)?;
            let mut child = y;
            for _ in 0..count {
                stack.push((child.clone(), s + 1));
                child += &ps;
            }
        }
    }
    out.sort_by(|x, y| x.residue.cmp(&y.residue));
    Some(out)
}

/// Primes below this bound have their `n`-th roots enumerated directly:
/// `p` machine-word exponentiations beat the primitive-root machinery.
const NTHROOT_BRUTE_FORCE_LIMIT: u64 = 1 << 10;

/// Sorted roots of `xⁿ ≡ a (mod p)` for prime `p`, `p ∤ a`, `n ≥ 1`;
/// `None` when there are more than [`MAX_ROOTS_MOD_PRIME`] of them, or a
/// discrete logarithm on the way is beyond [`discrete_log`]'s bound.
fn nthroot_mod_prime(a: &Integer, n: &Integer, p: &Integer) -> Option<Vec<Integer>> {
    if *p == 2 {
        // a ≡ 1 and xⁿ ≡ 1 (mod 2) ⇔ x ≡ 1.
        return Some(vec![Integer::one()]);
    }
    let pm1 = p - Integer::one();
    if let (Some(pu), Some(au)) = (p.to_u64(), a.to_u64())
        && pu < NTHROOT_BRUTE_FORCE_LIMIT
    {
        // x^n ≡ x^{n mod (p−1)} for p ∤ x (Fermat); n ≥ 1 so exponent 0 means p − 1.
        let mut e = n.mod_floor(&pm1).to_u64().unwrap_or(0);
        if e == 0 {
            e = pu - 1;
        }
        return Some(
            (1..pu)
                .filter(|&x| mod_pow_u64(x, e, pu) == au)
                .map(Integer::from)
                .collect(),
        );
    }
    let d = n.gcd(&pm1);
    if !a.modpow(&(&pm1 / &d), p).is_one() {
        return Some(vec![]);
    }
    if d > MAX_ROOTS_MOD_PRIME {
        return None;
    }
    // gcd(xⁿ − a, x^{p−1} − 1) by Euclid on the exponents: the pair
    // (x^{pa} − ca, x^{pb} − cb) becomes (x^{pb} − cb, x^{pa mod pb} − cb^{−q}·ca).
    let (mut pa, mut pb) = (n.clone(), pm1.clone());
    let (mut ca, mut cb) = (a.clone(), Integer::one());
    if pa < pb {
        std::mem::swap(&mut pa, &mut pb);
        std::mem::swap(&mut ca, &mut cb);
    }
    while !pb.is_zero() {
        let (q, r) = pa.div_rem(&pb);
        let cb_inv = mod_inverse(cb.clone(), p.clone())?;
        let c = (cb_inv.modpow(&q, p) * &ca).mod_floor(p);
        pa = pb;
        pb = r;
        ca = cb;
        cb = c;
    }
    // Now the roots are those of x^{pa} ≡ ca with pa = gcd(n, p − 1).
    if pa.is_one() {
        return Some(vec![ca]);
    }
    if pa == 2 {
        return Some(unit_square_roots(&ca, p, 1));
    }
    nthroot_mod_prime_divisor(&ca, &pa, p)
}

/// Sorted roots of `x^q ≡ s (mod p)` when `q | p − 1` and a root exists
/// (A. M. Johnston, "A generalized qth root algorithm", SODA 1999); `None`
/// when a discrete logarithm is refused (a subgroup of huge prime order).
fn nthroot_mod_prime_divisor(s: &Integer, q: &Integer, p: &Integer) -> Option<Vec<Integer>> {
    let g = primitive_root(p.clone())?;
    let pm1 = p - Integer::one();
    let mut r = s.clone();
    for (qx, ex) in factorint(q.clone()) {
        // f = (p − 1) with every factor qx removed; z ≡ 0 (mod f), z ≡ −1 (mod qx).
        let mut f = &pm1 / qx.pow(ex);
        while (&f % &qx).is_zero() {
            f /= &qx;
        }
        let neg_f_inv = mod_inverse(-&f, qx.clone())?;
        let z = &f * neg_f_inv;
        let x = (&z + Integer::one()) / &qx;
        // t = log_h(r^f) inside the subgroup generated by h = g^{f·qx}.
        let h = g.modpow(&(&f * &qx), p);
        let mut t = discrete_log(h, r.modpow(&f, p), p.clone())?;
        for _ in 0..ex {
            // (r^x · g^{−z·t})^{qx} = r
            let zt = (&z * &t).mod_floor(&pm1);
            let g_pow = g.modpow(&(&pm1 - &zt), p);
            r = (r.modpow(&x, p) * g_pow).mod_floor(p);
            t /= &qx;
        }
    }
    // All q roots: r · ζ^i with ζ = g^{(p−1)/q} a primitive q-th root of unity.
    let count = crate::base::cast::bounded_len(q, MAX_ROOTS_MOD_PRIME)?;
    let zeta = g.modpow(&(&pm1 / q), p);
    let mut out = Vec::with_capacity(count);
    let mut cur = r;
    for _ in 0..count {
        out.push(cur.clone());
        cur = (&cur * &zeta).mod_floor(p);
    }
    out.sort();
    out.dedup();
    Some(out)
}

/// The quadratic residues modulo `n`: the sorted distinct values of
/// `x² mod n` for `0 ≤ x < n` (SymPy `quadratic_residues`).  Includes `0`.
///
/// Brute force over `x ≤ n/2`; `n < 1` gives an empty vector.
///
/// # Refusal
///
/// For `n ≥ 2²⁶` (the squares are listed first: 2²⁵ of them) the vector
/// is **empty although residues exist**; use [`try_quadratic_residues`] to
/// tell, and [`is_quad_residue`] for one value.  (Up to 0.57
/// `quadratic_residues(2³¹ − 1)` asked for 8 GB and aborted the process.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::quadratic_residues;
/// use symplex::num::Integer;
///
/// let to_i = |v: Vec<Integer>| -> Vec<i64> { v.iter().map(|t| t.try_into().unwrap()).collect() };
/// assert_eq!(to_i(quadratic_residues(7)), vec![0, 1, 2, 4]);   // SymPy: [0, 1, 2, 4]
/// assert_eq!(to_i(quadratic_residues(8)), vec![0, 1, 4]);      // SymPy: [0, 1, 4]
/// assert_eq!(to_i(quadratic_residues(1)), vec![0]);
/// ```
pub fn quadratic_residues(n: impl Into<Integer>) -> Vec<Integer> {
    try_quadratic_residues(n).unwrap_or_default()
}

/// [`quadratic_residues`] with the oversized case reported: the sorted
/// distinct values of `x² mod n` (empty for `n < 1`).
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] for `n ≥ 2²⁶`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_quadratic_residues;
/// use symplex::num::Integer;
///
/// assert_eq!(try_quadratic_residues(5).unwrap(), vec![Integer::from(0), Integer::from(1), Integer::from(4)]);
/// assert!(try_quadratic_residues(1u64 << 40).is_err());
/// ```
pub fn try_quadratic_residues(n: impl Into<Integer>) -> Result<Vec<Integer>, SymplexError> {
    let n: Integer = n.into();
    if n < Integer::one() {
        return Ok(vec![]);
    }
    let too_many = || list_too_long("quadratic_residues", "quadratic residues modulo", &n);
    let nu = n.to_u64().ok_or_else(too_many)?;
    let half = crate::base::cast::bounded_len(nu / 2, (1u64 << 25) - 1).ok_or_else(too_many)?;
    let mut squares: Vec<u64> = Vec::with_capacity(half + 1);
    squares.extend((0..=nu / 2).map(|x| mod_mul_u64(x, x, nu)));
    squares.sort_unstable();
    squares.dedup();
    Ok(squares.into_iter().map(Integer::from).collect())
}

/// Does `xⁿ ≡ a (mod m)` have a solution?  (SymPy `is_nthpow_residue`.)
///
/// `false` for `m < 1` or `n < 0`.  `n = 0` asks whether `a ≡ 1`;
/// everything is a residue modulo `1` (SymPy returns `False` for
/// `n = 0, m = 1`, which this function does not reproduce).  `n = 2` is
/// [`is_quad_residue`]; for `n ≥ 3` the criterion is applied to every
/// prime-power factor of `m` (generalised Euler criterion for odd primes;
/// `a ≡ 1 (mod 2^{min(ν₂(n)+2, k)})` for `2ᵏ`), so no root is ever
/// enumerated and `m` may be large.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_nthpow_residue;
///
/// assert!(!is_nthpow_residue(2, 3, 7));   // SymPy: False
/// assert!(is_nthpow_residue(2, 4, 7));    // SymPy: True   (2 ≡ 3⁴ mod 7)
/// assert!(is_nthpow_residue(16, 4, 17));  // SymPy: True
/// assert!(!is_nthpow_residue(2, 2, 15));  // SymPy: False
/// assert!(is_nthpow_residue(0, 2, 15));   // SymPy: True
/// assert!(is_nthpow_residue(17, 4, 32));  // SymPy: True
/// assert!(!is_nthpow_residue(9, 4, 16));  // SymPy: False
/// ```
pub fn is_nthpow_residue(
    a: impl Into<Integer>,
    n: impl Into<Integer>,
    m: impl Into<Integer>,
) -> bool {
    let n: Integer = n.into();
    let m: Integer = m.into();
    if m < Integer::one() || n.is_negative() {
        return false;
    }
    if m.is_one() {
        return true;
    }
    let a: Integer = a.into().mod_floor(&m);
    if n.is_zero() {
        return a.is_one();
    }
    if a.is_zero() || n.is_one() {
        return true;
    }
    if n == 2 {
        return is_quad_residue(a, m);
    }
    factorint(m)
        .iter()
        .all(|(p, k)| is_nthpow_residue_prime_power(&a, &n, p, *k))
}

/// Roots in `[0, m)` of an integer polynomial modulo `m` (SymPy
/// `polynomial_congruence`).
///
/// `coeffs` are listed **highest degree first**, like SymPy's
/// `Poly.all_coeffs()` and [`Poly::all_coeffs`](crate::prelude::Poly::all_coeffs):
/// `x² − 1` is `&[1, 0, −1]`.  Returns the sorted roots; an empty vector
/// when there are none or `m < 1`.  Modulo `1` everything is a root and
/// `[0]` is returned.
///
/// Linear congruences are solved directly (without factoring `m`), the
/// monic binomial `xⁿ − a` as in [`nthroot_mod`].  Any other polynomial is
/// solved modulo each prime power `pᵏ` of `m`: the roots `r` of `f` modulo
/// `p` (brute force for `p ≤ 2¹⁶`, otherwise `gcd(f, xᵖ − x)` followed by
/// Cantor–Zassenhaus splitting, machine words below `2⁶³` and `Integer`
/// coefficients above), then `f(r + p·y)` with its content `pᶜ` divided out,
/// down to the precision left; a polynomial that vanishes identically
/// there contributes a whole residue class (`x² ≡ 0 (mod 2⁶⁰)` is
/// `x ≡ 0 (mod 2³⁰)`).  The classes are combined with the Chinese
/// Remainder Theorem.
///
/// # Refusal
///
/// A solution set of more than `2²²` elements is not listed, and neither
/// is one whose class recursion visits more than `2¹⁴` nodes: the vector
/// is then **empty although roots may exist**, which this signature cannot
/// tell from "no solution".  Callers that may meet such inputs use
/// [`try_polynomial_congruence`], which reports both refusals as an `Err`.
/// (Up to 0.39 such sets were enumerated — `(x − 19)² (mod 2·10³²)`
/// aborted the process on the allocation — or came back empty when they
/// had more than `u64::MAX` elements.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::polynomial_congruence;
/// use symplex::num::Integer;
///
/// let c = |v: &[i64]| -> Vec<Integer> { v.iter().map(|&t| Integer::from(t)).collect() };
/// let to_i = |v: Vec<Integer>| -> Vec<i64> { v.iter().map(|t| t.try_into().unwrap()).collect() };
///
/// // x² − 1 ≡ 0 (mod 8)                       SymPy: [1, 3, 5, 7]
/// assert_eq!(to_i(polynomial_congruence(&c(&[1, 0, -1]), 8)), vec![1, 3, 5, 7]);
/// // x⁶ − 2x⁵ − 35 ≡ 0 (mod 6125)             SymPy: [3257]
/// assert_eq!(to_i(polynomial_congruence(&c(&[1, -2, 0, 0, 0, 0, -35]), 6125)), vec![3257]);
/// // 6x⁵ + 10x⁴ + 5x³ + x² + x + 1 (mod 7)     SymPy: [2, 6]
/// assert_eq!(to_i(polynomial_congruence(&c(&[6, 10, 5, 1, 1, 1]), 7)), vec![2, 6]);
/// // x² + 1 has no root modulo 7
/// assert!(polynomial_congruence(&c(&[1, 0, 1]), 7).is_empty());
/// ```
pub fn polynomial_congruence(coeffs: &[Integer], m: impl Into<Integer>) -> Vec<Integer> {
    try_polynomial_congruence(coeffs, m).unwrap_or_default()
}

/// [`polynomial_congruence`] with its refusals reported: the sorted roots
/// in `[0, m)` (empty when there are none, or for `m < 1`).
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] when there are more than `2²²`
/// roots, which are not listed, or when the root-class recursion exceeds
/// its work bound.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_polynomial_congruence;
/// use symplex::num::Integer;
///
/// let c = |v: &[i64]| -> Vec<Integer> { v.iter().map(|&t| Integer::from(t)).collect() };
/// // (x − 3)² ≡ 0 (mod 2¹⁰): x ≡ 3 (mod 32), 32 roots
/// let roots = try_polynomial_congruence(&c(&[1, -6, 9]), 1024).unwrap();
/// assert_eq!(roots.len(), 32);
/// assert_eq!(roots[1], Integer::from(35));
/// // x² ≡ 0 (mod 2¹⁰⁰) has 2⁵⁰ roots
/// assert!(try_polynomial_congruence(&c(&[1, 0, 0]), Integer::from(1) << 100).is_err());
/// ```
pub fn try_polynomial_congruence(
    coeffs: &[Integer],
    m: impl Into<Integer>,
) -> Result<Vec<Integer>, SymplexError> {
    const OP: &str = "polynomial_congruence";
    let m: Integer = m.into();
    if m < Integer::one() {
        return Ok(vec![]);
    }
    if m.is_one() {
        return Ok(vec![Integer::zero()]);
    }
    let reduced: Vec<Integer> = coeffs.iter().map(|c| c.mod_floor(&m)).collect();
    let first_nonzero = reduced
        .iter()
        .position(|c| !c.is_zero())
        .unwrap_or(reduced.len());
    let c = &reduced[first_nonzero..];
    let beyond_bound =
        || SymplexError::computation_failed(OP, "the root classes exceed the work bound");
    let parts = match c {
        [] => {
            // Every residue: one class modulo 1.
            vec![PrimePowerRoots {
                pk: m,
                classes: vec![ResidueClass {
                    residue: Integer::zero(),
                    modulus: Integer::one(),
                }],
            }]
        }
        [_] => return Ok(vec![]),
        [a, b] => linear_congruence_classes(a, &-b, &m),
        [lead, middle @ .., last] if lead.is_one() && middle.iter().all(Integer::is_zero) => {
            let degree = Integer::from(c.len() - 1);
            nthroot_mod_parts(&(-last).mod_floor(&m), &degree, &m).ok_or_else(beyond_bound)?
        }
        _ => polynomial_congruence_parts(c, &m).ok_or_else(beyond_bound)?,
    };
    list_roots(&parts).ok_or_else(|| too_many_roots(OP, &parts))
}

/// The solutions of `a·x ≡ b (mod m)` (`m ≥ 2`) as one part: the class
/// `x₀ (mod m/g)`, `g = gcd(a, m)`, when `g | b`.  `m` is not factored; the
/// part's "prime power" is `m` itself, which [`list_roots`] and
/// [`roots_count`] accept.
fn linear_congruence_classes(a: &Integer, b: &Integer, m: &Integer) -> Vec<PrimePowerRoots> {
    let a = a.mod_floor(m);
    let b = b.mod_floor(m);
    // g = gcd(a, m) ≥ 1 since m ≥ 2.
    let (g, x, _) = extended_gcd_big(&a, m);
    let classes = if !(&b % &g).is_zero() {
        vec![]
    } else {
        let step = m / &g;
        vec![ResidueClass {
            residue: (x * (&b / &g)).mod_floor(&step),
            modulus: step,
        }]
    };
    vec![PrimePowerRoots {
        pk: m.clone(),
        classes,
    }]
}

/// Work bound of the root-class recursion of [`polynomial_congruence`]:
/// nodes visited over all prime powers of the modulus.
const POLY_ROOT_NODE_BUDGET: u64 = 1 << 14;

/// The solutions of `f(x) ≡ 0 (mod m)` per prime power of `m`; `c` has a
/// non-zero leading coefficient modulo `m` (highest degree first).  `None`
/// beyond the work bound.  Stops at the first prime power without a
/// solution.
fn polynomial_congruence_parts(c: &[Integer], m: &Integer) -> Option<Vec<PrimePowerRoots>> {
    let mut budget = POLY_ROOT_NODE_BUDGET;
    let mut parts = Vec::new();
    for (p, k) in factorint(m.clone()) {
        let part = poly_prime_power_classes(c, &p, k, &mut budget)?;
        let empty = part.classes.is_empty();
        parts.push(part);
        if empty {
            break;
        }
    }
    Some(parts)
}

/// The solutions of `f(x) ≡ 0 (mod pᵏ)` as classes (`c` highest degree
/// first), or `None` beyond the work bound.
///
/// A node `(g, κ, x₀, pᵈ)` stands for `x = x₀ + pᵈ·y` with the condition
/// `g(y) ≡ 0 (mod p^κ)`.  If every coefficient of `g` is divisible by
/// `p^κ`, every `y` qualifies: the class `x₀ (mod pᵈ)`.  Otherwise the
/// content `pᶜ` (`c < κ`) is divided out, and each root `r` of `g` modulo
/// `p` gives the child `(g(r + p·z), κ − c, x₀ + pᵈ·r, pᵈ⁺¹)`, whose
/// coefficients are all divisible by `p` — so `κ` falls at every level
/// and the depth is at most `k`.
fn poly_prime_power_classes(
    c: &[Integer],
    p: &Integer,
    k: u32,
    budget: &mut u64,
) -> Option<PrimePowerRoots> {
    let pk = p.pow(k);
    let g0: Vec<Integer> = c.iter().rev().map(|x| x.mod_floor(&pk)).collect();
    let mut classes = Vec::new();
    let mut stack: Vec<(Vec<Integer>, u32, Integer, Integer)> =
        vec![(g0, k, Integer::zero(), Integer::one())];
    while let Some((mut g, kappa, prefix, scale)) = stack.pop() {
        *budget = budget.checked_sub(1)?;
        let content = g
            .iter()
            .filter(|x| !x.is_zero())
            .map(|x| split_valuation(x, p).0.min(kappa))
            .min()
            .unwrap_or(kappa);
        if content >= kappa {
            classes.push(ResidueClass {
                residue: prefix,
                modulus: scale,
            });
            continue;
        }
        let kappa = kappa - content;
        let divisor = p.pow(content);
        let modulus = p.pow(kappa);
        for x in g.iter_mut() {
            *x = (&*x / &divisor).mod_floor(&modulus);
        }
        let mut high: Vec<Integer> = g.iter().rev().cloned().collect();
        let lead = high.iter().position(|x| !x.is_zero()).unwrap_or(high.len());
        high.drain(..lead);
        for r in poly_roots_mod_prime(&high, p) {
            let child = taylor_shift_scaled(&g, &r, p, &modulus);
            stack.push((child, kappa, &prefix + &scale * &r, &scale * p));
        }
    }
    classes.sort_by(|x, y| x.residue.cmp(&y.residue));
    Some(PrimePowerRoots { pk, classes })
}

/// The coefficients (lowest degree first) of `g(r + p·y)` modulo `modulus`,
/// for `g` lowest degree first: the Taylor shift by `r` (repeated synthetic
/// division), then coefficient `j` times `pʲ`.
fn taylor_shift_scaled(g: &[Integer], r: &Integer, p: &Integer, modulus: &Integer) -> Vec<Integer> {
    let mut a = g.to_vec();
    let d = a.len();
    for i in 0..d.saturating_sub(1) {
        for j in (i..d - 1).rev() {
            let next = &a[j + 1] * r;
            a[j] = (&a[j] + next).mod_floor(modulus);
        }
    }
    let mut pj = Integer::one();
    for x in a.iter_mut() {
        *x = (&*x * &pj).mod_floor(modulus);
        pj *= p;
    }
    a
}

/// Threshold below which roots modulo `p` are found by brute force.
const BRUTE_FORCE_ROOT_LIMIT: u64 = 1 << 16;

/// Sorted roots of `c` (highest degree first, non-zero leading
/// coefficient over ℤ) modulo the prime `p`.
fn poly_roots_mod_prime(c: &[Integer], p: &Integer) -> Vec<Integer> {
    let Some(pu) = p.to_u64().filter(|&pu| pu < 1 << 63) else {
        return big_prime_poly_roots(c, p);
    };
    let cu: Vec<u64> = c
        .iter()
        .map(|x| x.mod_floor(p).to_u64().unwrap_or(0))
        .collect();
    if pu <= BRUTE_FORCE_ROOT_LIMIT {
        return (0..pu)
            .filter(|&x| {
                cu.iter()
                    .fold(0u64, |acc, &ci| (mod_mul_u64(acc, x, pu) + ci) % pu)
                    == 0
            })
            .map(Integer::from)
            .collect();
    }
    // Dense `𝔽ₚ[x]` (the value-level ring in `poly::modpoly`): `gcd(f, xᵖ − x)`
    // followed by Cantor–Zassenhaus splitting, all factors linear.
    let f = PolyIn::over_prime(pu, cu.iter().rev().copied().collect());
    if f.is_zero() {
        // Vanishes identically modulo p: every residue is a root.
        return (0..pu).map(Integer::from).collect();
    }
    f.roots().into_iter().map(Integer::from).collect()
}

/// A polynomial over `𝔽ₚ` with `Integer` coefficients, lowest degree
/// first, without trailing zeros (the zero polynomial is empty).
type BigModPoly = Vec<Integer>;

fn bmp_trim(mut a: BigModPoly) -> BigModPoly {
    while a.last().is_some_and(Integer::is_zero) {
        a.pop();
    }
    a
}

/// `a mod b` over `𝔽ₚ` (`b` non-zero and trimmed), with the quotient.
fn bmp_div_rem(a: &[Integer], b: &[Integer], p: &Integer) -> (BigModPoly, BigModPoly) {
    let mut r: BigModPoly = a.iter().map(|x| x.mod_floor(p)).collect();
    r = bmp_trim(r);
    let db = b.len() - 1;
    let Some(inv) = b.last().and_then(|l| mod_inverse(l.clone(), p.clone())) else {
        return (vec![], r);
    };
    let mut q = vec![Integer::zero(); r.len().saturating_sub(db).max(1)];
    while r.len() > db {
        let shift = r.len() - 1 - db;
        let Some(lead) = r.last() else { break };
        let t = (lead * &inv).mod_floor(p);
        for (i, bi) in b.iter().enumerate() {
            r[shift + i] = (&r[shift + i] - &t * bi).mod_floor(p);
        }
        q[shift] = t;
        r = bmp_trim(r);
    }
    (bmp_trim(q), r)
}

/// `a·b mod f` over `𝔽ₚ`.
fn bmp_mul_mod(a: &[Integer], b: &[Integer], f: &[Integer], p: &Integer) -> BigModPoly {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let mut prod = vec![Integer::zero(); a.len() + b.len() - 1];
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            prod[i + j] += ai * bj;
        }
    }
    bmp_div_rem(&prod, f, p).1
}

/// `base^e mod f` over `𝔽ₚ`, square-and-multiply over the bits of `e`.
fn bmp_pow_mod(base: &[Integer], e: &Integer, f: &[Integer], p: &Integer) -> BigModPoly {
    let mut acc: BigModPoly = vec![Integer::one()];
    for i in (0..e.bits()).rev() {
        acc = bmp_mul_mod(&acc, &acc, f, p);
        if e.bit(i) {
            acc = bmp_mul_mod(&acc, base, f, p);
        }
    }
    acc
}

/// The monic gcd over `𝔽ₚ`.
fn bmp_gcd(a: &[Integer], b: &[Integer], p: &Integer) -> BigModPoly {
    let mut x = bmp_trim(a.to_vec());
    let mut y = bmp_trim(b.iter().map(|v| v.mod_floor(p)).collect());
    while !y.is_empty() {
        let r = bmp_div_rem(&x, &y, p).1;
        x = y;
        y = r;
    }
    match x.last().and_then(|l| mod_inverse(l.clone(), p.clone())) {
        Some(inv) => x.iter().map(|v| (v * &inv).mod_floor(p)).collect(),
        None => x,
    }
}

/// Sorted roots modulo a prime `p ≥ 2⁶³` of `c` (highest degree first):
/// `g = gcd(f, xᵖ − x)` is the product of `x − r` over the roots `r`,
/// split by Cantor–Zassenhaus — `gcd(h, (x + a)^((p−1)/2) − 1)` separates
/// the roots `r` with `r + a` a quadratic residue from the others — for
/// `a = 1, 2, …` (each splits a factor with probability about ½; an
/// explicit stack, no recursion).  The machine-word ring of `poly::modpoly`
/// stops at `2⁶³`, and these roots were reported as none (SymPy finds
/// them).  A polynomial vanishing identically modulo `p` has `p` roots,
/// which cannot be listed; that case stays empty.
fn big_prime_poly_roots(c: &[Integer], p: &Integer) -> Vec<Integer> {
    let f = bmp_trim(c.iter().rev().map(|x| x.mod_floor(p)).collect());
    if f.len() < 2 {
        return vec![];
    }
    let x = vec![Integer::zero(), Integer::one()];
    let xp = bmp_pow_mod(&x, p, &f, p);
    let mut xp_minus_x = xp;
    xp_minus_x.resize(xp_minus_x.len().max(2), Integer::zero());
    xp_minus_x[1] = (&xp_minus_x[1] - Integer::one()).mod_floor(p);
    let g = bmp_gcd(&f, &bmp_trim(xp_minus_x), p);
    let half = (p - 1) / 2;
    let mut roots = Vec::new();
    let mut stack = vec![g];
    while let Some(h) = stack.pop() {
        match h.len() {
            0 | 1 => {}
            2 => roots.push((-&h[0]).mod_floor(p)),
            n => {
                let mut split = false;
                for a in 1..=256u32 {
                    let shifted = vec![Integer::from(a), Integer::one()];
                    let mut t = bmp_pow_mod(&shifted, &half, &h, p);
                    if t.is_empty() {
                        t.push(Integer::zero());
                    }
                    t[0] = (&t[0] - Integer::one()).mod_floor(p);
                    let d = bmp_gcd(&h, &bmp_trim(t), p);
                    if d.len() > 1 && d.len() < n {
                        let q = bmp_div_rem(&h, &d, p).0;
                        stack.push(d);
                        stack.push(q);
                        split = true;
                        break;
                    }
                }
                if !split {
                    return vec![];
                }
            }
        }
    }
    roots.sort();
    roots.dedup();
    roots
}

// ═══════════════════════════════════════════════════════════════════════════
// Arithmetic functions (0.9.1)
// ═══════════════════════════════════════════════════════════════════════════

/// The multiplicity of `p` in `n`: the largest `k` with `pᵏ | n`
/// (SymPy `multiplicity`).  Works on absolute values; returns `0` when
/// `|p| ≤ 1` or `n = 0` (SymPy raises there — the multiplicity of `0` is
/// infinite and `±1` divides everything).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::multiplicity;
///
/// assert_eq!(multiplicity(2, 40), 3);        // SymPy: 3
/// assert_eq!(multiplicity(3, 81), 4);        // SymPy: 4
/// assert_eq!(multiplicity(6, 72), 2);        // SymPy: 2
/// assert_eq!(multiplicity(5, 7), 0);         // SymPy: 0
/// assert_eq!(multiplicity(10, 1_000_000), 6);
/// assert_eq!(multiplicity(2, 0), 0);         // undefined → 0
/// ```
pub fn multiplicity(p: impl Into<Integer>, n: impl Into<Integer>) -> u32 {
    let p: Integer = p.into().abs();
    let n: Integer = n.into().abs();
    if p <= Integer::one() || n.is_zero() {
        return 0;
    }
    split_valuation(&n, &p).0
}

/// `ν(n)`: the number of *distinct* prime factors of `|n|` (SymPy
/// `primenu`).  `0` for `n ∈ {−1, 0, 1}`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primenu;
///
/// assert_eq!(primenu(1), 0);      // SymPy: 0
/// assert_eq!(primenu(30), 3);     // SymPy: 3  (2·3·5)
/// assert_eq!(primenu(72), 2);     // SymPy: 2  (2³·3²)
/// assert_eq!(primenu(1024), 1);   // SymPy: 1
/// ```
pub fn primenu(n: impl Into<Integer>) -> u32 {
    let n: Integer = n.into();
    u32::try_from(factorint(n).len()).unwrap_or(u32::MAX)
}

/// `Ω(n)`: the number of prime factors of `|n|` counted with multiplicity
/// (SymPy `primeomega`).  `0` for `n ∈ {−1, 0, 1}`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primeomega;
///
/// assert_eq!(primeomega(1), 0);       // SymPy: 0
/// assert_eq!(primeomega(30), 3);      // SymPy: 3
/// assert_eq!(primeomega(72), 5);      // SymPy: 5  (2³·3²)
/// assert_eq!(primeomega(1024), 10);   // SymPy: 10
/// ```
pub fn primeomega(n: impl Into<Integer>) -> u32 {
    let n: Integer = n.into();
    factorint(n).iter().map(|(_, e)| *e).sum()
}

/// Balanced product of a list of integers (empty product is `1`).
fn product_tree(mut values: Vec<Integer>) -> Integer {
    if values.is_empty() {
        return Integer::one();
    }
    while values.len() > 1 {
        let mut next = Vec::with_capacity(values.len().div_ceil(2));
        let mut it = values.into_iter();
        while let Some(a) = it.next() {
            match it.next() {
                Some(b) => next.push(a * b),
                None => next.push(a),
            }
        }
        values = next;
    }
    values.into_iter().next().unwrap_or_else(Integer::one)
}

/// The product of the first `n` primes, `pₙ#` (SymPy `primorial(n)`,
/// i.e. `nth=True`).  `primorial(0) = 1` (SymPy rejects `n < 1`).
///
/// Sieves up to the Rosser–Schoenfeld bound for the `n`-th prime.
///
/// # Refusal
///
/// Beyond `n = 5·10⁶` (a value of 124 million bits) the product is not
/// formed: the result is then **`0`, which is not the value** (a primorial
/// is at least 1).  Callers that may pass such `n` use [`try_primorial`],
/// which reports the refusal as an `Err`.  (Up to 0.58 a larger `n` walked
/// [`nextprime`] `n` times: `primorial(2⁴⁰)` never returned.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primorial;
/// use symplex::num::Integer;
///
/// assert_eq!(primorial(0), Integer::from(1));
/// assert_eq!(primorial(1), Integer::from(2));         // SymPy: 2
/// assert_eq!(primorial(5), Integer::from(2310));      // SymPy: 2310 = 2·3·5·7·11
/// assert_eq!(primorial(10), Integer::from(6469693230u64));   // SymPy: 6469693230
/// assert_eq!(primorial(20).to_string(), "557940830126698960967415390");
/// ```
pub fn primorial(n: u64) -> Integer {
    try_primorial(n).unwrap_or_default()
}

/// The largest `n` for which [`primorial`] forms the product: `5·10⁶`
/// (`pₙ = 86,028,121`; the value has 124 million bits).
const MAX_PRIMORIAL_INDEX: u64 = 5_000_000;

/// [`primorial`] with the oversized case reported.
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] for `n > 5·10⁶`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_primorial;
/// use symplex::num::Integer;
///
/// assert_eq!(try_primorial(5).unwrap(), Integer::from(2310));
/// assert!(try_primorial(1 << 40).is_err());
/// ```
pub fn try_primorial(n: u64) -> Result<Integer, SymplexError> {
    if n == 0 {
        return Ok(Integer::one());
    }
    let Some(count) = crate::base::cast::bounded_len(n, MAX_PRIMORIAL_INDEX) else {
        return Err(SymplexError::computation_failed(
            "primorial",
            format!(
                "the product of the first {n} primes is beyond n = 5·10^6: it would have more \
                 than 124 million bits"
            ),
        ));
    };
    let bound = if n < 6 {
        12
    } else {
        let nf = n as f64;
        (nf * (nf.ln() + nf.ln().ln())).ceil() as u64 + 10
    };
    let sieve = BitSieve::new(bound);
    let mut primes = Vec::with_capacity(count);
    let mut k = 2u64;
    while k <= bound && (primes.len() as u64) < n {
        if sieve.is_prime(k) {
            primes.push(Integer::from(k));
        }
        k += if k == 2 { 1 } else { 2 };
    }
    if primes.len() as u64 == n {
        return Ok(product_tree(primes));
    }
    // The bound holds the `n`-th prime (Rosser–Schoenfeld), so this walk
    // of at most `MAX_PRIMORIAL_INDEX` steps is not reached.
    let mut primes = Vec::with_capacity(count);
    let mut p = Integer::from(2);
    for _ in 0..count {
        primes.push(p.clone());
        p = nextprime(p);
    }
    Ok(product_tree(primes))
}

/// The product of all primes `≤ n` (SymPy `primorial(n, nth=False)`).
/// `1` for `n < 2`.
///
/// # Refusal
///
/// As [`primorial`]: beyond `n = 86,028,121` (the `5·10⁶`-th prime; a
/// value of 124 million bits) the result is **`0`, which is not the
/// value**; [`try_primorial_up_to`] reports the refusal.  (Up to 0.58
/// `primorial_up_to(2³¹)` listed 10⁸ primes and multiplied them.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::primorial_up_to;
/// use symplex::num::Integer;
///
/// assert_eq!(primorial_up_to(1), Integer::from(1));       // SymPy: 1
/// assert_eq!(primorial_up_to(5), Integer::from(30));      // SymPy: 30
/// assert_eq!(primorial_up_to(10), Integer::from(210));    // SymPy: 210
/// assert_eq!(primorial_up_to(100).to_string(), "2305567963945518424753102147331756070");
/// ```
pub fn primorial_up_to(n: impl Into<Integer>) -> Integer {
    try_primorial_up_to(n).unwrap_or_default()
}

/// The largest `n` of [`primorial_up_to`]: the prime of index
/// [`MAX_PRIMORIAL_INDEX`].
const MAX_PRIMORIAL_BOUND: u64 = 86_028_121;

/// [`primorial_up_to`] with the oversized case reported.
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] for `n > 86,028,121`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_primorial_up_to;
/// use symplex::num::Integer;
///
/// assert_eq!(try_primorial_up_to(10).unwrap(), Integer::from(210));
/// assert!(try_primorial_up_to(1u64 << 40).is_err());
/// ```
pub fn try_primorial_up_to(n: impl Into<Integer>) -> Result<Integer, SymplexError> {
    let n: Integer = n.into();
    if n < 2 {
        return Ok(Integer::one());
    }
    if n > MAX_PRIMORIAL_BOUND {
        return Err(SymplexError::computation_failed(
            "primorial_up_to",
            format!(
                "the product of the primes up to a bound of {} bits is beyond 86028121: it would \
                 have more than 124 million bits",
                n.bits()
            ),
        ));
    }
    Ok(product_tree(primerange(2, n + Integer::one())))
}

/// Is `n` a Carmichael number (SymPy `is_carmichael`)?  Korselt's
/// criterion: `n` is composite, odd, square-free, and `(p − 1) | (n − 1)`
/// for every prime `p | n`.  The smallest is `561 = 3·11·17`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_carmichael;
///
/// assert!(is_carmichael(561));     // SymPy: True
/// assert!(is_carmichael(1105));    // SymPy: True
/// assert!(is_carmichael(41041));   // SymPy: True
/// assert!(!is_carmichael(7));      // prime
/// assert!(!is_carmichael(15));     // SymPy: False
/// assert!(!is_carmichael(1));
/// ```
pub fn is_carmichael(n: impl Into<Integer>) -> bool {
    let n: Integer = n.into();
    if n < 3 || n.is_even() {
        return false;
    }
    // A Carmichael number is composite and passes Fermat's test to every
    // coprime base: one power of 2 settles nearly every other `n` without
    // factoring it.
    let two = Integer::from(2);
    if isprime_big_internal(&n) || !two.modpow(&(&n - 1u32), &n).is_one() {
        return false;
    }
    let factors = factorint(n.clone());
    if factors.len() < 2 {
        return false;
    }
    let n_minus_1 = &n - Integer::one();
    factors
        .iter()
        .all(|(p, e)| *e == 1 && (&n_minus_1 % (p - Integer::one())).is_zero())
}

/// Are `a` and `b` an amicable pair (SymPy `is_amicable`)?  That is,
/// `a ≠ b`, both positive, and each is the sum of the proper divisors of
/// the other: `σ(a) − a = b` and `σ(b) − b = a`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::is_amicable;
///
/// assert!(is_amicable(220, 284));     // SymPy: True
/// assert!(is_amicable(1184, 1210));   // SymPy: True
/// assert!(is_amicable(2620, 2924));   // SymPy: True
/// assert!(!is_amicable(220, 285));    // SymPy: False
/// assert!(!is_amicable(6, 6));        // perfect, not amicable (SymPy: False)
/// ```
pub fn is_amicable(a: impl Into<Integer>, b: impl Into<Integer>) -> bool {
    let a: Integer = a.into();
    let b: Integer = b.into();
    if !a.is_positive() || !b.is_positive() || a == b {
        return false;
    }
    let sum = &a + &b;
    divisor_sigma(a, 1) == sum && divisor_sigma(b, 1) == sum
}

/// Row `n` of Pascal's triangle, `[C(n,0), C(n,1), …, C(n,n)]` (SymPy
/// `binomial_coefficients_list`).
///
/// # Refusal
///
/// The row is the dense coefficient list of `(1 + x)ⁿ`: beyond
/// `n = 2¹⁶` (where it holds about 2³¹ bits) the vector is **empty**; use
/// [`try_binomial_coefficients_list`] to tell, and
/// [`binomial`] for one coefficient.  (Up
/// to 0.57 `binomial_coefficients_list(2³¹ − 1)` aborted the process.)
///
/// # Examples
///
/// ```
/// use symplex::ntheory::binomial_coefficients_list;
/// use symplex::num::Integer;
///
/// let to_i = |v: Vec<Integer>| -> Vec<i64> { v.iter().map(|t| t.try_into().unwrap()).collect() };
/// assert_eq!(to_i(binomial_coefficients_list(0)), vec![1]);
/// assert_eq!(to_i(binomial_coefficients_list(4)), vec![1, 4, 6, 4, 1]);   // SymPy: [1, 4, 6, 4, 1]
/// assert_eq!(to_i(binomial_coefficients_list(6)), vec![1, 6, 15, 20, 15, 6, 1]);
/// ```
pub fn binomial_coefficients_list(n: u32) -> Vec<Integer> {
    try_binomial_coefficients_list(n).unwrap_or_default()
}

/// [`binomial_coefficients_list`] with the oversized case reported.
///
/// # Errors
///
/// [`SymplexError::ComputationFailed`] for `n > 2¹⁶`.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::try_binomial_coefficients_list;
/// use symplex::num::Integer;
///
/// assert_eq!(try_binomial_coefficients_list(2).unwrap(), vec![Integer::from(1), Integer::from(2), Integer::from(1)]);
/// assert!(try_binomial_coefficients_list(1 << 20).is_err());
/// ```
pub fn try_binomial_coefficients_list(n: u32) -> Result<Vec<Integer>, SymplexError> {
    let Some(len) = crate::base::cast::bounded_len(n, crate::base::cast::MAX_DENSE_DEGREE) else {
        return Err(list_too_long(
            "binomial_coefficients_list",
            "binomial coefficients of degree",
            &n,
        ));
    };
    let n = u64::from(n);
    let mut row = Vec::with_capacity(len + 1);
    let mut c = Integer::one();
    row.push(c.clone());
    for k in 0..n {
        c = c * Integer::from(n - k) / Integer::from(k + 1);
        row.push(c.clone());
    }
    Ok(row)
}

/// The binomial coefficients of `(x + y)ⁿ` keyed by exponent pair (SymPy
/// `binomial_coefficients`, which returns the dictionary
/// `{(k₁, k₂): C(n, k₁)}` with `k₁ + k₂ = n`).  Returned as pairs sorted
/// by `k₁`; empty beyond `n = 2¹⁶`, as [`binomial_coefficients_list`].
///
/// # Examples
///
/// ```
/// use symplex::ntheory::binomial_coefficients;
/// use symplex::num::Integer;
///
/// // SymPy: binomial_coefficients(4) == {(0, 4): 1, (1, 3): 4, (2, 2): 6, (3, 1): 4, (4, 0): 1}
/// let c = binomial_coefficients(4);
/// assert_eq!(c.len(), 5);
/// assert_eq!(c[2], ((2, 2), Integer::from(6)));
/// assert!(c.iter().all(|((k1, k2), _)| k1 + k2 == 4));
/// ```
pub fn binomial_coefficients(n: u32) -> Vec<((u32, u32), Integer)> {
    binomial_coefficients_list(n)
        .into_iter()
        .enumerate()
        .map(|(k, c)| {
            let k1 = u32::try_from(k).unwrap_or(u32::MAX);
            ((k1, n - k1), c)
        })
        .collect()
}

// ═══════════════════════════════════════════════════════════════════════════
// Continued fraction reduction (0.9.1)
// ═══════════════════════════════════════════════════════════════════════════

/// The rational number with the finite simple continued fraction
/// `[a₀; a₁, …, aₙ]` (SymPy `continued_fraction_reduce` on a plain list).
///
/// This is the last convergent `hₙ/kₙ`.  Returns `None` for the empty list
/// and when `kₙ = 0` (`[1; 0]` would be `1 + 1/0`; SymPy returns `zoo`
/// there).  A zero further inside is no obstacle: `[1; 2, 0]` is
/// `1 + 1/(2 + 1/0) = 1` (up to 0.65 it gave `None`).
///
/// # Examples
///
/// ```
/// use symplex::ntheory::continued_fraction_reduce;
/// use symplex::num::{Integer, Rational};
///
/// let cf = |v: &[i64]| -> Vec<Integer> { v.iter().map(|&t| Integer::from(t)).collect() };
/// let q = |p: i64, d: i64| Rational::new(Integer::from(p), Integer::from(d)).unwrap();
/// assert_eq!(continued_fraction_reduce(&cf(&[4, 2, 6, 7])), Some(q(415, 93)));   // SymPy: 415/93
/// assert_eq!(continued_fraction_reduce(&cf(&[3, 7, 15, 1])), Some(q(355, 113))); // SymPy: 355/113
/// assert_eq!(continued_fraction_reduce(&cf(&[-3, 1, 2])), Some(q(-7, 3)));       // SymPy: -7/3
/// assert_eq!(continued_fraction_reduce(&cf(&[1, 0])), None);
/// assert_eq!(continued_fraction_reduce(&[]), None);
/// ```
pub fn continued_fraction_reduce(terms: &[Integer]) -> Option<Q> {
    if terms.is_empty() {
        return None;
    }
    let (h, _, k, _) = convergent_pair(terms);
    (!k.is_zero()).then(|| Rational::from_parts(h, k))
}

/// The quadratic surd **`(p + √d) / q`** with integer `p`, `q` and `d`.
///
/// `d > 0` is not a perfect square and `q ≠ 0` **may be negative** — that
/// is how a negative radical coefficient is encoded: `(80 − √30)/52` is
/// `(−80 + √30)/(−52)`, i.e. `p = -80, q = -52, d = 30`.  The value is
/// reduced: no integer `g > 1` divides `p` and `q` with `g² | d`.
///
/// Produced by [`continued_fraction_reduce_periodic`];
/// [`continued_fraction_reduce_periodic_ex`] builds the same value as a
/// symbolic `Ex`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuadraticSurd {
    /// The integer part of the numerator `p`.
    pub p: Integer,
    /// The denominator `q ≠ 0`; its sign carries the sign of the radical.
    pub q: Integer,
    /// The radicand `d > 0`, not a perfect square.
    pub d: Integer,
}

/// The quadratic irrational with the periodic continued fraction
/// `[pre₀; pre₁, …, (period₀, …, periodₖ) repeating]` (SymPy
/// `continued_fraction_reduce([a₀, …, [b₀, …]])`), returned as the
/// [`QuadraticSurd`] `{ p, q, d }` meaning **`(p + √d) / q`**.
///
/// `d > 0` is not a perfect square, `q ≠ 0` **may be negative** (that is
/// how a negative radical coefficient is encoded: `(80 − √30)/52` is
/// `(−80 + √30)/(−52)`, i.e. `p = -80, q = -52, d = 30`), and the surd is
/// reduced: no integer `g > 1` divides `p` and `q` with `g² | d`.  (The
/// reduction uses gcds and a bounded factorisation, which settle every
/// case but one: a prime `g` with `g² | d` whose exponent in `d` does not
/// exceed its exponent in `gcd(p, q)`, hidden in a composite factor beyond
/// 64 bits without prime factors below `2¹⁶` — such a `g` may stay.)
/// [`continued_fraction_reduce_periodic_ex`] builds the same value as a
/// symbolic `Ex`.
///
/// The purely periodic tail `y = [b₀; …, bₖ, y]` satisfies
/// `k·y² + (k′ − h)·y − h′ = 0` for its last two convergents `h/k`,
/// `h′/k′`; the pre-period is then applied as the Möbius map
/// `x = (P·y + P′)/(Q·y + Q′)` and the denominator rationalised.
///
/// Returns `None` when `period` is empty (use
/// [`continued_fraction_reduce`]) or contains a non-positive term.
///
/// # Examples
///
/// ```
/// use symplex::ntheory::{continued_fraction_reduce_periodic, QuadraticSurd};
/// use symplex::num::Integer;
///
/// let cf = |v: &[i64]| -> Vec<Integer> { v.iter().map(|&t| Integer::from(t)).collect() };
/// let surd = |p: i64, q: i64, d: i64| {
///     Some(QuadraticSurd { p: Integer::from(p), q: Integer::from(q), d: Integer::from(d) })
/// };
/// // √2 = [1; (2)]                       SymPy: sqrt(2)
/// assert_eq!(continued_fraction_reduce_periodic(&cf(&[1]), &cf(&[2])), surd(0, 1, 2));
/// // golden ratio [(1)]                  SymPy: (1 + sqrt(5))/2
/// assert_eq!(continued_fraction_reduce_periodic(&[], &cf(&[1])), surd(1, 2, 5));
/// // √7 = [2; (1, 1, 1, 4)]              SymPy: sqrt(7)
/// assert_eq!(continued_fraction_reduce_periodic(&cf(&[2]), &cf(&[1, 1, 1, 4])), surd(0, 1, 7));
/// // [1; 2, 3, (4, 5)]                   SymPy: (80 - sqrt(30))/52
/// assert_eq!(continued_fraction_reduce_periodic(&cf(&[1, 2, 3]), &cf(&[4, 5])), surd(-80, -52, 30));
/// assert_eq!(continued_fraction_reduce_periodic(&cf(&[1]), &[]), None);
/// ```
pub fn continued_fraction_reduce_periodic(
    pre: &[Integer],
    period: &[Integer],
) -> Option<QuadraticSurd> {
    if period.is_empty() || period.iter().any(|b| !b.is_positive()) {
        return None;
    }
    // Last two convergents h/k, h′/k′ of the period (h′/k′ = 1/0 for a
    // one-term period): y = (h·y + h′)/(k·y + k′).
    let (h, h_prev, k, k_prev) = convergent_pair(period);
    // k·y² + (k′ − h)·y − h′ = 0, positive root y = (s + √D)/t.
    let s = &h - &k_prev;
    let disc = &s * &s + Integer::from(4) * &k * &h_prev;
    let t: Integer = &k * 2;
    if is_square_big(&disc) || t.is_zero() {
        return None;
    }
    // x = (P·y + P′)/(Q·y + Q′) with y = (s + √D)/t:
    //   numerator   (P·s + P′·t) + P·√D = A + B√D
    //   denominator (Q·s + Q′·t) + Q·√D = C + E√D
    let (pp, pp_prev, qq, qq_prev) = convergent_pair(pre);
    let a = &pp * &s + &pp_prev * &t;
    let b = pp;
    let c = &qq * &s + &qq_prev * &t;
    let e = qq;
    // Rationalise: (A + B√D)(C − E√D) / (C² − E²D).
    let mut alpha = &a * &c - &b * &e * &disc;
    let mut beta = &b * &c - &a * &e;
    let mut gamma = &c * &c - &e * &e * &disc;
    if gamma.is_zero() || beta.is_zero() {
        return None;
    }
    // Fold β into the radical: (α + β√D)/γ = (±α + √(β²D))/(±γ).
    if beta.is_negative() {
        alpha = -alpha;
        gamma = -gamma;
        beta = -beta;
    }
    let mut d = &beta * &beta * &disc;
    // Reduce: strip every g with g | α, g | γ, g² | d.  Up to 0.39 this
    // factored gcd(α, γ), a number of the size of the convergents: the
    // 116-term period of √89134 took 4 s, 362 terms (√6688276) beyond a
    // minute.  A common factor `c = gcd(α, γ, d)` is stripped whole when
    // `c² | d` (the rule for the surds of `√D`, where γ divides out
    // completely), else its part `gcd(c, d/c)` when that one's square
    // divides `d`, else the primes a bounded factorisation of `c` finds.
    let strip = |alpha: &mut Integer, gamma: &mut Integer, d: &mut Integer, c: &Integer| {
        *alpha /= c;
        *gamma /= c;
        *d /= c * c;
    };
    loop {
        let c = alpha.gcd(&gamma).gcd(&d);
        if c.is_one() {
            break;
        }
        if (&d % (&c * &c)).is_zero() {
            strip(&mut alpha, &mut gamma, &mut d, &c);
            continue;
        }
        let part = c.gcd(&(&d / &c));
        if !part.is_one() && (&d % (&part * &part)).is_zero() {
            strip(&mut alpha, &mut gamma, &mut d, &part);
            continue;
        }
        let mut stripped = false;
        for (prime, _) in factorint_bounded(&c, 64).0 {
            let square = &prime * &prime;
            while (&alpha % &prime).is_zero()
                && (&gamma % &prime).is_zero()
                && (&d % &square).is_zero()
            {
                strip(&mut alpha, &mut gamma, &mut d, &prime);
                stripped = true;
            }
        }
        if !stripped {
            break;
        }
    }
    Some(QuadraticSurd {
        p: alpha,
        q: gamma,
        d,
    })
}

/// `(hₙ, hₙ₋₁, kₙ, kₙ₋₁)` — the last two convergent numerators and
/// denominators of `terms`, starting from `h₋₁/k₋₁ = 1/0`,
/// `h₋₂/k₋₂ = 0/1`.  For the empty list this is `(1, 0, 0, 1)`.
fn convergent_pair(terms: &[Integer]) -> (Integer, Integer, Integer, Integer) {
    let (mut h_prev, mut h) = (Integer::zero(), Integer::one());
    let (mut k_prev, mut k) = (Integer::one(), Integer::zero());
    for a in terms {
        let h_next = a * &h + &h_prev;
        let k_next = a * &k + &k_prev;
        h_prev = std::mem::replace(&mut h, h_next);
        k_prev = std::mem::replace(&mut k, k_next);
    }
    (h, h_prev, k, k_prev)
}

/// [`continued_fraction_reduce_periodic`] as a symbolic expression
/// `(p + √d)/q` in `ctx`, which canonicalises it (`√8/2` becomes `√2`).
///
/// # Examples
///
/// ```
/// use symplex::prelude::*;
/// use symplex::ntheory::continued_fraction_reduce_periodic_ex;
/// use symplex::num::Integer;
///
/// let ctx = Context::new();
/// let cf = |v: &[i64]| -> Vec<Integer> { v.iter().map(|&t| Integer::from(t)).collect() };
/// let sqrt2 = continued_fraction_reduce_periodic_ex(&ctx, &cf(&[1]), &cf(&[2])).unwrap();
/// assert_eq!(sqrt2, ctx.int(2).sqrt());
/// let phi = continued_fraction_reduce_periodic_ex(&ctx, &[], &cf(&[1])).unwrap();
/// assert!((phi.eval_f64().unwrap() - 1.618033988749895).abs() < 1e-12);
/// ```
pub fn continued_fraction_reduce_periodic_ex(
    ctx: &Context,
    pre: &[Integer],
    period: &[Integer],
) -> Option<Ex> {
    let QuadraticSurd { p, q, d } = continued_fraction_reduce_periodic(pre, period)?;
    let radical = ctx.from_integer(d).sqrt();
    Some((ctx.from_integer(p) + radical) / ctx.from_integer(q))
}

// ═══════════════════════════════════════════════════════════════════════════
// Unit tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squarefree_parts_refine_the_bounded_factorisation() {
        let p = |s: &str| Integer::from_str_radix(s, 10).unwrap_or_default();
        let (a, b) = (bi(65_537), bi(4_194_319)); // primes > 2^16
        let (c, d) = (p("1099511627791"), p("4398046511191")); // 41- and 43-bit primes
        let big = p("633825300114223350089361919699"); // 100-bit composite
        let cases = [
            &a * &b * 12,                                 // 48-bit piece kept whole
            &a * &a * &b,                                 // p^2 q
            (&a * &b).pow(3) * 5,                         // perfect cube of a squarefree piece
            &c * &d,                                      // 84 bits: split
            &c * &c * &d * 9,                             // square factor inside 125 bits
            &big * &big * 3,                              // over the bound: cofactor big^2
            big.pow(3) * &a * &a,                         // perfect power of an unfactored base
            p("170141183460469231731687303715884105727"), // 2^127 - 1
        ];
        for n in cases {
            let (parts, cofactor) = squarefree_parts_bounded(&n, 84);
            let (mut factors, mut cofactor_ref) = factorint_bounded(&n, 84);
            // A remainder over the bound that is not a perfect power is not
            // tested for primality: a prime one (2¹²⁷ − 1) is the cofactor
            // here and a factor in `factorint_bounded`, exponent 1 either way.
            if let Some(i) = factors.iter().position(|(p, k)| *k == 1 && p.bits() > 84) {
                cofactor_ref = factors.remove(i).0;
            }
            assert_eq!(cofactor, cofactor_ref, "{n}");
            let mut expanded: Vec<(Integer, u32)> = Vec::new();
            for (i, (d, e)) in parts.iter().enumerate() {
                for (q, _) in parts.iter().skip(i + 1) {
                    assert!(d.gcd(q).is_one(), "{n}: parts {d}, {q} share a factor");
                }
                for (prime, k) in factorint(d.clone()) {
                    assert_eq!(k, 1, "{n}: part {d} is not squarefree");
                    expanded.push((prime, *e));
                }
            }
            expanded.sort();
            assert_eq!(expanded, factors, "{n}");
        }
    }

    #[test]
    fn coprime_base_refines_a_product() {
        // 12 · 18 = 2^3 · 3^3 → {2^3, 3^3} with 2 and 3 as bases.
        let mut got = coprime_base(bi(12), bi(18));
        got.sort();
        assert_eq!(got, vec![(bi(2), 3), (bi(3), 3)]);
        let mut got = coprime_base(bi(35), bi(35));
        got.sort();
        assert_eq!(got, vec![(bi(35), 2)]);
        assert_eq!(coprime_base(bi(7), bi(11)).len(), 2);
    }

    #[test]
    fn ecm_stage_2_finds_what_stage_1_misses() {
        // 1099511627791 · 4398046511191 (41- and 43-bit primes).
        let n = Integer::from(1_099_511_627_791u64) * Integer::from(4_398_046_511_191u64);
        let ring = Mont128::new(n.to_u128().unwrap_or(0));
        let stage1_only = EcmStage2::new(2_000, 2_000);
        let with_stage2 = EcmStage2::new(2_000, 100_000);
        let (mut hits1, mut hits2) = (0, 0);
        for sigma in 6..46 {
            if let Some(g) = ecm_curve_ring(&ring, &n, sigma, &stage1_only) {
                assert!((&n % &g).is_zero() && !g.is_one() && g != n);
                hits1 += 1;
            }
            if let Some(g) = ecm_curve_ring(&ring, &n, sigma, &with_stage2) {
                assert!((&n % &g).is_zero() && !g.is_one() && g != n);
                hits2 += 1;
            }
        }
        // Stage 2 only adds primes: every stage-1 hit is kept, and more.
        assert!(hits2 > hits1, "stage 1: {hits1}, stage 2: {hits2}");
    }

    /// Shorthand for Integer::from.
    fn bi(n: i64) -> Integer {
        Integer::from(n)
    }

    // ── isprime ────────────────────────────────────────────────────────
    #[test]
    fn test_isprime_small() {
        assert!(isprime(2));
        assert!(isprime(3));
        assert!(!isprime(4));
        assert!(isprime(5));
    }

    #[test]
    fn test_isprime_larger() {
        assert!(isprime(104729));
        assert!(!isprime(104730));
    }

    #[test]
    fn test_isprime_mersenne() {
        assert!(isprime(2_147_483_647)); // 2^31 − 1
    }

    #[test]
    fn test_isprime_edge() {
        assert!(!isprime(-1));
        assert!(!isprime(0));
        assert!(!isprime(1));
        assert!(isprime(2));
        assert!(!isprime(9));
    }

    // ── isprime with Integer values ────────────────────────────────────
    #[test]
    fn test_isprime_bigint_small() {
        assert!(isprime(Integer::from(2)));
        assert!(isprime(Integer::from(3)));
        assert!(!isprime(Integer::from(4)));
        assert!(isprime(Integer::from(5)));
        assert!(!isprime(Integer::from(0)));
        assert!(!isprime(Integer::from(-7)));
    }

    #[test]
    fn test_isprime_bigint_mersenne_m31() {
        let m31 = Integer::from(2_147_483_647i64);
        assert!(isprime(m31));
    }

    #[test]
    fn test_isprime_bigint_mersenne_m61() {
        let m61 = Integer::from(2u64.pow(61) - 1);
        assert!(isprime(m61));
    }

    #[test]
    fn test_isprime_bigint_large_composite() {
        let m31 = Integer::from(2_147_483_647i64);
        let other = Integer::from(2_147_483_659i64);
        let product = &m31 * &other;
        assert!(!isprime(product));
    }

    #[test]
    fn test_isprime_bigint_carmichael() {
        for &c in &[561i64, 1105, 1729, 2465, 2821, 6601, 8911] {
            assert!(
                !isprime(Integer::from(c)),
                "Carmichael number {c} should not be prime"
            );
        }
    }

    // ── factorint ─────────────────────────────────────────────────────
    #[test]
    fn test_factorint_60() {
        assert_eq!(factorint(60), vec![(bi(2), 2), (bi(3), 1), (bi(5), 1)]);
    }

    #[test]
    fn test_factorint_1() {
        assert_eq!(factorint(1), vec![]);
    }

    #[test]
    fn test_factorint_prime() {
        assert_eq!(factorint(97), vec![(bi(97), 1)]);
    }

    #[test]
    fn test_factorint_power_of_two() {
        assert_eq!(factorint(1024), vec![(bi(2), 10)]);
    }

    #[test]
    fn test_factorint_negative() {
        assert_eq!(factorint(-60), vec![(bi(2), 2), (bi(3), 1), (bi(5), 1)]);
    }

    // ── factorint with Integer input ───────────────────────────────────
    #[test]
    fn test_factorint_bigint_60() {
        let factors = factorint(Integer::from(60));
        assert_eq!(factors, vec![(bi(2), 2), (bi(3), 1), (bi(5), 1)]);
    }

    #[test]
    fn test_factorint_bigint_zero_and_one() {
        assert_eq!(factorint(Integer::from(0)), vec![]);
        assert_eq!(factorint(Integer::from(1)), vec![]);
    }

    #[test]
    fn test_factorint_bigint_negative() {
        let factors = factorint(Integer::from(-60));
        assert_eq!(factors, vec![(bi(2), 2), (bi(3), 1), (bi(5), 1)]);
    }

    #[test]
    fn test_factorint_bigint_mersenne_prime_m31() {
        let m31 = Integer::from(2_147_483_647i64);
        let factors = factorint(m31.clone());
        assert_eq!(factors, vec![(m31, 1)]);
    }

    #[test]
    fn test_factorint_bigint_m61_is_prime() {
        let m61 = Integer::from(2u64.pow(61) - 1);
        let factors = factorint(m61.clone());
        assert_eq!(factors, vec![(m61, 1)]);
    }

    #[test]
    fn test_factorint_bigint_large_power_of_two() {
        let n = Integer::from(1u64 << 40);
        let factors = factorint(n);
        assert_eq!(factors, vec![(bi(2), 40)]);
    }

    #[test]
    fn test_factorint_bigint_roundtrip() {
        for val in [60i64, 360, 2310, 100_000, 123456789, 999_999_937] {
            let n = Integer::from(val);
            let factors = factorint(n.clone());
            let mut product = Integer::one();
            for (p, e) in &factors {
                for _ in 0..*e {
                    product *= p;
                }
            }
            assert_eq!(product, n, "factorization of {val} doesn't multiply back");
        }
    }

    #[test]
    fn test_factorint_bigint_all_factors_prime() {
        for val in [60i64, 360, 2310, 100_000, 123456789] {
            let n = Integer::from(val);
            let factors = factorint(n);
            for (p, _) in &factors {
                assert!(isprime(p.clone()), "factor {p} of {val} is not prime");
            }
        }
    }

    #[test]
    fn test_factorint_bigint_beyond_f64_precision() {
        let n = Integer::from(2u64.pow(53) + 1);
        let factors = factorint(n.clone());
        let mut product = Integer::one();
        for (p, e) in &factors {
            for _ in 0..*e {
                product *= p;
            }
        }
        assert_eq!(
            product, n,
            "factorization beyond f64 precision must be exact"
        );
        for (p, _) in &factors {
            assert!(isprime(p.clone()), "factor {p} should be prime");
        }
    }

    // ── nextprime / prevprime ─────────────────────────────────────────
    #[test]
    fn test_nextprime() {
        assert_eq!(nextprime(10), bi(11));
        assert_eq!(nextprime(11), bi(13));
    }

    #[test]
    fn test_nextprime_from_negative() {
        assert_eq!(nextprime(-10), bi(2));
    }

    #[test]
    fn test_prevprime() {
        assert_eq!(prevprime(10), Some(bi(7)));
        assert_eq!(prevprime(2), None);
    }

    #[test]
    fn test_prevprime_3() {
        assert_eq!(prevprime(3), Some(bi(2)));
    }

    // ── divisors ──────────────────────────────────────────────────────
    #[test]
    fn test_divisors_12() {
        assert_eq!(
            divisors(12),
            vec![bi(1), bi(2), bi(3), bi(4), bi(6), bi(12)]
        );
    }

    #[test]
    fn test_divisors_1() {
        assert_eq!(divisors(1), vec![bi(1)]);
    }

    #[test]
    fn test_divisor_count_12() {
        assert_eq!(divisor_count(12), 6);
    }

    #[test]
    fn test_divisor_sum_12() {
        assert_eq!(divisor_sum(12), bi(28));
    }

    // ── totient ───────────────────────────────────────────────────────
    #[test]
    fn test_totient_12() {
        assert_eq!(totient(12), bi(4));
    }

    #[test]
    fn test_totient_prime() {
        assert_eq!(totient(13), bi(12));
    }

    #[test]
    fn test_totient_1() {
        assert_eq!(totient(1), bi(1));
    }

    // ── mobius ─────────────────────────────────────────────────────────
    #[test]
    fn test_mobius() {
        assert_eq!(mobius(1), 1);
        assert_eq!(mobius(6), 1); // 2·3, even number of factors
        assert_eq!(mobius(4), 0); // 2², squared factor
        assert_eq!(mobius(30), -1); // 2·3·5, odd number of factors
    }

    // ── mod_inverse ───────────────────────────────────────────────────
    #[test]
    fn test_mod_inverse() {
        assert_eq!(mod_inverse(3, 7), Some(bi(5)));
        assert_eq!(mod_inverse(2, 4), None);
    }

    #[test]
    fn test_mod_inverse_verify() {
        let inv = mod_inverse(17, 43).unwrap();
        assert_eq!((bi(17) * &inv) % bi(43), bi(1));
    }

    // ── crt ───────────────────────────────────────────────────────────
    #[test]
    fn test_crt() {
        let r: Vec<Integer> = vec![bi(2), bi(3), bi(2)];
        let m: Vec<Integer> = vec![bi(3), bi(5), bi(7)];
        assert_eq!(crt(&r, &m), Some(bi(23)));
    }

    #[test]
    fn test_crt_no_solution() {
        let r: Vec<Integer> = vec![bi(0), bi(1)];
        let m: Vec<Integer> = vec![bi(2), bi(4)];
        assert_eq!(crt(&r, &m), None);
    }

    #[test]
    fn test_crt_i64() {
        assert_eq!(crt_i64(&[2, 3, 2], &[3, 5, 7]), Some(23));
    }

    #[test]
    fn test_crt_i64_no_solution() {
        assert_eq!(crt_i64(&[0, 1], &[2, 4]), None);
    }

    // ── gcd / lcm ────────────────────────────────────────────────────
    #[test]
    fn test_gcd_lcm() {
        assert_eq!(gcd(12, 8), bi(4));
        assert_eq!(lcm(4, 6), bi(12));
    }

    // ── is_coprime ───────────────────────────────────────────────────
    #[test]
    fn test_is_coprime() {
        assert!(is_coprime(8, 15));
        assert!(!is_coprime(8, 12));
    }

    // ── mod_pow ──────────────────────────────────────────────────────
    #[test]
    fn test_mod_pow() {
        assert_eq!(mod_pow(2, 10, 1000), bi(24));
        assert_eq!(mod_pow(3, 4, 17), bi(13));
    }

    // ── is_square / isqrt ────────────────────────────────────────────
    #[test]
    fn test_is_square() {
        assert!(is_square(0));
        assert!(is_square(1));
        assert!(is_square(144));
        assert!(!is_square(145));
        assert!(!is_square(-4));
    }

    #[test]
    fn test_isqrt() {
        assert_eq!(isqrt(0), Some(bi(0)));
        assert_eq!(isqrt(9), Some(bi(3)));
        assert_eq!(isqrt(10), Some(bi(3)));
        assert_eq!(isqrt(-1i64), None);
    }

    // ── primes_up_to ─────────────────────────────────────────────────
    #[test]
    fn test_primes_up_to() {
        assert_eq!(primes_up_to(30), vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
    }

    // ── legendre_symbol ──────────────────────────────────────────────
    #[test]
    fn test_legendre_symbol() {
        assert_eq!(legendre_symbol(2, 7).unwrap(), 1);
        assert_eq!(legendre_symbol(3, 7).unwrap(), -1);
        assert_eq!(legendre_symbol(7, 7).unwrap(), 0);
    }

    // ═══════════════════════════════════════════════════════════════════
    // 0.2 additions
    // ═══════════════════════════════════════════════════════════════════

    fn big(s: &str) -> Integer {
        Integer::from_str_radix(s, 10).unwrap()
    }

    fn product_of(factors: &[(Integer, u32)]) -> Integer {
        factors.iter().map(|(p, e)| p.pow(*e)).product()
    }

    // ── factorint: rho / ECM ──────────────────────────────────────────

    #[test]
    fn factorint_2_pow_64_plus_1() {
        let n = big("18446744073709551617");
        let f = factorint(n.clone());
        assert_eq!(f, vec![(bi(274177), 1), (big("67280421310721"), 1)]);
        assert_eq!(product_of(&f), n);
    }

    #[test]
    fn factorint_10_pow_18_plus_9_is_prime() {
        // 10^18 + 9 happens to be prime; factorint must recognise that
        // quickly rather than trial-dividing to 10^9.
        let n = 1_000_000_000_000_000_009i64;
        let f = factorint(n);
        assert_eq!(f, vec![(bi(n), 1)]);
        // And neighbours that are composite:
        let f = factorint(n + 2); // 10^18 + 11
        assert_eq!(product_of(&f), bi(n + 2));
        assert!(f.iter().all(|(p, _)| isprime(p.clone())));
    }

    #[test]
    fn factorint_semiprime_of_two_32_bit_primes() {
        let p = 4_294_967_291u64; // largest prime below 2^32
        let q = 4_294_967_279u64;
        let n = Integer::from(p) * Integer::from(q);
        let f = factorint(n.clone());
        assert_eq!(f, vec![(Integer::from(q), 1), (Integer::from(p), 1)]);
    }

    #[test]
    fn factorint_30_digit_semiprime_two_15_digit_primes() {
        // 1_000_000_000_000_037 × 1_000_000_000_000_091 (both prime)
        let p = big("1000000000000037");
        let q = big("1000000000000091");
        assert!(isprime(p.clone()) && isprime(q.clone()));
        let n = &p * &q;
        let (f, elapsed) = crate::base::perf_assert::cpu_time(|| factorint(n.clone()));
        assert_eq!(f, vec![(p, 1), (q, 1)]);
        eprintln!("30-digit semiprime factored in {elapsed:?}");
    }

    /// ECM on a 39-digit input above the `u128` Montgomery range (Integer
    /// arithmetic): ~1.5 s in release, ~13 s in debug.  Run with
    /// `cargo test --release --lib factorint_2_pow_128 -- --ignored`.
    #[test]
    #[ignore = "slow in debug builds (~13 s); passes in ~1.5 s with --release"]
    fn factorint_2_pow_128_plus_1() {
        // 2^128 + 1 = 59649589127497217 × 5704689200685129054721
        let n: Integer = (Integer::one() << 128usize) + 1;
        let (f, elapsed) = crate::base::perf_assert::cpu_time(|| factorint(n.clone()));
        assert_eq!(
            f,
            vec![
                (big("59649589127497217"), 1),
                (big("5704689200685129054721"), 1)
            ]
        );
        eprintln!("2^128 + 1 factored in {elapsed:?}");
    }

    /// 20-digit factor of a 40-digit semiprime via ECM (B1 = 11 000 range):
    /// ~7 s in release.  Run with
    /// `cargo test --release --lib factorint_40_digit -- --ignored`.
    #[test]
    #[ignore = "slow (~7 s in release); ECM with 20-digit factors"]
    fn factorint_40_digit_with_20_digit_factor() {
        // p = 10^19 + 51 (prime), q = 10^20 + 39 (prime)
        let p = big("10000000000000000051");
        let q = big("100000000000000000039");
        assert!(isprime(p.clone()) && isprime(q.clone()));
        let n = &p * &q;
        let (f, elapsed) = crate::base::perf_assert::cpu_time(|| factorint(n));
        eprintln!("40-digit semiprime factored in {elapsed:?}");
        assert_eq!(f, vec![(p, 1), (q, 1)]);
    }

    #[test]
    fn factorint_prime_power_beyond_u64() {
        // 4294967291^3
        let p = Integer::from(4_294_967_291u64);
        let n = p.pow(3);
        assert_eq!(factorint(n), vec![(p, 3)]);
    }

    #[test]
    fn factorint_mixed_big() {
        // 2^70 · 3 · 1000000007 · 274177
        let n: Integer = (Integer::one() << 70usize) * 3 * 1_000_000_007i64 * 274177i64;
        let f = factorint(n.clone());
        assert_eq!(product_of(&f), n);
        assert_eq!(f[0], (bi(2), 70));
        assert!(f.iter().all(|(p, _)| isprime(p.clone())));
    }

    #[test]
    fn factorint_u64_range_exhaustive_small_random() {
        // Products of two ~30-bit primes: exercises pollard_brent_u64.
        let ps = [1_000_000_007u64, 998_244_353, 1_000_000_009, 999_999_937];
        for i in 0..ps.len() {
            for j in i..ps.len() {
                let n = ps[i] * ps[j];
                let f = factorint(Integer::from(n));
                assert_eq!(product_of(&f), Integer::from(n));
                assert!(f.iter().all(|(p, _)| isprime(p.clone())));
            }
        }
    }

    // ── isprime: BPSW range ───────────────────────────────────────────

    #[test]
    fn isprime_mersenne_127() {
        let m127: Integer = (Integer::one() << 127usize) - 1;
        assert!(isprime(m127));
    }

    #[test]
    fn isprime_large_carmichael_like_composites() {
        // 2^127 − 1 is prime, so its square and small multiples are not.
        let m127: Integer = (Integer::one() << 127usize) - 1;
        assert!(!isprime(&m127 * &m127));
        assert!(!isprime(&m127 * 3));
        // Strong pseudoprime to base 2: 2047 = 23·89 (below BPSW range but sanity).
        assert!(!isprime(2047));
        // A large composite: (2^89 − 1)(2^107 − 1), both Mersenne primes.
        let a: Integer = (Integer::one() << 89usize) - 1;
        let b: Integer = (Integer::one() << 107usize) - 1;
        assert!(isprime(a.clone()) && isprime(b.clone()));
        assert!(!isprime(&a * &b));
    }

    #[test]
    fn isprime_large_known_primes() {
        // 10^30 + 57 is prime (first prime after 10^30).
        assert!(isprime(big("1000000000000000000000000000057")));
        assert!(!isprime(big("1000000000000000000000000000056")));
        // Known 40-digit prime: 2^131 − 1 is composite; 2^127−1 tested above.
        // Next prime after 10^40 is 10^40 + 121.
        assert!(isprime(big("10000000000000000000000000000000000000121")));
    }

    #[test]
    fn is_probable_prime_agrees_with_isprime() {
        for n in [2i64, 3, 97, 561, 1105, 104729, 1_000_000_007] {
            assert_eq!(is_probable_prime(n, 10), isprime(n), "{n}");
        }
        let m127: Integer = (Integer::one() << 127usize) - 1;
        assert!(is_probable_prime(m127.clone(), 8));
        assert!(!is_probable_prime(&m127 * 7, 8));
    }

    #[test]
    fn strong_lucas_rejects_strong_base2_pseudoprimes() {
        // Strong pseudoprimes base 2 above 2^64 do not fit, so check the
        // Lucas component directly on known spsp(2) values.
        for &n in &[2047u64, 3277, 4033, 4681, 8321, 15841, 29341, 42799, 49141] {
            let nb = Integer::from(n);
            assert!(strong_fermat_big(&nb, &Integer::from(2)), "{n} is spsp(2)");
            assert!(!strong_lucas_big(&nb), "{n} must fail strong Lucas");
        }
        for &p in &[101u64, 1_000_003, 2_147_483_647] {
            assert!(strong_lucas_big(&Integer::from(p)), "{p} is prime");
        }
    }

    // ── prime counting / n-th prime / ranges ──────────────────────────

    #[test]
    fn primepi_known_values() {
        assert_eq!(primepi(1), Some(0));
        assert_eq!(primepi(2), Some(1));
        assert_eq!(primepi(10), Some(4));
        assert_eq!(primepi(1000), Some(168));
        assert_eq!(primepi(10_000), Some(1229));
        assert_eq!(primepi(100_000), Some(9592));
        assert_eq!(primepi(1_000_000), Some(78_498));
        assert_eq!(primepi(10_000_000), Some(664_579));
    }

    #[test]
    fn primepi_matches_sieve_for_small_n() {
        let ps = primes_up_to(2000);
        for n in 0..=2000i64 {
            let expected = ps.iter().filter(|&&p| p <= n).count() as u64;
            assert_eq!(primepi(n), Some(expected), "π({n})");
        }
    }

    #[test]
    fn nth_prime_known_values() {
        assert_eq!(prime(1), Some(bi(2)));
        assert_eq!(prime(2), Some(bi(3)));
        assert_eq!(prime(6), Some(bi(13)));
        assert_eq!(prime(25), Some(bi(97)));
        assert_eq!(prime(1000), Some(bi(7919)));
        assert_eq!(prime(100_000), Some(bi(1_299_709)));
        assert_eq!(prime(0), None);
    }

    #[test]
    fn primerange_segmented_and_iterative() {
        let small: Vec<i64> = primerange(0, 30)
            .iter()
            .map(|p| p.try_into().unwrap())
            .collect();
        assert_eq!(small, vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
        // Segment far from zero.
        let seg = primerange(1_000_000, 1_000_100);
        assert_eq!(seg.len(), 6);
        assert_eq!(seg[0], bi(1_000_003));
        // Huge numbers → nextprime iteration.
        let start = big("1000000000000000000000000000000");
        let end = &start + 200;
        let big_ps = primerange(start.clone(), end);
        assert_eq!(big_ps[0], &start + 57);
        assert!(big_ps.iter().all(|p| isprime(p.clone())));
    }

    #[test]
    fn primes_up_to_matches_primepi() {
        assert_eq!(
            primes_up_to(100_000).len() as u64,
            primepi(100_000).unwrap()
        );
    }

    // ── divisor functions ─────────────────────────────────────────────

    #[test]
    fn divisor_sigma_values() {
        assert_eq!(divisor_sigma(1, 0), bi(1));
        assert_eq!(divisor_sigma(12, 0), bi(6));
        assert_eq!(divisor_sigma(12, 1), bi(28));
        assert_eq!(divisor_sigma(12, 2), bi(210));
        assert_eq!(divisor_sigma(0, 1), bi(0));
        // σ₁ matches divisor_sum for a range.
        for n in 1..200i64 {
            assert_eq!(divisor_sigma(n, 1), divisor_sum(n));
            assert_eq!(divisor_sigma(n, 0), bi(divisor_count(n) as i64));
        }
    }

    #[test]
    fn perfect_abundant_deficient_classification() {
        let perfect: Vec<i64> = (1..10_000).filter(|&n| is_perfect(n)).collect();
        assert_eq!(perfect, vec![6, 28, 496, 8128]);
        assert!(is_abundant(12) && is_abundant(945)); // 945 first odd abundant
        assert!(is_deficient(1) && is_deficient(7) && is_deficient(16));
        let abundant_below_50: Vec<i64> = (1..50).filter(|&n| is_abundant(n)).collect();
        assert_eq!(abundant_below_50, vec![12, 18, 20, 24, 30, 36, 40, 42, 48]);
    }

    #[test]
    fn carmichael_lambda_oeis_a002322() {
        let expected = [
            1i64, 1, 2, 2, 4, 2, 6, 2, 6, 4, 10, 2, 12, 6, 4, 4, 16, 6, 18, 4, 6, 10, 22, 2, 20,
            12, 18, 6, 28, 4,
        ];
        for (i, &e) in expected.iter().enumerate() {
            assert_eq!(carmichael_lambda(i as i64 + 1), bi(e), "λ({})", i + 1);
        }
    }

    #[test]
    fn perfect_power_detection() {
        assert_eq!(perfect_power(64), Some((bi(2), 6)));
        assert_eq!(perfect_power(1024), Some((bi(2), 10)));
        assert_eq!(perfect_power(36), Some((bi(6), 2)));
        assert_eq!(perfect_power(216), Some((bi(6), 3)));
        assert_eq!(perfect_power(-8), Some((bi(-2), 3)));
        assert_eq!(perfect_power(-4), None);
        assert_eq!(perfect_power(1), None);
        assert_eq!(perfect_power(0), None);
        assert_eq!(perfect_power(10), None);
        let big_pow = Integer::from(1_000_000_007u64).pow(5);
        assert_eq!(perfect_power(big_pow), Some((bi(1_000_000_007), 5)));
        assert!(is_perfect_power(3u64.pow(20)));
        assert!(!is_perfect_power(3u64.pow(20) + 1));
    }

    #[test]
    fn mersenne_prime_exponents() {
        let known = [2i64, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127];
        for p in 2..=130i64 {
            assert_eq!(is_mersenne_prime(p), known.contains(&p), "p = {p}");
        }
        assert!(is_mersenne_prime(521));
        assert!(!is_mersenne_prime(-3));
    }

    // ── quadratic residues ────────────────────────────────────────────

    #[test]
    fn jacobi_and_kronecker() {
        assert_eq!(jacobi_symbol(1001, 9907).unwrap(), -1);
        assert_eq!(jacobi_symbol(19, 45).unwrap(), 1);
        assert_eq!(jacobi_symbol(8, 21).unwrap(), -1);
        assert_eq!(jacobi_symbol(5, 21).unwrap(), 1);
        assert_eq!(jacobi_symbol(0, 21).unwrap(), 0);
        assert!(jacobi_symbol(1, 10).is_err());
        assert!(jacobi_symbol(1, -3).is_err());
        // Jacobi agrees with Legendre for primes.
        for p in [3i64, 5, 7, 11, 13, 17, 19, 23] {
            for a in -10..30i64 {
                assert_eq!(
                    jacobi_symbol(a, p).unwrap(),
                    legendre_symbol(a, p).unwrap(),
                    "({a}/{p})"
                );
                assert_eq!(kronecker_symbol(a, p), legendre_symbol(a, p).unwrap());
            }
        }
        // Kronecker at 2, −1, 0.
        assert_eq!(kronecker_symbol(1, 2), 1);
        assert_eq!(kronecker_symbol(7, 2), 1);
        assert_eq!(kronecker_symbol(3, 2), -1);
        assert_eq!(kronecker_symbol(4, 2), 0);
        assert_eq!(kronecker_symbol(-3, -1), -1);
        assert_eq!(kronecker_symbol(3, -1), 1);
        assert_eq!(kronecker_symbol(1, 0), 1);
        assert_eq!(kronecker_symbol(2, 0), 0);
        // Multiplicativity in the bottom argument: (a/mn) = (a/m)(a/n).
        for a in -7..8i64 {
            assert_eq!(
                kronecker_symbol(a, 12),
                kronecker_symbol(a, 4) * kronecker_symbol(a, 3)
            );
        }
    }

    #[test]
    fn sqrt_mod_primes_brute_force_check() {
        for p in [3i64, 5, 7, 11, 13, 17, 41, 97, 101, 113, 193, 257, 65537] {
            for a in 0..p.min(60) {
                let r = sqrt_mod(a, p);
                let exists = (0..p).any(|x| (x * x) % p == a);
                assert_eq!(r.is_some(), exists, "a={a} p={p}");
                if let Some(r) = r {
                    let r: i64 = r.try_into().unwrap();
                    assert_eq!((r * r) % p, a);
                }
                assert_eq!(is_quad_residue(a, p), exists);
            }
        }
    }

    #[test]
    fn sqrt_mod_all_composite_brute_force_check() {
        for n in [
            1i64, 2, 4, 8, 9, 12, 15, 16, 27, 36, 45, 64, 72, 100, 105, 128, 225, 4096, 8192,
        ] {
            for a in 0..n.min(40) {
                let roots = sqrt_mod_all(a, n);
                let expected: Vec<Integer> =
                    (0..n).filter(|x| (x * x) % n == a % n).map(bi).collect();
                assert_eq!(roots, expected, "a={a} n={n}");
            }
        }
    }

    #[test]
    fn sqrt_mod_large_prime_and_prime_power() {
        let p = big("1000000000000000000000000000057");
        let a = Integer::from(123456789u64);
        let a2 = (&a * &a) % &p;
        let r = sqrt_mod(a2.clone(), p.clone()).unwrap();
        assert_eq!((&r * &r) % &p, a2);
        // 7^10 modulus, a = 3^2 · 7^4 → roots exist
        let n = Integer::from(7).pow(10);
        let a = Integer::from(9) * Integer::from(7).pow(4);
        let roots = sqrt_mod_all(a.clone(), n.clone());
        assert!(!roots.is_empty());
        for r in &roots {
            assert_eq!((r * r) % &n, a);
        }
        // 2^20, a = 17 ≡ 1 mod 8 → 4 roots
        let n = Integer::one() << 20usize;
        let roots = sqrt_mod_all(17, n.clone());
        assert_eq!(roots.len(), 4);
        for r in &roots {
            assert_eq!((r * r) % &n, bi(17));
        }
    }

    // ── orders, primitive roots, discrete logs ────────────────────────

    #[test]
    fn n_order_values() {
        assert_eq!(n_order(2, 7), Some(bi(3)));
        assert_eq!(n_order(3, 7), Some(bi(6)));
        assert_eq!(n_order(1, 7), Some(bi(1)));
        assert_eq!(n_order(2, 8), None);
        assert_eq!(n_order(5, 1), Some(bi(1)));
        assert_eq!(n_order(10, 561), multiplicative_order(10, 561));
        // Order divides λ(n).
        for n in 2..60i64 {
            for a in 1..n {
                if gcd(a, n).is_one() {
                    let ord = n_order(a, n).unwrap();
                    assert!((carmichael_lambda(n) % &ord).is_zero());
                    assert_eq!(mod_pow(a, ord, n), bi(1));
                }
            }
        }
    }

    #[test]
    fn primitive_roots_oeis_a001918() {
        // Smallest primitive root of the n-th prime (n ≥ 2): 2,2,3,2,2,3,2,5,2,3,2,6,3,5,2,2,2,2,7,5,3,2,3,5
        let primes = [
            3i64, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
            89, 97,
        ];
        let expected = [
            2i64, 2, 3, 2, 2, 3, 2, 5, 2, 3, 2, 6, 3, 5, 2, 2, 2, 2, 7, 5, 3, 2, 3, 5,
        ];
        for (p, g) in primes.iter().zip(expected.iter()) {
            assert_eq!(primitive_root(*p), Some(bi(*g)), "p = {p}");
            assert!(is_primitive_root(*g, *p));
        }
        assert_eq!(primitive_root(1), Some(bi(0)));
        assert_eq!(primitive_root(2), Some(bi(1)));
        assert_eq!(primitive_root(4), Some(bi(3)));
        assert_eq!(primitive_root(9), Some(bi(2)));
        assert_eq!(primitive_root(18), Some(bi(5)));
        assert_eq!(primitive_root(8), None);
        assert_eq!(primitive_root(15), None);
        assert_eq!(primitive_root(0), None);
        assert!(!is_primitive_root(2, 15));
    }

    #[test]
    fn discrete_log_brute_force_check() {
        for n in [7i64, 11, 13, 17, 25, 27, 31, 49, 97, 101, 128, 255, 1009] {
            for a in 2..n.min(12) {
                if !gcd(a, n).is_one() {
                    continue;
                }
                for x in 0..20i64 {
                    let b = mod_pow(a, x, n);
                    let got = discrete_log(a, b.clone(), n).expect("solution exists");
                    assert_eq!(mod_pow(a, got.clone(), n), b, "a={a} b={b} n={n}");
                    // Smallest solution: no smaller y works.
                    let got_i: i64 = got.try_into().unwrap();
                    assert!(
                        (0..got_i).all(|y| mod_pow(a, y, n) != b),
                        "a={a} n={n}: {got_i} is not minimal"
                    );
                }
            }
        }
    }

    #[test]
    fn discrete_log_pohlig_hellman_large() {
        // Smooth group order: p = 7 · 2^26 + 1 (an NTT prime).
        let p = 469_762_049i64;
        assert!(isprime(p));
        let g = primitive_root(p).unwrap();
        let x = bi(123_456_789);
        let b = mod_pow(g.clone(), x.clone(), p);
        assert_eq!(discrete_log(g, b, p), Some(x));
        // Non-smooth: p = 1_000_000_007, order = p − 1 = 2 · 500000003
        let p = 1_000_000_007i64;
        let g = primitive_root(p).unwrap();
        let x = bi(987_654_321);
        let b = mod_pow(g.clone(), x.clone(), p);
        assert_eq!(discrete_log(g, b, p), Some(x));
    }

    #[test]
    fn discrete_log_no_solution_and_non_coprime() {
        assert_eq!(discrete_log(2, 3, 7), None); // 2 has order 3
        assert_eq!(discrete_log(4, 2, 8), None); // 4^x ∈ {1, 4, 0}
        assert_eq!(discrete_log(2, 4, 8), Some(bi(2)));
        assert_eq!(discrete_log(3, 1, 7), Some(bi(0)));
    }

    // ── digits, palindromes, continued fractions ──────────────────────

    #[test]
    fn digits_and_palindromes() {
        assert_eq!(digits(0, 10).unwrap(), vec![0]);
        assert_eq!(digits(1234, 10).unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(digits(255, 2).unwrap(), vec![1; 8]);
        assert_eq!(digits(-255, 16).unwrap(), vec![15, 15]);
        assert!(digits(5, 0).is_err());
        assert!(is_palindromic(0, 10));
        assert!(is_palindromic(1221, 10));
        assert!(is_palindromic(585, 2)); // 1001001001
        assert!(!is_palindromic(10, 10));
        assert!(!is_palindromic(10, 1));
    }

    #[test]
    fn continued_fraction_roundtrip_via_convergents() {
        for (p, q) in [
            (415i64, 93i64),
            (-7, 3),
            (1, 1),
            (0, 1),
            (355, 113),
            (-1, 7),
            (100, 3),
        ] {
            let r = Rational::from_parts(bi(p), bi(q));
            let cf = continued_fraction(&r);
            let conv = continued_fraction_convergents(&cf);
            assert_eq!(*conv.last().unwrap(), r, "{p}/{q}: {cf:?}");
            // Canonical: last term > 1 unless the expansion has length 1.
            if cf.len() > 1 {
                assert!(*cf.last().unwrap() > Integer::one());
            }
        }
    }

    #[test]
    fn continued_fraction_periodic_known() {
        let cf = |d: i64| {
            let cf = continued_fraction_periodic(d).unwrap();
            let hi: Vec<i64> = cf
                .pre_period
                .iter()
                .map(|t| t.try_into().unwrap())
                .collect();
            let pi: Vec<i64> = cf.period.iter().map(|t| t.try_into().unwrap()).collect();
            (hi, pi)
        };
        assert_eq!(cf(2), (vec![1], vec![2]));
        assert_eq!(cf(3), (vec![1], vec![1, 2]));
        assert_eq!(cf(5), (vec![2], vec![4]));
        assert_eq!(cf(7), (vec![2], vec![1, 1, 1, 4]));
        assert_eq!(cf(13), (vec![3], vec![1, 1, 1, 1, 6]));
        assert_eq!(cf(61), (vec![7], vec![1, 4, 3, 1, 2, 2, 1, 3, 4, 1, 14]));
        assert_eq!(cf(16), (vec![4], vec![]));
        assert_eq!(cf(0), (vec![0], vec![]));
        assert!(continued_fraction_periodic(-2).is_none());
    }

    #[test]
    fn egyptian_fraction_greedy() {
        let to_i =
            |v: Vec<Integer>| -> Vec<i64> { v.iter().map(|t| t.try_into().unwrap()).collect() };
        assert_eq!(
            to_i(egyptian_fraction(&Rational::from_parts(bi(4), bi(13))).unwrap()),
            vec![4, 18, 468]
        );
        let e = egyptian_fraction(&Rational::from_parts(bi(5), bi(121))).unwrap();
        assert_eq!(e.len(), 5);
        assert_eq!(e[0], bi(25));
        assert_eq!(e[1], bi(757));
        assert_eq!(e[2], bi(763309));
        assert_eq!(e[3], bi(873960180913));
        assert_eq!(e[4], big("1527612795642093418846225"));
        assert_eq!(
            to_i(egyptian_fraction(&Rational::from_parts(bi(1), bi(1))).unwrap()),
            vec![1]
        );
        assert_eq!(
            to_i(egyptian_fraction(&Rational::from_parts(bi(3), bi(4))).unwrap()),
            vec![2, 4]
        );
        assert!(egyptian_fraction(&Rational::from_parts(bi(0), bi(1))).is_none());
        assert!(egyptian_fraction(&Rational::from_parts(bi(-1), bi(2))).is_none());
        // Sum check.
        let r = Rational::from_parts(bi(7), bi(15));
        let sum: Q = egyptian_fraction(&r)
            .unwrap()
            .iter()
            .map(|d| Rational::from_parts(Integer::one(), d.clone()))
            .sum();
        assert_eq!(sum, r);
    }

    // ── sequences ─────────────────────────────────────────────────────

    #[test]
    fn fibonacci_and_lucas_values() {
        let fibs = [0i64, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144];
        for (i, &f) in fibs.iter().enumerate() {
            assert_eq!(fibonacci(i as i64), bi(f), "F({i})");
        }
        assert_eq!(fibonacci(-1), bi(1));
        assert_eq!(fibonacci(-2), bi(-1));
        assert_eq!(fibonacci(-8), bi(-21));
        assert_eq!(fibonacci(-9), bi(34));
        assert_eq!(fibonacci(100), big("354224848179261915075"));
        assert_eq!(fibonacci(300).to_string().len(), 63);
        let lucas_vals = [2i64, 1, 3, 4, 7, 11, 18, 29, 47, 76, 123];
        for (i, &l) in lucas_vals.iter().enumerate() {
            assert_eq!(lucas(i as i64), bi(l), "L({i})");
        }
        assert_eq!(lucas(-1), bi(-1));
        assert_eq!(lucas(-2), bi(3));
        assert_eq!(lucas(-3), bi(-4));
        // Identity: L_n = F_{n−1} + F_{n+1}
        for n in 1..40i64 {
            assert_eq!(lucas(n), fibonacci(n - 1) + fibonacci(n + 1));
        }
    }

    #[test]
    fn bernoulli_euler_harmonic_values() {
        let r = |p: i64, q: i64| Rational::from_parts(bi(p), bi(q));
        assert_eq!(bernoulli(0), Some(r(1, 1)));
        assert_eq!(bernoulli(1), Some(r(1, 2)));
        assert_eq!(bernoulli(2), Some(r(1, 6)));
        assert_eq!(bernoulli(4), Some(r(-1, 30)));
        assert_eq!(bernoulli(6), Some(r(1, 42)));
        assert_eq!(bernoulli(8), Some(r(-1, 30)));
        assert_eq!(bernoulli(10), Some(r(5, 66)));
        assert_eq!(bernoulli(12), Some(r(-691, 2730)));
        assert_eq!(bernoulli(20), Some(r(-174611, 330)));
        assert_eq!(bernoulli(-1), None);
        // Euler numbers A000364 (with signs): 1, −1, 5, −61, 1385, −50521, 2702765
        let euler = [1i64, -1, 5, -61, 1385, -50521, 2_702_765, -199_360_981];
        for (i, &e) in euler.iter().enumerate() {
            assert_eq!(euler_number(2 * i as i64), Some(bi(e)), "E({})", 2 * i);
        }
        assert_eq!(euler_number(5), Some(bi(0)));
        assert_eq!(euler_number(-2), None);
        assert_eq!(harmonic(1), Some(r(1, 1)));
        assert_eq!(harmonic(2), Some(r(3, 2)));
        assert_eq!(harmonic(3), Some(r(11, 6)));
        assert_eq!(harmonic(10), Some(r(7381, 2520)));
        assert_eq!(harmonic(-1), None);
    }

    #[test]
    fn gcdex_bezout() {
        for (a, b) in [(240i64, 46i64), (0, 5), (5, 0), (-12, 18), (17, 31), (0, 0)] {
            let g = gcdex(a, b);
            assert_eq!(g.gcd, gcd(a, b));
            assert_eq!(bi(a) * &g.x + bi(b) * &g.y, g.gcd);
        }
    }

    /// `gcdex` delegates to `num_integer`; the Bézout coefficients it
    /// returns must be exactly those of the crate's own `extended_gcd_big`
    /// (same recurrence, same `gcd ≥ 0` normalisation), including the
    /// sign choices for negative and zero inputs.
    #[test]
    fn gcdex_matches_internal_extended_gcd() {
        for a in -40i64..=40 {
            for b in -40i64..=40 {
                let g = gcdex(a, b);
                let (g0, x0, y0) = extended_gcd_big(&bi(a), &bi(b));
                assert_eq!((g.gcd, g.x, g.y), (g0, x0, y0), "gcdex({a}, {b})");
            }
        }
    }

    #[test]
    fn iroot_values() {
        assert_eq!(iroot(1000, 3), Some(bi(10)));
        assert_eq!(iroot(1001, 3), Some(bi(10)));
        assert_eq!(iroot(999, 3), Some(bi(9)));
        assert_eq!(iroot(-8, 3), Some(bi(-2)));
        assert_eq!(iroot(-9, 3), Some(bi(-3)));
        assert_eq!(iroot(-8, 2), None);
        assert_eq!(iroot(8, 0), None);
        assert_eq!(iroot(0, 5), Some(bi(0)));
    }

    #[test]
    fn re_exported_combinatorics_reachable() {
        assert_eq!(bell(5), Some(bi(52)));
        assert_eq!(catalan(5), Some(bi(42)));
        assert_eq!(binomial(10, 3), bi(120));
        assert_eq!(derangements(4), Some(bi(9)));
        assert_eq!(npartitions(5), Some(bi(7)));
        assert_eq!(partitions(4).count(), 5);
        let _: PartitionIter = partitions(3);
    }

    // ── gcd_many / lcm_many / denominators ────────────────────────────────────────

    #[test]
    fn gcd_many_basic_and_negatives() {
        assert_eq!(gcd_many(&[bi(12), bi(18), bi(30)]), bi(6));
        assert_eq!(gcd_many(&[bi(-12), bi(18)]), bi(6));
        assert_eq!(gcd_many(&[bi(-7)]), bi(7));
        assert_eq!(gcd_many(&[bi(0), bi(0)]), bi(0));
        assert_eq!(gcd_many(&[bi(0), bi(5)]), bi(5));
        assert_eq!(gcd_many(&[bi(7), bi(11), bi(13)]), bi(1));
    }

    #[test]
    fn gcd_many_empty_is_zero() {
        assert_eq!(gcd_many(&[]), bi(0));
        assert_eq!(igcd::<i64>(&[]), bi(0));
    }

    #[test]
    fn lcm_many_basic_and_zero() {
        assert_eq!(lcm_many(&[bi(4), bi(6), bi(10)]), bi(60));
        assert_eq!(lcm_many(&[bi(-4), bi(6)]), bi(12));
        assert_eq!(lcm_many(&[bi(3), bi(0)]), bi(0));
        assert_eq!(lcm_many(&[bi(9)]), bi(9));
    }

    #[test]
    fn lcm_many_empty_is_one() {
        assert_eq!(lcm_many(&[]), bi(1));
        assert_eq!(ilcm::<i64>(&[]), bi(1));
    }

    #[test]
    fn igcd_ilcm_accept_i64_slices() {
        assert_eq!(igcd(&[12i64, 18, 30]), bi(6));
        assert_eq!(ilcm(&[2i64, 3, 4]), bi(12));
        assert_eq!(igcd(&[bi(100), bi(75)]), bi(25));
    }

    #[test]
    fn rational_lcm_of_denominators_clears() {
        let q = |n: i64, d: i64| Rational::from_parts(bi(n), bi(d));
        let v = [q(1, 3), q(1, 7), q(5, 21), q(2, 1)];
        let l = rational_lcm_of_denominators(&v);
        assert_eq!(l, bi(21));
        for r in &v {
            assert!((r * Rational::from(l.clone())).is_integer());
        }
        assert_eq!(rational_lcm_of_denominators(&[]), bi(1));
        assert_eq!(rational_lcm_of_denominators(&[q(4, 1)]), bi(1));
    }

    /// The gcd-based reduction of `continued_fraction_reduce_periodic`
    /// leaves no prime `g` with `g | p`, `g | q`, `g² | d` — the form the
    /// full factorisation of `gcd(p, q)` gave up to 0.39 (it is unique) —
    /// on 3,000 pseudo-random expansions with small terms.
    #[test]
    fn reduce_periodic_is_fully_reduced() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |m: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % m
        };
        for _ in 0..3000 {
            let pre: Vec<Integer> = (0..next(4)).map(|_| bi(next(30) as i64 + 1)).collect();
            let period: Vec<Integer> = (0..next(6) + 1).map(|_| bi(next(30) as i64 + 1)).collect();
            let Some(s) = continued_fraction_reduce_periodic(&pre, &period) else {
                continue;
            };
            for (g, _) in factorint(s.p.gcd(&s.q)) {
                let stays = (&s.d % (&g * &g)).is_zero();
                assert!(!stays, "{pre:?} {period:?}: {s:?} keeps {g}");
            }
        }
    }
}
