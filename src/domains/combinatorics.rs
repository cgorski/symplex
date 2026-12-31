//! Combinatorial functions: factorials, binomial and multinomial
//! coefficients, Stirling, Bell and Catalan numbers, derangements, and
//! integer partitions (counting and enumeration).
//!
//! **Unified API** — every function accepts arbitrary-precision integers via
//! `impl Into<Integer>`.  Returns `Option<Integer>` where `None` means the
//! input doesn't fit in a machine-sized integer, or that the exact result
//! would have more than [`MAX_RESULT_BITS`] bits (half a gigabyte), which
//! is decided from a proven lower bound on its size — such a value cannot
//! be built in memory (up to 0.29 `stirling2(u64::MAX, 2)` aborted the
//! process on the allocation, and `catalan(2⁶³)` overflowed `2n`: a panic,
//! or `0` in a release build).  Otherwise the function returns the exact
//! result; the time it takes is that of the documented algorithm.
//!
//! At the CAS expression layer, `None` causes the node to remain in
//! unevaluated symbolic form (e.g. the user sees `stirling2(n, k)`),
//! which is the mathematically honest response when computation isn't
//! feasible.
//!
//! # Examples
//!
//! ```
//! use symplex::combinatorics::{stirling2, stirling1, multinomial, partition_count};
//! use symplex::num::Integer;
//!
//! // Stirling number of the second kind: S(4, 2) = 7
//! assert_eq!(stirling2(4, 2), Some(Integer::from(7)));
//!
//! // Stirling number of the first kind (signed): s(4, 1) = -6
//! assert_eq!(stirling1(4, 1), Some(Integer::from(-6)));
//!
//! // Multinomial coefficient: 6! / (2! * 3! * 1!) = 60
//! assert_eq!(multinomial(6, &[2, 3, 1]), Some(Integer::from(60)));
//!
//! // Number of integer partitions: p(5) = 7
//! assert_eq!(partition_count(5), Some(Integer::from(7)));
//! ```

// The integer kernels live in `base` so that every layer can use them;
// this module is their public home.
pub use crate::base::combinatorics::{binomial, factorial, multinomial};
use crate::num::Integer;

/// Largest result, in bits, that the functions of this module compute
/// (`2³²` bits, 512 MiB); beyond it they return `None`.  The test is made
/// on a lower bound of the result's size, so a `None` is never returned for
/// a value that would have fitted.
pub const MAX_RESULT_BITS: u64 = 1 << 32;

/// `log₂ n!` from below: `n! ≥ (n/e)ⁿ`.
fn log2_factorial_lower(n: u64) -> f64 {
    if n < 3 {
        return 0.0;
    }
    let nf = n as f64;
    nf * (nf / std::f64::consts::E).log2()
}

/// `log₂ S(n, k)` from below, for `1 ≤ k ≤ n`: `S(n, k) ≥ k^(n−k)` (put
/// `1, …, k` in separate blocks, then each other element in any of them).
/// Also bounds `|s(n, k)| ≥ S(n, k)` and `Bₙ ≥ S(n, k)`.
fn log2_stirling2_lower(n: u64, k: u64) -> f64 {
    if k < 2 || k > n {
        return 0.0;
    }
    (n - k) as f64 * (k as f64).log2()
}

/// Is a result whose size is at least `2^log2_lower` beyond [`MAX_RESULT_BITS`]?
fn too_large(log2_lower: f64) -> bool {
    log2_lower > MAX_RESULT_BITS as f64
}

/// The most cells `n·k` of a Stirling triangle (`S(i, j)` or `s(i, j)` for
/// `i ≤ n`, `j ≤ k`, each a big addition) that [`stirling1`] and
/// [`stirling2`] build; beyond it they return `None`.  The size guard
/// passes a small result for `k` close to `n` (`S(n, n − 2)` has about
/// `4·log₂ n` bits), whose triangle has `n` rows of `k + 1` entries: up to
/// 0.57 `stirling2(2⁴⁰, 2⁴⁰ − 2)` asked for 35 TB and aborted.
const MAX_TRIANGLE_CELLS: u64 = 1 << 32;

// ═══════════════════════════════════════════════════════════════════════════
// Stirling numbers of the second kind: S(n, k)
// ═══════════════════════════════════════════════════════════════════════════

/// Stirling number of the second kind `S(n, k)`.
///
/// Counts the number of ways to partition a set of `n` elements into
/// exactly `k` non-empty subsets.
///
/// Uses the recurrence `S(n, k) = k·S(n−1, k) + S(n−1, k−1)` with
/// base cases `S(0, 0) = 1` and `S(n, 0) = S(0, k) = 0` for `n, k > 0`.
///
/// Returns `Some(0)` for negative inputs or when `k > n`.
/// Returns `None` if the inputs don't fit in `u64`, the result would
/// exceed [`MAX_RESULT_BITS`], or the explicit sum's powers `jⁿ` would and
/// the triangle has more than 2³² cells (`k` close to a huge `n`).
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::stirling2;
/// use symplex::num::Integer;
///
/// assert_eq!(stirling2(0, 0), Some(Integer::from(1)));
/// assert_eq!(stirling2(4, 2), Some(Integer::from(7)));
/// assert_eq!(stirling2(5, 3), Some(Integer::from(25)));
/// assert_eq!(stirling2(u64::MAX, 2), None); // 2⁶³ bits
/// ```
pub fn stirling2(n: impl Into<Integer>, k: impl Into<Integer>) -> Option<Integer> {
    let n = n.into();
    let k = k.into();
    if n.is_negative() || k.is_negative() {
        return Some(Integer::zero());
    }
    let n: u64 = n.try_into().ok()?;
    let k: u64 = k.try_into().ok()?;
    if too_large(log2_stirling2_lower(n, k)) {
        return None;
    }
    stirling2_u64(n, k)
}

fn stirling2_u64(n: u64, k: u64) -> Option<Integer> {
    // Base cases
    if k > n {
        return Some(Integer::zero());
    }
    if n == 0 && k == 0 {
        return Some(Integer::one());
    }
    if k == 0 || n == 0 {
        return Some(Integer::zero());
    }

    // Fast paths (closed-form, O(1) or O(n) — work for any u64 n)
    if k == 1 || k == n {
        return Some(Integer::one());
    }
    if k == 2 {
        // S(n, 2) = 2^(n-1) - 1
        return Some((Integer::one() << (n - 1) as usize) - Integer::one());
    }
    if k == n - 1 {
        // S(n, n-1) = C(n, 2) = n*(n-1)/2
        return Some(Integer::from(n) * Integer::from(n - 1) / Integer::from(2));
    }

    // Close to the diagonal the number is small and its triangle is not.
    if let Some(v) = stirling_near_diagonal(n, n - k, false) {
        return Some(v);
    }

    // General case: S(n, k) = (1/k!)·Σⱼ (−1)^(k−j)·C(k, j)·jⁿ (DLMF
    // 26.8.6), k powers and one exact division, in the memory of the
    // result.  Up to 0.39 the triangle S(i, j), j ≤ k, was built row by
    // row: n·k big additions and a row of k values of up to the result's
    // size (`stirling2(100000, 50)` ran for minutes).  The powers `jⁿ`
    // are bounded like the result (`k` close to `n`: a small result whose
    // terms are not); beyond, the triangle, within its own bound.
    let Ok(exponent) = u32::try_from(n) else {
        return stirling2_by_rows(n, k);
    };
    if too_large(n as f64 * (k as f64).log2()) {
        return stirling2_by_rows(n, k);
    }
    let mut sum = Integer::zero();
    let mut binom = Integer::one(); // C(k, j)
    for j in 0..=k {
        if j > 0 {
            binom = binom * Integer::from(k - j + 1) / Integer::from(j);
        }
        let term = &binom * Integer::from(j).pow(exponent);
        if (k - j).is_multiple_of(2) {
            sum += term;
        } else {
            sum -= term;
        }
    }
    Some(sum / crate::base::combinatorics::factorial(k))
}

/// The largest `m = n − k` for which `S(n, n − m)` and `s(n, n − m)` come
/// from [`stirling_near_diagonal`]: a table of `2m²` entries (0.2 s at 512).
const STIRLING_DIAGONAL_MAX_M: u64 = 512;

/// `S(n, n − m)`, or `s(n, n − m)` with `first_kind`, for `1 ≤ m < n`,
/// `m ≤` [`STIRLING_DIAGONAL_MAX_M`] and `3m ≤ n`; `None` elsewhere.
///
/// A partition of `n` elements into `n − m` blocks has `j ≤ m` blocks of two
/// or more elements, and these hold `m + j` elements, so
/// `S(n, n − m) = Σⱼ C(n, m + j)·b(m + j, j)` with the associated Stirling
/// numbers `b(a, j) = j·b(a − 1, j) + (a − 1)·b(a − 2, j − 1)` (partitions
/// without singletons; Comtet, *Advanced Combinatorics*, p. 221).  For
/// cycles `d(a, j) = (a − 1)·(d(a − 1, j) + d(a − 2, j − 1))`.
fn stirling_near_diagonal(n: u64, m: u64, first_kind: bool) -> Option<Integer> {
    if m == 0 || n / 3 < m {
        return None;
    }
    let top = crate::base::cast::bounded_len(m, STIRLING_DIAGONAL_MAX_M)?;
    // Rows a − 2 and a − 1 of the table; row a holds j = 0, …, m.
    let mut before = vec![Integer::zero(); top + 1];
    let mut last = vec![Integer::zero(); top + 1];
    before[0] = Integer::one(); // a = 0; row a = 1 is zero
    let mut binom = Integer::from(n); // C(n, a)
    let mut sum = Integer::zero();
    for a in 2..=2 * m {
        binom = binom * (n - a + 1) / a;
        let mut row = vec![Integer::zero(); top + 1];
        for j in 1..=top {
            if 2 * j as u64 > a {
                break;
            }
            row[j] = if first_kind {
                (&last[j] + &before[j - 1]) * (a - 1)
            } else {
                &last[j] * j + &before[j - 1] * (a - 1)
            };
        }
        if a > m
            && let Some(entry) = usize::try_from(a - m).ok().and_then(|j| row.get(j))
        {
            sum += &binom * entry;
        }
        before = std::mem::replace(&mut last, row);
    }
    Some(if first_kind && m % 2 == 1 { -sum } else { sum })
}

/// `S(n, k)` from the triangle `S(i, j) = j·S(i−1, j) + S(i−1, j−1)`, row
/// by row (`O(n·k)` additions); `None` beyond [`MAX_TRIANGLE_CELLS`].
fn stirling2_by_rows(n: u64, k: u64) -> Option<Integer> {
    if n.checked_mul(k)? > MAX_TRIANGLE_CELLS {
        return None;
    }
    let n = usize::try_from(n).ok()?;
    let k = crate::base::cast::bounded_len(k, crate::base::cast::MAX_TERMS)?;

    let mut prev = vec![Integer::zero(); k + 1];
    prev[0] = Integer::one(); // S(0, 0) = 1

    for i in 1..=n {
        let mut curr = vec![Integer::zero(); k + 1];
        for j in 1..=k.min(i) {
            // S(i, j) = j * S(i-1, j) + S(i-1, j-1)
            curr[j] = Integer::from(j as u64) * &prev[j] + &prev[j - 1];
        }
        prev = curr;
    }

    Some(prev[k].clone())
}

// ═══════════════════════════════════════════════════════════════════════════
// Stirling numbers of the first kind: s(n, k)  (signed)
// ═══════════════════════════════════════════════════════════════════════════

/// Signed Stirling number of the first kind `s(n, k)`.
///
/// Related to the number of permutations of `n` elements with exactly
/// `k` cycles.  The unsigned Stirling number `|s(n, k)|` counts those
/// permutations; the signed version satisfies `s(n, k) = (-1)^{n-k} |s(n, k)|`.
///
/// Uses the recurrence `s(n, k) = -(n−1)·s(n−1, k) + s(n−1, k−1)` with
/// base cases `s(0, 0) = 1` and `s(n, 0) = s(0, k) = 0` for `n, k > 0`.
///
/// The signed Stirling numbers connect falling factorials to ordinary
/// powers: `x^{(n)} = Σ_k s(n, k) x^k`.
///
/// Returns `Some(0)` for negative inputs or when `k > n`.
/// Returns `None` if the inputs don't fit in `u64`, the result would
/// exceed [`MAX_RESULT_BITS`], or its triangle has more than 2³² cells
/// (`k` close to a huge `n`).
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::stirling1;
/// use symplex::num::Integer;
///
/// assert_eq!(stirling1(0, 0), Some(Integer::from(1)));
/// assert_eq!(stirling1(3, 1), Some(Integer::from(2)));
/// assert_eq!(stirling1(4, 1), Some(Integer::from(-6)));
/// assert_eq!(stirling1(u64::MAX, 1), None); // (2⁶⁴ − 2)!
/// ```
pub fn stirling1(n: impl Into<Integer>, k: impl Into<Integer>) -> Option<Integer> {
    let n = n.into();
    let k = k.into();
    if n.is_negative() || k.is_negative() {
        return Some(Integer::zero());
    }
    let n: u64 = n.try_into().ok()?;
    let k: u64 = k.try_into().ok()?;
    // |s(n, 1)| = (n − 1)!, and |s(n, k)| ≥ S(n, k).
    let lower = if k == 1 && n >= 1 {
        log2_factorial_lower(n - 1)
    } else {
        log2_stirling2_lower(n, k)
    };
    if too_large(lower) {
        return None;
    }
    stirling1_u64(n, k)
}

fn stirling1_u64(n: u64, k: u64) -> Option<Integer> {
    // Base cases
    if k > n {
        return Some(Integer::zero());
    }
    if n == 0 && k == 0 {
        return Some(Integer::one());
    }
    if k == 0 || n == 0 {
        return Some(Integer::zero());
    }

    // Fast paths (closed-form — work for any u64 n)
    if k == n {
        return Some(Integer::one());
    }
    if k == n - 1 {
        // s(n, n-1) = -C(n, 2) = -n*(n-1)/2
        return Some(-(Integer::from(n) * Integer::from(n - 1) / Integer::from(2)));
    }
    if k == 1 {
        // s(n, 1) = (-1)^{n-1} * (n-1)!, by binary splitting (up to 0.39 a
        // running product: `stirling1(10⁶, 1)` ran for minutes).
        let fact = crate::base::combinatorics::factorial(n - 1);
        if (n - 1).is_multiple_of(2) {
            return Some(fact);
        } else {
            return Some(-fact);
        }
    }

    if let Some(v) = stirling_near_diagonal(n, n - k, true) {
        return Some(v);
    }

    // The tree's top products cost about k·log₂ n times the triangle's
    // additions per row; it wins for a small k and a large n.
    let log2_n = u64::from(64 - n.leading_zeros());
    if k <= STIRLING1_PRODUCT_MAX_K && 4 * k * log2_n <= n {
        // s(n, k) is the coefficient of xᵏ in x(x − 1)⋯(x − n + 1), that is
        // of xᵏ⁻¹ in (x − 1)⋯(x − n + 1): a product tree of polynomials cut
        // at degree k − 1, the work of a few factorials.  (Up to 0.39 the
        // triangle below ran for every k: `stirling1(100000, 3)`, n·k big
        // additions, took minutes.)
        let k = k as usize;
        return Some(
            falling_product_low(1, n - 1, k - 1)
                .get(k - 1)
                .cloned()
                .unwrap_or_default(),
        );
    }

    // General case: build triangle row by row, within
    // `MAX_TRIANGLE_CELLS` (`k` close to a huge `n`: a small result).
    if n.checked_mul(k)? > MAX_TRIANGLE_CELLS {
        return None;
    }
    let n = usize::try_from(n).ok()?;
    let k = crate::base::cast::bounded_len(k, crate::base::cast::MAX_TERMS)?;

    let mut prev = vec![Integer::zero(); k + 1];
    prev[0] = Integer::one(); // s(0, 0) = 1

    for i in 1..=n {
        let mut curr = vec![Integer::zero(); k + 1];
        for j in 1..=k.min(i) {
            // s(i, j) = -(i-1) * s(i-1, j) + s(i-1, j-1)
            curr[j] = -Integer::from((i - 1) as u64) * &prev[j] + &prev[j - 1];
        }
        prev = curr;
    }

    Some(prev[k].clone())
}

/// Largest `k` for which [`stirling1`] multiplies out the falling
/// factorial (each product of the tree costs `O(k²)` multiplications, the
/// triangle `O(n·k)` additions in all).
const STIRLING1_PRODUCT_MAX_K: u64 = 64;

/// The coefficients of `x⁰, …, xᵈ` (lowest first) of `∏_{i=lo}^{hi} (x − i)`,
/// by halves (depth `log₂(hi − lo)`).
fn falling_product_low(lo: u64, hi: u64, d: usize) -> Vec<Integer> {
    const LEAF: u64 = 16;
    if hi < lo {
        return vec![Integer::one()];
    }
    if hi - lo < LEAF {
        let mut c = vec![Integer::one()];
        for i in lo..=hi {
            // c · (x − i), cut at degree d
            let mut next = vec![Integer::zero(); (c.len() + 1).min(d + 1)];
            for (j, cj) in c.iter().enumerate() {
                next[j] -= cj * i;
                if j < d {
                    next[j + 1] += cj;
                }
            }
            c = next;
        }
        return c;
    }
    let mid = lo + (hi - lo) / 2;
    let a = falling_product_low(lo, mid, d);
    let b = falling_product_low(mid + 1, hi, d);
    let mut out = vec![Integer::zero(); (a.len() + b.len() - 1).min(d + 1)];
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate().take(d + 1 - i.min(d + 1)) {
            out[i + j] += ai * bj;
        }
    }
    out
}

// ═══════════════════════════════════════════════════════════════════════════
// Integer partition count: p(n)
// ═══════════════════════════════════════════════════════════════════════════

/// Number of integer partitions of `n`.
///
/// An integer partition of `n` is a way to write `n` as a sum of positive
/// integers (order doesn't matter).  For example, `p(5) = 7` because
/// 5 = 5 = 4+1 = 3+2 = 3+1+1 = 2+2+1 = 2+1+1+1 = 1+1+1+1+1.
///
/// Uses Euler's pentagonal number theorem recurrence:
/// `p(n) = Σ_{k≠0} (-1)^{k+1} p(n − k(3k−1)/2)`
/// with `p(0) = 1` and `p(n) = 0` for `n < 0`.
///
/// Returns `Some(0)` for negative inputs, `Some(1)` for `n = 0`.
/// Returns `None` if `n` doesn't fit in `usize`, or if the table of
/// `p(0), …, p(n)` the recurrence keeps would exceed [`MAX_RESULT_BITS`]
/// (`n` beyond about 10⁶; `p(n)` has `≈ 3.7·√n` bits).
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::partition_count;
/// use symplex::num::Integer;
///
/// assert_eq!(partition_count(0), Some(Integer::from(1)));
/// assert_eq!(partition_count(5), Some(Integer::from(7)));
/// assert_eq!(partition_count(10), Some(Integer::from(42)));
/// ```
pub fn partition_count(n: impl Into<Integer>) -> Option<Integer> {
    let n = n.into();
    if n.is_negative() {
        return Some(Integer::zero());
    }
    if n.is_zero() {
        return Some(Integer::one());
    }
    let n: usize = n.try_into().ok()?;
    // log₂ p(n) < π·√(2n/3)/ln 2 (Hardy–Ramanujan), so the table holds
    // fewer than n·(that + 1) bits; refuse when even half of that bound
    // (the table's size to within a factor of two) is too large.
    let nf = n as f64;
    let bits_pn = std::f64::consts::PI * (2.0 * nf / 3.0).sqrt() / std::f64::consts::LN_2;
    if too_large(nf * (bits_pn + 1.0) / 2.0) {
        return None;
    }
    Some(partition_count_usize(n))
}

fn partition_count_usize(n: usize) -> Integer {
    // Build table bottom-up using Euler's pentagonal recurrence.
    // p(n) = Σ_{k=1,2,3,...} (-1)^{k+1} * [p(n - g1(k)) + p(n - g2(k))]
    // where g1(k) = k*(3k-1)/2 and g2(k) = k*(3k+1)/2 are the
    // generalized pentagonal numbers.
    let mut table = vec![Integer::zero(); n + 1];
    table[0] = Integer::one();

    for i in 1..=n {
        // `g1`, `g2 ≤ i ≤ n`: k stays below √n + 1 and the products in
        // i128 whatever `n` is.
        let (done, rest) = table.split_at_mut(i);
        let entry = &mut rest[0];
        let mut k: i128 = 1;
        loop {
            let g1 = (k * (3 * k - 1) / 2) as usize;
            let g2 = (k * (3 * k + 1) / 2) as usize;

            if g1 > i {
                break;
            }

            if k % 2 == 1 {
                *entry += &done[i - g1];
                if g2 <= i {
                    *entry += &done[i - g2];
                }
            } else {
                *entry -= &done[i - g1];
                if g2 <= i {
                    *entry -= &done[i - g2];
                }
            }

            k += 1;
        }
    }

    table[n].clone()
}

/// Alias for [`partition_count`]: the number of integer partitions `p(n)`.
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::npartitions;
/// use symplex::num::Integer;
/// assert_eq!(npartitions(100), Some(Integer::from(190_569_292u64)));
/// ```
pub fn npartitions(n: impl Into<Integer>) -> Option<Integer> {
    partition_count(n)
}

// ═══════════════════════════════════════════════════════════════════════════
// Partition enumeration
// ═══════════════════════════════════════════════════════════════════════════

/// Lazy iterator over the integer partitions of `n` in reverse
/// lexicographic order (each partition is a non-increasing `Vec<u64>`).
///
/// Created by [`partitions`].  `partitions(0)` yields the single empty
/// partition.
#[derive(Debug, Clone)]
pub struct PartitionIter {
    /// Current partition (non-increasing); `None` once exhausted.
    current: Option<Vec<u64>>,
}

impl Iterator for PartitionIter {
    type Item = Vec<u64>;

    fn next(&mut self) -> Option<Vec<u64>> {
        let cur = self.current.take()?;
        // Compute the successor (Kelleher–O'Sullivan style): find the
        // rightmost part > 1, decrement it, and redistribute the remainder
        // into parts no larger than the new value.
        let mut next = cur.clone();
        // Count trailing ones.
        let ones = next.iter().rev().take_while(|&&p| p == 1).count();
        next.truncate(next.len() - ones);
        match next.pop() {
            None => {
                // cur was all ones (or empty): this was the last partition.
                self.current = None;
            }
            Some(last) => {
                let new_part = last - 1;
                let mut remainder = ones as u64 + 1; // freed by decrementing `last`
                next.push(new_part);
                while remainder >= new_part {
                    next.push(new_part);
                    remainder -= new_part;
                }
                if remainder > 0 {
                    next.push(remainder);
                }
                self.current = Some(next);
            }
        }
        Some(cur)
    }
}

/// All integer partitions of `n`, lazily, in reverse lexicographic order
/// (`[n]` first, `[1, 1, …, 1]` last).
///
/// The iterator is cheap to create; consuming all `p(n)` partitions is
/// only feasible for moderate `n` (`p(60) ≈ 10⁶`, `p(100) ≈ 1.9·10⁸`).
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::partitions;
///
/// let parts: Vec<Vec<u64>> = partitions(4).collect();
/// assert_eq!(parts, vec![vec![4], vec![3, 1], vec![2, 2], vec![2, 1, 1], vec![1, 1, 1, 1]]);
/// assert_eq!(partitions(10).count(), 42);
/// assert_eq!(partitions(0).collect::<Vec<_>>(), vec![Vec::<u64>::new()]);
/// ```
pub fn partitions(n: u64) -> PartitionIter {
    PartitionIter {
        current: Some(if n == 0 { vec![] } else { vec![n] }),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Bell, Catalan, derangements
// ═══════════════════════════════════════════════════════════════════════════

/// Bell number `Bₙ`: the number of set partitions of an `n`-element set
/// (`1, 1, 2, 5, 15, 52, 203, …`).
///
/// Computed with the Bell triangle in `O(n²)` big-integer additions.
/// Returns `Some(0)` for negative `n`; `None` if `n` doesn't fit in
/// `usize` or the result would exceed [`MAX_RESULT_BITS`].
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::bell;
/// use symplex::num::Integer;
///
/// assert_eq!(bell(0), Some(Integer::from(1)));
/// assert_eq!(bell(5), Some(Integer::from(52)));
/// assert_eq!(bell(10), Some(Integer::from(115_975)));
/// ```
pub fn bell(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    if n.is_negative() {
        return Some(Integer::zero());
    }
    let n = n.to_usize()?;
    if n == 0 {
        return Some(Integer::one());
    }
    // Bₙ ≥ S(n, k) for every k; k ≈ n/ln n nearly maximises the bound.
    let nf = n as f64;
    let k = if n >= 3 {
        (nf / nf.ln()).round().clamp(2.0, nf) as u64
    } else {
        1
    };
    if too_large(log2_stirling2_lower(n as u64, k)) {
        return None;
    }
    // Bell triangle: row[0] = last element of the previous row,
    // row[i] = row[i-1] + prev[i-1].  B_n = first element of row n.
    let mut prev = vec![Integer::one()];
    for _ in 1..=n {
        let mut row = Vec::with_capacity(prev.len() + 1);
        row.push(prev.last().cloned().unwrap_or_else(Integer::one));
        for i in 0..prev.len() {
            let next = &row[i] + &prev[i];
            row.push(next);
        }
        prev = row;
    }
    prev.first().cloned()
}

/// Catalan number `Cₙ = (2n)! / ((n+1)! n!)` (`1, 1, 2, 5, 14, 42, …`).
///
/// Returns `Some(0)` for negative `n`; `None` if `n` doesn't fit in `u64`
/// or the result would exceed [`MAX_RESULT_BITS`].
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::catalan;
/// use symplex::num::Integer;
///
/// assert_eq!(catalan(0), Some(Integer::from(1)));
/// assert_eq!(catalan(5), Some(Integer::from(42)));
/// assert_eq!(catalan(15), Some(Integer::from(9_694_845)));
/// assert_eq!(catalan(1u64 << 63), None); // about 2⁶⁴ bits
/// ```
pub fn catalan(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    if n.is_negative() {
        return Some(Integer::zero());
    }
    let n = n.to_u64()?;
    // Cₙ ≥ 4ⁿ/((2n + 1)(n + 1)); this also keeps 2n inside u64.
    let nf = n as f64;
    if too_large(2.0 * nf - ((2.0 * nf + 1.0) * (nf + 1.0)).log2()) {
        return None;
    }
    Some(binomial(2 * n, n) / Integer::from(n + 1))
}

/// Number of derangements `!n` (permutations with no fixed point):
/// `1, 0, 1, 2, 9, 44, 265, …`.
///
/// Uses the recurrence `!n = (n − 1)(!(n−1) + !(n−2))`.  Returns
/// `Some(0)` for negative `n`; `None` if `n` doesn't fit in `u64` or the
/// result would exceed [`MAX_RESULT_BITS`].
///
/// # Examples
///
/// ```
/// use symplex::combinatorics::derangements;
/// use symplex::num::Integer;
///
/// assert_eq!(derangements(0), Some(Integer::from(1)));
/// assert_eq!(derangements(1), Some(Integer::from(0)));
/// assert_eq!(derangements(4), Some(Integer::from(9)));
/// assert_eq!(derangements(10), Some(Integer::from(1_334_961)));
/// ```
pub fn derangements(n: impl Into<Integer>) -> Option<Integer> {
    let n: Integer = n.into();
    if n.is_negative() {
        return Some(Integer::zero());
    }
    let n = n.to_u64()?;
    if n == 0 {
        return Some(Integer::one());
    }
    // !n = round(n!/e) ≥ n!/3 for n ≥ 2.
    if too_large(log2_factorial_lower(n) - 2.0) {
        return None;
    }
    // !n = n·!(n−1) + (−1)ⁿ from !0 = 1: the composition of the maps
    // x ↦ i·x + (−1)ⁱ, i = 1, …, n, by binary splitting.  Up to 0.39 the
    // recurrence ran term by term, quadratic in the size of the result
    // (`derangements(200000)` ran for minutes).
    let (p, q) = derangement_maps(1, n);
    Some(p + q)
}

/// The composition `x ↦ p·x + q` of `x ↦ i·x + (−1)ⁱ` for `i = lo, …, hi`
/// (applied in that order), by halves: depth `log₂(hi − lo)`.
fn derangement_maps(lo: u64, hi: u64) -> (Integer, Integer) {
    const LEAF: u64 = 16;
    if hi - lo < LEAF {
        let (mut p, mut q) = (Integer::one(), Integer::zero());
        for i in lo..=hi {
            p *= i;
            q *= i;
            if i.is_multiple_of(2) {
                q += 1u32;
            } else {
                q -= 1u32;
            }
        }
        return (p, q);
    }
    let mid = lo + (hi - lo) / 2;
    let (p_lo, q_lo) = derangement_maps(lo, mid);
    let (p_hi, q_hi) = derangement_maps(mid + 1, hi);
    // x ↦ p_hi·(p_lo·x + q_lo) + q_hi
    (&p_hi * p_lo, p_hi * q_lo + q_hi)
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn bi(n: i64) -> Integer {
        Integer::from(n)
    }

    /// The closed forms and product trees that replaced the recurrences of
    /// 0.39 give the recurrences' values, across their thresholds.
    #[test]
    fn fast_algorithms_match_the_recurrences() {
        // Triangles of S(n, k) and s(n, k) up to n = 300.
        let size = 300usize;
        let (mut s2, mut s1) = (vec![bi(1)], vec![bi(1)]);
        for i in 1..=size {
            let (mut n2, mut n1) = (vec![bi(0); i + 1], vec![bi(0); i + 1]);
            for j in 1..=i {
                let (p2, p1) = (
                    s2.get(j).cloned().unwrap_or_default(),
                    s1.get(j).cloned().unwrap_or_default(),
                );
                n2[j] = Integer::from(j) * p2 + &s2[j - 1];
                n1[j] = -Integer::from(i - 1) * p1 + &s1[j - 1];
            }
            if i == size || i == 40 {
                for j in 0..=i {
                    let (n, k) = (i as u64, j as u64);
                    assert_eq!(stirling2(n, k), Some(n2[j].clone()), "S({n}, {k})");
                    assert_eq!(stirling1(n, k), Some(n1[j].clone()), "s({n}, {k})");
                }
            }
            (s2, s1) = (n2, n1);
        }
        assert_eq!(stirling2_by_rows(300, 77), stirling2_u64(300, 77));
        // !n = (n − 1)(!(n−1) + !(n−2))
        let (mut a, mut b) = (bi(1), bi(0));
        for n in 2..=200u64 {
            let next = Integer::from(n - 1) * (&a + &b);
            (a, b) = (b, next);
            assert_eq!(derangements(n), Some(b.clone()), "!{n}");
        }
        // multinomial = n!/∏ kᵢ!
        let f = |m: u64| crate::base::combinatorics::factorial(m);
        assert_eq!(
            multinomial(1000, &[300u64, 0, 500, 200]),
            Some(f(1000) / (f(300) * f(500) * f(200)))
        );
    }

    // ── Stirling2: known values ─────────────────────────────────────

    #[test]
    fn stirling2_base_cases() {
        assert_eq!(stirling2(0, 0), Some(bi(1)));
        assert_eq!(stirling2(1, 0), Some(bi(0)));
        assert_eq!(stirling2(0, 1), Some(bi(0)));
        assert_eq!(stirling2(1, 1), Some(bi(1)));
    }

    #[test]
    fn stirling2_known_values() {
        // OEIS A008277: S(n,k) triangle
        assert_eq!(stirling2(3, 1), Some(bi(1)));
        assert_eq!(stirling2(3, 2), Some(bi(3)));
        assert_eq!(stirling2(3, 3), Some(bi(1)));
        assert_eq!(stirling2(4, 1), Some(bi(1)));
        assert_eq!(stirling2(4, 2), Some(bi(7)));
        assert_eq!(stirling2(4, 3), Some(bi(6)));
        assert_eq!(stirling2(4, 4), Some(bi(1)));
        assert_eq!(stirling2(5, 2), Some(bi(15)));
        assert_eq!(stirling2(5, 3), Some(bi(25)));
        assert_eq!(stirling2(5, 4), Some(bi(10)));
        assert_eq!(stirling2(5, 5), Some(bi(1)));
        assert_eq!(stirling2(6, 3), Some(bi(90)));
        assert_eq!(stirling2(7, 4), Some(bi(350)));
        assert_eq!(stirling2(8, 4), Some(bi(1701)));
        assert_eq!(stirling2(10, 5), Some(bi(42525)));
    }

    #[test]
    fn stirling2_k_equals_1_always_1() {
        for n in 1..=15u64 {
            assert_eq!(stirling2(n, 1u64), Some(bi(1)), "S({n}, 1) should be 1");
        }
    }

    #[test]
    fn stirling2_k_equals_n_always_1() {
        for n in 0..=15u64 {
            assert_eq!(stirling2(n, n), Some(bi(1)), "S({n}, {n}) should be 1");
        }
    }

    #[test]
    fn stirling2_k_equals_2() {
        // S(n, 2) = 2^(n-1) - 1
        for n in 2..=12u64 {
            let expected = bi(1 << (n - 1)) - bi(1);
            assert_eq!(stirling2(n, 2u64), Some(expected), "S({n}, 2)");
        }
    }

    #[test]
    fn stirling2_k_equals_n_minus_1() {
        // S(n, n-1) = C(n, 2) = n*(n-1)/2
        for n in 2..=15u64 {
            let expected = bi((n * (n - 1) / 2) as i64);
            assert_eq!(stirling2(n, n - 1), Some(expected), "S({n}, {n}-1)");
        }
    }

    #[test]
    fn stirling2_k_greater_than_n_is_zero() {
        assert_eq!(stirling2(3, 5), Some(bi(0)));
        assert_eq!(stirling2(0, 1), Some(bi(0)));
        assert_eq!(stirling2(5, 10), Some(bi(0)));
    }

    #[test]
    fn stirling2_negative_inputs() {
        assert_eq!(stirling2(-1, 0), Some(bi(0)));
        assert_eq!(stirling2(0, -1), Some(bi(0)));
        assert_eq!(stirling2(-3, -2), Some(bi(0)));
    }

    #[test]
    fn stirling2_recurrence_identity() {
        // S(n, k) = k * S(n-1, k) + S(n-1, k-1)
        for n in 2..=10u64 {
            for k in 1..=n {
                let lhs = stirling2(n, k).unwrap();
                let rhs =
                    bi(k as i64) * stirling2(n - 1, k).unwrap() + stirling2(n - 1, k - 1).unwrap();
                assert_eq!(lhs, rhs, "recurrence failed for S({n}, {k})");
            }
        }
    }

    #[test]
    fn stirling2_row_sum_equals_bell() {
        // Σ_k S(n, k) = B(n) (Bell number)
        // Known Bell numbers: B(0)=1, B(1)=1, B(2)=2, B(3)=5, B(4)=15,
        //   B(5)=52, B(6)=203, B(7)=877, B(8)=4140
        let bells = [1i64, 1, 2, 5, 15, 52, 203, 877, 4140];
        for (n, &b) in bells.iter().enumerate() {
            let mut sum = Integer::zero();
            for k in 0..=n {
                sum += stirling2(n as u64, k as u64).unwrap();
            }
            assert_eq!(sum, bi(b), "Σ S({n}, k) should equal B({n}) = {b}");
        }
    }

    #[test]
    fn stirling2_huge_n_none() {
        // Inputs that don't fit in u64 return None
        let huge = Integer::from(u64::MAX) + Integer::one();
        assert_eq!(stirling2(huge, 2), None);
    }

    // ── Stirling1: known values ─────────────────────────────────────

    #[test]
    fn stirling1_base_cases() {
        assert_eq!(stirling1(0, 0), Some(bi(1)));
        assert_eq!(stirling1(1, 0), Some(bi(0)));
        assert_eq!(stirling1(0, 1), Some(bi(0)));
        assert_eq!(stirling1(1, 1), Some(bi(1)));
    }

    #[test]
    fn stirling1_known_values() {
        // OEIS A008275: signed Stirling numbers of the first kind
        assert_eq!(stirling1(2, 1), Some(bi(-1)));
        assert_eq!(stirling1(2, 2), Some(bi(1)));
        assert_eq!(stirling1(3, 1), Some(bi(2)));
        assert_eq!(stirling1(3, 2), Some(bi(-3)));
        assert_eq!(stirling1(3, 3), Some(bi(1)));
        assert_eq!(stirling1(4, 1), Some(bi(-6)));
        assert_eq!(stirling1(4, 2), Some(bi(11)));
        assert_eq!(stirling1(4, 3), Some(bi(-6)));
        assert_eq!(stirling1(4, 4), Some(bi(1)));
        assert_eq!(stirling1(5, 1), Some(bi(24)));
        assert_eq!(stirling1(5, 2), Some(bi(-50)));
        assert_eq!(stirling1(5, 3), Some(bi(35)));
        assert_eq!(stirling1(5, 4), Some(bi(-10)));
        assert_eq!(stirling1(5, 5), Some(bi(1)));
    }

    #[test]
    fn stirling1_k_equals_n_always_1() {
        for n in 0..=15u64 {
            assert_eq!(stirling1(n, n), Some(bi(1)), "s({n}, {n}) should be 1");
        }
    }

    #[test]
    fn stirling1_k_equals_n_minus_1() {
        // s(n, n-1) = -C(n, 2) = -n*(n-1)/2
        for n in 2..=15u64 {
            let expected = -bi((n * (n - 1) / 2) as i64);
            assert_eq!(stirling1(n, n - 1), Some(expected), "s({n}, {n}-1)");
        }
    }

    #[test]
    fn stirling1_k_equals_1() {
        // s(n, 1) = (-1)^{n-1} * (n-1)!
        // 0!=1, 1!=1, 2!=2, 3!=6, 4!=24, 5!=120, 6!=720, 7!=5040, 8!=40320
        let factorials = [1i64, 1, 2, 6, 24, 120, 720, 5040, 40320];
        for n in 1..=9u64 {
            let expected = if (n - 1) % 2 == 0 {
                bi(factorials[n as usize - 1])
            } else {
                bi(-factorials[n as usize - 1])
            };
            assert_eq!(stirling1(n, 1u64), Some(expected), "s({n}, 1)");
        }
    }

    #[test]
    fn stirling1_k_greater_than_n_is_zero() {
        assert_eq!(stirling1(3, 5), Some(bi(0)));
        assert_eq!(stirling1(0, 1), Some(bi(0)));
    }

    #[test]
    fn stirling1_negative_inputs() {
        assert_eq!(stirling1(-1, 0), Some(bi(0)));
        assert_eq!(stirling1(0, -1), Some(bi(0)));
    }

    #[test]
    fn stirling1_recurrence_identity() {
        // s(n, k) = -(n-1) * s(n-1, k) + s(n-1, k-1)
        for n in 2..=10u64 {
            for k in 1..=n {
                let lhs = stirling1(n, k).unwrap();
                let rhs = -bi((n - 1) as i64) * stirling1(n - 1, k).unwrap()
                    + stirling1(n - 1, k - 1).unwrap();
                assert_eq!(lhs, rhs, "recurrence failed for s({n}, {k})");
            }
        }
    }

    #[test]
    fn stirling1_row_sum_is_zero_for_n_ge_2() {
        // x^{(n)} evaluated at x=1: 1*0*(-1)*... = 0 for n >= 2.
        // So Σ_k s(n, k) * 1^k = 0 for n >= 2.
        for n in 2..=10u64 {
            let mut sum = Integer::zero();
            for k in 0..=n {
                sum += stirling1(n, k).unwrap();
            }
            assert_eq!(sum, bi(0), "Σ s({n}, k) should be 0");
        }
    }

    #[test]
    fn stirling1_unsigned_row_sum_is_n_factorial() {
        // Σ_k |s(n, k)| = n!
        let factorials = [1i64, 1, 2, 6, 24, 120, 720, 5040, 40320];
        for n in 0..=8u64 {
            let mut sum = Integer::zero();
            for k in 0..=n {
                let s = stirling1(n, k).unwrap();
                sum += if s.is_negative() { -s } else { s };
            }
            assert_eq!(
                sum,
                bi(factorials[n as usize]),
                "Σ |s({n}, k)| should be {n}!"
            );
        }
    }

    #[test]
    fn stirling1_huge_n_none() {
        let huge = Integer::from(u64::MAX) + Integer::one();
        assert_eq!(stirling1(huge, 2), None);
    }

    // ── Stirling orthogonality ──────────────────────────────────────

    #[test]
    fn stirling_orthogonality() {
        // Σ_j s(n, j) * S(j, k) = δ(n, k)  (Kronecker delta)
        // This is the fundamental inverse relationship.
        for n in 0..=7u64 {
            for k in 0..=7u64 {
                let mut sum = Integer::zero();
                for j in 0..=n.max(k) {
                    sum += stirling1(n, j).unwrap() * stirling2(j, k).unwrap();
                }
                let expected = if n == k { bi(1) } else { bi(0) };
                assert_eq!(
                    sum, expected,
                    "orthogonality failed: Σ_j s({n},j)*S(j,{k}) = {sum}, expected {expected}"
                );
            }
        }
    }

    // ── Multinomial: known values ───────────────────────────────────

    #[test]
    fn multinomial_basic() {
        // 6! / (2! * 3! * 1!) = 720 / 12 = 60
        assert_eq!(multinomial(6, &[2, 3, 1]), Some(bi(60)));
    }

    #[test]
    fn multinomial_reduces_to_binomial() {
        // multinomial(n, [k, n-k]) = C(n, k)
        assert_eq!(multinomial(10, &[3, 7]), Some(bi(120)));
        assert_eq!(multinomial(6, &[2, 4]), Some(bi(15)));
        assert_eq!(multinomial(20, &[10, 10]), Some(bi(184756)));
    }

    #[test]
    fn multinomial_all_ones() {
        // multinomial(n, [1, 1, ..., 1]) = n!
        assert_eq!(multinomial(4, &[1, 1, 1, 1]), Some(bi(24)));
        assert_eq!(multinomial(5, &[1, 1, 1, 1, 1]), Some(bi(120)));
    }

    #[test]
    fn multinomial_single_group() {
        // multinomial(n, [n]) = 1
        assert_eq!(multinomial(5, &[5]), Some(bi(1)));
        assert_eq!(multinomial(10, &[10]), Some(bi(1)));
    }

    #[test]
    fn multinomial_with_zeros() {
        assert_eq!(multinomial(6, &[2, 0, 3, 0, 1]), Some(bi(60)));
    }

    #[test]
    fn multinomial_sum_mismatch_returns_zero() {
        assert_eq!(multinomial(5, &[2, 2]), Some(bi(0)));
        assert_eq!(multinomial(5, &[3, 3]), Some(bi(0)));
    }

    #[test]
    fn multinomial_negative_k_returns_zero() {
        assert_eq!(multinomial(5, &[-1, 6]), Some(bi(0)));
    }

    #[test]
    fn multinomial_zero() {
        let empty: &[i64] = &[];
        assert_eq!(multinomial(0, empty), Some(bi(1)));
        assert_eq!(multinomial(0, &[0]), Some(bi(1)));
    }

    #[test]
    fn multinomial_larger() {
        // 12! / (3! * 4! * 5!) = 479001600 / (6 * 24 * 120) = 27720
        assert_eq!(multinomial(12, &[3, 4, 5]), Some(bi(27720)));
    }

    #[test]
    fn multinomial_huge_k_none() {
        let huge = Integer::from(u64::MAX) + Integer::one();
        assert_eq!(multinomial(huge.clone(), &[huge]), None);
    }

    // ── Partition count: known values ───────────────────────────────

    #[test]
    fn partition_count_small() {
        // OEIS A000041: 1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42, ...
        let expected = [1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42];
        for (n, &p) in expected.iter().enumerate() {
            assert_eq!(
                partition_count(n as u64),
                Some(bi(p)),
                "p({n}) should be {p}"
            );
        }
    }

    #[test]
    fn partition_count_medium() {
        assert_eq!(partition_count(20u64), Some(bi(627)));
        assert_eq!(partition_count(30u64), Some(bi(5604)));
        assert_eq!(partition_count(50u64), Some(bi(204226)));
    }

    #[test]
    fn partition_count_100() {
        assert_eq!(partition_count(100u64), Some(bi(190569292)));
    }

    #[test]
    fn partition_count_200() {
        assert_eq!(
            partition_count(200u64),
            Some(Integer::from_str_radix("3972999029388", 10).unwrap())
        );
    }

    #[test]
    fn partition_count_negative() {
        assert_eq!(partition_count(-1), Some(bi(0)));
        assert_eq!(partition_count(-100), Some(bi(0)));
    }

    #[test]
    fn partition_count_zero() {
        assert_eq!(partition_count(0), Some(bi(1)));
    }
}
