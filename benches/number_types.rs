//! The library's own number types against the ones they are to replace:
//! `symplex::num::Rational` against `num_rational::Ratio<BigInt>`, and
//! `symplex::num::Integer` against `num_bigint::BigInt`, for the operations
//! the hot paths use: add, multiply, compare, hash and the normalisation of a
//! new fraction.
//!
//! Each benchmark runs one operation over a fixed list of operand pairs, so
//! the time per operation is the reported time divided by the list length
//! (in the benchmark's name).  Before the timings the program prints the
//! heap allocations per operation for the same lists.
//!
//! Run with: `cargo bench --bench number_types`

use std::alloc::{GlobalAlloc, Layout, System};
use std::hash::{Hash, Hasher};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use criterion::{BenchmarkId, Criterion};
use num_bigint::{BigInt, Sign};
use num_rational::Ratio;
use num_traits::Zero;
use symplex::num::{Integer, Rational};

type Q = Ratio<BigInt>;

// ── Counting allocations ────────────────────────────────────────────────

/// The system allocator, counting allocations while `COUNTING` is set (one
/// relaxed load per allocation otherwise).
struct CountingAllocator;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

// SAFETY: every method forwards to `System` with the caller's arguments;
// the counter does not touch the memory.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the caller's contract is `System::alloc`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Heap allocations made by `f`.
fn allocations(f: impl FnOnce()) -> u64 {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.store(true, Ordering::Relaxed);
    f();
    COUNTING.store(false, Ordering::Relaxed);
    ALLOCATIONS.load(Ordering::Relaxed)
}

// ── Operands ────────────────────────────────────────────────────────────

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }

    /// A non-zero integer in `[-hi, hi]`.
    fn nonzero(&mut self, hi: u64) -> i64 {
        let v = 1 + (self.next() % hi) as i64;
        if self.next() & 1 == 0 { v } else { -v }
    }

    /// A non-zero integer of exactly `bits` bits, of either sign.
    fn big(&mut self, bits: u64) -> BigInt {
        let bytes: Vec<u8> = (0..bits.div_ceil(8)).map(|_| self.next() as u8).collect();
        let mut n = BigInt::from_bytes_le(Sign::Plus, &bytes) >> (bytes.len() as u64 * 8 - bits);
        n.set_bit(bits - 1, true);
        if self.next() & 1 == 0 { n } else { -n }
    }
}

/// One list of operand pairs, in both worlds, and as the unreduced parts
/// they were made from.
struct Operands {
    name: &'static str,
    parts: Vec<[BigInt; 4]>,
    old: Vec<(Q, Q)>,
    new: Vec<(Rational, Rational)>,
}

fn integer(n: &BigInt) -> Integer {
    Integer::from_signed_bytes_le(&n.to_signed_bytes_le())
}

fn rational(q: &Q) -> Rational {
    Rational::new(integer(q.numer()), integer(q.denom())).unwrap()
}

fn operands(
    name: &'static str,
    len: usize,
    mut pair: impl FnMut(&mut Lcg) -> [BigInt; 4],
) -> Operands {
    let mut g = Lcg(0x5eed_0000 + len as u64);
    let parts: Vec<[BigInt; 4]> = (0..len).map(|_| pair(&mut g)).collect();
    let old: Vec<(Q, Q)> = parts
        .iter()
        .map(|[a, b, c, d]| {
            (
                Ratio::new(a.clone(), b.clone()),
                Ratio::new(c.clone(), d.clone()),
            )
        })
        .collect();
    let new = old
        .iter()
        .map(|(a, b)| (rational(a), rational(b)))
        .collect();
    Operands {
        name,
        parts,
        old,
        new,
    }
}

/// The lists: the small numbers that most numbers of a computer-algebra
/// system are, word-sized parts (the end of the machine path), and long
/// ones.
fn all_operands() -> Vec<Operands> {
    let small = |g: &mut Lcg, hi: u64| BigInt::from(g.nonzero(hi));
    let one = || BigInt::from(1);
    vec![
        // Integers below 1000.
        operands("small_int", 1000, |g| {
            [small(g, 1000), one(), small(g, 1000), one()]
        }),
        // Fractions like 5/12, 7/60.
        operands("small_frac", 1000, |g| {
            [small(g, 60), small(g, 60), small(g, 60), small(g, 60)]
        }),
        // Half integers, half fractions.
        operands("small_mixed", 1000, |g| {
            if g.next() & 1 == 0 {
                [small(g, 1000), one(), small(g, 60), small(g, 60)]
            } else {
                [small(g, 60), small(g, 60), small(g, 1000), one()]
            }
        }),
        // Parts of about 30 bits: results still fit a word.
        operands("word_half", 1000, |g| {
            [
                small(g, 1 << 30),
                small(g, 1 << 30),
                small(g, 1 << 30),
                small(g, 1 << 30),
            ]
        }),
        // Parts of about 62 bits: results leave the word.
        operands("word_full", 1000, |g| {
            [
                small(g, 1 << 62),
                small(g, 1 << 62),
                small(g, 1 << 62),
                small(g, 1 << 62),
            ]
        }),
        operands("big_256", 200, |g| {
            [g.big(256), g.big(256), g.big(256), g.big(256)]
        }),
        operands("big_2048", 20, |g| {
            [g.big(2048), g.big(2048), g.big(2048), g.big(2048)]
        }),
        // A long integer and a small number: `n + 1`, `3·n`, `n/2`.
        operands("long_int_and_small", 20, |g| {
            [g.big(4096), one(), small(g, 60), small(g, 4)]
        }),
    ]
}

fn fx_hash<T: Hash>(x: &T) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    x.hash(&mut h);
    h.finish()
}

// ── The operations ──────────────────────────────────────────────────────

fn old_add(o: &Operands) {
    for (a, b) in &o.old {
        black_box(a + b);
    }
}
fn new_add(o: &Operands) {
    for (a, b) in &o.new {
        black_box(a + b);
    }
}
fn old_sub(o: &Operands) {
    for (a, b) in &o.old {
        black_box(a - b);
    }
}
fn new_sub(o: &Operands) {
    for (a, b) in &o.new {
        black_box(a - b);
    }
}
fn old_mul(o: &Operands) {
    for (a, b) in &o.old {
        black_box(a * b);
    }
}
fn new_mul(o: &Operands) {
    for (a, b) in &o.new {
        black_box(a * b);
    }
}
fn old_div(o: &Operands) {
    for (a, b) in &o.old {
        if !b.is_zero() {
            black_box(a / b);
        }
    }
}
fn new_div(o: &Operands) {
    for (a, b) in &o.new {
        if !b.is_zero() {
            black_box(a / b);
        }
    }
}
fn old_cmp(o: &Operands) {
    for (a, b) in &o.old {
        black_box(a.cmp(b));
    }
}
fn new_cmp(o: &Operands) {
    for (a, b) in &o.new {
        black_box(a.cmp(b));
    }
}
fn old_hash(o: &Operands) {
    for (a, b) in &o.old {
        black_box(fx_hash(a) ^ fx_hash(b));
    }
}
fn new_hash(o: &Operands) {
    for (a, b) in &o.new {
        black_box(fx_hash(a) ^ fx_hash(b));
    }
}
/// A fraction from its unreduced parts: the gcd and the sign.
fn old_normalise(o: &Operands) {
    for [a, b, c, d] in &o.parts {
        black_box(Ratio::new(a.clone(), b.clone()));
        black_box(Ratio::new(c.clone(), d.clone()));
    }
}
fn new_normalise(parts: &[[Integer; 4]]) {
    for [a, b, c, d] in parts {
        black_box(Rational::new(a.clone(), b.clone()).unwrap());
        black_box(Rational::new(c.clone(), d.clone()).unwrap());
    }
}
fn old_clone(o: &Operands) {
    for (a, b) in &o.old {
        black_box((a.clone(), b.clone()));
    }
}
fn new_clone(o: &Operands) {
    for (a, b) in &o.new {
        black_box((a.clone(), b.clone()));
    }
}

fn new_parts(o: &Operands) -> Vec<[Integer; 4]> {
    o.parts
        .iter()
        .map(|[a, b, c, d]| [integer(a), integer(b), integer(c), integer(d)])
        .collect()
}

/// Allocations per operation, old and new, for every list.
fn report_allocations(all: &[Operands]) {
    println!("heap allocations per operation (old / new)");
    println!(
        "{:<20} {:>11} {:>11} {:>11} {:>11} {:>13} {:>11}",
        "operands", "add", "mul", "cmp", "hash", "normalise", "clone"
    );
    for o in all {
        let per = |count: u64, ops: usize| count as f64 / ops as f64;
        let n = o.old.len();
        let parts = new_parts(o);
        println!(
            "{:<20} {:>5.2}/{:>5.2} {:>5.2}/{:>5.2} {:>5.2}/{:>5.2} {:>5.2}/{:>5.2} {:>6.2}/{:>6.2} {:>5.2}/{:>5.2}",
            o.name,
            per(allocations(|| old_add(o)), n),
            per(allocations(|| new_add(o)), n),
            per(allocations(|| old_mul(o)), n),
            per(allocations(|| new_mul(o)), n),
            per(allocations(|| old_cmp(o)), n),
            per(allocations(|| new_cmp(o)), n),
            per(allocations(|| old_hash(o)), 2 * n),
            per(allocations(|| new_hash(o)), 2 * n),
            per(allocations(|| old_normalise(o)), 2 * n),
            per(allocations(|| new_normalise(&parts)), 2 * n),
            per(allocations(|| old_clone(o)), 2 * n),
            per(allocations(|| new_clone(o)), 2 * n),
        );
    }
    println!(
        "(normalise includes the clones of its two parts; sizes: Ratio<BigInt> {} bytes, Rational {} bytes)",
        std::mem::size_of::<Q>(),
        std::mem::size_of::<Rational>()
    );
}

fn bench(c: &mut Criterion, all: &[Operands]) {
    type Old = fn(&Operands);
    let cases: [(&str, Old, Old); 6] = [
        ("add", old_add, new_add),
        ("sub", old_sub, new_sub),
        ("mul", old_mul, new_mul),
        ("div", old_div, new_div),
        ("cmp", old_cmp, new_cmp),
        ("hash", old_hash, new_hash),
    ];
    for (op, old, new) in cases {
        let mut group = c.benchmark_group(op);
        group
            .sample_size(30)
            .warm_up_time(Duration::from_millis(300))
            .measurement_time(Duration::from_millis(1500));
        for o in all {
            let id = format!("{}x{}", o.name, o.old.len());
            group.bench_with_input(BenchmarkId::new("ratio", &id), o, |b, o| b.iter(|| old(o)));
            group.bench_with_input(BenchmarkId::new("rational", &id), o, |b, o| {
                b.iter(|| new(o))
            });
        }
        group.finish();
    }
    let mut group = c.benchmark_group("normalise");
    group
        .sample_size(30)
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_millis(1500));
    for o in all {
        let id = format!("{}x{}", o.name, 2 * o.old.len());
        let parts = new_parts(o);
        group.bench_with_input(BenchmarkId::new("ratio", &id), o, |b, o| {
            b.iter(|| old_normalise(o))
        });
        group.bench_with_input(BenchmarkId::new("rational", &id), &parts, |b, p| {
            b.iter(|| new_normalise(p))
        });
    }
    group.finish();
}

/// `Integer` forwards to `BigInt`: the same operations on both, to show
/// that the wrapper costs nothing.
fn bench_integer(c: &mut Criterion) {
    let mut g = Lcg(0x1234_5678);
    let mut list = |name: &'static str, len: usize, bits: u64| {
        let old: Vec<(BigInt, BigInt)> = (0..len).map(|_| (g.big(bits), g.big(bits))).collect();
        let new: Vec<(Integer, Integer)> =
            old.iter().map(|(a, b)| (integer(a), integer(b))).collect();
        (name, old, new)
    };
    let lists = [
        list("bits_10", 1000, 10),
        list("bits_60", 1000, 60),
        list("bits_2048", 100, 2048),
    ];
    let mut group = c.benchmark_group("integer");
    group
        .sample_size(30)
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_millis(1500));
    for (name, old, new) in &lists {
        let id = |op: &str| format!("{op}_{name}x{}", old.len());
        macro_rules! pair {
            ($op:literal, |$a:ident, $b:ident| $body:expr) => {
                group.bench_function(BenchmarkId::new("bigint", id($op)), |bench| {
                    bench.iter(|| {
                        for ($a, $b) in old {
                            black_box($body);
                        }
                    })
                });
                group.bench_function(BenchmarkId::new("integer", id($op)), |bench| {
                    bench.iter(|| {
                        for ($a, $b) in new {
                            black_box($body);
                        }
                    })
                });
            };
        }
        pair!("add", |a, b| a + b);
        pair!("mul", |a, b| a * b);
        pair!("div", |a, b| a / b);
        pair!("cmp", |a, b| a.cmp(b));
        pair!("hash", |a, b| fx_hash(a) ^ fx_hash(b));
        pair!("add_owned", |a, b| a.clone() + b);
        // A primitive on either side: the backend's own forms, not a number built first.
        pair!("add_scalar", |a, _b| a + 7);
        pair!("mul_scalar", |a, _b| a * 7);
        pair!("div_scalar", |a, _b| a / 2);
        pair!("rem_scalar", |a, _b| a % 10_u64);
        pair!("scalar_sub", |a, _b| 1 - a);
        pair!("shl", |a, _b| a << 3);
        pair!("shr", |a, _b| a >> 3);
        pair!("sqrt_of_square", |a, _b| (a * a).sqrt());
    }
    group.finish();
}

fn main() {
    let all = all_operands();
    // The two worlds hold the same values.
    for o in &all {
        for ((a, b), (x, y)) in o.old.iter().zip(&o.new) {
            assert_eq!((a + b).to_string(), (x + y).to_string());
            assert_eq!((a * b).to_string(), (x * y).to_string());
            assert_eq!(a.cmp(b), x.cmp(y));
        }
    }
    report_allocations(&all);
    let mut criterion = Criterion::default().configure_from_args();
    bench(&mut criterion, &all);
    bench_integer(&mut criterion);
    criterion.final_summary();
}
