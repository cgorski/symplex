//! The factors of the units: each one against pint, all products of two and
//! random products of eight against exact integer arithmetic.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use num_bigint::BigInt;
use num_traits::{Pow as _, Signed};
use symplex::prelude::*;
use symplex::quantities::__private::{KINDS, MAX_PARTS, Part, UNITS, untyped};
use symplex::quantities::{unit::*, *};

/// A unit of a pure number: every unit of the table without its dimension.
type Plain = Unit<<kind::Ratio as QuantityKind>::Dim>;

fn plain(part: Part) -> Plain {
    untyped(part).named()
}

// ═══════════════════════════════════════════════════════════════════════════
// Against pint
// ═══════════════════════════════════════════════════════════════════════════

/// A row of `pint_factors.tsv`.
struct Row {
    /// The fraction as text, and the power of π it is multiplied with.
    fraction: String,
    pi: i64,
    remark: &'static str,
}

fn pint_table() -> BTreeMap<&'static str, Row> {
    let mut out = BTreeMap::new();
    for line in include_str!("pint_factors.tsv").lines() {
        if line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let [name, _, num, den, pi, remark] = f[..] else {
            panic!("not six columns: {line}");
        };
        let row = Row {
            fraction: format!("{num}/{den}"),
            pi: pi.parse().unwrap(),
            remark,
        };
        assert!(out.insert(name, row).is_none(), "{name} twice");
    }
    out
}

/// Oracle: `scripts/gen_pint_factors.py` (pint 0.26.2 with
/// `non_int_type=Fraction`).  Equal means equal as exact numbers.
#[test]
fn every_factor_is_that_of_pint() {
    let ctx = Context::new();
    let mut table = pint_table();
    let mut ours: Vec<(&str, Ex)> = UNITS
        .iter()
        .map(|u| (u.name, plain(u.part).factor(&ctx)))
        .collect();
    ours.push(("SQUARE_METER", SQUARE_METER.factor(&ctx)));
    ours.push(("CUBIC_METER", CUBIC_METER.factor(&ctx)));
    ours.push(("RADIAN_PER_SECOND", RADIAN_PER_SECOND.factor(&ctx)));

    let (mut wrong, mut differ) = (String::new(), Vec::new());
    for (name, factor) in &ours {
        let Some(row) = table.remove(name) else {
            writeln!(wrong, "{name} is not in pint_factors.tsv").unwrap();
            continue;
        };
        let pint = (ctx.parse(&row.fraction).unwrap() * ctx.pi().powi(row.pi)).eval();
        if row.remark.starts_with("differs") {
            // The reason is in the table; the size is bounded here.
            differ.push(*name);
            let off = (factor / &pint).eval_f64().unwrap() - 1.0;
            assert!(off != 0.0 && off.abs() < 1e-9, "{name}: {off:e}");
        } else if *factor != pint {
            writeln!(wrong, "{name}: {factor}, pint {pint}").unwrap();
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
    assert!(table.is_empty(), "no such unit: {:?}", table.keys());
    assert_eq!(
        differ,
        ["PARSEC", "VACUUM_PERMITTIVITY", "VACUUM_PERMEABILITY"]
    );
}

/// The three units whose factor is not pint's, against their definitions:
/// IAU 2015 resolution B2 (1 pc = 648000/π au), and CODATA 2022
/// (`scipy.constants.physical_constants["vacuum electric permittivity"]`:
/// 8.8541878188e-12, `"vacuum mag. permeability"`: 1.25663706127e-06).
#[test]
fn the_factors_that_are_not_those_of_pint() {
    let ctx = Context::new();
    let parsec = ctx.int(648_000) / ctx.pi() * ASTRONOMICAL_UNIT.factor(&ctx);
    assert_eq!(PARSEC.factor(&ctx), parsec.eval());
    assert_eq!(VACUUM_PERMITTIVITY.factor_f64(), 8.854_187_818_8e-12);
    assert_eq!(VACUUM_PERMEABILITY.factor_f64(), 1.256_637_061_27e-6);
}

/// The zeros of the two scales; pint: `Quantity(Fraction(0), "degC").to("K")`
/// is 273.15, `degF` 45967/180.
#[test]
fn zeros_of_the_temperature_scales() {
    let ctx = Context::new();
    assert_eq!((ctx.int(0) * CELSIUS).si(), &ctx.rational(5463, 20));
    assert_eq!((ctx.int(0) * FAHRENHEIT).si(), &ctx.rational(45_967, 180));
    // −40 is the same place on both.
    let cold = ctx.int(-40) * CELSIUS;
    assert_eq!(cold.in_unit(FAHRENHEIT), ctx.int(-40));
    // In a product a degree is a difference.
    assert_eq!((WATT / CELSIUS).factor(&ctx), ctx.int(1));
}

/// Made with a unit and read in it: the same number, exactly, and within one
/// rounding of each step in `f64`.
#[test]
fn a_unit_reads_what_it_made() {
    let ctx = Context::new();
    let seven_thirds = ctx.rational(7, 3);
    for u in UNITS {
        let unit = plain(u.part);
        let back = (&seven_thirds * unit).in_unit(unit);
        assert_eq!(back, seven_thirds, "{}", u.name);
        let back = (0.7 * unit).in_unit(unit);
        assert!(
            (back - 0.7).abs() < 4.0 * f64::EPSILON,
            "{}: {back}",
            u.name
        );
    }
    for unit in [CELSIUS, FAHRENHEIT, KELVIN] {
        assert_eq!((&seven_thirds * unit).in_unit(unit), seven_thirds);
        assert!(((0.7 * unit).in_unit(unit) - 0.7).abs() < 1e-12);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// The table
// ═══════════════════════════════════════════════════════════════════════════

/// Equal parts of a unit are merged, and the text of a unit shows only
/// symbols: one symbol, one factor.
#[test]
fn no_symbol_stands_for_two_factors() {
    let mut seen: BTreeMap<&str, (&str, Part)> = BTreeMap::new();
    for u in UNITS {
        let (name, part) = *seen.entry(u.part.sym).or_insert((u.name, u.part));
        assert_eq!(part, u.part, "`{}`: {name} and {}", u.part.sym, u.name);
    }
}

#[test]
fn the_tables_are_consistent() {
    assert!(KINDS.len() >= 60 && UNITS.len() >= 130);
    let mut kinds = BTreeMap::new();
    for k in KINDS {
        assert!(kinds.insert(k.name, k.dim).is_none(), "{} twice", k.name);
    }
    for u in UNITS {
        // A constant whose dimension has no name has no kind.
        if !u.kind.is_empty() {
            assert_eq!(kinds.get(u.kind), Some(&u.dim), "{}", u.name);
        }
    }
    // The unit of a kind, written by its special name, has its dimension:
    // one Pa·√m is one kg/(√m·s²).
    let special: BTreeMap<&str, DimValue> = UNITS
        .iter()
        .filter(|u| (u.part.num, u.part.den, u.part.ten, u.part.pi) == (1, 1, 0, 0))
        .map(|u| (u.part.sym, u.dim))
        .collect();
    for k in KINDS.iter().filter(|k| !k.unit.is_empty()) {
        let mut sum = [0i32; 7];
        for (sym, halves) in k.unit {
            let dim = *special.get(sym).expect("a unit of the table");
            for (s, d) in sum.iter_mut().zip(dim.0) {
                *s += i32::from(d) * i32::from(*halves) / 2;
            }
        }
        assert_eq!(sum.map(|s| i8::try_from(s).unwrap()), k.dim.0, "{}", k.name);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Products
// ═══════════════════════════════════════════════════════════════════════════

/// The square of a product of parts as `num/den`, unreduced: the square, so
/// that half steps stay rational.  π is a decimal of 60 digits.
struct Square {
    num: BigInt,
    den: BigInt,
}

impl Square {
    fn of(parts: &[Part]) -> Square {
        const PI: &str = "3141592653589793238462643383279502884197169399375105820974944";
        let pi: BigInt = PI.parse().unwrap();
        let pi_den = BigInt::from(10).pow(60u32);
        let (mut num, mut den) = (BigInt::from(1), BigInt::from(1));
        for p in parts {
            let ten = BigInt::from(10).pow(u32::from(p.ten.unsigned_abs()));
            let mut up = BigInt::from(p.num);
            let mut down = BigInt::from(p.den);
            *if p.ten < 0 { &mut down } else { &mut up } *= ten;
            for _ in 0..p.pi.unsigned_abs() {
                if p.pi > 0 {
                    up *= &pi;
                    down *= &pi_den;
                } else {
                    up *= &pi_den;
                    down *= &pi;
                }
            }
            let h = u32::from(p.halves.unsigned_abs());
            if p.halves < 0 {
                std::mem::swap(&mut up, &mut down);
            }
            num *= up.pow(h);
            den *= down.pow(h);
        }
        Square { num, den }
    }

    /// Is `x` the root of this, correctly rounded?  With `x = m·2^e` and an
    /// `m` of 53 bits: `(m − ½)² ≤ self/2^(2e) ≤ (m + ½)²`, where a
    /// millionth of the half is granted to the 32 digits of the library.
    fn is_rounded_to(&self, x: f64) -> bool {
        assert!(x.is_normal() && x > 0.0, "{x:e}");
        let bits = x.to_bits();
        let m = (bits & ((1 << 52) - 1)) | (1 << 52);
        let e = i64::try_from(bits >> 52).unwrap() - 1075;
        let (m, half) = (BigInt::from(m) << 21u32, BigInt::from((1i64 << 20) + 1));
        let two_e = 2 * (e - 21);
        let (mut num, mut den) = (self.num.clone(), self.den.clone());
        let shift = u64::try_from(two_e.abs()).unwrap();
        if two_e < 0 {
            num <<= shift;
        } else {
            den <<= shift;
        }
        let bound = |v: BigInt| &v * &v * &den;
        bound(&m - &half) <= num && num <= bound(m + half)
    }
}

/// In the first version of the design one horsepower-hour, 37284993579113511
/// × 3600, did not fit an `i64`.  Every unit times and by every unit: the
/// `f64` factor is correctly rounded, and nothing overflows.
#[test]
fn all_products_and_quotients_of_two_units() {
    let mut pairs = 0;
    for a in UNITS {
        for b in UNITS {
            let mut inverse = b.part;
            inverse.halves = -2;
            for (unit, parts) in [
                (plain(a.part) * plain(b.part), [a.part, b.part]),
                (plain(a.part) / plain(b.part), [a.part, inverse]),
            ] {
                assert!(
                    Square::of(&parts).is_rounded_to(unit.factor_f64()),
                    "{} and {}: {unit}",
                    a.name,
                    b.name
                );
                pairs += 1;
            }
        }
    }
    assert!(pairs >= 33_800, "{pairs}");
}

/// The exact factor of a product is the product of the exact factors, for a
/// part of the pairs.
#[test]
fn exact_factors_of_products() {
    let ctx = Context::new();
    let factors: Vec<Ex> = UNITS.iter().map(|u| plain(u.part).factor(&ctx)).collect();
    for (i, a) in UNITS.iter().enumerate() {
        for (j, b) in UNITS.iter().enumerate().filter(|(j, _)| (i + j) % 11 == 0) {
            let (x, y) = (plain(a.part), plain(b.part));
            assert_eq!((x * y).factor(&ctx), (&factors[i] * &factors[j]).eval());
            assert_eq!((x / y).factor(&ctx), (&factors[i] / &factors[j]).eval());
        }
    }
}

/// Xorshift, for a list that is the same every time.
struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % u64::try_from(n).unwrap()).unwrap()
    }
}

/// Eight units with powers from ±½ to ±3.  Multiplied out, three of four such
/// products do not fit an `i128`.
#[test]
fn random_products_of_eight_units() {
    const HALVES: [i8; 12] = [2, 2, 2, -2, -2, -2, 4, -4, 6, -6, 1, -1];
    let ctx = Context::new();
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut out_of_range = 0;
    for n in 0..20_000 {
        let parts: [Part; 8] = std::array::from_fn(|_| {
            let mut p = UNITS[random.below(UNITS.len())].part;
            p.halves = HALVES[random.below(HALVES.len())];
            p
        });
        let unit = parts[1..]
            .iter()
            .try_fold(plain(parts[0]), |u, p| u.try_mul(plain(*p)))
            .unwrap();
        let square = Square::of(&parts);
        let bits = |v: &BigInt| i64::try_from(v.abs().bits()).unwrap();
        let log2_of_square = bits(&square.num) - bits(&square.den);
        let x = unit.factor_f64();
        if x.is_nan() {
            // Beyond `f64`, here or on the way: never a zero or an infinity.
            out_of_range += 1;
            assert!(log2_of_square.abs() > 600, "{unit}: {log2_of_square}");
        } else {
            assert!(square.is_rounded_to(x), "{unit}: {x:e}");
        }
        if n % 200 == 0 {
            let exact = unit.factor(&ctx);
            let product = parts
                .iter()
                .fold(ctx.one(), |f, p| f * plain(*p).factor(&ctx));
            assert_eq!(exact.equals(&product), Some(true), "{unit}");
        }
    }
    assert!(out_of_range < 200, "{out_of_range}");
}

// ═══════════════════════════════════════════════════════════════════════════
// More than eight parts
// ═══════════════════════════════════════════════════════════════════════════

/// A multiple of a scale would lose its zero.
#[test]
#[should_panic(expected = "a scale with a zero of its own")]
fn a_multiple_of_celsius() {
    let _ = CELSIUS.multiple("m°C", 1, 1000);
}

/// Eight different units.
fn eight() -> Plain {
    UNITS[1..=MAX_PARTS]
        .iter()
        .fold(plain(UNITS[0].part) / plain(UNITS[0].part), |u, v| {
            u * plain(v.part)
        })
}

#[test]
fn the_ninth_part_is_an_error_of_try_mul() {
    let ninth = plain(UNITS[20].part);
    for e in [eight().try_mul(ninth), eight().try_div(ninth)] {
        let Err(SymplexError::InvalidArgument { reason, .. }) = e else {
            panic!("{e:?}");
        };
        assert_eq!(reason, "a unit has at most 8 different parts");
    }
    // The same unit once more is no new part, and one that cancels makes
    // room.
    let known = plain(UNITS[3].part);
    assert!(eight().try_mul(known).is_ok());
    let seven = eight().try_div(known).unwrap();
    assert!(seven.try_mul(ninth).is_ok());
    assert!(eight().try_mul(ninth / known).is_ok());
}

#[test]
#[should_panic(expected = "a unit has at most 8 different parts")]
fn the_ninth_part_panics_in_an_operator() {
    let _ = eight() * plain(UNITS[20].part);
}

#[test]
fn a_power_beyond_63() {
    let p = PERCENT.pow::<12>();
    assert_eq!(p.try_pow::<5>().unwrap().to_string(), "%⁶⁰");
    assert!(matches!(
        p.try_pow::<6>(),
        Err(SymplexError::InvalidArgument { .. })
    ));
    assert!(p.try_pow::<5>().unwrap().try_mul(p).is_ok());
    assert_eq!(p.try_pow::<-5>().unwrap().to_string(), "1/%⁶⁰");
}

#[test]
#[should_panic(expected = "a part of this unit is a square root already")]
fn the_root_of_a_root() {
    // √m·√km is a length, and its root has no √√m.
    let _ = (METER.sqrt() * KILOMETER.sqrt()).sqrt();
}
