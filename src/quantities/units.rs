//! Units of measure: named parts, never multiplied out in machine integers.
//!
//! A part is `(num/den · 10^ten · π^pi)^(halves/2)`.  The exact factor is
//! built from the parts; the `f64` factor is a pair `up / down`, composed in
//! double-double arithmetic (by the compiler, for a `const`).  Multiplied
//! out, three of four products of eight units would not fit an `i128`.

use std::borrow::Cow;
use std::fmt;
use std::marker::PhantomData;
use std::num::FpCategory;
use std::ops;

use super::dim::{DimDiv, DimMul, DimPow, DimRoot};
use super::exponent::Exp;
use super::kinds::{Choice, Compatible, Factor, QuantityKind, class};
use super::quantity::Quantity;
use super::text::{self, Style};
use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::base::dimension::DimValue;
use crate::base::errors::SymplexError;

/// The number of different parts a unit can have.
pub const MAX_PARTS: usize = 8;

/// One named unit in a product of units, with its power.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    /// The symbol, `km`.
    pub sym: &'static str,
    /// The factor to the coherent SI unit is `num/den · 10^ten · π^pi`.
    pub num: i64,
    /// See `num`.
    pub den: i64,
    /// See `num`.
    pub ten: i8,
    /// See `num`.
    pub pi: i8,
    /// The power of this part, in half steps.
    pub halves: i8,
    /// The factor is a measured value, not a definition.
    pub measured: bool,
    /// The SI prefix that is written before the symbol, as its place in
    /// `PREFIXES` plus one; 0 for none.  Its power of ten is in `ten`
    /// already.  Only a unit that was read from a text has one: the units of
    /// the table have the prefix in their symbol.
    pub prefix: u8,
}

/// An SI prefix.
pub struct Prefix {
    /// `k`
    pub symbol: &'static str,
    /// `kilo`
    pub word: &'static str,
    /// Its power of ten.
    pub ten: i8,
}

const fn prefix(symbol: &'static str, word: &'static str, ten: i8) -> Prefix {
    Prefix { symbol, word, ten }
}

/// The SI prefixes.
pub const PREFIXES: [Prefix; 24] = [
    prefix("Q", "quetta", 30),
    prefix("R", "ronna", 27),
    prefix("Y", "yotta", 24),
    prefix("Z", "zetta", 21),
    prefix("E", "exa", 18),
    prefix("P", "peta", 15),
    prefix("T", "tera", 12),
    prefix("G", "giga", 9),
    prefix("M", "mega", 6),
    prefix("k", "kilo", 3),
    prefix("h", "hecto", 2),
    prefix("da", "deca", 1),
    prefix("d", "deci", -1),
    prefix("c", "centi", -2),
    prefix("m", "milli", -3),
    prefix("µ", "micro", -6),
    prefix("n", "nano", -9),
    prefix("p", "pico", -12),
    prefix("f", "femto", -15),
    prefix("a", "atto", -18),
    prefix("z", "zepto", -21),
    prefix("y", "yocto", -24),
    prefix("r", "ronto", -27),
    prefix("q", "quecto", -30),
];

impl Part {
    /// The symbol with its prefix.
    pub(super) fn symbol(&self) -> Cow<'static, str> {
        let prefix = usize::from(self.prefix).checked_sub(1);
        match prefix.and_then(|i| PREFIXES.get(i)) {
            Some(prefix) => Cow::Owned(format!("{}{}", prefix.symbol, self.sym)),
            None => Cow::Borrowed(self.sym),
        }
    }

    /// The name of this part in a formula, in ASCII as all of a formula:
    /// `hbar`, `epsilon_0`.  The elementary charge is `e_0`, because `e` in a
    /// text is Euler's number.
    pub(super) fn constant_name(&self) -> String {
        match text::symbol(Style::Ascii, &self.symbol()) {
            name if name == "e" => "e_0".into(),
            name => name,
        }
    }

    /// Is it a coherent SI unit, of factor 1?
    fn is_coherent(&self) -> bool {
        (self.num, self.den, self.ten, self.pi) == (1, 1, 0, 0)
    }

    /// Its factor, without its power.
    fn factor(&self, ctx: &Context) -> Ex {
        ctx.rational(self.num, self.den)
            * ctx.int(10).powi(self.ten.into())
            * ctx.pi().powi(self.pi.into())
    }
}

/// `base` to a power that counts in half steps.
fn raised(base: &Ex, halves: i8) -> Ex {
    if halves % 2 == 0 {
        base.powi((halves / 2).into())
    } else {
        base.powi(halves.into()).sqrt()
    }
}

const NONE: Part = Part {
    sym: "",
    num: 1,
    den: 1,
    ten: 0,
    pi: 0,
    halves: 0,
    measured: false,
    prefix: 0,
};

/// Why a unit cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Problem {
    TooManyParts,
    PowerTooHigh,
    RootOfRoot,
    NotPositive,
    NotSimple,
    MultipleTooLarge,
    Scale,
}

impl Problem {
    const fn text(self) -> &'static str {
        match self {
            Problem::TooManyParts => "a unit has at most 8 different parts",
            Problem::PowerTooHigh => "the power of a part of a unit is beyond 63",
            Problem::RootOfRoot => "a part of this unit is a square root already",
            Problem::NotPositive => "a unit has a positive factor",
            Problem::NotSimple => "a multiple is taken of a unit with a symbol of its own",
            Problem::Scale => "a scale with a zero of its own (°C, °F) has no multiples",
            Problem::MultipleTooLarge => {
                "this multiple does not fit: give the factor with a power of ten (`Unit::with_factor`)"
            }
        }
    }

    fn error(self, operation: &'static str) -> SymplexError {
        SymplexError::invalid_argument(operation, self.text())
    }
}

/// The one place where building a unit panics: in a `const` this is a
/// compile error with the text of the problem.
#[cold]
#[track_caller]
const fn refuse(problem: Problem) -> ! {
    panic!("{}", problem.text())
}

/// A unit of measure for quantities of the kind `K`: `x * unit` makes a
/// quantity, [`in_unit`](super::Quantity::in_unit) reads one.
///
/// Units multiply and divide: `KILOMETER / HOUR` is a unit.  In a `const`,
/// where operators are not allowed, write [`per`](Self::per) and
/// [`times`](Self::times), and [`named`](Self::named) for the kind:
///
/// ```
/// use symplex::quantities::{kind, unit::*, Unit};
///
/// const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
/// assert_eq!((90.0 * KMH).to_string(), "25 m/s");
/// assert_eq!(KMH.to_string(), "km/h");
/// ```
///
/// A unit is a value of some 400 bytes that the compiler folds away; do not keep
/// one beside every number.
///
/// # More than eight parts
///
/// A unit holds up to eight *different* named units (`km·kg/(h·s)` has
/// four).  The operators and `per`, `times`, `pow`, `sqrt` **panic** beyond
/// that, as the integer division panics at zero; in a `const` it is a
/// compile error.  [`try_mul`](Self::try_mul), [`try_div`](Self::try_div)
/// and [`try_pow`](Self::try_pow) return an error, for units that are not
/// written in the source.
pub struct Unit<K> {
    list: List,
    /// Added after the factor: 273.15 for °C.  Lost in products: inside a
    /// product a degree is a difference.
    offset: Option<Offset>,
    ratio: Ratio,
    fast: Fast,
    kind: PhantomData<fn() -> K>,
}

impl<K> Clone for Unit<K> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for Unit<K> {}

/// A fraction.
#[derive(Clone, Copy)]
struct Offset {
    num: i64,
    den: i64,
}

/// What `x * unit` computes with: `x · up / down + offset`.
#[derive(Clone, Copy)]
pub(crate) struct Fast {
    pub up: f64,
    pub down: f64,
    pub offset: Option<f64>,
}

/// The factor and the offset of a unit as expressions.
pub(crate) struct Exact {
    pub factor: Ex,
    pub offset: Ex,
}

// ═══════════════════════════════════════════════════════════════════════════
// The factor in double-double arithmetic, usable in a `const`
// ═══════════════════════════════════════════════════════════════════════════

/// The unevaluated sum of two `f64`, about 32 digits.
#[derive(Clone, Copy)]
struct Dd(f64, f64);

impl Dd {
    const ONE: Dd = Dd(1.0, 0.0);

    /// Is the value an `f64`?
    #[inline(always)]
    const fn is_short(self) -> bool {
        matches!(self.1.classify(), FpCategory::Zero)
    }

    #[inline(always)]
    const fn of_int(v: i64) -> Dd {
        let hi = v as f64;
        Dd(hi, (v as i128 - hi as i128) as f64)
    }

    /// `a · b` exactly (Dekker, with Veltkamp's split).
    #[inline(always)]
    const fn product(a: f64, b: f64) -> Dd {
        const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
        let p = a * b;
        let (ta, tb) = (SPLIT * a, SPLIT * b);
        let (ah, bh) = (ta - (ta - a), tb - (tb - b));
        let (al, bl) = (a - ah, b - bh);
        Dd(p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
    }

    #[inline(always)]
    const fn normal(a: f64, b: f64) -> Dd {
        let s = a + b;
        Dd(s, b - (s - a))
    }

    #[inline(always)]
    const fn times(self, o: Dd) -> Dd {
        let p = Dd::product(self.0, o.0);
        Dd::normal(p.0, p.1 + (self.0 * o.1 + self.1 * o.0))
    }

    /// √self: Newton's iteration from a start with the right exponent.
    #[inline]
    const fn sqrt(self) -> Dd {
        let mut x = f64::from_bits((self.0.to_bits() >> 1) + (1023 << 51));
        let mut i = 0;
        while i < 6 {
            x = 0.5 * (x + self.0 / x);
            i += 1;
        }
        let square = Dd::product(x, x);
        Dd::normal(x, ((self.0 - square.0) - square.1 + self.1) / (2.0 * x))
    }
}

/// The factor as `up / down`, both at least 1.  Composed without a look at
/// the parts, so that the compiler folds `x * (KILOMETER / HOUR)` to a
/// constant.
#[derive(Clone, Copy)]
struct Ratio {
    up: Dd,
    down: Dd,
}

impl Ratio {
    const ONE: Ratio = Ratio {
        up: Dd::ONE,
        down: Dd::ONE,
    };

    /// Scaled back when both are large: only the ratio counts.
    #[inline]
    const fn new(up: Dd, down: Dd) -> Self {
        const BIG: f64 = f64::from_bits((1023 + 480) << 52); // 2^480
        if up.0 > BIG && down.0 > BIG {
            Ratio {
                up: Dd(up.0 / BIG, up.1 / BIG),
                down: Dd(down.0 / BIG, down.1 / BIG),
            }
        } else {
            Ratio { up, down }
        }
    }

    #[inline]
    const fn times(self, o: Self) -> Self {
        Self::new(self.up.times(o.up), self.down.times(o.down))
    }

    #[inline]
    const fn inverse(self) -> Self {
        Ratio {
            up: self.down,
            down: self.up,
        }
    }

    #[inline]
    const fn pow(self, e: i8) -> Self {
        let base = if e < 0 { self.inverse() } else { self };
        let (mut r, mut i) = (Ratio::ONE, 0);
        while i < e.unsigned_abs() {
            r = r.times(base);
            i += 1;
        }
        r
    }

    #[inline]
    const fn sqrt(self) -> Self {
        Ratio {
            up: self.up.sqrt(),
            down: self.down.sqrt(),
        }
    }

    /// `num/den · 10^ten · π^pi`, without the power of the part.
    const fn of(p: &Part) -> Self {
        const PI: Dd = Dd(std::f64::consts::PI, 1.224_646_799_147_353_2e-16);
        let ten = Ratio {
            up: Dd(10.0, 0.0),
            down: Dd::ONE,
        };
        let pi = Ratio {
            up: PI,
            down: Dd::ONE,
        };
        Ratio::new(Dd::of_int(p.num), Dd::of_int(p.den))
            .times(ten.pow(p.ten))
            .times(pi.pow(p.pi))
    }

    #[inline]
    const fn fast(self, offset: Option<Offset>) -> Fast {
        let Ratio { up, down } = self;
        let offset = match offset {
            Some(o) => Some(o.num as f64 / o.den as f64),
            None => None,
        };
        // Both are `f64` (km/h = 1000/3600): kept as a pair, so that 90 km/h
        // is exactly 25 m/s.
        if up.is_short() && down.is_short() {
            return Fast {
                up: up.0,
                down: down.0,
                offset,
            };
        }
        // Otherwise the rounded quotient (1 eV: 10^28 is no `f64`).
        let q = up.0 / down.0;
        let r = Dd::product(q, down.0);
        let factor = q + (((up.0 - r.0) - r.1) + (up.1 - q * down.1)) / down.0;
        // Out of the range of `f64`, here or on the way: no number, not 0.
        let factor = if factor.is_normal() { factor } else { f64::NAN };
        Fast {
            up: factor,
            down: 1.0,
            offset,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// The list of parts
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy)]
struct List {
    parts: [Part; MAX_PARTS],
    len: u8,
}

const fn same_text(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The same unit: symbol AND factor.  By the symbol alone an hour times a
/// constant `h` would become `h²`.
const fn same_part(a: &Part, b: &Part) -> bool {
    a.num == b.num
        && a.den == b.den
        && a.ten == b.ten
        && a.pi == b.pi
        && a.prefix == b.prefix
        && same_text(a.sym, b.sym)
}

impl List {
    const EMPTY: List = List {
        parts: [NONE; MAX_PARTS],
        len: 0,
    };

    const fn one(part: Part) -> List {
        let mut list = List::EMPTY;
        list.parts[0] = part;
        list.len = 1;
        list
    }

    /// Every part to the power −1.
    #[inline]
    const fn inverse(mut self) -> List {
        let mut i = 0;
        while i < self.len as usize {
            self.parts[i].halves = -self.parts[i].halves;
            i += 1;
        }
        self
    }

    /// One more part, merged with an equal one.
    const fn with(mut self, part: Part) -> Result<List, Problem> {
        let len = self.len as usize;
        let mut k = 0;
        while k < len && !same_part(&self.parts[k], &part) {
            k += 1;
        }
        if k < len {
            // −128 stays out: its negative is no `i8`.
            match self.parts[k].halves.checked_add(part.halves) {
                Some(h) if h > i8::MIN => self.parts[k].halves = h,
                _ => return Err(Problem::PowerTooHigh),
            }
            if self.parts[k].halves == 0 {
                // A part that cancelled leaves its place.
                while k + 1 < len {
                    self.parts[k] = self.parts[k + 1];
                    k += 1;
                }
                self.parts[len - 1] = NONE;
                self.len -= 1;
            }
        } else if part.halves == 0 {
        } else if len < MAX_PARTS {
            self.parts[len] = part;
            self.len += 1;
        } else {
            return Err(Problem::TooManyParts);
        }
        Ok(self)
    }

    /// Equal parts merged.
    const fn merged(self) -> Result<List, Problem> {
        List::EMPTY.and_merged(self)
    }

    /// The parts of `o` added one by one; first those that are in `self`
    /// already, because one of them may cancel and make room.
    const fn and_merged(self, o: List) -> Result<List, Problem> {
        let (mut out, mut round) = (self, 0);
        while round < 2 {
            let mut i = 0;
            while i < o.len as usize {
                let mut k = 0;
                while k < self.len as usize && !same_part(&self.parts[k], &o.parts[i]) {
                    k += 1;
                }
                let known = k < self.len as usize;
                if known == (round == 0) {
                    out = match out.with(o.parts[i]) {
                        Ok(list) => list,
                        Err(problem) => return Err(problem),
                    };
                }
                i += 1;
            }
            round += 1;
        }
        Ok(out)
    }

    /// The parts of a product: put side by side, and merged only if they
    /// would not fit (the compiler folds the short way).
    #[inline]
    const fn and(self, o: List) -> Result<List, Problem> {
        if self.len as usize + o.len as usize > MAX_PARTS {
            return match (self.merged(), o.merged()) {
                (Ok(a), Ok(b)) => a.and_merged(b),
                (Err(problem), _) | (_, Err(problem)) => Err(problem),
            };
        }
        let (mut out, mut i) = (self, 0);
        while i < o.len as usize {
            out.parts[self.len as usize + i] = o.parts[i];
            i += 1;
        }
        out.len = self.len + o.len;
        Ok(out)
    }

    const fn pow(mut self, e: i8) -> Result<List, Problem> {
        let mut i = 0;
        while i < self.len as usize {
            match self.parts[i].halves.checked_mul(e) {
                Some(h) if h > i8::MIN => self.parts[i].halves = h,
                _ => return Err(Problem::PowerTooHigh),
            }
            i += 1;
        }
        Ok(self)
    }

    const fn sqrt(self) -> Result<List, Problem> {
        let mut list = match self.merged() {
            Ok(list) => list,
            Err(problem) => return Err(problem),
        };
        let mut i = 0;
        while i < list.len as usize {
            if list.parts[i].halves % 2 != 0 {
                return Err(Problem::RootOfRoot);
            }
            list.parts[i].halves /= 2;
            i += 1;
        }
        Ok(list)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Units
// ═══════════════════════════════════════════════════════════════════════════

/// `Ok(unit)`, or the panic of [`refuse`].
macro_rules! or_refuse {
    ($e:expr) => {
        match $e {
            Ok(unit) => unit,
            Err(problem) => refuse(problem),
        }
    };
}

impl<K> Unit<K> {
    #[inline]
    const fn build(list: List, ratio: Ratio, offset: Option<Offset>) -> Self {
        Unit {
            list,
            offset,
            ratio,
            fast: ratio.fast(offset),
            kind: PhantomData,
        }
    }

    /// A unit of `num/den` coherent SI units.
    ///
    /// ```
    /// use symplex::quantities::{kind, unit::METER, Unit};
    ///
    /// const SMOOT: Unit<kind::Length> = Unit::new("smoot", 8509, 5000);
    /// assert_eq!(format!("{:.2}", (364.4 * SMOOT).in_unit(METER)), "620.14");
    /// ```
    ///
    /// # Panics
    ///
    /// If `num` or `den` is not positive (a compile error in a `const`);
    /// [`try_with_factor`](Self::try_with_factor) returns an error.
    #[track_caller]
    pub const fn new(symbol: &'static str, num: i64, den: i64) -> Self {
        Self::with_factor(symbol, num, den, 0, 0)
    }

    /// A unit of `num/den · 10^ten · π^pi` coherent SI units: an
    /// electronvolt is 1602176634 · 10⁻²⁸ J, a degree π/180.
    ///
    /// ```
    /// use symplex::quantities::{kind, unit::DEGREE, Unit};
    ///
    /// const GRADIAN: Unit<kind::Angle> = Unit::with_factor("gon", 1, 200, 0, 1);
    /// assert_eq!(format!("{:.9}", (100.0 * GRADIAN).in_unit(DEGREE)), "90.000000000");
    /// ```
    ///
    /// # Panics
    ///
    /// If `num` or `den` is not positive (a compile error in a `const`);
    /// [`try_with_factor`](Self::try_with_factor) returns an error.
    #[track_caller]
    pub const fn with_factor(symbol: &'static str, num: i64, den: i64, ten: i8, pi: i8) -> Self {
        or_refuse!(Self::simple(symbol, num, den, ten, pi))
    }

    /// [`with_factor`](Self::with_factor) for numbers that are not written in the
    /// source.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `num` or `den` is not positive.
    pub fn try_with_factor(
        symbol: &'static str,
        num: i64,
        den: i64,
        ten: i8,
        pi: i8,
    ) -> Result<Self, SymplexError> {
        Self::simple(symbol, num, den, ten, pi).map_err(|p| p.error("Unit::try_with_factor"))
    }

    const fn simple(
        sym: &'static str,
        num: i64,
        den: i64,
        ten: i8,
        pi: i8,
    ) -> Result<Self, Problem> {
        if num <= 0 || den <= 0 {
            return Err(Problem::NotPositive);
        }
        let part = Part {
            sym,
            num,
            den,
            ten,
            pi,
            halves: 2,
            measured: false,
            prefix: 0,
        };
        Ok(Self::build(List::one(part), Ratio::of(&part), None))
    }

    /// For the table: a scale whose zero is at `num/den` SI units.
    pub(super) const fn with_zero_at(self, num: i64, den: i64) -> Self {
        Self::build(self.list, self.ratio, Some(Offset { num, den }))
    }

    /// For the table: the factor is measured, `_value` with its uncertainty.
    pub(super) const fn measured_as(self, _value: &'static str) -> Self {
        self.measured()
    }

    const fn measured(mut self) -> Self {
        self.list.parts[0].measured = true;
        self
    }

    /// `num/den` of this unit, under a symbol of its own.
    ///
    /// ```
    /// use symplex::quantities::{kind, unit::*, Unit};
    ///
    /// const FURLONG: Unit<kind::Length> = FOOT.multiple("fur", 660, 1);
    /// assert_eq!((5.0 * FURLONG).to_string(), "1005.84 m");
    /// ```
    ///
    /// # Panics
    ///
    /// If this unit is a product of units or a scale with a zero of its own
    /// (`CELSIUS`; take `KELVIN`), if `num` or `den` is not positive, or if the factor does not fit two `i64` (a compile error in
    /// a `const`).  [`try_with_factor`](Self::try_with_factor) returns an error, and
    /// takes a power of ten for factors that do not fit.
    #[track_caller]
    pub const fn multiple(self, symbol: &'static str, num: i64, den: i64) -> Self {
        let part = self.list.parts[0];
        if self.list.len != 1 || part.halves != 2 {
            refuse(Problem::NotSimple)
        }
        if self.offset.is_some() {
            refuse(Problem::Scale)
        }
        match (part.num.checked_mul(num), part.den.checked_mul(den)) {
            (Some(n), Some(d)) => {
                let unit = Self::with_factor(symbol, n, d, part.ten, part.pi);
                if part.measured { unit.measured() } else { unit }
            }
            _ => refuse(Problem::MultipleTooLarge),
        }
    }

    #[inline]
    pub(super) const fn retyped<T>(self) -> Unit<T> {
        Unit {
            list: self.list,
            offset: self.offset,
            ratio: self.ratio,
            fast: self.fast,
            kind: PhantomData,
        }
    }

    /// The same unit for a named kind of its dimension:
    /// `KILOMETER.per(HOUR).named()` as a `Unit<kind::Velocity>`.  The
    /// compiler checks the dimension.
    #[inline]
    pub const fn named<T>(self) -> Unit<T>
    where
        K: Compatible<T>,
    {
        self.retyped()
    }

    /// The same unit for a kind that the dimension does not decide: 1/s is
    /// rad/s, Hz or Bq, and the caller says which.
    ///
    /// ```
    /// use symplex::quantities::{kind, unit::*, Unit};
    ///
    /// const DEG_PER_S: Unit<kind::AngularVelocity> = DEGREE.per(SECOND).choose();
    /// assert_eq!((1.0 * RPM).in_unit(DEG_PER_S), 6.0);
    /// ```
    #[inline]
    pub const fn choose<T>(self) -> Unit<T>
    where
        K: QuantityKind<Class = class::Bare>,
        T: Choice + QuantityKind<Dim = K>,
    {
        self.retyped()
    }

    /// The parts, equal ones merged.
    pub(super) fn parts(&self) -> impl Iterator<Item = Part> {
        // A list that does not merge (a power beyond 63) is shown as it is.
        let list = self.list.merged().unwrap_or(self.list);
        list.parts.into_iter().take(list.len.into())
    }

    #[inline]
    pub(crate) const fn fast(&self) -> Fast {
        self.fast
    }

    /// How many coherent SI units this unit is, as an `f64`; correctly
    /// rounded for every unit of the library and for their products.  Where
    /// two `f64` are equally near, as to 10²³, it is one of them.
    ///
    /// NaN if the factor, or a part of the product on the way to it, is
    /// outside of the range of `f64`; [`factor`](Self::factor) has no such
    /// limit.
    #[inline]
    pub const fn factor_f64(&self) -> f64 {
        self.fast.up / self.fast.down
    }

    pub(crate) fn exact(&self, ctx: &Context) -> Exact {
        let mut factor = ctx.one();
        for p in self.parts() {
            factor *= raised(&p.factor(ctx), p.halves);
        }
        let offset = match self.offset {
            Some(o) => ctx.rational(o.num, o.den),
            None => ctx.zero(),
        };
        Exact {
            factor: factor.eval(),
            offset,
        }
    }

    /// How many coherent SI units this unit is, exactly.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::unit::*;
    ///
    /// let ctx = Context::new();
    /// assert_eq!((KILOMETER / HOUR).factor(&ctx), ctx.rational(5, 18));
    /// assert_eq!(DEGREE.factor(&ctx), ctx.pi() / 180);
    /// ```
    pub fn factor(&self, ctx: &Context) -> Ex {
        self.exact(ctx).factor
    }

    /// Is the factor a definition?  `false` if a measured constant is among
    /// the parts (the unified mass unit, Newton's constant): the last digits
    /// of its factor change with the next adjustment of CODATA.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// assert!((MEGAELECTRONVOLT / SPEED_OF_LIGHT.pow::<2>()).is_exact());
    /// assert!(!(GRAVITATIONAL_CONSTANT * KILOGRAM).is_exact());
    /// ```
    pub fn is_exact(&self) -> bool {
        self.parts().all(|p| !p.measured)
    }

    /// The symbol in LaTeX, `\mathrm{km}/\mathrm{h}`.
    pub fn to_latex(&self) -> String {
        self.write(Style::Latex)
    }

    fn write(&self, style: Style) -> String {
        let parts: Vec<_> = self.parts().map(|p| (p.symbol(), p.halves)).collect();
        text::write(style, parts.iter().map(|(symbol, h)| (symbol.as_ref(), *h)))
    }
}

/// `km/h`; `{:#}` writes ASCII, `m^2`.
impl<K> fmt::Display for Unit<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.write(Style::of(f)))
    }
}

impl<K> fmt::Debug for Unit<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Unit({})", self.write(Style::Unicode))
    }
}

/// The unit of `a * b`.
type Product<A, B> = Unit<<<A as QuantityKind>::Dim as DimMul<<B as QuantityKind>::Dim>>::Out>;
/// The unit of `a / b`.
type Quotient<A, B> = Unit<<<A as QuantityKind>::Dim as DimDiv<<B as QuantityKind>::Dim>>::Out>;
/// The unit of `a.pow::<E>()`.
type Power<A, const E: i8> = Unit<<<A as QuantityKind>::Dim as DimPow<Exp<E>>>::Out>;

impl<K: QuantityKind> Unit<K> {
    /// One of this unit as a constant with a name: a formula shows `c`, and
    /// computes with 299792458.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::{unit::*, Energy, Mass};
    ///
    /// let ctx = Context::new();
    /// let (m, c) = (Mass::symbol(&ctx, "m")?, SPEED_OF_LIGHT.constant(&ctx));
    /// let rest = Energy::of(&m * &c.pow::<2>());
    /// assert_eq!(rest.to_string(), "m*c^2 [J]");
    /// let gram = rest.subs(&m, &(ctx.int(1) * GRAM));
    /// assert_eq!(gram.show(KILOWATT_HOUR, 4)?, "24970000 kWh");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// As a number, which is multiplied out at once, it is `ctx.int(1) *
    /// SPEED_OF_LIGHT`.
    ///
    /// The name is the symbol of the unit in ASCII, as `{:#}` writes it:
    /// `hbar`, `epsilon_0`, `k_B`, `G_N`, and `h_P` for Planck's constant.  Only the
    /// elementary charge has another one, `e_0`: an `e` in a text is Euler's
    /// number.  In a product of units each has its own name, `KILOMETER / HOUR`
    /// is `km/h`, and the coherent SI units, whose factor is 1, have none.
    ///
    /// `show`, `eval_f64` and `compile` put the number in by themselves, and
    /// [`subs`](Quantity::subs) does where it is wanted in a formula.  Before
    /// that the name is all that is compared: whether `c` equals 299792458 m/s
    /// is [`Truth::Unknown`](crate::Truth::Unknown).
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::unit::*;
    ///
    /// let ctx = Context::new();
    /// let (name, number) = (SPEED_OF_LIGHT.constant(&ctx), ctx.int(1) * SPEED_OF_LIGHT);
    /// let twice = &name * 2;
    /// assert_eq!(twice.to_string(), "2*c [m/s]");
    /// assert_eq!(twice.subs(&name, &number).to_string(), "599584916 [m/s]");
    /// assert!(name.equals(&number).is_unknown());
    /// ```
    ///
    /// A symbol that is called `c` as well prints the same and is another
    /// unknown.
    ///
    /// [`dimension_of`](super::dimension_of) knows the units of this library
    /// by name and value.  A unit of one's own is declared to it with
    /// [`Context::declare_dimension`].
    ///
    /// Not for a place on a scale, `CELSIUS`: it enters no product.
    pub fn constant(&self, ctx: &Context) -> Quantity<K>
    where
        K: Factor,
    {
        let named = self.parts().filter(|p| !p.is_coherent());
        Quantity::raw(named.fold(ctx.one(), |product, p| {
            let value = p.factor(ctx).eval();
            product * raised(&ctx.physical_constant(&p.constant_name(), value), p.halves)
        }))
    }
}

impl<A: QuantityKind> Unit<A> {
    #[inline]
    const fn product<B: QuantityKind>(self, b: Unit<B>) -> Result<Product<A, B>, Problem>
    where
        A::Dim: DimMul<B::Dim>,
    {
        match self.list.and(b.list) {
            Ok(list) => Ok(Unit::build(list, self.ratio.times(b.ratio), None)),
            Err(problem) => Err(problem),
        }
    }

    #[inline]
    const fn quotient<B: QuantityKind>(self, b: Unit<B>) -> Result<Quotient<A, B>, Problem>
    where
        A::Dim: DimDiv<B::Dim>,
    {
        match self.list.and(b.list.inverse()) {
            Ok(list) => Ok(Unit::build(list, self.ratio.times(b.ratio.inverse()), None)),
            Err(problem) => Err(problem),
        }
    }

    const fn power<const E: i8>(self) -> Result<Power<A, E>, Problem>
    where
        A::Dim: DimPow<Exp<E>>,
    {
        match self.list.pow(E) {
            Ok(list) => Ok(Unit::build(list, self.ratio.pow(E), None)),
            Err(problem) => Err(problem),
        }
    }

    /// `self * b`, usable in a `const`.
    ///
    /// # Panics
    ///
    /// If the product has more than eight different parts (a compile error
    /// in a `const`); [`try_mul`](Self::try_mul) returns an error.
    #[inline]
    #[track_caller]
    pub const fn times<B: QuantityKind>(self, b: Unit<B>) -> Product<A, B>
    where
        A::Dim: DimMul<B::Dim>,
    {
        or_refuse!(self.product(b))
    }

    /// `self / b`, usable in a `const`.
    ///
    /// # Panics
    ///
    /// If the quotient has more than eight different parts (a compile error
    /// in a `const`); [`try_div`](Self::try_div) returns an error.
    #[inline]
    #[track_caller]
    pub const fn per<B: QuantityKind>(self, b: Unit<B>) -> Quotient<A, B>
    where
        A::Dim: DimDiv<B::Dim>,
    {
        or_refuse!(self.quotient(b))
    }

    /// A power, `METER.pow::<2>()`, usable in a `const`.  The exponent goes
    /// from −12 to 12, and no power in the dimension beyond ±16; more does
    /// not compile.
    ///
    /// # Panics
    ///
    /// If a part gets a power beyond 63 (a compile error in a `const`);
    /// [`try_pow`](Self::try_pow) returns an error.
    #[track_caller]
    pub const fn pow<const E: i8>(self) -> Power<A, E>
    where
        A::Dim: DimPow<Exp<E>>,
    {
        or_refuse!(self.power::<E>())
    }

    /// The square root: `MEGAPASCAL * METER.sqrt()` is `MPa·√m`.  Usable in
    /// a `const`.
    ///
    /// # Panics
    ///
    /// If a part is a square root already, as in the root of `√km·√m` (a
    /// compile error in a `const`).
    #[track_caller]
    pub const fn sqrt(self) -> Unit<<A::Dim as DimRoot>::Out>
    where
        A::Dim: DimRoot,
    {
        let list = or_refuse!(self.list.sqrt());
        Unit::build(list, self.ratio.sqrt(), None)
    }

    /// `self * b` for units that are not written in the source.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the product has more than eight
    /// different parts.  A part that would get a power beyond 63 is written
    /// twice while there is room, and is an error then.
    pub fn try_mul<B: QuantityKind>(self, b: Unit<B>) -> Result<Product<A, B>, SymplexError>
    where
        A::Dim: DimMul<B::Dim>,
    {
        self.product(b).map_err(|p| p.error("Unit::try_mul"))
    }

    /// `self / b` for units that are not written in the source.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the quotient has more than eight
    /// different parts.  A part that would get a power beyond 63 is written
    /// twice while there is room, and is an error then.
    pub fn try_div<B: QuantityKind>(self, b: Unit<B>) -> Result<Quotient<A, B>, SymplexError>
    where
        A::Dim: DimDiv<B::Dim>,
    {
        self.quotient(b).map_err(|p| p.error("Unit::try_div"))
    }

    /// A power, for units that are not written in the source.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if a part gets a power beyond 63.
    pub fn try_pow<const E: i8>(self) -> Result<Power<A, E>, SymplexError>
    where
        A::Dim: DimPow<Exp<E>>,
    {
        self.power::<E>().map_err(|p| p.error("Unit::try_pow"))
    }

    /// The dimension of what this unit measures.
    pub fn dimension(&self) -> DimValue {
        A::DIM
    }
}

/// Panics if the product has more than eight different parts
/// ([`Unit`], "More than eight parts").
impl<A: QuantityKind, B: QuantityKind> ops::Mul<Unit<B>> for Unit<A>
where
    A::Dim: DimMul<B::Dim>,
{
    type Output = Product<A, B>;
    #[inline]
    #[track_caller]
    fn mul(self, r: Unit<B>) -> Self::Output {
        self.times(r)
    }
}

/// Panics if the quotient has more than eight different parts
/// ([`Unit`], "More than eight parts").
impl<A: QuantityKind, B: QuantityKind> ops::Div<Unit<B>> for Unit<A>
where
    A::Dim: DimDiv<B::Dim>,
{
    type Output = Quotient<A, B>;
    #[inline]
    #[track_caller]
    fn div(self, r: Unit<B>) -> Self::Output {
        self.per(r)
    }
}

/// What [`AnyUnit`](super::AnyUnit) computes with: the rules of `product`,
/// `quotient`, `power` and `sqrt` for a unit whose dimension is a value that
/// is kept beside it.
impl Unit<()> {
    /// The number 1 as a unit: no part at all.
    pub(super) const ONE: Self = Self::build(List::EMPTY, Ratio::ONE, None);

    pub(super) fn is_one(&self) -> bool {
        self.parts().next().is_none()
    }

    pub(super) fn run_time_product(
        self,
        b: Self,
        operation: &'static str,
    ) -> Result<Self, SymplexError> {
        let list = self.list.and(b.list).map_err(|p| p.error(operation))?;
        Ok(Self::build(list, self.ratio.times(b.ratio), None))
    }

    pub(super) fn run_time_quotient(
        self,
        b: Self,
        operation: &'static str,
    ) -> Result<Self, SymplexError> {
        let list = self.list.and(b.list.inverse());
        let list = list.map_err(|p| p.error(operation))?;
        Ok(Self::build(list, self.ratio.times(b.ratio.inverse()), None))
    }

    pub(super) fn run_time_power(
        self,
        e: i8,
        operation: &'static str,
    ) -> Result<Self, SymplexError> {
        let list = self.list.pow(e).map_err(|p| p.error(operation))?;
        Ok(Self::build(list, self.ratio.pow(e), None))
    }

    pub(super) fn run_time_sqrt(self, operation: &'static str) -> Result<Self, SymplexError> {
        let list = self.list.sqrt().map_err(|p| p.error(operation))?;
        Ok(Self::build(list, self.ratio.sqrt(), None))
    }

    /// Has the scale a zero of its own, as °C has?
    pub(super) fn has_zero(&self) -> bool {
        self.offset.is_some()
    }

    /// The degree as a distance.
    pub(super) fn without_zero(self) -> Self {
        Self::build(self.list, self.ratio, None)
    }

    /// The one named unit this is, if it is no product and no power.
    pub(super) fn single(&self) -> Option<Part> {
        let mut parts = self.parts();
        match (parts.next(), parts.next()) {
            (Some(part), None) if part.halves == 2 => Some(part),
            _ => None,
        }
    }

    /// This unit with the prefix `PREFIXES[index]`; `None` if it is no single
    /// unit, or has one already.
    pub(super) fn with_prefix(&self, index: usize) -> Option<Self> {
        let mut part = self.single().filter(|p| p.prefix == 0)?;
        part.ten = part.ten.checked_add(PREFIXES.get(index)?.ten)?;
        part.prefix = u8::try_from(index + 1).ok()?;
        Some(Self::build(List::one(part), Ratio::of(&part), None))
    }

    /// The same parts with the same powers, in any order, and the same zero?
    pub(super) fn is_same(&self, other: &Self) -> bool {
        let (a, b): (Vec<_>, Vec<_>) = (self.parts().collect(), other.parts().collect());
        let zero = |u: &Self| u.offset.map(|o| (o.num, o.den));
        a.len() == b.len() && a.iter().all(|p| b.contains(p)) && zero(self) == zero(other)
    }
}

/// For tests over the whole table: a unit without its dimension.
pub const fn untyped(part: Part) -> Unit<super::tables::kind::Ratio> {
    let base = Ratio::of(&part);
    let ratio = if part.halves % 2 == 0 {
        base.pow(part.halves / 2)
    } else {
        base.sqrt().pow(part.halves)
    };
    Unit::build(List::one(part), ratio, None)
}
