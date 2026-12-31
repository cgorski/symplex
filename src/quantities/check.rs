//! Checking formulas: the dimension of an expression, found from the
//! dimensions its symbols were declared with, and what follows from it.
//!
//! One bottom-up pass with an explicit stack.  Inside it the powers of the
//! base quantities are exact fractions: `cbrt(a*b*c)` is a length though
//! `cbrt(a)` alone has no dimension in half steps.  A power that is no number
//! (`V^gamma`) is carried along, for it can cancel: `p*V^gamma` on both sides
//! of an equation.

mod formula;

use self::formula::Formula;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::{SmallVec, smallvec};

use super::Quantity;
use super::any::AnyUnit;
use super::kinds::QuantityKind;
use super::quantity::unit_of;
use super::tables::KINDS;
use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::base::arena::Arena;
use crate::base::dimension::{DimValue, Style, write};
use crate::base::errors::{LimitKind, SymplexError};
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::{Q, gcd_u64};
use crate::base::symbol::describe_dimension;
use crate::base::truth::Truth;
use crate::base::walk::{self, Binder};
use crate::domains::exact_matrix::QMatrix;
use crate::num::Integer;

// ═══════════════════════════════════════════════════════════════════════════
// Dimensions with exact powers
// ═══════════════════════════════════════════════════════════════════════════

/// A power of a base quantity, in lowest terms with a positive denominator.
/// Numerator and denominator stay below [`MAX_PART`], so a sum or a product of
/// two of them fits.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Power {
    numer: i64,
    denom: i64,
}

impl Power {
    /// `numer/denom` for `denom > 0`.
    fn new(numer: i64, denom: i64) -> Self {
        let g = i64::try_from(gcd_u64(numer.unsigned_abs(), denom.unsigned_abs())).unwrap_or(1);
        Power {
            numer: numer / g,
            denom: denom / g,
        }
    }

    fn from_integer(numer: i64) -> Self {
        Power { numer, denom: 1 }
    }

    fn zero() -> Self {
        Power::from_integer(0)
    }

    fn one() -> Self {
        Power::from_integer(1)
    }

    fn is_zero(self) -> bool {
        self.numer == 0
    }

    fn is_one(self) -> bool {
        self == Power::one()
    }

    fn is_integer(self) -> bool {
        self.denom == 1
    }
}

impl std::ops::Neg for Power {
    type Output = Power;
    fn neg(self) -> Power {
        Power {
            numer: -self.numer,
            denom: self.denom,
        }
    }
}

impl std::ops::Add for Power {
    type Output = Power;
    fn add(self, b: Power) -> Power {
        Power::new(
            self.numer * b.denom + b.numer * self.denom,
            self.denom * b.denom,
        )
    }
}

impl std::ops::Mul for Power {
    type Output = Power;
    fn mul(self, b: Power) -> Power {
        Power::new(self.numer * b.numer, self.denom * b.denom)
    }
}

impl std::fmt::Display for Power {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.denom {
            1 => write!(f, "{}", self.numer),
            _ => write!(f, "{}/{}", self.numer, self.denom),
        }
    }
}

const MAX_PART: i64 = 1 << 30;

/// The most exponents of one dimension that are no numbers: they are looked
/// through one after the other.
const MAX_OPEN: usize = 1_000;

fn bounded(power: Power) -> Option<Power> {
    (power.numer.abs() <= MAX_PART && power.denom <= MAX_PART).then_some(power)
}

fn to_power(q: &Q) -> Option<Power> {
    let (numer, denom) = (q.numer().to_i64()?, q.denom().to_i64()?);
    // Bounded before anything is computed with it; `Q` is in lowest terms.
    bounded(Power {
        numer: numer.max(-i64::MAX),
        denom,
    })
}

/// The powers of the seven base quantities, in the order of [`DimValue`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct Powers([Power; 7]);

impl Default for Powers {
    fn default() -> Self {
        Powers([Power::zero(); 7])
    }
}

impl Powers {
    fn of(dim: DimValue) -> Self {
        Powers(dim.0.map(|halves| Power::new(i64::from(halves), 2)))
    }

    fn is_none(&self) -> bool {
        self.0.iter().all(|p| p.is_zero())
    }

    /// Multiply by `other^times`; `None` beyond [`MAX_PART`].
    fn add(&mut self, other: &Powers, times: Power) -> Option<()> {
        for (mine, theirs) in self.0.iter_mut().zip(&other.0) {
            *mine = bounded(*mine + bounded(*theirs * times)?)?;
        }
        Some(())
    }

    /// As a value in half steps, if it is one.
    fn halves(&self) -> Option<DimValue> {
        let mut out = [0i8; 7];
        for (half, power) in out.iter_mut().zip(&self.0) {
            let doubled = *power * Power::from_integer(2);
            if !doubled.is_integer() {
                return None;
            }
            *half = i8::try_from(doubled.numer).ok()?;
        }
        Some(DimValue(out))
    }

    /// In base units, also with a power that is no half step:
    /// `kg^(1/3)·m^(2/3)`.
    fn in_base_units(&self) -> String {
        if let Some(dim) = self.halves() {
            return dim.to_string();
        }
        let [length, mass, time, current, temperature, amount, luminous] = self.0;
        [
            ("kg", mass),
            ("m", length),
            ("s", time),
            ("A", current),
            ("K", temperature),
            ("mol", amount),
            ("cd", luminous),
        ]
        .iter()
        .filter(|(_, power)| !power.is_zero())
        .map(|(unit, power)| match power.is_integer() {
            true if power.is_one() => (*unit).to_owned(),
            true => format!("{unit}^{power}"),
            false => format!("{unit}^({power})"),
        })
        .collect::<Vec<_>>()
        .join("·")
    }
}

/// The factors of a term of an exponent that are no numbers: `gamma` in
/// `2*gamma`.  Compared with [`same_factors`].
type Factors = SmallVec<[ExprId; 2]>;

/// Are the products equal?  Their order can differ: `(V^a)^b` and `V^(a*b)`.
fn same_factors(a: &Factors, b: &Factors) -> bool {
    let count = |list: &Factors, x: &ExprId| list.iter().filter(|y| *y == x).count();
    a.len() == b.len() && a.iter().all(|x| count(a, x) == count(b, x))
}

/// An exponent: a number plus multiples of what is no number.
struct Exponent {
    number: Power,
    open: SmallVec<[(Factors, Power); 1]>,
}

impl Exponent {
    /// Read off the canonical form of `id`; `None` for a number beyond
    /// [`MAX_PART`].
    fn read(arena: &Arena, id: ExprId) -> Option<Self> {
        let mut out = Exponent {
            number: Power::zero(),
            open: SmallVec::new(),
        };
        let one = [id];
        let terms = match arena.node(id) {
            ExprNode::Add(terms) => &terms[..],
            _ => &one,
        };
        for &term in terms {
            let (mut coefficient, term) = match arena.node(term) {
                ExprNode::Neg(inner) => (-Power::one(), *inner),
                _ => (Power::one(), term),
            };
            let one = [term];
            let factors = match arena.node(term) {
                ExprNode::Mul(factors) => &factors[..],
                _ => &one,
            };
            let mut open = Factors::new();
            for &factor in factors {
                match arena.as_num(factor) {
                    Some(q) => coefficient = bounded(coefficient * to_power(q)?)?,
                    None => open.push(factor),
                }
            }
            if open.is_empty() {
                out.number = bounded(out.number + coefficient)?;
            } else {
                out.open.push((open, coefficient));
            }
        }
        Some(out)
    }
}

/// A dimension: fixed powers, and powers times an exponent that is no
/// number.  `p*V^gamma` is `kg/(m·s²)` and `gamma` times `m³`.
#[derive(Clone, PartialEq, Default)]
struct Form {
    fixed: Powers,
    open: Vec<(Factors, Powers)>,
}

impl Form {
    fn of(dim: DimValue) -> Self {
        Form {
            fixed: Powers::of(dim),
            open: Vec::new(),
        }
    }

    fn is_pure(&self) -> bool {
        self.fixed.is_none() && self.open.is_empty()
    }

    fn add_open(&mut self, factors: &Factors, powers: &Powers, times: Power) -> Option<()> {
        if self.open.len() > MAX_OPEN {
            return None;
        }
        let at = match self.open.iter().position(|(f, _)| same_factors(f, factors)) {
            Some(at) => at,
            None => {
                self.open.push((factors.clone(), Powers::default()));
                self.open.len() - 1
            }
        };
        let entry = self.open.get_mut(at)?;
        entry.1.add(powers, times)?;
        if entry.1.is_none() {
            self.open.swap_remove(at);
        }
        Some(())
    }

    /// Multiply by `other^times`; `None` out of range.
    fn add(&mut self, other: &Form, times: Power) -> Option<()> {
        self.fixed.add(&other.fixed, times)?;
        for (factors, powers) in &other.open {
            self.add_open(factors, powers, times)?;
        }
        Some(())
    }

    /// `self^exponent`; `None` out of range.
    fn raised(&self, exponent: &Exponent) -> Option<Form> {
        let mut out = Form::default();
        out.add(self, exponent.number)?;
        for (factors, times) in &exponent.open {
            out.add_open(factors, &self.fixed, *times)?;
            for (mine, powers) in &self.open {
                let both: Factors = mine.iter().chain(factors).copied().collect();
                out.add_open(&both, powers, *times)?;
            }
        }
        Some(out)
    }
}

/// What the pass knows of a node.
#[derive(Clone, PartialEq)]
enum Value {
    /// Zero and the infinities fit every dimension.  A symbol without a
    /// dimension counts as one until the pass ends, with an error that names
    /// it.
    Any,
    Of(Form),
}

impl Value {
    fn pure() -> Self {
        Value::Of(Form::default())
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Words
// ═══════════════════════════════════════════════════════════════════════════

/// The names that say more than the unit, for a dimension that several kinds
/// share: an energy, though a torque has the same.
const SPOKEN: [&str; 2] = ["Energy", "Pressure"];

/// A dimension in the words of a message: `an energy (J)`, `a velocity
/// (m/s)`, `a quantity in m²/s²`.
fn in_words(dim: DimValue) -> String {
    let plain = describe_dimension(dim);
    if !plain.starts_with("a quantity in") {
        return plain;
    }
    let mut kinds = KINDS.iter().filter(|k| k.dim == dim);
    let kind = match (kinds.next(), kinds.next()) {
        (Some(only), None) if !only.is_choice => Some(only),
        _ => KINDS
            .iter()
            .find(|k| k.dim == dim && SPOKEN.contains(&k.name)),
    };
    let Some(kind) = kind else { return plain };
    let unit = match kind.unit {
        [] => dim.to_string(),
        unit => write(Style::Unicode, unit.iter().copied()),
    };
    kind_in_words(kind.name, &unit)
}

/// `MagneticFlux` as `a magnetic flux (Wb)`.
fn kind_in_words(kind: &str, unit: &str) -> String {
    let mut name = String::new();
    for c in kind.chars() {
        if c.is_uppercase() && !name.is_empty() {
            name.push(' ');
        }
        name.extend(c.to_lowercase());
    }
    let article = match name.as_bytes().first() {
        Some(b'a' | b'e' | b'i' | b'o') => "an",
        _ => "a",
    };
    format!("{article} {name} ({unit})")
}

/// The longest text of a term in a message, in characters.
const MAX_TEXT: usize = 72;

/// Terms with more parts than this are not printed at all.
const MAX_PRINTED: u32 = 2_000;

/// The text of an expression, shortened in the middle.
fn text_of(arena: &Arena, id: ExprId) -> String {
    let parts = arena.facts(id).tree_size;
    if parts > MAX_PRINTED {
        return format!("(an expression with {parts} parts)");
    }
    shortened(&arena.display(id).to_string())
}

fn shortened(text: &str) -> String {
    let length = text.chars().count();
    if length <= MAX_TEXT {
        return text.to_owned();
    }
    let head: String = text.chars().take(MAX_TEXT - 22).collect();
    let tail: String = text.chars().skip(length - 18).collect();
    format!("{head} … {tail}")
}

fn form_in_words(arena: &Arena, form: &Form) -> String {
    if form.open.is_empty() {
        return match form.fixed.halves() {
            Some(dim) => in_words(dim),
            None => format!("a quantity in {}", form.fixed.in_base_units()),
        };
    }
    let mut parts = Vec::new();
    if !form.fixed.is_none() {
        parts.push(form.fixed.in_base_units());
    }
    for (factors, powers) in &form.open {
        let exponent: Vec<String> = factors.iter().map(|&f| text_of(arena, f)).collect();
        let power = [powers.in_base_units(), exponent.join("*")]
            .map(|t| match t.chars().all(|c| c.is_ascii_alphanumeric()) {
                true => t,
                false => format!("({t})"),
            })
            .join("^");
        parts.push(power);
    }
    format!("a quantity in {}", parts.join("·"))
}

/// `a`, `a and b`, `a, b and c`; at most six, and how many more.
fn list(names: &[String]) -> String {
    const SHOWN: usize = 6;
    let quoted: Vec<String> = names.iter().take(SHOWN).map(|n| format!("`{n}`")).collect();
    match quoted.as_slice() {
        [] => String::new(),
        [one] => one.clone(),
        all if names.len() > SHOWN => {
            format!("{} and {} more", all.join(", "), names.len() - SHOWN)
        }
        [front @ .., last] => format!("{} and {last}", front.join(", ")),
    }
}

/// Why there is no dimension.
enum Trouble {
    /// Dimensions that do not agree.
    Wrong(String),
    /// Names without a dimension.
    Undeclared(String),
    /// Whether they agree depends on the value of an exponent.
    Open(String),
    TooLarge,
}

impl Trouble {
    fn into_error(self, operation: &'static str) -> SymplexError {
        match self {
            Trouble::Wrong(reason) | Trouble::Undeclared(reason) => {
                SymplexError::invalid_argument(operation, reason)
            }
            Trouble::Open(reason) => SymplexError::undetermined(operation, reason),
            Trouble::TooLarge => {
                SymplexError::size_limit(operation, LimitKind::ExpressionNodes, MAX_STEPS, None)
            }
        }
    }

    /// The same, with `after` behind the reason.
    fn followed_by(self, after: &str) -> Self {
        match self {
            Trouble::Wrong(reason) => Trouble::Wrong(reason + after),
            other => other,
        }
    }

    /// The same, with `before` in front of the reason.
    fn within(self, before: &str) -> Self {
        match self {
            Trouble::Wrong(reason) => Trouble::Wrong(format!("{before}{reason}")),
            Trouble::Undeclared(reason) => Trouble::Undeclared(format!("{before}{reason}")),
            Trouble::Open(reason) => Trouble::Open(format!("{before}{reason}")),
            Trouble::TooLarge => Trouble::TooLarge,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// The pass
// ═══════════════════════════════════════════════════════════════════════════

/// The most steps of one pass.  A step is a node in a scope: without bound
/// variables an expression takes two per node, and nested sums can need a
/// shared part once for each scope.  Four million take about a second.
const MAX_STEPS: u64 = 1 << 22;

/// An operand whose dimension is compared, and what a message calls it.
struct Operand {
    noun: &'static str,
    id: ExprId,
    value: Value,
}

/// A bound variable: the index of a sum, the variable of an integral.
struct Bound {
    outer: u32,
    var: ExprId,
    value: Value,
}

enum Step {
    Enter(ExprId, u32),
    /// The bounds are done: what is the variable, and then the body.
    Bind(ExprId, u32),
    /// The operands are done.  The second scope is that of the body.
    Leave(ExprId, u32, u32),
}

struct Pass<'a> {
    arena: &'a Arena,
    values: FxHashMap<(ExprId, u32), Value>,
    /// Scope 0 binds nothing, and has no entry: scope `n` is `bound[n - 1]`.
    bound: Vec<Bound>,
    /// The scopes that bind this variable directly inside that scope.
    scopes: FxHashMap<(u32, ExprId), SmallVec<[u32; 1]>>,
    /// The names without a dimension.
    undeclared: FxHashSet<String>,
    /// The exponents that are asked for, and what they have to fulfil: each
    /// form must be a pure number.
    unknowns: Vec<ExprId>,
    equations: Vec<Form>,
    /// The nodes that are numbers only up to the logarithm of a unit.
    logarithms: FxHashMap<(ExprId, u32), Vec<Loose>>,
    steps: u64,
}

/// What the logarithm of a quantity leaves in a term: with `n*ln(V)` the
/// value depends on the unit of `V`, and `n*ln(V1) - n*ln(V2)` does not.
/// Integrals come out in that form.
#[derive(Clone)]
struct Loose {
    /// The other factors of the term, and an exponent inside the logarithm
    /// that is no number: `ln(V^n)` is `n*ln(V)`.
    times: Factors,
    /// The dimension in the logarithm, to the power of the number in front.
    powers: Powers,
    /// The logarithm, and the dimension of its argument, for the message.
    ln: ExprId,
    argument: Form,
}

impl<'a> Pass<'a> {
    fn new(arena: &'a Arena) -> Self {
        Pass {
            arena,
            values: FxHashMap::default(),
            bound: Vec::new(),
            scopes: FxHashMap::default(),
            undeclared: FxHashSet::default(),
            unknowns: Vec::new(),
            equations: Vec::new(),
            logarithms: FxHashMap::default(),
            steps: 0,
        }
    }

    fn text(&self, id: ExprId) -> String {
        text_of(self.arena, id)
    }

    fn words(&self, form: &Form) -> String {
        form_in_words(self.arena, form)
    }

    fn out_of_range(&self, id: ExprId) -> Trouble {
        Trouble::Wrong(format!(
            "in {}: the powers of a dimension are too large or too many",
            self.text(id)
        ))
    }

    /// The value of `root`, with everything below it checked.
    fn run(&mut self, root: ExprId) -> Result<Value, Trouble> {
        let mut stack = vec![Step::Enter(root, 0)];
        while let Some(step) = stack.pop() {
            self.steps += 1;
            if self.steps > MAX_STEPS {
                return Err(Trouble::TooLarge);
            }
            match step {
                Step::Enter(id, scope) => {
                    if self.values.contains_key(&(id, scope)) {
                        continue;
                    }
                    if let Some(binder) = walk::binder(self.arena, id) {
                        stack.push(Step::Bind(id, scope));
                        stack.extend(binder.outer.iter().map(|&c| Step::Enter(c, scope)));
                        continue;
                    }
                    stack.push(Step::Leave(id, scope, scope));
                    match self.arena.node(id) {
                        ExprNode::PhysicalConstant(_, value) => {
                            if self.is_made_of_constants(*value) {
                                stack.push(Step::Enter(*value, 0));
                            }
                        }
                        node => node.for_each_child(|c| stack.push(Step::Enter(c, scope))),
                    }
                }
                Step::Bind(id, scope) => {
                    let Some(binder) = walk::binder(self.arena, id) else {
                        continue;
                    };
                    let inner = self.bind(id, &binder, scope)?;
                    stack.push(Step::Leave(id, scope, inner));
                    stack.extend(binder.scoped.iter().map(|&c| Step::Enter(c, inner)));
                }
                Step::Leave(id, scope, inner) => {
                    self.no_loose_operand(id, scope, inner)?;
                    let value = self.value(id, scope, inner)?;
                    self.values.insert((id, scope), value);
                }
            }
        }
        if let Some([first, ..]) = self.logarithms.get(&(root, 0)).map(Vec::as_slice) {
            return Err(self.loose(first));
        }
        Ok(self.at(root, 0))
    }

    /// The value found for an operand.  Every operand is done before its
    /// parent.
    fn at(&self, id: ExprId, scope: u32) -> Value {
        self.values.get(&(id, scope)).cloned().unwrap_or(Value::Any)
    }

    // ── names ──────────────────────────────────────────────────────────

    fn miss(&mut self, name: String) -> Value {
        self.undeclared.insert(name);
        Value::Any
    }

    /// The dimension the symbol was declared with.
    fn declared(&self, id: ExprId) -> Option<DimValue> {
        match self.arena.node(id) {
            ExprNode::Symbol(name) => self.arena.symbols.dimension(*name),
            _ => None,
        }
    }

    /// The value of a variable bound in `scope` or around it.
    fn bound_value(&self, var: ExprId, mut scope: u32) -> Option<&Value> {
        while let Some(at) = scope.checked_sub(1) {
            let bound = self.bound.get(at as usize)?;
            if bound.var == var {
                return Some(&bound.value);
            }
            scope = bound.outer;
        }
        None
    }

    fn symbol(&mut self, id: ExprId, scope: u32) -> Value {
        if let Some(value) = self.bound_value(id, scope) {
            return value.clone();
        }
        if self.unknowns.contains(&id) {
            return Value::pure();
        }
        match self.declared(id) {
            Some(dim) => Value::Of(Form::of(dim)),
            None => self.miss(self.text(id)),
        }
    }

    /// Does the value of a constant name other constants?  ħ is ℎ/(2π).
    fn is_made_of_constants(&self, value: ExprId) -> bool {
        self.arena.as_num(value).is_none()
            && walk::post_order_ids(self.arena, value)
                .iter()
                .any(|&id| matches!(self.arena.node(id), ExprNode::PhysicalConstant(..)))
    }

    /// A constant with a name and a value: one of the library, known by
    /// both, or one whose name has a dimension.
    fn constant(&mut self, id: ExprId, value: ExprId) -> Value {
        let ExprNode::PhysicalConstant(name, _) = self.arena.node(id) else {
            return Value::Any;
        };
        let text = self.arena.symbol_name(*name);
        if let Some(dim) = library_constant(self.arena, text, value) {
            return Value::Of(Form::of(dim));
        }
        if let Some(dim) = self.arena.symbols.dimension(*name) {
            return Value::Of(Form::of(dim));
        }
        if self.is_made_of_constants(value) {
            return self.at(value, 0);
        }
        self.miss(text.to_owned())
    }

    // ── bound variables ────────────────────────────────────────────────

    /// The scope of the body of `id`: its variable has the dimension it was
    /// declared with, or else that of the bounds.  An index counts.
    fn bind(&mut self, id: ExprId, binder: &Binder, scope: u32) -> Result<u32, Trouble> {
        let declared = self.declared(binder.var);
        let counts = matches!(
            self.arena.node(id),
            ExprNode::Sum(..) | ExprNode::Product_(..) | ExprNode::ImageSet(..)
        );
        let value = match declared {
            Some(dim) if counts && dim != DimValue::default() => {
                return Err(Trouble::Wrong(format!(
                    "in {}: the index counts, but `{}` is declared as {}; use another name for \
                     the index",
                    self.text(id),
                    self.text(binder.var),
                    in_words(dim)
                )));
            }
            Some(dim) => Value::Of(Form::of(dim)),
            None if counts => Value::pure(),
            None => {
                let mut bounds = binder.outer.iter().map(|&c| self.at(c, scope));
                let known = bounds.find(|v| *v != Value::Any);
                match known {
                    Some(Value::Of(form)) => match self.arena.node(id) {
                        // The other variable is one over this one.
                        ExprNode::LaplaceTransform(..) | ExprNode::InverseLaplaceTransform(..) => {
                            let mut inverse = Form::default();
                            inverse
                                .add(&form, -Power::one())
                                .ok_or_else(|| self.out_of_range(id))?;
                            Value::Of(inverse)
                        }
                        // The index of a root says nothing about the variable.
                        ExprNode::RootOf(..) => self.miss(self.text(binder.var)),
                        _ => Value::Of(form),
                    },
                    _ => self.miss(self.text(binder.var)),
                }
            }
        };
        let key = (scope, binder.var);
        let known = self.scopes.entry(key).or_default();
        for &scope in known.iter() {
            let same = scope
                .checked_sub(1)
                .and_then(|at| self.bound.get(at as usize));
            if same.is_some_and(|b| b.value == value) {
                return Ok(scope);
            }
        }
        self.bound.push(Bound {
            outer: scope,
            var: binder.var,
            value,
        });
        // At most `MAX_STEPS` scopes.
        let new = u32::try_from(self.bound.len()).map_err(|_| Trouble::TooLarge)?;
        known.push(new);
        Ok(new)
    }

    /// The dimension of a body must not change with its bound variable:
    /// `x^k` in a sum over `k`.
    fn steady(&self, id: ExprId, form: &Form, var: ExprId) -> Result<(), Trouble> {
        let changes = |f: &ExprId| walk::has_free_var(self.arena, *f, var);
        match form
            .open
            .iter()
            .any(|(factors, _)| factors.iter().any(changes))
        {
            false => Ok(()),
            true => Err(Trouble::Wrong(format!(
                "in {}: the dimension changes with `{}`: {}",
                self.text(id),
                self.text(var),
                self.words(form)
            ))),
        }
    }

    // ── comparisons ────────────────────────────────────────────────────

    /// Do the two agree?  Unknown if it depends on an exponent.  With an
    /// exponent that is asked for they do, and that is an equation for it.
    fn agree(&mut self, id: ExprId, a: &Form, b: &Form) -> Result<Truth, Trouble> {
        let mut difference = a.clone();
        difference
            .add(b, -Power::one())
            .ok_or_else(|| self.out_of_range(id))?;
        if difference.is_pure() {
            return Ok(Truth::True);
        }
        let asked = |f: &ExprId| self.unknowns.contains(f);
        let mut unknown = false;
        for (factors, _) in &difference.open {
            if factors.iter().any(asked) {
                unknown = true;
                if factors.len() > 1 {
                    let product: Vec<String> = factors.iter().map(|&f| self.text(f)).collect();
                    return Err(Trouble::Open(format!(
                        "in {}: the exponent {} is a product; only exponents that are sums of \
                         multiples of the unknown ones are solved",
                        self.text(id),
                        product.join("*")
                    )));
                }
            }
        }
        if unknown {
            self.equations.push(difference);
            return Ok(Truth::True);
        }
        Ok(if difference.open.is_empty() {
            Truth::False
        } else {
            Truth::Unknown
        })
    }

    /// The one value of several operands.  An error quotes two of them: the
    /// first, and the first that is something else.
    fn same(&mut self, id: ExprId, operands: &[Operand]) -> Result<Value, Trouble> {
        let mut first: Option<(&Operand, &Form)> = None;
        let mut other: Option<(&Operand, &Form)> = None;
        let (mut like_first, mut like_other) = (0usize, 0usize);
        for operand in operands {
            let Value::Of(form) = &operand.value else {
                continue;
            };
            let Some((a, expected)) = first else {
                first = Some((operand, form));
                continue;
            };
            match self.agree(id, form, expected)? {
                Truth::True => like_first += 1,
                Truth::False if other.is_none() => other = Some((operand, form)),
                Truth::False => {
                    like_other += usize::from(other.is_some_and(|(_, known)| known == form));
                }
                Truth::Unknown => {
                    return Err(Trouble::Open(format!(
                        "in {}: {}, {}: whether they agree depends on the exponents",
                        self.text(id),
                        self.says(a, expected, 0),
                        self.says(operand, form, 0)
                    )));
                }
            }
        }
        match (first, other) {
            (None, _) => Ok(Value::Any),
            (Some((_, form)), None) => Ok(Value::Of(form.clone())),
            (Some((a, a_form)), Some((b, b_form))) => {
                let a_text = self.says(a, a_form, like_first);
                let b_text = self.says(b, b_form, like_other);
                // The one that stands alone comes first.
                let (one, two) = if like_first > like_other {
                    (b_text, a_text)
                } else {
                    (a_text, b_text)
                };
                Err(Trouble::Wrong(format!(
                    "in {}: {one}, {two}",
                    self.text(id)
                )))
            }
        }
    }

    /// `the term g*h*m is an energy (J)`.
    fn says(&self, operand: &Operand, form: &Form, more: usize) -> String {
        let more = match more {
            0 => String::new(),
            n => format!(", like {n} more"),
        };
        format!(
            "the {} {} is {}{more}",
            operand.noun,
            self.text(operand.id),
            self.words(form)
        )
    }

    fn operands(&self, noun: &'static str, ids: &[ExprId], scope: u32) -> Vec<Operand> {
        ids.iter()
            .map(|&id| Operand {
                noun,
                id,
                value: self.at(id, scope),
            })
            .collect()
    }

    /// Two operands of one dimension.
    fn pair(
        &mut self,
        id: ExprId,
        (a_noun, a): (&'static str, ExprId),
        (b_noun, b): (&'static str, ExprId),
        scope: u32,
    ) -> Result<Value, Trouble> {
        let pair = [
            Operand {
                noun: a_noun,
                id: a,
                value: self.at(a, scope),
            },
            Operand {
                noun: b_noun,
                id: b,
                value: self.at(b, scope),
            },
        ];
        self.same(id, &pair)
    }

    /// The operand must be a pure number.
    fn number(
        &mut self,
        id: ExprId,
        noun: &str,
        operand: ExprId,
        scope: u32,
    ) -> Result<(), Trouble> {
        let Value::Of(form) = self.at(operand, scope) else {
            return Ok(());
        };
        let words = |pass: &Self| {
            format!(
                "in {}: the {noun} {} is {}, and must be a pure number",
                pass.text(id),
                pass.text(operand),
                pass.words(&form)
            )
        };
        match self.agree(id, &form, &Form::default())? {
            Truth::True => Ok(()),
            Truth::False => Err(Trouble::Wrong(words(self))),
            Truth::Unknown => Err(Trouble::Open(words(self))),
        }
    }

    // ── logarithms ─────────────────────────────────────────────────────

    fn loose(&self, loose: &Loose) -> Trouble {
        let mut argument = loose.ln;
        self.arena.node(loose.ln).for_each_child(|c| argument = c);
        Trouble::Wrong(format!(
            "in {}: the argument {} is {}, and must be a pure number; ln(a/b) and ln(a) - ln(b) \
             are right if a and b have one dimension",
            self.text(loose.ln),
            self.text(argument),
            self.words(&loose.argument)
        ))
    }

    /// Only sums and products take a logarithm of a quantity.
    fn no_loose_operand(&self, id: ExprId, scope: u32, inner: u32) -> Result<(), Trouble> {
        let node = self.arena.node(id);
        if self.logarithms.is_empty()
            || matches!(node, ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Neg(_))
        {
            return Ok(());
        }
        let mut found = None;
        node.for_each_child(|c| {
            let of = |scope| self.logarithms.get(&(c, scope)).and_then(|l| l.first());
            found = found.or_else(|| of(scope).or_else(|| of(inner)));
        });
        found.map_or(Ok(()), |loose| Err(self.loose(loose)))
    }

    /// The logarithms of the terms, added: those of one dimension with
    /// opposite numbers in front cancel.
    fn add_logarithms(&mut self, id: ExprId, terms: &[ExprId], scope: u32) -> Result<(), Trouble> {
        if self.logarithms.is_empty() {
            return Ok(());
        }
        let mut sum: Vec<Loose> = Vec::new();
        for &term in terms {
            for loose in self.logarithms.get(&(term, scope)).into_iter().flatten() {
                self.steps += sum.len() as u64;
                if self.steps > MAX_STEPS {
                    return Err(Trouble::TooLarge);
                }
                match sum
                    .iter_mut()
                    .find(|l| same_factors(&l.times, &loose.times))
                {
                    Some(known) => known
                        .powers
                        .add(&loose.powers, Power::one())
                        .ok_or_else(|| self.out_of_range(id))?,
                    None => sum.push(loose.clone()),
                }
            }
        }
        sum.retain(|loose| !loose.powers.is_none());
        if !sum.is_empty() {
            self.logarithms.insert((id, scope), sum);
        }
        Ok(())
    }

    /// A product with a logarithm of a quantity: the other factors go along.
    fn multiply_logarithm(
        &mut self,
        id: ExprId,
        factors: &[ExprId],
        sign: Power,
        scope: u32,
    ) -> Result<(), Trouble> {
        if self.logarithms.is_empty() {
            return Ok(());
        }
        let mut with = factors
            .iter()
            .filter(|&&f| self.logarithms.contains_key(&(f, scope)));
        let (one, more) = (with.next(), with.next());
        let Some(&one) = one else { return Ok(()) };
        let mut list = self
            .logarithms
            .get(&(one, scope))
            .cloned()
            .unwrap_or_default();
        if let (Some(_), Some(first)) = (more, list.first()) {
            return Err(self.loose(first));
        }
        let mut number = sign;
        let mut others = Factors::new();
        for &factor in factors.iter().filter(|&&f| f != one) {
            let power = self.arena.as_num(factor).and_then(to_power);
            match power.and_then(|p| bounded(number * p)) {
                Some(product) => number = product,
                None => others.push(factor),
            }
        }
        for loose in &mut list {
            let mut powers = Powers::default();
            powers
                .add(&loose.powers, number)
                .ok_or_else(|| self.out_of_range(id))?;
            loose.powers = powers;
            loose.times.extend_from_slice(&others);
        }
        self.logarithms.insert((id, scope), list);
        Ok(())
    }

    // ── the rules ──────────────────────────────────────────────────────

    fn product(
        &self,
        id: ExprId,
        factors: impl IntoIterator<Item = (Value, i64)>,
    ) -> Result<Value, Trouble> {
        let mut product = Form::default();
        let mut any = false;
        for (value, times) in factors {
            match value {
                Value::Any => any = true,
                Value::Of(form) => product
                    .add(&form, Power::from_integer(times))
                    .ok_or_else(|| self.out_of_range(id))?,
            }
        }
        Ok(if any { Value::Any } else { Value::Of(product) })
    }

    fn raised(&self, id: ExprId, base: &Form, exponent: ExprId) -> Result<Form, Trouble> {
        Exponent::read(self.arena, exponent)
            .and_then(|e| base.raised(&e))
            .ok_or_else(|| self.out_of_range(id))
    }

    /// The value of the node `id`, whose operands are done: those of a body
    /// in the scope `inner`, the others in `scope`.
    fn value(&mut self, id: ExprId, scope: u32, inner: u32) -> Result<Value, Trouble> {
        let arena = self.arena;
        let pure = Ok(Value::pure());
        match arena.node(id) {
            ExprNode::Num(_) if arena.is_zero_structural(id) => Ok(Value::Any),
            ExprNode::Infinity
            | ExprNode::NegInfinity
            | ExprNode::ComplexInfinity
            | ExprNode::NaN => Ok(Value::Any),
            ExprNode::Num(_)
            | ExprNode::Pi
            | ExprNode::E
            | ExprNode::ImaginaryUnit
            | ExprNode::EulerGamma
            | ExprNode::Catalan
            | ExprNode::GoldenRatio
            | ExprNode::BoolTrue
            | ExprNode::BoolFalse
            | ExprNode::And(_)
            | ExprNode::Or(_)
            | ExprNode::Not(_) => pure,
            ExprNode::Symbol(_) => Ok(self.symbol(id, scope)),
            ExprNode::PhysicalConstant(_, value) => Ok(self.constant(id, *value)),

            ExprNode::Add(terms) => {
                self.add_logarithms(id, terms, scope)?;
                let terms = self.operands("term", terms, scope);
                self.same(id, &terms)
            }
            ExprNode::Min(items) | ExprNode::Max(items) => {
                let items = self.operands("argument", items, scope);
                self.same(id, &items)
            }
            ExprNode::Mul(factors) => {
                self.multiply_logarithm(id, factors, Power::one(), scope)?;
                self.product(id, factors.iter().map(|&f| (self.at(f, scope), 1)))
            }
            ExprNode::Pow(base, exponent) => {
                self.number(id, "exponent", *exponent, scope)?;
                match self.at(*base, scope) {
                    Value::Of(form) if !form.is_pure() => {
                        self.raised(id, &form, *exponent).map(Value::Of)
                    }
                    other => Ok(other),
                }
            }
            ExprNode::Neg(a) => {
                self.multiply_logarithm(id, &[*a], -Power::one(), scope)?;
                Ok(self.at(*a, scope))
            }
            // With exponents to be found, a condition for them.
            ExprNode::Ln(a) if self.unknowns.is_empty() => {
                if let Value::Of(form) = self.at(*a, scope)
                    && !form.is_pure()
                {
                    let loose = |times: Factors, powers: Powers| Loose {
                        times,
                        powers,
                        ln: id,
                        argument: form.clone(),
                    };
                    let mut list = vec![loose(Factors::new(), form.fixed)];
                    list.extend(form.open.iter().map(|(f, p)| loose(f.clone(), *p)));
                    list.retain(|loose| !loose.powers.is_none());
                    self.logarithms.insert((id, scope), list);
                }
                pure
            }
            ExprNode::Abs(a) | ExprNode::Re(a) | ExprNode::Im(a) | ExprNode::Conjugate(a) => {
                Ok(self.at(*a, scope))
            }
            // The sign of a quantity and its phase are numbers.
            ExprNode::Sign(_) | ExprNode::Heaviside(_) | ExprNode::Arg(_) => pure,
            // Its integral over the argument is 1.
            ExprNode::DiracDelta(a) => self.product(id, [(self.at(*a, scope), -1)]),
            ExprNode::Atan2(y, x) => {
                self.pair(id, ("argument", *y), ("argument", *x), scope)?;
                pure
            }
            ExprNode::Gt(a, b) | ExprNode::Ge(a, b) | ExprNode::Eq_(a, b) | ExprNode::Ne(a, b) => {
                self.pair(id, ("left side", *a), ("right side", *b), scope)?;
                pure
            }
            ExprNode::Piecewise(arms) => {
                let values: Vec<ExprId> = arms.iter().map(|&(value, _)| value).collect();
                let values = self.operands("branch", &values, scope);
                self.same(id, &values)
            }
            // What a function gives is declared for its name; what it takes
            // is its own business.
            ExprNode::Apply(name, _) => Ok(match arena.symbols.dimension(*name) {
                Some(dim) => Value::Of(Form::of(dim)),
                None => self.miss(arena.symbol_name(*name).to_owned()),
            }),

            ExprNode::Derivative(f, x) => {
                self.product(id, [(self.at(*f, scope), 1), (self.at(*x, scope), -1)])
            }
            ExprNode::Integral(f, x) => {
                self.product(id, [(self.at(*f, scope), 1), (self.at(*x, scope), 1)])
            }
            ExprNode::DefiniteIntegral(f, x, lo, hi) => {
                let x = self.variable(
                    id,
                    *x,
                    &[("lower bound", *lo), ("upper bound", *hi)],
                    scope,
                    inner,
                )?;
                let f = self.body(id, *f, inner)?;
                self.product(id, [(f, 1), (x, 1)])
            }
            ExprNode::Sum(f, _, lo, hi) => {
                self.number(id, "lower bound", *lo, scope)?;
                self.number(id, "upper bound", *hi, scope)?;
                self.body(id, *f, inner)
            }
            ExprNode::Product_(f, _, lo, hi) => {
                self.number(id, "lower bound", *lo, scope)?;
                self.number(id, "upper bound", *hi, scope)?;
                match self.body(id, *f, inner)? {
                    Value::Of(form) if !form.is_pure() => self.repeated(id, &form, *lo, *hi),
                    other => Ok(other),
                }
            }
            ExprNode::Limit(f, x, point) => {
                self.variable(id, *x, &[("point", *point)], scope, inner)?;
                self.body(id, *f, inner)
            }
            ExprNode::Subs(f, x, point) => {
                self.variable(id, *x, &[("point", *point)], scope, inner)?;
                self.body(id, *f, inner)
            }
            ExprNode::Residue(f, z, point) => {
                let z = self.variable(id, *z, &[("point", *point)], scope, inner)?;
                let f = self.body(id, *f, inner)?;
                self.product(id, [(f, 1), (z, 1)])
            }
            ExprNode::Series(f, x, point, order) => {
                self.number(id, "order", *order, scope)?;
                self.pair(id, ("variable", *x), ("point", *point), scope)?;
                Ok(self.at(*f, scope))
            }
            // ∫₀^∞ f(t)·exp(−s·t) dt, and back.
            ExprNode::LaplaceTransform(f, from, to)
            | ExprNode::InverseLaplaceTransform(f, from, to) => {
                let from = self
                    .bound_value(*from, inner)
                    .cloned()
                    .unwrap_or(Value::Any);
                let both = self.product(id, [(from.clone(), 1), (self.at(*to, scope), 1)])?;
                if let Value::Of(form) = both
                    && !form.is_pure()
                {
                    return Err(Trouble::Wrong(format!(
                        "in {}: the product of the two variables is {}, and must be a pure number",
                        self.text(id),
                        self.words(&form)
                    )));
                }
                let f = self.body(id, *f, inner)?;
                self.product(id, [(f, 1), (from, 1)])
            }
            ExprNode::RootOf(poly, x, index) => {
                self.number(id, "index", *index, scope)?;
                self.body(id, *poly, inner)?;
                Ok(self.bound_value(*x, inner).cloned().unwrap_or(Value::Any))
            }
            ExprNode::RootSum(_, body, _) => self.body(id, *body, inner),

            ExprNode::DSolve(..)
            | ExprNode::ConditionSet(..)
            | ExprNode::ImageSet(..)
            | ExprNode::EmptySet
            | ExprNode::UniversalSet
            | ExprNode::Interval(..)
            | ExprNode::FiniteSet(_)
            | ExprNode::SetUnion(_)
            | ExprNode::SetIntersection(_)
            | ExprNode::SetComplement(..) => Err(Trouble::Wrong(format!(
                "{} is no quantity: a set, or an equation to be solved, has no dimension",
                self.text(id)
            ))),

            // Every other function takes numbers and gives one.
            function => {
                let mut arguments: SmallVec<[ExprId; 4]> = smallvec![];
                function.for_each_child(|c| arguments.push(c));
                for argument in arguments {
                    self.number(id, "argument", argument, scope)?;
                }
                pure
            }
        }
    }

    /// The value of a bound variable, which that of its bounds agrees with.
    fn variable(
        &mut self,
        id: ExprId,
        var: ExprId,
        bounds: &[(&'static str, ExprId)],
        scope: u32,
        inner: u32,
    ) -> Result<Value, Trouble> {
        let value = self.bound_value(var, inner).cloned().unwrap_or(Value::Any);
        let mut operands = vec![Operand {
            noun: "variable",
            id: var,
            value,
        }];
        operands.extend(bounds.iter().map(|&(noun, id)| Operand {
            noun,
            id,
            value: self.at(id, scope),
        }));
        self.same(id, &operands)
    }

    fn body(&self, id: ExprId, body: ExprId, inner: u32) -> Result<Value, Trouble> {
        let value = self.at(body, inner);
        if let Value::Of(form) = &value
            && let Some(binder) = walk::binder(self.arena, id)
        {
            self.steady(id, form, binder.var)?;
        }
        Ok(value)
    }

    /// A product of `hi − lo + 1` factors of the dimension `form`.
    fn repeated(&self, id: ExprId, form: &Form, lo: ExprId, hi: ExprId) -> Result<Value, Trouble> {
        let mut out = form.clone();
        out.add(&self.raised(id, form, hi)?, Power::one())
            .and_then(|()| out.add(&self.raised(id, form, lo).ok()?, -Power::one()))
            .ok_or_else(|| self.out_of_range(id))?;
        // A product with the upper bound below the lower one is 1, or one
        // over the factors between: with numbers the count is known.
        if let (Some(lo), Some(hi)) = (self.arena.as_num(lo), self.arena.as_num(hi))
            && hi - lo + Q::one() < Q::zero()
        {
            return Err(Trouble::Open(format!(
                "in {}: the upper bound is below the lower one",
                self.text(id)
            )));
        }
        Ok(Value::Of(out))
    }

    // ── the end ────────────────────────────────────────────────────────

    /// `ctx.parse` reads `i` as the imaginary unit also where `i` is declared
    /// as a current: `U/i` would be a voltage.  An expression with that
    /// constant, in a context with that symbol, is refused.
    fn unambiguous(&self, ids: &[ExprId]) -> Result<(), Trouble> {
        let constants = [
            (ExprNode::E, "Euler's number", ["E", "e"]),
            (ExprNode::ImaginaryUnit, "the imaginary unit", ["I", "i"]),
        ];
        let symbols = &self.arena.symbols;
        let declared = |name: &str| symbols.get(name).and_then(|s| symbols.dimension(s));
        for (constant, what, mut letters) in constants {
            letters.sort_unstable_by_key(|letter| declared(letter).is_none());
            let [Some(dim), other] = letters.map(declared) else {
                continue;
            };
            let there = |&&id: &&ExprId| {
                walk::post_order_ids(self.arena, id)
                    .iter()
                    .any(|&id| *self.arena.node(id) == constant)
            };
            let Some(&id) = ids.iter().find(there) else {
                continue;
            };
            let [letter, second] = letters;
            let second = match other {
                Some(dim) => format!(", `{second}` as {}", in_words(dim)),
                None => String::new(),
            };
            return Err(Trouble::Wrong(format!(
                "{what} is in {}, and `{letter}` is declared as {}{second}: if the symbol is \
                 meant, write `ctx.symbol(\"{letter}\")` where `ctx.parse` read the constant, or \
                 give the text to `check_formulas`; if the constant is meant, use another name for \
                 the symbol",
                self.text(id),
                in_words(dim)
            )));
        }
        Ok(())
    }

    /// An error if a name had no dimension.
    fn all_declared(&self) -> Result<(), Trouble> {
        let mut names: Vec<String> = self.undeclared.iter().cloned().collect();
        names.sort_unstable();
        let Some(first) = names.first() else {
            return Ok(());
        };
        Err(Trouble::Undeclared(format!(
            "no dimension is declared for {}: declare a symbol with its kind, for a length \
             `Length::symbol(&ctx, \"{first}\")`, for a pure number `Ratio::symbol`, and any \
             name, also of a function or a constant, with `ctx.declare_dimension`",
            list(&names)
        )))
    }

    /// The dimension in half steps.
    fn finish(&self, id: ExprId, value: &Value) -> Result<DimValue, Trouble> {
        self.all_declared()?;
        let Value::Of(form) = value else {
            return Ok(DimValue::default());
        };
        if !form.open.is_empty() {
            return Err(Trouble::Open(format!(
                "the dimension of {} depends on the value of an exponent: it is {}",
                self.text(id),
                self.words(form)
            )));
        }
        form.fixed.halves().ok_or_else(|| {
            Trouble::Wrong(format!(
                "{} is {}: a dimension has whole and half powers, up to 63",
                self.text(id),
                self.words(form)
            ))
        })
    }

    /// Have the sides of an equation one dimension?
    fn sides(&mut self, sides: &[ExprId]) -> Result<(), Trouble> {
        const NOUNS: [&str; 2] = ["left side", "right side"];
        let noun = |at: usize| match sides.len() {
            0..=2 => NOUNS.get(at).copied().unwrap_or("side"),
            _ => "side",
        };
        let mut good: Vec<Operand> = Vec::new();
        let mut bad: Vec<(usize, Trouble)> = Vec::new();
        for (at, &id) in sides.iter().enumerate() {
            match self.run(id) {
                Ok(value) => good.push(Operand {
                    noun: noun(at),
                    id,
                    value,
                }),
                Err(Trouble::TooLarge) => return Err(Trouble::TooLarge),
                Err(trouble) => bad.push((at, trouble)),
            }
        }
        let several = bad.len() > 1;
        if let Some((at, trouble)) = bad.into_iter().next() {
            let also = if several { ", and so is another" } else { "" };
            // What the other side is tells which of the two terms is wrong.
            let after = good.iter().find_map(|o| match &o.value {
                Value::Of(form) => Some(format!("; {}", self.says(o, form, 0))),
                Value::Any => None,
            });
            let trouble = match sides.len() {
                1 => trouble,
                _ => trouble.within(&format!("the {} is inconsistent{also}: ", noun(at))),
            };
            return Err(match (trouble, after) {
                (Trouble::Wrong(text), Some(after)) => Trouble::Wrong(text + &after),
                (trouble, _) => trouble,
            });
        }
        self.all_declared()?;
        let mut first: Option<(&Operand, &Form)> = None;
        for side in &good {
            let Value::Of(form) = &side.value else {
                continue;
            };
            let Some((a, expected)) = first else {
                first = Some((side, form));
                continue;
            };
            let both = format!(
                "{}, {}",
                self.says(a, expected, 0),
                self.says(side, form, 0)
            );
            match self.agree(side.id, expected, form)? {
                Truth::True => {}
                Truth::False => {
                    let mut factor = expected.fixed;
                    let factor = factor
                        .add(&form.fixed, -Power::one())
                        .map(|()| format!(": left over right is in {}", factor.in_base_units()));
                    let factor = factor.filter(|_| sides.len() == 2).unwrap_or_default();
                    return Err(Trouble::Wrong(both + &factor));
                }
                Truth::Unknown => {
                    return Err(Trouble::Open(format!(
                        "{both}: whether they agree depends on the exponents"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The units that [`Unit::constant`](super::Unit::constant) gives a name in a
/// formula, by name and value: `c` with another value is not the speed of
/// light.  The letters of the books for Planck's and Newton's constant are
/// known as well, for a [`Context::physical_constant`].
fn library_constant(arena: &Arena, name: &str, value: ExprId) -> Option<DimValue> {
    let (number, pi) = rational_and_pi(arena, value)?;
    let ten = Q::from(10);
    let is_worth_it = |unit: &AnyUnit| {
        unit.single_part().is_some_and(|p| {
            i64::from(p.pi) == pi
                && Q::from_parts(p.num.into(), p.den.into()) * ten.powi(p.ten.into()) == number
        })
    };
    let symbols = match name {
        "e_0" => ["e", ""],
        // An hour, too.
        "h" => ["h", "h_P"],
        "G" => ["G_N", ""],
        name => [name, ""],
    };
    let known = symbols.into_iter().filter(|symbol| !symbol.is_empty());
    let mut units = known.filter_map(|symbol| AnyUnit::parse(symbol).ok());
    units.find(is_worth_it).map(|unit| unit.dimension())
}

/// `value` as a fraction times a power of π.
fn rational_and_pi(arena: &Arena, value: ExprId) -> Option<(Q, i64)> {
    let (mut number, mut pi) = (Q::one(), 0);
    let factors = match arena.node(value) {
        ExprNode::Mul(factors) => &factors[..],
        _ => std::slice::from_ref(&value),
    };
    for &factor in factors {
        match arena.node(factor) {
            ExprNode::Pi => pi += 1,
            ExprNode::Pow(base, power) if matches!(arena.node(*base), ExprNode::Pi) => {
                let power = arena.as_num(*power).filter(|p| p.is_integer())?;
                pi += power.trunc().to_i64()?;
            }
            _ => number *= arena.as_num(factor)?,
        }
    }
    Some((number, pi))
}

// ═══════════════════════════════════════════════════════════════════════════
// The public functions
// ═══════════════════════════════════════════════════════════════════════════

/// The dimension of a formula, from the dimensions its symbols were declared
/// with.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// let ctx = Context::new();
/// quantities!(ctx; m: Mass, g: Acceleration, h: Length, v: Velocity);
/// let energy = ctx.parse("m*g*h + m*v^2/2")?;
/// assert_eq!(dimension_of(&energy)?, Energy::dimension());
///
/// // A mistake is reported with the two terms that do not fit.
/// let e = dimension_of(&ctx.parse("m*g*h + v^2/2")?).unwrap_err();
/// assert_eq!(
///     e.to_string(),
///     "dimension_of: invalid argument: in g*h*m + 1/2*v^2: the term 1/2*v^2 is a quantity in \
///      m²/s², the term g*h*m is an energy (J)"
/// );
/// # Ok::<(), SymplexError>(())
/// ```
///
/// | | |
/// |---|---|
/// | `a + b`, `min`, `max`, the branches of a `Piecewise`, the sides of a condition | one dimension |
/// | `a*b`, `a^(p/q)` | multiplied; the powers of the result are whole or half |
/// | `a^n`, `n` a symbol | `n` is a number; if `a` is none, the powers must cancel: `(V1/V2)^n` |
/// | `sin`, `exp`, `ln`, `erf` and every function of the library but those below | takes numbers, gives one |
/// | `abs`, `re`, `im` | that of the argument |
/// | `ln(a) - ln(b)`, `c*ln(a) - c*ln(b)` | as `ln(a/b)`: right if `a` and `b` have one dimension |
/// | `sign`, `atan2(a, b)`, `heaviside` | a number; `a` and `b` have one dimension |
/// | `f(x)`, a function of one's own | what [`declare_dimension`](Context::declare_dimension) says of `f` |
/// | derivative, integral | divided by, multiplied by the variable |
/// | sum, limit, value at a point | that of the body; an index is a number |
/// | `0`, the infinities | fit everywhere; alone they count as a number |
///
/// A bound variable without a dimension takes that of its bounds.
///
/// **A number is a number.**  `ctx.int(1) * STANDARD_GRAVITY` holds 9.80665
/// and not its unit, so in a formula that is to be checked a constant is a
/// symbol, `Acceleration::symbol(&ctx, "g")`.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if two parts do not fit, with their text
/// and what they are; if a symbol, a function or a constant has no dimension
/// (it is never taken for a number); if the result has powers that are not half
/// steps; or if the imaginary unit is in the expression and `i` or `I` is
/// declared as a quantity, or Euler's number and `e` or `E`: it may stand there
/// by mistake, and `U/i` would be a voltage.
/// [`SymplexError::ComputationFailed`] if the answer depends on the value of an
/// exponent, as for `V^gamma`.
pub fn dimension_of(expr: &Ex) -> Result<DimValue, SymplexError> {
    let inner = expr.inner.read();
    let mut pass = Pass::new(&inner.arena);
    let id = expr.raw_id();
    pass.unambiguous(&[id])
        .and_then(|()| pass.run(id))
        .and_then(|value| pass.finish(id, &value))
        .map_err(|trouble| trouble.into_error("dimension_of"))
}

/// Do the two sides of an equation have one dimension?
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// let ctx = Context::new();
/// quantities!(ctx; m: Mass, c: Velocity, p: Momentum, E: Energy);
/// check_equation(E.si(), &ctx.parse("sqrt(p^2*c^2 + m^2*c^4)")?)?;
///
/// let e = check_equation(E.si(), &ctx.parse("m*c")?).unwrap_err();
/// assert_eq!(
///     e.to_string(),
///     "check_equation: invalid argument: the left side E is an energy (J), the right side c*m \
///      is a momentum (kg·m/s): left over right is in m/s"
/// );
/// # Ok::<(), SymplexError>(())
/// ```
///
/// Formulas that are text go through [`check_formulas`].
///
/// A power that is a symbol may stand on both sides: `p1*V1^gamma =
/// p2*V2^gamma` passes, though neither side has a dimension for itself.
///
/// # Errors
///
/// Those of [`dimension_of`], for either side, and one that says what the
/// sides are if they differ.
///
/// # Panics
///
/// If the sides belong to different contexts.
pub fn check_equation(lhs: &Ex, rhs: &Ex) -> Result<(), SymplexError> {
    let sides = [lhs.raw_id(), lhs.checked_id(rhs)];
    let inner = lhs.inner.read();
    let mut pass = Pass::new(&inner.arena);
    pass.unambiguous(&sides)
        .and_then(|()| pass.sides(&sides))
        .map_err(|trouble| trouble.into_error("check_equation"))
}

/// Checks formulas that are text, each for itself: one answer per formula, in
/// their order.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// let ctx = Context::new();
/// quantities!(ctx; m: Mass, c: Velocity, E: Energy, h: Action, f: Frequency);
/// let answers = check_formulas(&ctx, &["E = m*c^2", "E = m*c", "E = h*f = m*c^2"]);
/// assert!(answers[0].is_ok() && answers[2].is_ok());
/// assert_eq!(
///     answers[1].as_ref().unwrap_err().to_string(),
///     "check_formulas: invalid argument: `E = m*c`: the left side E is an energy (J), the right \
///      side c*m is a momentum (kg·m/s): left over right is in m/s"
/// );
/// # Ok::<(), SymplexError>(())
/// ```
///
/// The text is that of [`Context::parse`], with `=`, or a sign such as `<`,
/// between the sides; without one the formula has to be consistent in itself.
/// The signs of print are read too: `E = ½·m·v²`, `λ = h/(m·v)`, `√(l/g)`.  A
/// product is `m*v` or `m v`; `mv` is one name.
///
/// **A name that was declared with a dimension is that symbol**, also `E`,
/// `e`, `I` and `i`.  [`Context::parse`] reads them so too, once they are declared;
/// before that they are Euler's number and the imaginary unit.  With a charge
/// `e` write `exp(x)` for the exponential function.
///
/// What cancels while the text is read is gone before the check: `E = m*c^2 +
/// v - v` passes.
///
/// # Errors
///
/// In the place of a formula that cannot be read, or that
/// [`check_equation`] refuses.
pub fn check_formulas(
    ctx: &Context,
    formulas: &[impl AsRef<str>],
) -> Vec<Result<(), SymplexError>> {
    const OPERATION: &str = "check_formulas";
    let check = |formula: &str| {
        let quoted = format!("`{}`", shortened(formula));
        let formula = Formula::read(ctx, formula).map_err(|unread| {
            SymplexError::invalid_argument(
                OPERATION,
                format!(
                    "{quoted} cannot be read at position {}: {}",
                    unread.at, unread.reason
                ),
            )
        })?;
        let ids: Vec<ExprId> = formula.sides.iter().map(|side| side.raw_id()).collect();
        let inner = ctx.inner.read();
        let mut pass = Pass::new(&inner.arena);
        let checked = pass.sides(&ids);
        let undeclared = std::mem::take(&mut pass.undeclared);
        drop(inner);
        checked.map_err(|trouble| {
            let trouble = match trouble {
                Trouble::Undeclared(reason) => {
                    let mut names: Vec<&String> = undeclared.iter().collect();
                    names.sort_unstable();
                    let hint = names.iter().find_map(|n| formula.misspelled(ctx, n));
                    Trouble::Undeclared(hint.unwrap_or(reason))
                }
                other => other,
            };
            let read_as = |letter: &String| match letter.as_str() {
                "E" | "e" => format!("; `{letter}` is read as Euler's number"),
                _ => format!("; `{letter}` is read as the imaginary unit"),
            };
            let mut also: String = formula.constants.iter().map(read_as).collect();
            if !also.is_empty() {
                also.push_str(", a symbol of that name has to be declared");
            }
            let trouble = trouble.within(&format!("{quoted}: ")).followed_by(&also);
            trouble.into_error(OPERATION)
        })
    };
    formulas.iter().map(|f| check(f.as_ref())).collect()
}

/// The exponents that make a formula right: see [`find_exponents`].  In the
/// order in which they were asked for.
#[derive(Clone, Debug, PartialEq)]
pub enum Exponents {
    /// These, and no others.
    Unique(Vec<Ex>),
    /// Infinitely many.  An exponent that can be chosen stands for itself,
    /// the others are given by those.
    Family(Vec<Ex>),
    /// No exponents make the dimensions agree.
    None,
}

/// The exponents with which both sides have one dimension.
///
/// The force that keeps a mass on a circle depends on speed and radius.  How?
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// let ctx = Context::new();
/// quantities!(ctx; F: Force, m: Mass, v: Velocity, r: Length, g: Acceleration);
/// let (a, b) = (ctx.symbol("a"), ctx.symbol("b"));
/// let guess = m.si() * v.si().pow(&a) * r.si().pow(&b);
/// assert_eq!(
///     find_exponents(F.si(), &guess, &[&a, &b])?,
///     Exponents::Unique(vec![ctx.int(2), ctx.int(-1)]) // m·v²/r
/// );
///
/// // With gravity there is more than one way.
/// let c = ctx.symbol("c");
/// let guess = guess * g.si().pow(&c);
/// assert_eq!(
///     find_exponents(F.si(), &guess, &[&a, &b, &c])?,
///     Exponents::Family(vec![2 - 2 * &c, &c - 1, c.clone()])
/// );
/// # Ok::<(), SymplexError>(())
/// ```
///
/// The dimensions say nothing about a number in front, such as the ½ of
/// `m*v^2/2`, and nothing about a power of a pure number.
///
/// # Errors
///
/// Those of [`dimension_of`] for a part that is wrong whatever the exponents
/// are, such as a sum of a length and a time;
/// [`SymplexError::InvalidArgument`] for an unknown that is no symbol or has a
/// dimension;
/// [`SymplexError::ComputationFailed`] if an unknown is multiplied with
/// another symbol inside an exponent.
///
/// # Panics
///
/// If the arguments belong to different contexts.
pub fn find_exponents(lhs: &Ex, rhs: &Ex, unknowns: &[&Ex]) -> Result<Exponents, SymplexError> {
    const OPERATION: &str = "find_exponents";
    let (left, right) = (lhs.raw_id(), lhs.checked_id(rhs));
    let ids: Vec<ExprId> = unknowns.iter().map(|u| lhs.checked_id(u)).collect();
    let inner = lhs.inner.read();
    let arena = &inner.arena;
    if let Some(&no) = ids
        .iter()
        .find(|&&id| !matches!(arena.node(id), ExprNode::Symbol(_)))
    {
        return Err(SymplexError::invalid_argument(
            OPERATION,
            format!("the unknown {} is no symbol", text_of(arena, no)),
        ));
    }
    let mut pass = Pass::new(arena);
    for &id in &ids {
        if let Some(dim) = pass.declared(id)
            && dim != DimValue::default()
        {
            return Err(SymplexError::invalid_argument(
                OPERATION,
                format!(
                    "the unknown {} is declared as {}, and an exponent is a number",
                    text_of(arena, id),
                    in_words(dim)
                ),
            ));
        }
    }
    pass.unknowns.clone_from(&ids);
    let equations = pass
        .equations_of(left, right)
        .map_err(|trouble| trouble.into_error(OPERATION))?;
    let solution = solve_exponents(&ids, &equations).ok_or_else(|| {
        SymplexError::undetermined(
            OPERATION,
            "whether there are any depends on an exponent that is a symbol",
        )
    })?;
    drop(inner);
    let Some(solution) = solution else {
        return Ok(Exponents::None);
    };
    let ctx = lhs.context();
    let mut unique = true;
    let mut values = Vec::with_capacity(ids.len());
    for (number, terms) in solution {
        let mut value = ctx.from_rational(number);
        for (times, factors) in terms {
            unique &= !factors.iter().any(|f| ids.contains(f));
            let product = factors.iter().map(|&f| ctx.make_ex(f));
            value += product.fold(ctx.from_rational(times), |p, f| p * f);
        }
        values.push(value);
    }
    Ok(if unique {
        Exponents::Unique(values)
    } else {
        Exponents::Family(values)
    })
}

impl Pass<'_> {
    /// What must be a pure number for the two sides to agree.
    fn equations_of(&mut self, left: ExprId, right: ExprId) -> Result<Vec<Form>, Trouble> {
        self.unambiguous(&[left, right])?;
        let (a, b) = (self.run(left)?, self.run(right)?);
        self.all_declared()?;
        if let (Value::Of(a), Value::Of(b)) = (&a, &b)
            && !self.agree(right, a, b)?.is_true()
        {
            // No unknown is in the difference: without a solution.
            let mut difference = a.clone();
            difference
                .add(b, -Power::one())
                .ok_or_else(|| self.out_of_range(right))?;
            self.equations.push(difference);
        }
        Ok(std::mem::take(&mut self.equations))
    }
}

/// An exponent that was found: a number, and multiples of the unknowns that
/// stay free and of other exponents of the formula.
type Found = (Q, Vec<(Q, Factors)>);

/// Solves `form = pure number` for every form.  `None`: it depends on an
/// exponent that is not asked for; `Some(None)`: no solution.
fn solve_exponents(unknowns: &[ExprId], equations: &[Form]) -> Option<Option<Vec<Found>>> {
    let asked = |factors: &Factors| match factors.as_slice() {
        [one] => unknowns.iter().position(|u| u == one),
        _ => None,
    };
    let mut others: Vec<&Factors> = Vec::new();
    for (factors, _) in equations.iter().flat_map(|e| &e.open) {
        if asked(factors).is_none() && !others.iter().any(|o| same_factors(o, factors)) {
            others.push(factors);
        }
    }
    let n = unknowns.len();
    let wide = |p: Power| Q::from_parts(p.numer.into(), p.denom.into());
    // The unknowns, and on the other side the numbers and the other
    // exponents.
    let mut rows = Vec::with_capacity(7 * equations.len());
    for form in equations {
        for base in 0..7 {
            let mut row = vec![Q::zero(); n + 1 + others.len()];
            row[n] = -wide(form.fixed.0[base]);
            for (factors, powers) in &form.open {
                let power = wide(powers.0[base]);
                match asked(factors) {
                    Some(at) => row[at] = power,
                    None => {
                        if let Some(at) = others.iter().position(|o| same_factors(o, factors)) {
                            row[n + 1 + at] = -power;
                        }
                    }
                }
            }
            rows.push(row);
        }
    }
    let itself = |at: usize| (Q::one(), smallvec![unknowns[at]]);
    if rows.is_empty() {
        let free = (0..n).map(|at| (Q::zero(), vec![itself(at)])).collect();
        return Some(Some(free));
    }
    let height = rows.len();
    let (reduced, pivots) = QMatrix::new(rows).ok()?.rref_limited(n);
    for row in pivots.len()..height {
        if (0..others.len()).any(|k| !reduced[(row, n + 1 + k)].is_zero()) {
            return None;
        }
        if !reduced[(row, n)].is_zero() {
            return Some(None);
        }
    }
    let solution = (0..n).map(|at| {
        let Some(row) = pivots.iter().position(|&p| p == at) else {
            return (Q::zero(), vec![itself(at)]);
        };
        let mut terms = Vec::new();
        for (k, factors) in others.iter().enumerate() {
            let times = &reduced[(row, n + 1 + k)];
            if !times.is_zero() {
                terms.push((times.clone(), (*factors).clone()));
            }
        }
        for free in (0..n).filter(|c| !pivots.contains(c)) {
            let times = &reduced[(row, free)];
            if !times.is_zero() {
                terms.push((-times, smallvec![unknowns[free]]));
            }
        }
        (reduced[(row, n)].clone(), terms)
    });
    Some(Some(solution.collect()))
}

/// The independent products of these quantities that are pure numbers: what
/// the answer to a problem can depend on.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::quantities::*;
///
/// let ctx = Context::new();
/// quantities!(ctx; T: Time, m: Mass, l: Length, g: Acceleration);
/// // A pendulum: the mass drops out, and T = C·√(l/g).
/// let groups = dimensionless_groups(&[T.si(), m.si(), l.si(), g.si()])?;
/// assert_eq!(groups.len(), 1);
/// assert_eq!(groups[0], ctx.parse("T^2*g/l")?);
/// # Ok::<(), SymplexError>(())
/// ```
///
/// There are as many as there are quantities, less the independent dimensions
/// among them (Buckingham's theorem).  Which ones is a choice: the first
/// quantities of the list with independent dimensions appear in all groups,
/// and each of the others in one.  So name those to be repeated first: `[rho,
/// v, d, mu]` gives Reynolds' number `rho*v*d/mu`.  The powers are whole
/// numbers without a common divisor, and the first is positive.
///
/// A quantity that is a pure number already is a group by itself; one that is
/// given twice counts once.
///
/// # Errors
///
/// Those of [`dimension_of`] for each quantity, and
/// [`SymplexError::InvalidArgument`] for `0` and the infinities, which have
/// no dimension of their own.
///
/// # Panics
///
/// If the quantities belong to different contexts.
pub fn dimensionless_groups(quantities: &[&Ex]) -> Result<Vec<Ex>, SymplexError> {
    const OPERATION: &str = "dimensionless_groups";
    let Some(first) = quantities.first() else {
        return Ok(Vec::new());
    };
    let mut ids: Vec<ExprId> = Vec::new();
    for quantity in quantities {
        let id = first.checked_id(quantity);
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    let inner = first.inner.read();
    let mut pass = Pass::new(&inner.arena);
    let columns = pass
        .fixed_powers(&ids)
        .map_err(|trouble| trouble.into_error(OPERATION))?;
    drop(inner);
    let wide = |p: Power| Q::from_parts(p.numer.into(), p.denom.into());
    let matrix = QMatrix::from_fn(7, ids.len(), |base, at| wide(columns[at].0[base]))?;
    let ctx = first.context();
    let mut groups = Vec::new();
    for vector in matrix.nullspace() {
        let powers: Vec<&Q> = (0..ids.len()).map(|at| vector.get(at, 0)).collect();
        // Whole numbers without a common divisor, the first of them positive.
        let below = powers
            .iter()
            .fold(Integer::one(), |lcm, p| lcm.lcm(p.denom()));
        let whole: Vec<_> = powers
            .iter()
            .map(|p| (*p * Q::from(below.clone())).trunc())
            .collect();
        let mut divisor = whole.iter().fold(Integer::zero(), |gcd, p| gcd.gcd(p));
        if whole
            .iter()
            .find(|p| !p.is_zero())
            .is_some_and(|p| p.is_negative())
        {
            divisor = -divisor;
        }
        let mut group = ctx.one();
        for (&id, power) in ids.iter().zip(&whole) {
            let power = power.checked_div(&divisor).and_then(|p| p.to_i64());
            let power = power.ok_or_else(|| {
                SymplexError::invalid_argument(OPERATION, "a power of a group is too large")
            })?;
            if power != 0 {
                group *= ctx.make_ex(id).powi(power);
            }
        }
        groups.push(group);
    }
    Ok(groups)
}

impl Pass<'_> {
    /// The powers of each quantity, which are numbers.
    fn fixed_powers(&mut self, ids: &[ExprId]) -> Result<Vec<Powers>, Trouble> {
        self.unambiguous(ids)?;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            match self.run(id)? {
                Value::Of(form) if form.open.is_empty() => out.push(form.fixed),
                Value::Of(form) => {
                    self.finish(id, &Value::Of(form))?;
                }
                Value::Any => {
                    self.all_declared()?;
                    return Err(Trouble::Wrong(format!(
                        "{} has no dimension of its own",
                        self.text(id)
                    )));
                }
            }
        }
        Ok(out)
    }
}

impl Context {
    /// Says what a name measures, when that is known only while the program
    /// runs, and for what is no symbol: the function `x` of `x(t)`, or the
    /// name of a [`physical_constant`](Self::physical_constant).  Returns the
    /// symbol of that name.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, k: Stiffness, t: Time);
    /// // An oscillator: the function x(t) is a length.
    /// ctx.declare_dimension("x", Length::dimension())?;
    /// let x = ctx.function("x")?.apply(&[t.si()]);
    /// let force = m.si() * x.diff(t.si()).diff(t.si()) + k.si() * &x;
    /// assert_eq!(dimension_of(&force)?, Force::dimension());
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// Where the kind is known when the program is written,
    /// [`Quantity::symbol`] and [`quantities!`](crate::quantities!) are
    /// shorter.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if `name` is empty, or already
    /// declared with another dimension.
    pub fn declare_dimension(&self, name: &str, dimension: DimValue) -> Result<Ex, SymplexError> {
        let mut inner = self.inner.write();
        let id = inner.declare_with_dimension(name, &[], Some(dimension))?;
        drop(inner);
        Ok(self.make_ex(id))
    }
}

/// The door from a bare expression, with a check.
impl<K: QuantityKind> Quantity<K> {
    /// A bare expression as a quantity of this kind, if its dimension is that
    /// of the kind.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::*;
    ///
    /// let ctx = Context::new();
    /// quantities!(ctx; m: Mass, g: Acceleration, h: Length);
    /// let text = ctx.parse("m*g*h")?;
    /// let energy = Energy::try_from_ex(&text)?;
    /// assert_eq!(energy.to_string(), "g*h*m [J]");
    ///
    /// let e = Force::try_from_ex(&text).unwrap_err();
    /// assert_eq!(
    ///     e.to_string(),
    ///     "Quantity::try_from_ex: invalid argument: g*h*m is an energy (J), not a force (N)"
    /// );
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// The value counts in SI units.  `x * METER` takes any expression `x` for
    /// a **number** of metres and checks nothing; this function takes an
    /// expression that has the dimension already.
    ///
    /// Only the dimension is checked, for an expression knows nothing else:
    /// the same `m*g*h` is a [`Torque`](super::Torque) if you say so, and a
    /// sum of two temperatures a [`Temperature`](super::Temperature).
    ///
    /// # Errors
    ///
    /// Those of [`dimension_of`], and [`SymplexError::InvalidArgument`] for
    /// another dimension.
    pub fn try_from_ex(expr: &Ex) -> Result<Self, SymplexError> {
        let inner = expr.inner.read();
        let mut pass = Pass::new(&inner.arena);
        let id = expr.raw_id();
        let value = pass.unambiguous(&[id]).and_then(|()| pass.run(id));
        let checked = value.and_then(|value| {
            let found = pass.finish(id, &value)?;
            if value == Value::Any || found == K::DIM {
                return Ok(());
            }
            let wanted = if K::NAME.is_empty() {
                in_words(K::DIM)
            } else {
                match unit_of::<K>(Style::Unicode) {
                    unit if unit.is_empty() => kind_in_words(K::NAME, "a pure number"),
                    unit => kind_in_words(K::NAME, &unit),
                }
            };
            Err(Trouble::Wrong(format!(
                "{} is {}, not {wanted}",
                pass.text(id),
                in_words(found)
            )))
        });
        drop(inner);
        checked.map_err(|trouble| trouble.into_error("Quantity::try_from_ex"))?;
        Ok(Self::raw(expr.clone()))
    }
}
