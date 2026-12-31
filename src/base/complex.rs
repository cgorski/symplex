//! Complex analysis: real/imaginary decomposition, conjugation and argument.
//!
//! This module implements the canonical constructors behind
//! [`Arena::re`], [`Arena::im`], [`Arena::conjugate`] and [`Arena::arg`],
//! plus [`as_real_imag`], which splits any expression into its real and
//! imaginary parts: `expr = re + im·i`.
//!
//! # Design
//!
//! Nothing here *assumes* realness.  A symbol is only treated as real when
//! the assumption system ([`crate::base::assumptions`]) can prove it; every
//! other unknown quantity is represented by explicit
//! [`Re`](ExprNode::Re) / [`Im`](ExprNode::Im) / [`Arg`](ExprNode::Arg) /
//! [`Conjugate`](ExprNode::Conjugate) nodes.  This replaces the pre-0.2
//! behaviour of silently treating every bare symbol as real.
//!
//! Principal-branch semantics are used throughout: `arg(z) ∈ (−π, π]`,
//! `ln z = ln|z| + i·arg z`.  `conjugate` commutes with a function where
//! the function table's reflection rule says so ([`Func::spec`]`().conj`,
//! shared with `evalf`): everywhere for the entire and meromorphic
//! functions real on the real axis, and for a function with a branch cut
//! (`ln`, the inverse functions, `Ei`, `J_ν` of non-integer order, …) only
//! when the assumptions place the cut argument off the cut (a finite
//! non-real value, or a positive one for the cut `(−∞, 0]`).  Otherwise
//! the conjugate stays an unevaluated node unless the whole value is
//! provably real.
//!
//! [`Func::spec`]: crate::base::func::Func::spec
//!
//! All traversals are iterative (post-order over the DAG with a cache);
//! no recursion over expression trees.

use crate::base::arena::Arena;
use crate::base::assumptions::{AssumptionCache, Props};
use crate::base::func::{Conj, CutLine};
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::base::walk;
use num_bigint::BigInt;
use num_rational::Ratio;
use num_traits::{Signed, Zero};
use rustc_hash::FxHashMap;

// ═══════════════════════════════════════════════════════════════════════════
// Assumption helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Query a single property of `id` with a fresh assumption cache.
///
/// The cache reads symbol-level assumptions from the arena's symbol table,
/// so results agree with [`Context::query`](crate::api::context::Context::query)
/// for everything except properties that were asserted on *compound*
/// expressions via the context cache.
pub(crate) fn query_prop(arena: &Arena, id: ExprId, prop: Props) -> Option<bool> {
    let mut cache = AssumptionCache::new();
    cache.query(arena, id, prop)
}

/// Three-valued realness test: `Some(true)` if provably real, `Some(false)`
/// if provably not real, `None` if unknown.
pub(crate) fn is_real(arena: &Arena, id: ExprId) -> Option<bool> {
    query_prop(arena, id, Props::REAL)
}

/// Cheap structural test: is the node at `id` real-valued by construction
/// (a number, a real constant, `abs`, `re`, `im`, `arg`, …)?  `false` only
/// means "not obviously real", never "provably complex".
pub(crate) fn is_real_node(arena: &Arena, id: ExprId) -> bool {
    is_intrinsically_real(arena.node(id))
}

/// Nodes that are real-valued by definition regardless of their argument.
fn is_intrinsically_real(node: &ExprNode) -> bool {
    matches!(
        node,
        ExprNode::Num(_)
            | ExprNode::Pi
            | ExprNode::E
            | ExprNode::EulerGamma
            | ExprNode::Catalan
            | ExprNode::GoldenRatio
            | ExprNode::PhysicalConstant(_, _)
            | ExprNode::Infinity
            | ExprNode::NegInfinity
            | ExprNode::Abs(_)
            | ExprNode::Re(_)
            | ExprNode::Im(_)
            | ExprNode::Arg(_)
    )
}

// ═══════════════════════════════════════════════════════════════════════════
// Real / imaginary decomposition
// ═══════════════════════════════════════════════════════════════════════════

/// The decomposition of one sub-expression.
///
/// `exact` is `true` when the decomposition contains no opaque
/// `Re`/`Im`/`Arg`/`Conjugate` nodes that were introduced *for this
/// sub-expression* — i.e. the real and imaginary parts are fully determined
/// in terms of real quantities.  Products only distribute over factors that
/// are exact; inexact factors are grouped under a single `Re(∏)`/`Im(∏)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parts {
    /// Real part.
    pub(crate) re: ExprId,
    /// Imaginary part (a real quantity).
    pub(crate) im: ExprId,
    /// Whether the decomposition is free of opaque complex nodes.
    pub(crate) exact: bool,
}

/// Decompose `expr` into `(real_part, imaginary_part)` such that
/// `expr = real_part + imaginary_part * i`.
///
/// Symbols without a provable `Real` (or `Imaginary`) assumption yield
/// `Re(x)` / `Im(x)` nodes.
pub(crate) fn as_real_imag(arena: &mut Arena, expr: ExprId) -> (ExprId, ExprId) {
    let p = decompose(arena, expr);
    (p.re, p.im)
}

/// Full decomposition including the exactness flag.
pub(crate) fn decompose(arena: &mut Arena, expr: ExprId) -> Parts {
    let post_order = walk::post_order_ids(arena, expr);
    let mut cache: FxHashMap<ExprId, Parts> = FxHashMap::default();
    let mut assumptions = AssumptionCache::new();

    for &id in &post_order {
        let parts = decompose_node(arena, id, &cache, &mut assumptions);
        cache.insert(id, parts);
    }

    cache.get(&expr).copied().unwrap_or(Parts {
        re: expr,
        im: arena.zero,
        exact: true,
    })
}

/// Look up the cached decomposition of a child; falls back to an opaque
/// decomposition (never happens in a correct post-order walk).
fn child_parts(arena: &mut Arena, cache: &FxHashMap<ExprId, Parts>, id: ExprId) -> Parts {
    if let Some(p) = cache.get(&id) {
        *p
    } else {
        opaque(arena, id)
    }
}

/// The opaque decomposition `(Re(id), Im(id))`.
fn opaque(arena: &mut Arena, id: ExprId) -> Parts {
    let re = arena.intern(ExprNode::Re(id));
    let im = arena.intern(ExprNode::Im(id));
    Parts {
        re,
        im,
        exact: false,
    }
}

/// The trivially real decomposition `(id, 0)`.
fn real_parts(arena: &Arena, id: ExprId) -> Parts {
    Parts {
        re: id,
        im: arena.zero,
        exact: true,
    }
}

/// `exp(x)` with `exp(0) = 1` folded (the interner folds it too since
/// 0.30, see `canon::canon_function`; the short cut skips the lookup).
fn fexp(arena: &mut Arena, x: ExprId) -> ExprId {
    if x == arena.zero {
        arena.one
    } else {
        arena.exp(x)
    }
}
/// `sin(x)` with `sin(0) = 0` folded.
fn fsin(arena: &mut Arena, x: ExprId) -> ExprId {
    if x == arena.zero {
        arena.zero
    } else {
        arena.sin(x)
    }
}
/// `cos(x)` with `cos(0) = 1` folded.
fn fcos(arena: &mut Arena, x: ExprId) -> ExprId {
    if x == arena.zero {
        arena.one
    } else {
        arena.cos(x)
    }
}
/// `sinh(x)` with `sinh(0) = 0` folded.
fn fsinh(arena: &mut Arena, x: ExprId) -> ExprId {
    if x == arena.zero {
        arena.zero
    } else {
        arena.sinh(x)
    }
}
/// `cosh(x)` with `cosh(0) = 1` folded.
fn fcosh(arena: &mut Arena, x: ExprId) -> ExprId {
    if x == arena.zero {
        arena.one
    } else {
        arena.cosh(x)
    }
}

/// Complex product `(a + bi)(c + di)`.
///
/// A part that is structurally 0 is absent, not a factor: `(0 + 1i)(∞ + 0i)
/// = i·∞` has real part 0, not `0·∞ = nan` (up to 0.40 `re(i·∞)` and
/// `re(∞·x)` were `nan`; SymPy: `re(oo*I)` → 0, `re(oo*x)` → `oo*re(x)`).
fn cmul(arena: &mut Arena, a: ExprId, b: ExprId, c: ExprId, d: ExprId) -> (ExprId, ExprId) {
    let zero = arena.zero;
    let mut product = |u: ExprId, v: ExprId| {
        if u == zero || v == zero {
            zero
        } else {
            arena.mul(&[u, v])
        }
    };
    let ac = product(a, c);
    let bd = product(b, d);
    let ad = product(a, d);
    let bc = product(b, c);
    (arena.sub(ac, bd), arena.add(&[ad, bc]))
}

/// Complex reciprocal `1/(a + bi) = (a − bi)/(a² + b²)`; `1/a` and `−i/b`
/// when a part is structurally 0 (`a/a²` is `∞·∞⁻² = nan` for `a = ∞`).
fn cinv(arena: &mut Arena, a: ExprId, b: ExprId) -> (ExprId, ExprId) {
    if b == arena.zero {
        let minus_one = arena.neg_one;
        return (arena.pow(a, minus_one), arena.zero);
    }
    if a == arena.zero {
        let minus_one = arena.neg_one;
        let inv = arena.pow(b, minus_one);
        return (arena.zero, arena.neg(inv));
    }
    let two = arena.int(2);
    let a2 = arena.pow(a, two);
    let b2 = arena.pow(b, two);
    let denom = arena.add(&[a2, b2]);
    let re = arena.div(a, denom);
    let neg_b = arena.neg(b);
    let im = arena.div(neg_b, denom);
    (re, im)
}

/// Extract a small non-zero integer from a numeric node.
fn small_int(arena: &Arena, id: ExprId) -> Option<i64> {
    let r = arena.as_num(id)?;
    if !r.is_integer() {
        return None;
    }
    let n: i64 = r.to_integer().try_into().ok()?;
    Some(n)
}

/// Largest integer power that is expanded via repeated complex
/// multiplication.  Larger exponents stay as opaque `Re`/`Im` nodes.
const MAX_EXPANDED_POWER: i64 = 32;

/// The sign of the finite real nonzero `base` of a power: by the
/// assumptions, else, for a symbol-free base whose decomposition `bp` is
/// exact with imaginary part 0 (so the base is real), from its certified
/// value.  `None` when unknown (or the base may be 0 or infinite).
///
/// A negative symbol-free sum (`−√5/2 − 1/2`) gives `None` as well: its
/// powers keep opaque parts, by which `apart` recognises the imaginary
/// roots `±√(−√5/2 − 1/2)` of `x⁴ + x² − 1` and builds their real
/// quadratic term from both roots (`−√5/(5·(x² + √5/2 + 1/2))`); from
/// explicit parts its residue route leaves the coefficient as `2√φ/(−4φ^(3/2)
/// + 2√φ)`.
fn real_base_sign(
    arena: &mut Arena,
    base: ExprId,
    bp: &Parts,
    assumptions: &mut AssumptionCache,
) -> Option<std::cmp::Ordering> {
    if assumptions.query(arena, base, Props::FINITE) != Some(true) {
        return None;
    }
    let constant = walk::free_symbols(arena, base).is_empty();
    let negative_ok = !(constant && matches!(arena.node(base), ExprNode::Add(_)));
    if assumptions.query(arena, base, Props::POSITIVE) == Some(true) {
        return Some(std::cmp::Ordering::Greater);
    }
    if assumptions.query(arena, base, Props::NEGATIVE) == Some(true) {
        return negative_ok.then_some(std::cmp::Ordering::Less);
    }
    if bp.exact && bp.im == arena.zero && constant {
        let sign = crate::transforms::eval::certified_real_sign(arena, base)?;
        return (sign == std::cmp::Ordering::Greater || negative_ok).then_some(sign);
    }
    None
}

fn decompose_node(
    arena: &mut Arena,
    id: ExprId,
    cache: &FxHashMap<ExprId, Parts>,
    assumptions: &mut AssumptionCache,
) -> Parts {
    let node = arena.node(id).clone();

    // ── Intrinsically real nodes and anything the assumption system can
    //    prove real → (id, 0).
    if is_intrinsically_real(&node) || assumptions.query(arena, id, Props::REAL) == Some(true) {
        return real_parts(arena, id);
    }

    match node {
        ExprNode::ImaginaryUnit => Parts {
            re: arena.zero,
            im: arena.one,
            exact: true,
        },

        // Undefined quantities: both parts are NaN.
        ExprNode::ComplexInfinity | ExprNode::NaN => Parts {
            re: arena.nan,
            im: arena.nan,
            exact: true,
        },

        // Boolean and set-valued nodes have no complex structure; treat
        // them as inert.
        ExprNode::BoolTrue
        | ExprNode::BoolFalse
        | ExprNode::Gt(..)
        | ExprNode::Ge(..)
        | ExprNode::Eq_(..)
        | ExprNode::Ne(..)
        | ExprNode::And(_)
        | ExprNode::Or(_)
        | ExprNode::Not(_)
        | ExprNode::EmptySet
        | ExprNode::UniversalSet
        | ExprNode::Interval(..)
        | ExprNode::FiniteSet(_)
        | ExprNode::SetUnion(_)
        | ExprNode::SetIntersection(_)
        | ExprNode::SetComplement(..)
        | ExprNode::ConditionSet(..)
        | ExprNode::ImageSet(..) => real_parts(arena, id),

        // ── Symbols: pure-imaginary assumption → (0, −i·x); otherwise opaque.
        ExprNode::Symbol(_) => {
            if assumptions.query(arena, id, Props::IMAGINARY) == Some(true) {
                let neg_i = arena.neg(arena.i_unit);
                let im = arena.mul(&[neg_i, id]);
                Parts {
                    re: arena.zero,
                    im,
                    exact: true,
                }
            } else {
                opaque(arena, id)
            }
        }

        // ── Add: ℝ-linear.
        ExprNode::Add(ref children) => {
            let mut res: Vec<ExprId> = Vec::with_capacity(children.len());
            let mut ims: Vec<ExprId> = Vec::with_capacity(children.len());
            let mut exact = true;
            for &c in children.iter() {
                let p = child_parts(arena, cache, c);
                res.push(p.re);
                ims.push(p.im);
                exact &= p.exact;
            }
            Parts {
                re: arena.add(&res),
                im: arena.add(&ims),
                exact,
            }
        }

        // ── Neg.
        ExprNode::Neg(inner) => {
            let p = child_parts(arena, cache, inner);
            Parts {
                re: arena.neg(p.re),
                im: arena.neg(p.im),
                exact: p.exact,
            }
        }

        // ── Mul: distribute over exact factors; group inexact factors.
        ExprNode::Mul(ref children) => {
            let mut acc_re = arena.one;
            let mut acc_im = arena.zero;
            let mut inexact: Vec<ExprId> = Vec::new();
            let mut single_inexact: Option<Parts> = None;
            for &c in children.iter() {
                let p = child_parts(arena, cache, c);
                if p.exact {
                    let (r, i) = cmul(arena, acc_re, acc_im, p.re, p.im);
                    acc_re = r;
                    acc_im = i;
                } else {
                    inexact.push(c);
                    single_inexact = Some(p);
                }
            }
            match inexact.len() {
                0 => Parts {
                    re: acc_re,
                    im: acc_im,
                    exact: true,
                },
                1 => {
                    // Use the factor's own (partially known) decomposition,
                    // e.g. re(2·exp(z)) = 2·exp(re z)·cos(im z).
                    let p = single_inexact.unwrap_or_else(|| opaque(arena, inexact[0]));
                    let (r, i) = cmul(arena, acc_re, acc_im, p.re, p.im);
                    Parts {
                        re: r,
                        im: i,
                        exact: false,
                    }
                }
                _ => {
                    // Several unknown factors: a single Re(∏)/Im(∏) is
                    // simpler than the fully distributed form.
                    let w = arena.mul(&inexact);
                    let p = opaque(arena, w);
                    let (r, i) = cmul(arena, acc_re, acc_im, p.re, p.im);
                    Parts {
                        re: r,
                        im: i,
                        exact: false,
                    }
                }
            }
        }

        // ── Pow.
        ExprNode::Pow(base, exp) => {
            let bp = child_parts(arena, cache, base);
            let ep = child_parts(arena, cache, exp);

            // Integer exponents with an exact base: repeated multiplication.
            if let Some(n) = small_int(arena, exp)
                && bp.exact
                && n.abs() <= MAX_EXPANDED_POWER
            {
                let mut acc_re = arena.one;
                let mut acc_im = arena.zero;
                for _ in 0..n.unsigned_abs() {
                    let (r, i) = cmul(arena, acc_re, acc_im, bp.re, bp.im);
                    acc_re = r;
                    acc_im = i;
                }
                if n < 0 {
                    let (r, i) = cinv(arena, acc_re, acc_im);
                    acc_re = r;
                    acc_im = i;
                }
                return Parts {
                    re: acc_re,
                    im: acc_im,
                    exact: true,
                };
            }

            // Principal square root of an exact numeric complex a + bi, b ≠ 0:
            //   √z = √((|z|+a)/2) + i·sign(b)·√((|z|−a)/2)
            if bp.exact
                && let Some(r) = arena.as_num(exp)
                && *r == Ratio::new(BigInt::from(1), BigInt::from(2))
                && let (Some(a), Some(b)) =
                    (arena.as_num(bp.re).cloned(), arena.as_num(bp.im).cloned())
                && !b.is_zero()
            {
                let a2b2 = &a * &a + &b * &b;
                let nid = arena.intern_num(a2b2);
                let a2b2_id = arena.intern(ExprNode::Num(nid));
                let modulus = arena.sqrt(a2b2_id);
                let a_id = bp.re;
                let half = arena.rational(1, 2);
                let sum = arena.add(&[modulus, a_id]);
                let diff = arena.sub(modulus, a_id);
                let re_sq = arena.mul(&[half, sum]);
                let im_sq = arena.mul(&[half, diff]);
                let re = arena.sqrt(re_sq);
                let im_abs = arena.sqrt(im_sq);
                let im = if b.is_negative() {
                    arena.neg(im_abs)
                } else {
                    im_abs
                };
                return Parts {
                    re,
                    im,
                    exact: true,
                };
            }

            // Positive real base, exact complex exponent c + di:
            //   b^(c+di) = b^c · (cos(d·ln b) + i·sin(d·ln b))
            if ep.exact
                && ep.im != arena.zero
                && assumptions.query(arena, base, Props::POSITIVE) == Some(true)
            {
                let ln_b = arena.ln(base);
                let theta = arena.mul(&[ep.im, ln_b]);
                let mag = arena.pow(base, ep.re);
                let cos_t = fcos(arena, theta);
                let sin_t = fsin(arena, theta);
                return Parts {
                    re: arena.mul(&[mag, cos_t]),
                    im: arena.mul(&[mag, sin_t]),
                    exact: true,
                };
            }

            // Exact complex base z = a + bi with a real exponent e, where b is
            // *provably non-zero*: principal branch via the polar form
            //   z^e = |z|^e (cos(e·arg z) + i·sin(e·arg z)),
            //   |z|^e = (a² + b²)^{e/2},  arg z = atan2(b, a).
            // (Matches e.g. re((1+i)^{1/3}) = 2^{1/6} cos(π/12).)
            //
            // The non-zero requirement matters: if b is a symbolic quantity
            // that happens to vanish (e.g. nested Cardano radicals), z lies on
            // the branch cut of z^e and `atan2(b, a)` could pick either side,
            // silently flipping the branch.  Those cases stay opaque.
            if bp.exact
                && ep.exact
                && ep.im == arena.zero
                && (arena.as_num(exp).is_some()
                    || assumptions.query(arena, exp, Props::REAL) == Some(true))
                && (arena.as_num(bp.im).is_some_and(|r| !r.is_zero())
                    || assumptions.query(arena, bp.im, Props::NONZERO) == Some(true))
            {
                let theta = arg(arena, base);
                if !matches!(arena.node(theta), ExprNode::Arg(_)) {
                    let two = arena.int(2);
                    let a2 = arena.pow(bp.re, two);
                    let b2 = arena.pow(bp.im, two);
                    let r2 = arena.add(&[a2, b2]);
                    let half = arena.rational(1, 2);
                    let half_e = arena.mul(&[half, exp]);
                    let modulus_e = arena.pow(r2, half_e);
                    let angle = arena.mul(&[exp, theta]);
                    let c = fcos(arena, angle);
                    let s = fsin(arena, angle);
                    return Parts {
                        re: arena.mul(&[modulus_e, c]),
                        im: arena.mul(&[modulus_e, s]),
                        exact: true,
                    };
                }
            }

            // A real base of known sign under a real exponent `e`: `b^e` is
            // real for `b > 0`, and `|b|^e·(cos πe + i·sin πe)` for `b < 0`
            // on the principal branch (`arg b = π`).  The sign from the
            // assumptions (`√(−p) = i·√p` for a positive `p`, `n^(1/3)` for
            // a negative `n`), else, for a constant whose decomposition is
            // real, from its certified value (`∛(28/27 − √87/9)` is real).
            // As SymPy's `Pow.as_real_imag`; up to 0.44 both stayed opaque.
            if ep.exact
                && ep.im == arena.zero
                && (arena.as_num(exp).is_some()
                    || assumptions.query(arena, exp, Props::REAL) == Some(true))
                && let Some(sign) = real_base_sign(arena, base, &bp, assumptions)
            {
                if sign == std::cmp::Ordering::Greater {
                    return real_parts(arena, id);
                }
                let minus_base = arena.neg(base);
                let magnitude = arena.pow(minus_base, exp);
                let angle = arena.mul(&[exp, arena.pi]);
                let c = fcos(arena, angle);
                let s = fsin(arena, angle);
                let c = crate::transforms::eval::eval(arena, c);
                let s = crate::transforms::eval::eval(arena, s);
                let zero = arena.zero;
                let scaled = |arena: &mut Arena, t: ExprId| {
                    if t == zero {
                        zero
                    } else {
                        arena.mul(&[magnitude, t])
                    }
                };
                return Parts {
                    re: scaled(arena, c),
                    im: scaled(arena, s),
                    exact: true,
                };
            }

            // Branch cuts (non-integer powers of possibly negative or
            // complex bases): unevaluated.
            opaque(arena, id)
        }

        // ── exp(a + bi) = e^a (cos b + i sin b)
        ExprNode::Exp(inner) => {
            let p = child_parts(arena, cache, inner);
            if p.im == arena.zero {
                return Parts {
                    re: arena.exp(p.re),
                    im: arena.zero,
                    exact: p.exact,
                };
            }
            let ea = fexp(arena, p.re);
            let cb = fcos(arena, p.im);
            let sb = fsin(arena, p.im);
            Parts {
                re: arena.mul(&[ea, cb]),
                im: arena.mul(&[ea, sb]),
                exact: p.exact,
            }
        }

        // ── sin(a + bi) = sin a cosh b + i cos a sinh b
        ExprNode::Sin(inner) => {
            let p = child_parts(arena, cache, inner);
            if p.im == arena.zero {
                return Parts {
                    re: arena.sin(p.re),
                    im: arena.zero,
                    exact: p.exact,
                };
            }
            let sa = fsin(arena, p.re);
            let ca = fcos(arena, p.re);
            let chb = fcosh(arena, p.im);
            let shb = fsinh(arena, p.im);
            Parts {
                re: arena.mul(&[sa, chb]),
                im: arena.mul(&[ca, shb]),
                exact: p.exact,
            }
        }

        // ── cos(a + bi) = cos a cosh b − i sin a sinh b
        ExprNode::Cos(inner) => {
            let p = child_parts(arena, cache, inner);
            if p.im == arena.zero {
                return Parts {
                    re: arena.cos(p.re),
                    im: arena.zero,
                    exact: p.exact,
                };
            }
            let sa = fsin(arena, p.re);
            let ca = fcos(arena, p.re);
            let chb = fcosh(arena, p.im);
            let shb = fsinh(arena, p.im);
            let prod = arena.mul(&[sa, shb]);
            Parts {
                re: arena.mul(&[ca, chb]),
                im: arena.neg(prod),
                exact: p.exact,
            }
        }

        // ── sinh(a + bi) = sinh a cos b + i cosh a sin b
        ExprNode::Sinh(inner) => {
            let p = child_parts(arena, cache, inner);
            if p.im == arena.zero {
                return Parts {
                    re: arena.sinh(p.re),
                    im: arena.zero,
                    exact: p.exact,
                };
            }
            let sha = fsinh(arena, p.re);
            let cha = fcosh(arena, p.re);
            let cb = fcos(arena, p.im);
            let sb = fsin(arena, p.im);
            Parts {
                re: arena.mul(&[sha, cb]),
                im: arena.mul(&[cha, sb]),
                exact: p.exact,
            }
        }

        // ── cosh(a + bi) = cosh a cos b + i sinh a sin b
        ExprNode::Cosh(inner) => {
            let p = child_parts(arena, cache, inner);
            if p.im == arena.zero {
                return Parts {
                    re: arena.cosh(p.re),
                    im: arena.zero,
                    exact: p.exact,
                };
            }
            let sha = fsinh(arena, p.re);
            let cha = fcosh(arena, p.re);
            let cb = fcos(arena, p.im);
            let sb = fsin(arena, p.im);
            Parts {
                re: arena.mul(&[cha, cb]),
                im: arena.mul(&[sha, sb]),
                exact: p.exact,
            }
        }

        // ── tan(a + bi) = (sin 2a + i sinh 2b) / (cos 2a + cosh 2b)
        ExprNode::Tan(inner) => {
            let p = child_parts(arena, cache, inner);
            if p.im == arena.zero {
                return Parts {
                    re: arena.tan(p.re),
                    im: arena.zero,
                    exact: p.exact,
                };
            }
            if !p.exact {
                return opaque(arena, id);
            }
            let two = arena.int(2);
            let two_a = arena.mul(&[two, p.re]);
            let two_b = arena.mul(&[two, p.im]);
            let s2a = fsin(arena, two_a);
            let c2a = fcos(arena, two_a);
            let sh2b = fsinh(arena, two_b);
            let ch2b = fcosh(arena, two_b);
            let denom = arena.add(&[c2a, ch2b]);
            Parts {
                re: arena.div(s2a, denom),
                im: arena.div(sh2b, denom),
                exact: true,
            }
        }

        // ── tanh(a + bi) = (sinh 2a + i sin 2b) / (cosh 2a + cos 2b)
        ExprNode::Tanh(inner) => {
            let p = child_parts(arena, cache, inner);
            if p.im == arena.zero {
                return Parts {
                    re: arena.tanh(p.re),
                    im: arena.zero,
                    exact: p.exact,
                };
            }
            if !p.exact {
                return opaque(arena, id);
            }
            let two = arena.int(2);
            let two_a = arena.mul(&[two, p.re]);
            let two_b = arena.mul(&[two, p.im]);
            let sh2a = fsinh(arena, two_a);
            let ch2a = fcosh(arena, two_a);
            let s2b = fsin(arena, two_b);
            let c2b = fcos(arena, two_b);
            let denom = arena.add(&[ch2a, c2b]);
            Parts {
                re: arena.div(sh2a, denom),
                im: arena.div(s2b, denom),
                exact: true,
            }
        }

        // ── ln z = ln|z| + i·arg z  (principal branch, always valid)
        ExprNode::Ln(inner) => {
            let p = child_parts(arena, cache, inner);
            let arg_z = arg(arena, inner);
            let arg_is_opaque = matches!(arena.node(arg_z), ExprNode::Arg(_));
            let re = if p.exact && p.im != arena.zero {
                // ln|a + bi| = ½ ln(a² + b²)
                let two = arena.int(2);
                let a2 = arena.pow(p.re, two);
                let b2 = arena.pow(p.im, two);
                let sum = arena.add(&[a2, b2]);
                let ln_sum = arena.ln(sum);
                let half = arena.rational(1, 2);
                arena.mul(&[half, ln_sum])
            } else {
                let abs_z = arena.abs(inner);
                arena.ln(abs_z)
            };
            Parts {
                re,
                im: arg_z,
                exact: p.exact && !arg_is_opaque,
            }
        }

        // ── acosh(i·v) = asinh|v| + i·sgn(v)·π/2 for a real v ≠ 0: on the
        //    imaginary axis acosh is analytic (`z ± 1` stay off the cuts of
        //    `acosh z = ln(z + √(z + 1)·√(z − 1))`; mpmath: acosh(2i) =
        //    1.44363547517881 + 1.5707963267949i = asinh 2 + iπ/2, acosh(−2i) =
        //    asinh 2 − iπ/2).  The sign of `v` from the assumptions, else, for
        //    a constant, from its certified value.  Up to 0.45 opaque: the
        //    limit of `1/(acosh(2i + ix) − acosh(2i))` at `0⁺` took 12.6 s to
        //    find `∞`, its Gruntz expansion of `Im(1/D)` being identically 0.
        ExprNode::Acosh(inner) => {
            let p = child_parts(arena, cache, inner);
            if !p.exact || p.re != arena.zero || p.im == arena.zero {
                return opaque(arena, id);
            }
            let sign = if assumptions.query(arena, p.im, Props::POSITIVE) == Some(true) {
                Some(std::cmp::Ordering::Greater)
            } else if assumptions.query(arena, p.im, Props::NEGATIVE) == Some(true) {
                Some(std::cmp::Ordering::Less)
            } else if walk::free_symbols(arena, p.im).is_empty() {
                crate::transforms::eval::certified_real_sign(arena, p.im)
            } else {
                None
            };
            let (v, sign) = match sign {
                Some(std::cmp::Ordering::Greater) => (p.im, arena.one),
                Some(std::cmp::Ordering::Less) => (arena.neg(p.im), arena.neg_one),
                _ => return opaque(arena, id),
            };
            let half = arena.rational(1, 2);
            let pi = arena.pi;
            Parts {
                re: arena.asinh(v),
                im: arena.mul(&[sign, half, pi]),
                exact: true,
            }
        }

        // ── conjugate(w): (re w, −im w)
        ExprNode::Conjugate(inner) => {
            let p = child_parts(arena, cache, inner);
            Parts {
                re: p.re,
                im: arena.neg(p.im),
                exact: p.exact,
            }
        }

        // ── Everything else (functions with branch cuts, formal nodes,
        //    user functions, …) whose realness could not be established.
        _ => opaque(arena, id),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// re / im
// ═══════════════════════════════════════════════════════════════════════════

/// Canonical real part.  See the module docs for the evaluation rules.
pub(crate) fn re(arena: &mut Arena, z: ExprId) -> ExprId {
    decompose(arena, z).re
}

/// Canonical imaginary part (real-valued).
pub(crate) fn im(arena: &mut Arena, z: ExprId) -> ExprId {
    decompose(arena, z).im
}

/// Rewrite `z` as `re(z) + i·im(z)` with symbols expanded to
/// `Re(x) + i·Im(x)` unless they are provably real.
pub(crate) fn expand_complex(arena: &mut Arena, z: ExprId) -> ExprId {
    let p = decompose(arena, z);
    if p.im == arena.zero {
        return p.re;
    }
    let i_im = arena.mul(&[arena.i_unit, p.im]);
    arena.add(&[p.re, i_im])
}

// ═══════════════════════════════════════════════════════════════════════════
// conjugate
// ═══════════════════════════════════════════════════════════════════════════

/// Canonical complex conjugate.
///
/// Rules applied bottom-up:
/// * provably real → `z`; provably imaginary → `−z`; `i` → `−i`;
/// * distributes over `Add`, `Mul`, `Neg`, integer `Pow`;
/// * `b^e` with `b > 0` → `b^conj(e)`;
/// * `conj f(z…) = f(conj z…)` for a function where the function table's
///   reflection rule holds by the assumptions ([`reflects`]): `exp`, the
///   trigonometric and hyperbolic functions, `Γ`, `erf`, `erfi`, `Shi`, the
///   Airy and Fresnel functions, … everywhere; `ψ⁽ᵐ⁾`, `J_ν`, `I_ν` for
///   an integer order and the orthogonal polynomials for an integer degree
///   `≥ 0`; `ln`, the inverse functions, `Ei`, `Chi`, … off their cuts;
/// * `conjugate(conjugate(z)) = z`; `Abs`/`Re`/`Im`/`Arg` are real;
/// * anything else (non-integer powers, `W`, user functions, formal nodes,
///   a cut argument not known off the cut) → `Conjugate(z)` node.
///
/// Up to 0.48 a hand-written list of 14 functions commuted, and
/// `conjugate(erfi(z))`, `conjugate(Shi(x))` for a real `x` stayed
/// unevaluated, while `conjugate(polygamma(x, z))` for a real `x` became
/// `polygamma(x, conjugate(z))` also on the cut `z ≤ 0` of a non-integer
/// order.
pub(crate) fn conjugate(arena: &mut Arena, z: ExprId) -> ExprId {
    let post_order = walk::post_order_ids(arena, z);
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut assumptions = AssumptionCache::new();

    for &id in &post_order {
        let c = conjugate_node(arena, id, &cache, &mut assumptions);
        cache.insert(id, c);
    }

    cache.get(&z).copied().unwrap_or(z)
}

fn conjugate_node(
    arena: &mut Arena,
    id: ExprId,
    cache: &FxHashMap<ExprId, ExprId>,
    assumptions: &mut AssumptionCache,
) -> ExprId {
    let node = arena.node(id).clone();
    let get = |c: ExprId| cache.get(&c).copied().unwrap_or(c);

    if is_intrinsically_real(&node) || assumptions.query(arena, id, Props::REAL) == Some(true) {
        return id;
    }

    match node {
        ExprNode::ImaginaryUnit => arena.neg(arena.i_unit),
        ExprNode::ComplexInfinity | ExprNode::NaN => id,

        ExprNode::Symbol(_) => {
            if assumptions.query(arena, id, Props::IMAGINARY) == Some(true) {
                arena.neg(id)
            } else {
                arena.intern(ExprNode::Conjugate(id))
            }
        }

        ExprNode::Add(ref children) => {
            let new: Vec<ExprId> = children.iter().map(|&c| get(c)).collect();
            arena.add(&new)
        }
        ExprNode::Mul(ref children) => {
            let new: Vec<ExprId> = children.iter().map(|&c| get(c)).collect();
            arena.mul(&new)
        }
        ExprNode::Neg(inner) => {
            let c = get(inner);
            arena.neg(c)
        }

        ExprNode::Pow(base, exp) => {
            if arena.as_num(exp).is_some_and(|r| r.is_integer()) {
                let cb = get(base);
                arena.pow(cb, exp)
            } else if assumptions.query(arena, base, Props::POSITIVE) == Some(true) {
                let ce = get(exp);
                arena.pow(base, ce)
            } else {
                arena.intern(ExprNode::Conjugate(id))
            }
        }

        // Involution.
        ExprNode::Conjugate(inner) => inner,

        // A function: Schwarz reflection where the table's rule holds.
        _ => match node.func(arena) {
            Some((f, args)) if reflects(arena, f.spec().conj, &args, assumptions) => {
                let conjugated: Vec<ExprId> = args.iter().map(|&a| get(a)).collect();
                match arena.func(f, &conjugated) {
                    Ok(c) => c,
                    Err(_) => arena.intern(ExprNode::Conjugate(id)),
                }
            }
            // A cut argument not known off the cut, unknown structure.
            _ => arena.intern(ExprNode::Conjugate(id)),
        },
    }
}

/// Does `conj f(args) = f(conj args)` hold by the reflection rule `conj` of
/// a function, as far as the assumptions decide?
pub(crate) fn reflects(
    arena: &Arena,
    conj: Conj,
    args: &[ExprId],
    assumptions: &mut AssumptionCache,
) -> bool {
    let arg = |i: u8| args.get(usize::from(i)).copied();
    match conj {
        Conj::Entire => true,
        Conj::OffCut(cut) => {
            arg(cut.arg).is_some_and(|a| known_off_cut(arena, a, cut.line, assumptions))
        }
        Conj::IntegerOrderOffCut { cut, nonnegative } => {
            arg(0).is_some_and(|n| known_integer(arena, n, nonnegative, assumptions))
                || arg(cut.arg).is_some_and(|a| known_off_cut(arena, a, cut.line, assumptions))
        }
        Conj::Polynomial { degree } => {
            arg(degree).is_some_and(|n| known_integer(arena, n, true, assumptions))
        }
        Conj::No => false,
    }
}

/// The imaginary part of a Gaussian rational `a` (`2 + i`, `−3i/2`), which
/// the assumption system leaves undecided as "real or not"; `None` for
/// anything else.  Builds no node.
fn rational_imaginary_part(arena: &Arena, a: ExprId) -> Option<Q> {
    // The imaginary part of one term: a rational, `i`, or a rational times `i`.
    let term = |t: ExprId| -> Option<Q> {
        match arena.node(t) {
            ExprNode::Num(_) => Some(Q::zero()),
            ExprNode::ImaginaryUnit => Some(Q::from_integer(1.into())),
            ExprNode::Mul(fs) if fs.len() == 2 => {
                let c = if fs[1] == arena.i_unit {
                    fs[0]
                } else if fs[0] == arena.i_unit {
                    fs[1]
                } else {
                    return None;
                };
                arena.as_num(c).cloned()
            }
            _ => None,
        }
    };
    match arena.node(a) {
        ExprNode::Add(ts) => ts.iter().try_fold(Q::zero(), |im, &t| Some(im + term(t)?)),
        _ => term(a),
    }
}

/// Is `n` known to be an integer (`nonnegative`: an integer `≥ 0`)?
fn known_integer(
    arena: &Arena,
    n: ExprId,
    nonnegative: bool,
    assumptions: &mut AssumptionCache,
) -> bool {
    assumptions.query(arena, n, Props::INTEGER) == Some(true)
        && (!nonnegative || assumptions.query(arena, n, Props::NONNEGATIVE) == Some(true))
}

/// Is the value of `a` known to be off the cut `line`?  A finite non-real
/// value is off every cut on the real axis; a real one is off the cut on
/// the imaginary axis, and off `(−∞, 0]` when positive, off `[1, ∞)` when
/// non-positive.
fn known_off_cut(
    arena: &Arena,
    a: ExprId,
    line: CutLine,
    assumptions: &mut AssumptionCache,
) -> bool {
    let real = assumptions.query(arena, a, Props::REAL);
    let finite_non_real = (real == Some(false)
        && assumptions.query(arena, a, Props::COMPLEX) == Some(true))
        || rational_imaginary_part(arena, a).is_some_and(|q| !q.is_zero());
    match line {
        CutLine::NonPositiveReals => {
            finite_non_real
                || (real == Some(true)
                    && assumptions.query(arena, a, Props::POSITIVE) == Some(true))
        }
        CutLine::BelowOne | CutLine::OutsideUnitInterval => finite_non_real,
        CutLine::AtLeastOne => {
            finite_non_real
                || (real == Some(true)
                    && assumptions.query(arena, a, Props::NONPOSITIVE) == Some(true))
        }
        CutLine::ImaginaryOutsideUnit => real == Some(true),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// arg
// ═══════════════════════════════════════════════════════════════════════════

/// Canonical principal argument `arg(z) ∈ (−π, π]`.
///
/// * provably positive → `0`; provably negative → `π`; zero/`NaN`/`z∞` → `NaN`;
/// * `i` → `π/2`;
/// * positive real factors are dropped: `arg(c·w) = arg(w)` for `c > 0`;
/// * `arg(exp(a + bi))` with `b` a rational multiple of `π` is reduced
///   into `(−π, π]`;
/// * when `z = a + bi` decomposes exactly with `b ≠ 0`, the result is
///   `atan2(b, a)` (which folds for numeric arguments);
/// * otherwise an [`ExprNode::Arg`] node.
pub(crate) fn arg(arena: &mut Arena, z: ExprId) -> ExprId {
    let node = arena.node(z).clone();
    match node {
        ExprNode::NaN | ExprNode::ComplexInfinity => return arena.nan,
        ExprNode::ImaginaryUnit => {
            let half = arena.rational(1, 2);
            return arena.mul(&[half, arena.pi]);
        }
        ExprNode::Num(nid) => {
            let r = arena.num(nid).clone();
            return if r.is_zero() {
                arena.nan
            } else if r.is_positive() {
                arena.zero
            } else {
                arena.pi
            };
        }
        ExprNode::Infinity => return arena.zero,
        ExprNode::NegInfinity => return arena.pi,
        _ => {}
    }

    let mut assumptions = AssumptionCache::new();
    if assumptions.query(arena, z, Props::POSITIVE) == Some(true) {
        return arena.zero;
    }
    if assumptions.query(arena, z, Props::NEGATIVE) == Some(true) {
        return arena.pi;
    }
    if assumptions.query(arena, z, Props::ZERO) == Some(true) {
        return arena.nan;
    }

    // Strip provably positive factors: arg(c·w) = arg(w) for c > 0.
    if let ExprNode::Mul(ref children) = node {
        let mut rest: Vec<ExprId> = Vec::new();
        for &c in children.iter() {
            if assumptions.query(arena, c, Props::POSITIVE) != Some(true) {
                rest.push(c);
            }
        }
        if rest.len() < children.len() {
            let w = arena.mul(&rest);
            return arg(arena, w);
        }
    }

    // arg(exp(a + bi)) = b reduced into (−π, π] when b is a rational
    // multiple of π (including b = 0).
    if let ExprNode::Exp(inner) = node {
        let p = decompose(arena, inner);
        if p.exact
            && let Some(k) = as_pi_multiple(arena, p.im)
        {
            let reduced = reduce_pi_multiple(k);
            let nid = arena.intern_num(reduced);
            let coeff = arena.intern(ExprNode::Num(nid));
            return arena.mul(&[coeff, arena.pi]);
        }
        return arena.intern(ExprNode::Arg(z));
    }

    let p = decompose(arena, z);
    if !p.exact {
        return arena.intern(ExprNode::Arg(z));
    }
    if p.im == arena.zero {
        // Real with unknown sign.
        return match assumptions.query(arena, p.re, Props::POSITIVE) {
            Some(true) => arena.zero,
            _ => match assumptions.query(arena, p.re, Props::NEGATIVE) {
                Some(true) => arena.pi,
                _ => arena.intern(ExprNode::Arg(z)),
            },
        };
    }
    if let Some(folded) = crate::transforms::eval::eval_atan2(arena, p.im, p.re) {
        folded
    } else {
        arena.atan2(p.im, p.re)
    }
}

/// If `id` is `k·π` for a rational `k` (or the number `0`), return `k`.
fn as_pi_multiple(arena: &Arena, id: ExprId) -> Option<Q> {
    if id == arena.pi() {
        return Some(Ratio::from_integer(BigInt::from(1)));
    }
    if let Some(r) = arena.as_num(id)
        && r.is_zero()
    {
        return Some(Ratio::zero());
    }
    if let ExprNode::Mul(children) = arena.node(id)
        && children.len() == 2
        && children[1] == arena.pi()
        && let ExprNode::Num(nid) = arena.node(children[0])
    {
        return Some(arena.num(*nid).clone());
    }
    None
}

/// Reduce `k` (in units of π) into `(−1, 1]`.
fn reduce_pi_multiple(k: Q) -> Q {
    let two = Ratio::from_integer(BigInt::from(2));
    let one = Ratio::from_integer(BigInt::from(1));
    // k mod 2 into [0, 2)
    let mut m = &k - (&k / &two).floor() * &two;
    if m > one {
        m -= &two;
    }
    m
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::assumptions::Assumptions;

    fn sym(a: &mut Arena, name: &str) -> ExprId {
        a.symbol(name)
    }
    fn real_sym(a: &mut Arena, name: &str) -> ExprId {
        let id = a.symbol(name);
        if let ExprNode::Symbol(sid) = a.node(id).clone() {
            let mut asm = Assumptions::default();
            asm.assert_true(Props::REAL);
            a.set_symbol_assumptions(sid, asm);
        }
        id
    }
    fn positive_sym(a: &mut Arena, name: &str) -> ExprId {
        let id = a.symbol(name);
        if let ExprNode::Symbol(sid) = a.node(id).clone() {
            let mut asm = Assumptions::default();
            asm.assert_true(Props::POSITIVE);
            a.set_symbol_assumptions(sid, asm);
        }
        id
    }
    fn display(a: &Arena, id: ExprId) -> String {
        a.display(id).to_string()
    }

    #[test]
    fn real_number() {
        let mut a = Arena::new();
        let five = a.int(5);
        let (re, im) = as_real_imag(&mut a, five);
        assert_eq!(display(&a, re), "5");
        assert_eq!(display(&a, im), "0");
    }

    #[test]
    fn imaginary_unit() {
        let mut a = Arena::new();
        let i = a.i_unit;
        let (re, im) = as_real_imag(&mut a, i);
        assert_eq!(display(&a, re), "0");
        assert_eq!(display(&a, im), "1");
    }

    #[test]
    fn two_plus_three_i() {
        let mut a = Arena::new();
        let two = a.int(2);
        let three = a.int(3);
        let three_i = a.mul(&[three, a.i_unit]);
        let expr = a.add(&[two, three_i]);
        let (re, im) = as_real_imag(&mut a, expr);
        assert_eq!(display(&a, re), "2");
        assert_eq!(display(&a, im), "3");
    }

    #[test]
    fn i_squared() {
        let mut a = Arena::new();
        let i = a.i_unit;
        let two = a.int(2);
        let i_sq = a.pow(i, two); // canonicalizes to -1
        let (re, im) = as_real_imag(&mut a, i_sq);
        assert_eq!(display(&a, re), "-1");
        assert_eq!(display(&a, im), "0");
    }

    #[test]
    fn product_a_plus_bi_times_c_plus_di() {
        let mut a = Arena::new();
        let i = a.i_unit;
        // (1+2i)*(3+4i) = (3-8) + (4+6)i = -5 + 10i
        let one = a.int(1);
        let two = a.int(2);
        let three = a.int(3);
        let four = a.int(4);
        let two_i = a.mul(&[two, i]);
        let z1 = a.add(&[one, two_i]);
        let four_i = a.mul(&[four, i]);
        let z2 = a.add(&[three, four_i]);
        let product = a.mul(&[z1, z2]);
        let (re, im) = as_real_imag(&mut a, product);
        let re = crate::transforms::expand::expand(&mut a, re);
        let im = crate::transforms::expand::expand(&mut a, im);
        assert_eq!(display(&a, re), "-5");
        assert_eq!(display(&a, im), "10");
    }

    #[test]
    fn exp_of_i_x_real() {
        let mut a = Arena::new();
        let x = real_sym(&mut a, "x");
        let i = a.i_unit;
        let ix = a.mul(&[i, x]);
        let expr = a.exp(ix);
        let (re, im) = as_real_imag(&mut a, expr);
        assert_eq!(display(&a, re), "cos(x)");
        assert_eq!(display(&a, im), "sin(x)");
    }

    #[test]
    fn unknown_symbol_is_not_assumed_real() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let (re_x, im_x) = as_real_imag(&mut a, x);
        assert_eq!(display(&a, re_x), "re(x)");
        assert_eq!(display(&a, im_x), "im(x)");
        assert!(matches!(a.node(re_x), ExprNode::Re(_)));
        assert!(matches!(a.node(im_x), ExprNode::Im(_)));
    }

    #[test]
    fn real_symbol_is_real() {
        let mut a = Arena::new();
        let x = real_sym(&mut a, "x");
        assert_eq!(re(&mut a, x), x);
        assert_eq!(im(&mut a, x), a.zero);
        assert_eq!(conjugate(&mut a, x), x);
    }

    #[test]
    fn re_im_linear_over_add() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = real_sym(&mut a, "y");
        let i = a.i_unit;
        let iy = a.mul(&[i, y]);
        let expr = a.add(&[x, iy, a.one]);
        let r = re(&mut a, expr);
        let m = im(&mut a, expr);
        assert_eq!(display(&a, r), "re(x) + 1");
        assert_eq!(display(&a, m), "y + im(x)");
    }

    #[test]
    fn re_of_i_times_x_is_neg_im() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let ix = a.mul(&[a.i_unit, x]);
        let r = re(&mut a, ix);
        let m = im(&mut a, ix);
        assert_eq!(display(&a, r), "-im(x)");
        assert_eq!(display(&a, m), "re(x)");
    }

    #[test]
    fn re_of_scaled_symbol() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let three = a.int(3);
        let e = a.mul(&[three, x]);
        let r = re(&mut a, e);
        assert_eq!(display(&a, r), "3*re(x)");
    }

    #[test]
    fn product_of_two_unknowns_stays_single_node() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let y = sym(&mut a, "y");
        let xy = a.mul(&[x, y]);
        let r = re(&mut a, xy);
        assert_eq!(display(&a, r), "re(x*y)");
    }

    #[test]
    fn idempotence_and_interplay() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let rx = re(&mut a, x);
        let ix = im(&mut a, x);
        let cx = conjugate(&mut a, x);
        assert_eq!(re(&mut a, rx), rx, "re(re z) = re z");
        assert_eq!(im(&mut a, rx), a.zero, "im(re z) = 0");
        assert_eq!(re(&mut a, ix), ix, "re(im z) = im z");
        assert_eq!(re(&mut a, cx), rx, "re(conj z) = re z");
        let neg_ix = a.neg(ix);
        assert_eq!(im(&mut a, cx), neg_ix, "im(conj z) = -im z");
        assert_eq!(conjugate(&mut a, cx), x, "conj(conj z) = z");
    }

    #[test]
    fn conjugate_distributes_and_commutes() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let i = a.i_unit;
        // conj(x + 2i) = conj(x) - 2i
        let two = a.int(2);
        let two_i = a.mul(&[two, i]);
        let z = a.add(&[x, two_i]);
        let cz = conjugate(&mut a, z);
        let cx = a.intern(ExprNode::Conjugate(x));
        let expected = a.sub(cx, two_i);
        assert_eq!(cz, expected);

        // conj(sin(x)) = sin(conj(x))
        let sx = a.sin(x);
        let csx = conjugate(&mut a, sx);
        let expected = a.sin(cx);
        assert_eq!(csx, expected);

        // conj(x^3) = conj(x)^3
        let three = a.int(3);
        let x3 = a.pow(x, three);
        let cx3 = conjugate(&mut a, x3);
        let expected = a.pow(cx, three);
        assert_eq!(cx3, expected);

        // conj(ln(x)) stays unevaluated (branch cut)
        let lx = a.ln(x);
        let clx = conjugate(&mut a, lx);
        assert!(matches!(a.node(clx), ExprNode::Conjugate(_)));

        // conj(sqrt(x)) stays unevaluated
        let sq = a.sqrt(x);
        let csq = conjugate(&mut a, sq);
        assert!(matches!(a.node(csq), ExprNode::Conjugate(_)));
    }

    #[test]
    fn conjugate_of_i_and_numbers() {
        let mut a = Arena::new();
        let i = a.i_unit;
        let neg_i = a.neg(i);
        assert_eq!(conjugate(&mut a, i), neg_i);
        let five = a.int(5);
        assert_eq!(conjugate(&mut a, five), five);
        // conj(3 + 4i) = 3 - 4i
        let three = a.int(3);
        let four = a.int(4);
        let four_i = a.mul(&[four, i]);
        let z = a.add(&[three, four_i]);
        let cz = conjugate(&mut a, z);
        let expected = a.sub(three, four_i);
        assert_eq!(cz, expected);
    }

    #[test]
    fn arg_special_values() {
        let mut a = Arena::new();
        let one = a.int(1);
        assert_eq!(arg(&mut a, one), a.zero);
        let neg_two = a.int(-2);
        assert_eq!(arg(&mut a, neg_two), a.pi);
        let i = a.i_unit;
        let arg_i = arg(&mut a, i);
        assert_eq!(display(&a, arg_i), "1/2*pi");
        let zero = a.zero;
        assert_eq!(arg(&mut a, zero), a.nan);
        // arg(1 + i) = pi/4
        let z = a.add(&[one, i]);
        let az = arg(&mut a, z);
        assert_eq!(display(&a, az), "1/4*pi");
        // arg(-1 + i) = 3pi/4
        let neg_one = a.neg_one;
        let z2 = a.add(&[neg_one, i]);
        let az2 = arg(&mut a, z2);
        assert_eq!(display(&a, az2), "3/4*pi");
    }

    #[test]
    fn arg_with_assumptions() {
        let mut a = Arena::new();
        let p = positive_sym(&mut a, "p");
        assert_eq!(arg(&mut a, p), a.zero);
        let neg_p = a.neg(p);
        assert_eq!(arg(&mut a, neg_p), a.pi);
        // Unknown-sign real → Arg node
        let x = real_sym(&mut a, "x");
        let ax = arg(&mut a, x);
        assert!(matches!(a.node(ax), ExprNode::Arg(_)));
        // Unknown complex → Arg node
        let z = sym(&mut a, "z");
        let az = arg(&mut a, z);
        assert!(matches!(a.node(az), ExprNode::Arg(_)));
        // arg(3*z) = arg(z)
        let three = a.int(3);
        let three_z = a.mul(&[three, z]);
        assert_eq!(arg(&mut a, three_z), az);
        // arg(x + i*y) for real x,y = atan2(y, x)
        let y = real_sym(&mut a, "y");
        let iy = a.mul(&[a.i_unit, y]);
        let w = a.add(&[x, iy]);
        let aw = arg(&mut a, w);
        assert_eq!(display(&a, aw), "atan2(y, x)");
    }

    #[test]
    fn arg_of_exp_reduces_pi_multiple() {
        let mut a = Arena::new();
        // arg(exp(i*5pi/2)) = pi/2
        let k = a.rational(5, 2);
        let kpi = a.mul(&[k, a.pi]);
        let ikpi = a.mul(&[a.i_unit, kpi]);
        let e = a.exp(ikpi);
        let r = arg(&mut a, e);
        assert_eq!(display(&a, r), "1/2*pi");
        // arg(exp(i*pi)) = pi (boundary maps to +pi)
        let ipi = a.mul(&[a.i_unit, a.pi]);
        let e2 = a.exp(ipi);
        let r2 = arg(&mut a, e2);
        assert_eq!(r2, a.pi);
        // arg(exp(-i*pi)) = pi as well
        let neg_ipi = a.neg(ipi);
        let e3 = a.exp(neg_ipi);
        let r3 = arg(&mut a, e3);
        assert_eq!(r3, a.pi);
    }

    #[test]
    fn pow_of_complex_number_expands() {
        let mut a = Arena::new();
        // (1 + i)^2 = 2i
        let one = a.int(1);
        let z = a.add(&[one, a.i_unit]);
        let two = a.int(2);
        let z2 = a.pow(z, two);
        let (re, im) = as_real_imag(&mut a, z2);
        let re = crate::transforms::expand::expand(&mut a, re);
        let im = crate::transforms::expand::expand(&mut a, im);
        assert_eq!(display(&a, re), "0");
        assert_eq!(display(&a, im), "2");
        // 1/(1 + i) = 1/2 - i/2
        let inv = a.pow(z, a.neg_one);
        let (re, im) = as_real_imag(&mut a, inv);
        let re = crate::transforms::eval::eval(&mut a, re);
        let im = crate::transforms::eval::eval(&mut a, im);
        assert_eq!(display(&a, re), "1/2");
        assert_eq!(display(&a, im), "-1/2");
    }

    #[test]
    fn sqrt_of_unknown_symbol_is_opaque() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let s = a.sqrt(x);
        let r = re(&mut a, s);
        assert!(matches!(a.node(r), ExprNode::Re(_)));
        // But sqrt of a positive symbol is real.
        let p = positive_sym(&mut a, "p");
        let sp = a.sqrt(p);
        assert_eq!(re(&mut a, sp), sp);
        assert_eq!(im(&mut a, sp), a.zero);
    }

    #[test]
    fn complex_power_polar_form_when_imaginary_part_is_nonzero() {
        let mut a = Arena::new();
        let one = a.one;
        let z = a.add(&[one, a.i_unit]); // 1 + i
        let third = a.rational(1, 3);
        let c = a.pow(z, third);
        let p = decompose(&mut a, c);
        assert!(p.exact);
        assert_eq!(display(&a, p.re), "2^(1/6)*cos(1/12*pi)");
        assert_eq!(display(&a, p.im), "2^(1/6)*sin(1/12*pi)");
        // Symbolic real x with a provably non-zero imaginary part.
        let x = real_sym(&mut a, "x");
        let w = a.add(&[x, a.i_unit]);
        let cw = a.pow(w, third);
        let pw = decompose(&mut a, cw);
        assert!(pw.exact);
        assert_eq!(display(&a, pw.re), "(x^2 + 1)^(1/6)*cos(1/3*atan2(1, x))");
    }

    #[test]
    fn complex_power_stays_opaque_when_imaginary_part_may_vanish() {
        // y real but possibly zero: (x + i y)^(1/3) could sit on the branch
        // cut, so no polar decomposition is attempted.
        let mut a = Arena::new();
        let x = real_sym(&mut a, "x");
        let y = real_sym(&mut a, "y");
        let iy = a.mul(&[a.i_unit, y]);
        let w = a.add(&[x, iy]);
        let third = a.rational(1, 3);
        let cw = a.pow(w, third);
        let pw = decompose(&mut a, cw);
        assert!(!pw.exact);
        assert!(matches!(a.node(pw.re), ExprNode::Re(_)));
    }

    #[test]
    fn ln_of_negative_number() {
        let mut a = Arena::new();
        let neg_two = a.int(-2);
        let l = a.ln(neg_two);
        let (re_l, im_l) = as_real_imag(&mut a, l);
        assert_eq!(display(&a, re_l), "ln(2)");
        assert_eq!(im_l, a.pi);
    }

    #[test]
    fn expand_complex_of_symbol() {
        let mut a = Arena::new();
        let z = sym(&mut a, "z");
        let e = expand_complex(&mut a, z);
        assert_eq!(display(&a, e), "im(z)*I + re(z)");
        let x = real_sym(&mut a, "x");
        assert_eq!(expand_complex(&mut a, x), x);
    }

    #[test]
    fn reduce_pi_multiple_ranges() {
        let r = |p: i64, q: i64| Ratio::new(BigInt::from(p), BigInt::from(q));
        assert_eq!(reduce_pi_multiple(r(5, 2)), r(1, 2));
        assert_eq!(reduce_pi_multiple(r(1, 1)), r(1, 1));
        assert_eq!(reduce_pi_multiple(r(-1, 1)), r(1, 1));
        assert_eq!(reduce_pi_multiple(r(3, 1)), r(1, 1));
        assert_eq!(reduce_pi_multiple(r(-3, 2)), r(1, 2));
        assert_eq!(reduce_pi_multiple(r(7, 4)), r(-1, 4));
        assert_eq!(reduce_pi_multiple(r(0, 1)), r(0, 1));
    }
}
