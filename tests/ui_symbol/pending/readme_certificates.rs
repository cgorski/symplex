// PENDING (compiles once variable parameters take a `Symbol`) —
// PORTED SNIPPET, README.md:530-566 (certificates), verbatim except the
// typed `syms!`.
//
// Cause: `BoxBound::var` and `ParamBound::var` are `Ex` fields today; rule
// V-4 makes them `Symbol`, and `var: x.clone()` then compiles unchanged.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    use symplex::certificates::{prove_nonnegative_on_box, BoxBound, BoxOutcome};
    let ctx = Context::new();
    syms!(ctx; x, y);
    let square = [
        BoxBound { var: x.clone(), lo: ctx.int(0), hi: ctx.int(1) },
        BoxBound { var: y.clone(), lo: ctx.int(0), hi: ctx.int(1) },
    ];

    let cert = match prove_nonnegative_on_box(&(1 - &x * &y), &square, 2).unwrap() {
        BoxOutcome::Proved(c) => c,
        other => panic!("{other:?}"),
    };
    cert.to_string();                                     // -x*y + 1 = -y + y*(-x + 1) + 1, 0 ≤ x ≤ 1, 0 ≤ y ≤ 1
    cert.verify();                                        // true — exact re-check, independent of the LP
    cert.to_lean("one_minus_xy").unwrap();

    prove_nonnegative_on_box(&(&x * &y - ctx.rational(1, 2)), &square, 2).unwrap();
                                                          // Refuted { point: [(x, 0), (y, 0)], value: -1/2, .. }
    ((&x - 1) / (2 * &x)).to_lean().unwrap();             // "(x - 1) / (2 * x)"
    x.sqrt().gt(&ctx.int(0)).to_lean().unwrap();          // "0 < Real.sqrt x"

    // A polyhedron whose facets depend on a parameter j ≥ j₀.  On { t ≥ r, t + j·r ≥ j + 1 }
    // the goal t − 1 ≥ 0 needs the multiplier λ(j) = 1 + j: (j + 1)(t − 1) = j·h₀ + h₁.
    use symplex::certificates::{prove_nonnegative_on_polyhedron, ParamBound, PolyhedronOpts};
    syms!(ctx; j, r, t);
    let hyps = [&t - &r, &t + &j * &r - &j - 1];
    let j_bound = ParamBound { var: j.clone(), lower: ctx.int(0) };
    let out = prove_nonnegative_on_polyhedron(&(&t - 1), &hyps, Some(&j_bound), &PolyhedronOpts::default()).unwrap();
    out.certificate().unwrap().to_string();               // (j + 1)*(t - 1) = j*h0 + h1; h0 = -r + t, h1 = j*r - j + t - 1; j ≥ 0
    out.certificate().unwrap().to_lean("needs_lambda").unwrap();
}
