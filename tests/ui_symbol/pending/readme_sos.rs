// PENDING (compiles once variable parameters take a `Symbol`) —
// PORTED SNIPPET, README.md:573-588 (sums of squares), verbatim except the
// typed `syms!`.
//
// Cause: the variable list of `prove_sos` is `&[Ex]` today; rule V-2 makes
// it `&[impl AsRef<Symbol>]`, and `&[x.clone(), y.clone(), z.clone()]` then
// compiles unchanged (the shape itself: `pass/arg_asref_symbol.rs`).
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    // Sums of squares — non-negativity on all of ℝⁿ, interior zeros included.  The Gram SDP is
    // solved by a built-in interior-point method, rounded, projected and checked exactly (rational LDLᵀ).
    use symplex::certificates::{prove_sos, SosOpts};
    syms!(ctx; x, y, z);
    let amgm = x.powi(4) + y.powi(4) + z.powi(4) - &x * &y * &z * 4 + 1;
    let cert = prove_sos(&amgm, &[x.clone(), y.clone(), z.clone()], &SosOpts::default()).unwrap();
    cert.certificate().unwrap().to_string();
    cert.certificate().unwrap().to_lean("amgm3").unwrap();   // have h : … := by ring;  rw [h];  positivity
}
