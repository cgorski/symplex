// PORTED SNIPPET — book/src/getting-started/key-concepts.md:263-274 and
// :285-292 (what simplification assumes; compiled functions), verbatim
// except `symbol` → `symbol_typed` and `symbol_with` → `symbol_typed_with`.
use symplex::prelude::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    assert_eq!((&x.ln() + &y.ln()).simplify(), &x.ln() + &y.ln());   // x = y = −1: 2πi ≠ 0
    assert_eq!(x.powi(2).sqrt().simplify(), x.powi(2).sqrt());      // x = i:  i ≠ 1
    let r = ctx.symbol_typed_with("r", &[Assumption::Real]).unwrap();
    assert_eq!(r.powi(2).sqrt().simplify(), r.abs());
    let (p, q) = (ctx.symbol_typed_with("p", &[Assumption::Positive]).unwrap(), ctx.symbol_typed_with("q", &[Assumption::Positive]).unwrap());
    assert_eq!(format!("{}", (&p.ln() + &q.ln()).simplify()), "ln(p*q)");
    assert_eq!(format!("{}", (ctx.int(2).ln() + x.ln()).log_combine()), "ln(2*x)");
    assert_eq!(ctx.int(-8).real_root(3)?, ctx.int(-2));

    assert!(x.cbrt().compile(&["x"])?.call(&[-8.0]).is_nan());          // 1 + √3·i is not real
    assert_eq!(x.real_root(3)?.compile(&["x"])?.call(&[-8.0]), -2.0);   // the real root, spelled out
    let ln_abs_gamma = x.gamma().abs().ln().compile(&["x"])?;
    assert!((ln_abs_gamma.call(&[200.0]) - 857.933669825857).abs() < 1e-9); // Γ(200) overflows an f64
    Ok(())
}
