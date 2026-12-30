// PORTED SNIPPET — book/src/getting-started/first-steps.md:141-145,
// :153-164 and :170-175 (free symbols; substitution; numeric evaluation),
// verbatim except `symbol` → `symbol_typed`.
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));

    let result = x.sin().eval_f64();
    assert!(result.is_err());   // "expression contains free symbol 'x'"

    let f = expr!(ctx, x^2 + 1);

    // Substitute x = 3 (exact integer)
    let at_3 = f.subs(&x, &ctx.int(3)).eval();
    println!("{at_3}");   // 10

    // Substitute x = y + 1 (symbolic)
    let shifted = f.subs(&x, &(&y + 1));
    println!("{shifted}"); // (y + 1)^2 + 1

    let val = f.eval_f64_with(&[(&x, 3)]).unwrap();
    println!("{val}");   // 10.0
}
