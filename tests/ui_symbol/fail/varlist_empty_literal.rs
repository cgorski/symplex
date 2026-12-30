// MUST NOT COMPILE (known price of rule V-2, 13 sites in the user corpora) —
// an empty list literal for `&[impl AsRef<Symbol>]`: the element type cannot
// be inferred.  The user writes `&[] as &[Symbol]`.
use symplex::prelude::*;

fn gradient<S: AsRef<Symbol>>(f: &Ex, vars: &[S]) -> Vec<Ex> {
    vars.iter().map(|v| f.diff(v.as_ref())).collect()
}

fn main() {
    let ctx = Context::new();
    let f = ctx.symbol_typed("x").powi(2);
    let _ = gradient(&f, &[]);
}
