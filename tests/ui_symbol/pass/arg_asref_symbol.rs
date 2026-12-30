// MUST COMPILE — a function generic over `impl AsRef<Symbol>`, and the list
// rule V-2: `&[impl AsRef<Symbol>]` accepts `&[&x, &y]`,
// `&[x.clone(), y.clone()]` and `&vars` (review E: 242 + 107 + 166 sites).
use symplex::prelude::*;

fn name_of(v: impl AsRef<Symbol>) -> String {
    v.as_ref().name()
}

/// The 1.0 shape of a variable list (rule V-2).
fn gradient<S: AsRef<Symbol>>(f: &Ex, vars: &[S]) -> Vec<Ex> {
    vars.iter().map(|v| f.diff(v.as_ref())).collect()
}

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let y = ctx.symbol_typed("y");
    let f = &x * &x * &y;
    let want = vec![f.diff(&x), f.diff(&y)];

    assert_eq!(name_of(&x), "x");
    assert_eq!(name_of(x.clone()), "x");
    assert_eq!(gradient(&f, &[&x, &y]), want);
    assert_eq!(gradient(&f, &[x.clone(), y.clone()]), want);
    let vars = vec![x.clone(), y.clone()];
    assert_eq!(gradient(&f, &vars), want);
    assert_eq!(gradient(&f, vars.as_slice()), want);
    assert_eq!(gradient(&f, &vars[..1]), want[..1]);
    let refs: Vec<&Symbol> = vars.iter().collect();
    assert_eq!(gradient(&f, &refs), want);
    let pair = [x.clone(), y.clone()];
    assert_eq!(gradient(&f, &pair), want);
    // A list of references held in a variable (a `[&Symbol; 2]`).
    let by_ref = [&x, &y];
    assert_eq!(gradient(&f, &by_ref), want);
    // The price of the generic element (13 sites): the empty literal needs
    // its type written.  `fail/varlist_empty_literal.rs` is the bare form.
    assert!(gradient(&f, &[] as &[Symbol]).is_empty());
}
