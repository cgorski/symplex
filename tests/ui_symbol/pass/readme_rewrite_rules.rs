// PORTED SNIPPET — README.md:319-337 (rewrite rules), verbatim except
// `symbol` → `symbol_typed` and the typed `syms!`.
use symplex::prelude::*;

include!("../support/syms.rs");

fn main() {
    let ctx = Context::new();
    syms!(ctx; x, y);
    let (a, b) = (ctx.symbol_typed("a_"), ctx.symbol_typed("b_"));

    let rules = RuleSet::from_rules(vec![
        Rule::new("sin_sq", &a.sin().powi(2), &(1 - &a.cos().powi(2))),
        Rule::new("ln_add", &(&a.ln() + &b.ln()), &(&a * &b).ln()),
    ]);
    (&x.sin().powi(2) + 3).rewrite(&rules);               // -cos(x)^2 + 4
    (&x.ln() + &y.ln()).rewrite(&rules);                  // ln(x*y)

    let (result, steps) = (&x.sin().powi(2) + &x.cos().powi(2)).simplify_traced(&SimplifyOpts::default());
    // result = 1; steps name the strategy and the rules that fired

    x.powi(4).subs_algebraic(&x.powi(2), &y);             // y^2   (plain subs would leave x^4)
    (ctx.int(5) + ctx.int(24).sqrt()).sqrt().sqrtdenest();  // sqrt(2) + sqrt(3)
}
