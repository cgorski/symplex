// MUST COMPILE — queries and inspection through `Deref`, and the symbol's
// own four methods (rule S-1: their names are not names of `Ex` methods).
use symplex::expr::ExprType;
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let t = ctx.symbol_typed_with("t", &[Assumption::Positive]).unwrap();

    assert_eq!(x.is_positive(), None);
    assert_eq!(t.is_positive(), Some(true));
    assert_eq!(x.free_symbols(), vec![x.clone()]);
    assert_eq!(x.expr_type(), ExprType::Symbol);
    assert_eq!(x.to_latex(), "x");
    assert!(!x.has_unevaluated());
    assert!(!x.is_zero_structural());
    assert_eq!(x.count_ops(), 0);
    let _same_context: Context = x.context();
    // The symbol's own methods.
    assert_eq!(x.name(), "x");
    assert_eq!(x.assumptions(), Assumptions::default());
    assert_ne!(t.assumptions(), Assumptions::default());
    let _: &Ex = x.as_ex();
    let _: Ex = x.clone().into_ex();
    assert!(x.is_symbol());
}
