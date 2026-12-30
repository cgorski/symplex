// MUST COMPILE — helpers that make and return symbols; a helper that
// returns a symbol as an `Ex` converts (the unconverted form is
// `fail/fn_returns_ex_unconverted.rs`; review E: 13 sites).
use symplex::prelude::*;

fn time_var(ctx: &Context) -> Symbol {
    ctx.symbol_typed("t")
}

fn pair(ctx: &Context) -> (Symbol, Symbol) {
    (ctx.symbol_typed("x"), ctx.symbol_typed("y"))
}

fn positive(ctx: &Context, name: &str) -> Result<Symbol, SymplexError> {
    ctx.symbol_typed_with(name, &[Assumption::Positive])
}

fn as_expression(ctx: &Context) -> Ex {
    ctx.symbol_typed("x").into()
}

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let t = time_var(&ctx);
    let (x, y) = pair(&ctx);
    let p = positive(&ctx, "p")?;
    assert_eq!((&t + &x * &y).diff(&t), ctx.int(1));
    assert_eq!(p.is_positive(), Some(true));
    assert_eq!(as_expression(&ctx), x);
    Ok(())
}
