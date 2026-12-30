// MUST COMPILE — `FunctionSymbol`: the name of an undefined function, applied
// to symbols, to expressions, and to both in a list of references.
use symplex::prelude::*;
use symplex::symbol::FunctionSymbol;

fn at_zero(f: &FunctionSymbol, ctx: &Context) -> Ex {
    f.apply(&[ctx.int(0)])
}

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let f = ctx.function("f")?;

    assert_eq!(f.apply(&[&x]), ctx.apply("f", &[&x])?);
    assert_eq!(f.apply(&[&x, &y]).to_string(), "f(x, y)");
    assert_eq!(f.apply(&[&x + 1, y.sin()]).to_string(), "f(x + 1, sin(y))");
    let e = &x * 2;
    assert_eq!(f.apply(&[&e, &x]).to_string(), "f(2*x, x)");
    assert_eq!(at_zero(&f, &ctx).to_string(), "f(0)");
    // The names are shared with the symbols, the objects are not.
    assert_eq!(f.name(), "f");
    assert_eq!(format!("{f} {f:?}"), "f FunctionSymbol(f)");
    assert!(ctx.function("sin").is_err());
    Ok(())
}
