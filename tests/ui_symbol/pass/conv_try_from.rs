// MUST COMPILE — from an expression back to a symbol: `TryFrom`,
// `Ex::as_symbol`, and the variables of an expression as symbols (rule V-4
// will return them as `Symbol`s; today `free_symbols` returns `Vec<Ex>`).
use symplex::prelude::*;

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let e = ctx.parse("x")?;

    let s1 = Symbol::try_from(e.clone())?;
    let s2 = Symbol::try_from(&e)?;
    let s3: Symbol = e.clone().try_into()?;
    let s4 = e.as_symbol().unwrap();
    for s in [s1, s2, s3, s4] {
        assert_eq!(s, x);
    }
    assert!(Symbol::try_from(&e + 1).is_err());
    assert!((&e + 1).as_symbol().is_none());
    let vars: Vec<Symbol> = (&x * ctx.symbol("y") + 1)
        .free_symbols()
        .iter()
        .filter_map(Ex::as_symbol)
        .collect();
    assert_eq!(vars.len(), 2);
    Ok(())
}
