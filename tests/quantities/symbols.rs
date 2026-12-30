//! Symbols with a kind.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

#[test]
fn a_symbol_is_the_symbol_of_the_context() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let l = Length::symbol(&ctx, "l")?;
    assert_eq!(l.si(), &ctx.symbol("l"));
    assert_eq!(l.to_string(), "l [m]");
    Ok(())
}

#[test]
fn an_empty_name_is_an_error() {
    let ctx = Context::new();
    let e = Length::symbol(&ctx, "");
    assert!(
        matches!(e, Err(SymplexError::InvalidArgument { .. })),
        "{e:?}"
    );
}

/// A second declaration adds facts and takes none away; one that contradicts
/// is an error and changes nothing.
#[test]
fn declarations_only_add() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let l = Length::symbol_with(&ctx, "l", &[Assumption::Positive])?;
    let again = Length::symbol(&ctx, "l")?;
    assert_eq!(again.si().is_positive(), Some(true));
    let e = Length::symbol_with(&ctx, "l", &[Assumption::Negative]);
    assert!(
        matches!(e, Err(SymplexError::ContradictoryAssumptions { .. })),
        "{e:?}"
    );
    assert_eq!(l.si().is_positive(), Some(true));
    Ok(())
}

#[test]
fn the_macro_declares_several() -> Result<(), SymplexError> {
    quantity!(Snap(SnapKind) = Length / Time ^ 4);
    let ctx = Context::new();
    quantities!(ctx; m: Mass [Positive, Finite], a: Acceleration, s: Snap,);
    assert_eq!(m.si().is_positive(), Some(true));
    assert_eq!(a.si().is_positive(), None);
    assert_eq!(s.to_string(), "s [m/s⁴]");
    Ok(())
}

#[test]
fn the_macro_passes_the_error_on() {
    fn declare(ctx: &Context) -> Result<Mass, SymplexError> {
        quantities!(ctx; m: Mass [Positive, Negative]);
        Ok(m)
    }
    assert!(declare(&Context::new()).is_err());
}

/// A bare symbol stands for a number: `x * METER`, as with an expression.
#[test]
fn a_bare_symbol_times_a_unit() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let x = Symbol::try_from(ctx.symbol("x"))?;
    assert_eq!((&x * KILOMETER).to_string(), "1000*x [m]");
    assert_eq!((x * KILOMETER).in_unit(KILOMETER), ctx.symbol("x"));
    Ok(())
}
