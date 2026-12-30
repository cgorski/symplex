//! Symbols with a kind, and what the context remembers of them: the dimension
//! of a symbol stands in its symbol table, beside the facts.
//!
//! Before that (up to 0.62.0, and in `symplex::units` still) one name was one
//! symbol whatever it measured: `Length::symbol(&ctx, "x")` over
//! `Time::symbol(&ctx, "x")` was `1 [m/s]`.

use symplex::errors::ErrorKind;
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

/// The message of the refused declaration.
fn refusal<T: std::fmt::Debug>(declared: Result<T, SymplexError>) -> String {
    let e = declared.unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidArgument, "{e}");
    e.to_string()
}

/// A period `T` and a temperature `T` in one context: the second is refused,
/// and the first is what it was.
#[test]
fn a_time_cannot_become_a_temperature() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let period = Time::symbol(&ctx, "T")?;
    let want = "symbol declaration: invalid argument: `T` is already declared as a time (s) \
                in this context; use another name";
    assert_eq!(refusal(Temperature::symbol(&ctx, "T")), want);
    assert_eq!(
        refusal(TemperatureDifference::symbol_with(
            &ctx,
            "T",
            &[Assumption::Positive]
        )),
        want
    );
    assert_eq!(period.si().is_positive(), None);
    assert_eq!(period.to_string(), "T [s]");
    // Another context knows nothing of it.
    assert!(Temperature::symbol(&Context::new(), "T").is_ok());
    Ok(())
}

/// The message names what the symbol is, in the units that `{}` prints.
#[test]
fn the_refusal_says_what_the_symbol_is() -> Result<(), SymplexError> {
    let ctx = Context::new();
    Force::symbol(&ctx, "F")?;
    Ratio::symbol(&ctx, "r")?;
    Length::symbol(&ctx, "l")?;
    let said = |e: String| {
        let (_, rest) = e.split_once(" as ").unwrap();
        rest.split_once(" in this context").unwrap().0.to_owned()
    };
    assert_eq!(
        said(refusal(Energy::symbol(&ctx, "F"))),
        "a quantity in kg·m/s²"
    );
    assert_eq!(said(refusal(Length::symbol(&ctx, "r"))), "a pure number");
    assert_eq!(said(refusal(Area::symbol(&ctx, "l"))), "a length (m)");
    Ok(())
}

#[test]
fn the_same_kind_again_is_the_same_symbol() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (a, b) = (Time::symbol(&ctx, "T")?, Time::symbol(&ctx, "T")?);
    assert_eq!(a.si(), b.si());
    assert!(a.equals(&b).is_true());
    assert_eq!((&a / &b).to_string(), "1");
    Ok(())
}

/// The context remembers the dimension and not the kind, so two kinds of one
/// dimension share the symbol of a name, without an error.  This test holds
/// what is documented at `Quantity::symbol`; it does not say that it is good:
/// `w/f` is 1 here and 2π between a frequency and its angular velocity.
#[test]
fn two_kinds_of_one_dimension_share_the_symbol() -> Result<(), SymplexError> {
    quantity!(Width(WidthKind) = Length);
    let ctx = Context::new();
    let f = Frequency::symbol(&ctx, "f")?;
    let w = AngularVelocity::symbol(&ctx, "f")?;
    assert_eq!(f.si(), w.si());
    assert_eq!((&w / &f).to_string(), "1");
    assert_eq!(
        (f.to_string(), w.to_string()),
        ("f [Hz]".into(), "f [rad/s]".into())
    );

    let e = Energy::symbol(&ctx, "E")?;
    assert_eq!(Torque::symbol(&ctx, "E")?.si(), e.si());
    let t = Temperature::symbol(&ctx, "T")?;
    assert_eq!(TemperatureDifference::symbol(&ctx, "T")?.si(), t.si());
    let l = Length::symbol(&ctx, "l")?;
    assert_eq!(Width::symbol(&ctx, "l")?.si(), l.si());
    Ok(())
}

/// Facts and dimension are one declaration: a conflict in either leaves both
/// as they were.
#[test]
fn facts_and_dimension_are_declared_together() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let m = Mass::symbol_with(&ctx, "m", &[Assumption::Positive])?;

    // The dimension is wrong: the fact is not declared either.
    refusal(Length::symbol_with(&ctx, "m", &[Assumption::Integer]));
    assert_eq!(m.si().is_integer(), None);
    // Both are right: the fact is added.
    Mass::symbol_with(&ctx, "m", &[Assumption::Integer])?;
    assert_eq!(m.si().is_integer(), Some(true));
    assert_eq!(m.si().is_positive(), Some(true));

    // The fact is wrong: the dimension is not declared, and the name is free.
    let n = ctx.symbol_with("n", &[Assumption::Positive])?;
    let e = Time::symbol_with(&ctx, "n", &[Assumption::Negative]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::ContradictoryAssumptions);
    assert_eq!(Mass::symbol(&ctx, "n")?.si(), &n);
    Ok(())
}

/// A plain declaration takes no dimension away, and a plain symbol can get
/// one later: what was built with it stays true.
#[test]
fn a_plain_symbol_and_a_typed_one() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let t = Time::symbol(&ctx, "T")?;
    assert_eq!(&ctx.symbol("T"), t.si());
    assert_eq!(&ctx.symbol_with("T", &[Assumption::Real])?, t.si());
    assert_eq!(&ctx.parse("T")?, t.si());
    refusal(Temperature::symbol(&ctx, "T"));

    let x = ctx.symbol("x");
    let before = x.powi(2);
    let l = Length::symbol(&ctx, "x")?;
    assert_eq!(l.pow::<2>().si(), &before);
    refusal(Time::symbol(&ctx, "x"));
    Ok(())
}

#[test]
fn the_macro_refuses_another_dimension() -> Result<(), SymplexError> {
    fn heat(ctx: &Context) -> Result<Temperature, SymplexError> {
        quantities!(ctx; t: Temperature);
        Ok(t)
    }
    let ctx = Context::new();
    quantities!(ctx; t: Time [Positive]);
    let message = refusal(heat(&ctx));
    assert!(
        message.contains("`t` is already declared as a time (s)"),
        "{message}"
    );
    assert_eq!(t.si().is_positive(), Some(true));
    Ok(())
}

/// A copy of a formula in another context takes the dimensions of its symbols
/// along, through `compact` and through JSON.
#[test]
fn copies_of_a_formula_keep_the_dimensions() -> Result<(), SymplexError> {
    quantity!(Toughness(ToughnessKind) = Pressure * sqrt(Length));
    let ctx = Context::new();
    quantities!(ctx; m: Mass [Positive], v: Velocity, k: Toughness, unused: Time);
    let formula = (&m * &v.pow::<2>() / 2 * &k).si().clone();
    assert_eq!(unused.si().to_string(), "unused");

    let (compacted, moved) = ctx.compact(std::slice::from_ref(&formula));
    let read = Context::new();
    let back = read
        .from_json(&formula.to_json()?)
        .map_err(|e| SymplexError::invalid_argument("from_json", e.to_string()))?;
    for (copy, text) in [
        (&compacted, moved[0].to_string()),
        (&read, back.to_string()),
    ] {
        assert_eq!(text, formula.to_string());
        refusal(Length::symbol(copy, "m"));
        refusal(Length::symbol(copy, "v"));
        refusal(Pressure::symbol(copy, "k"));
        // The same kinds find their symbols, with the facts.
        assert_eq!(Mass::symbol(copy, "m")?.si().is_positive(), Some(true));
        assert_eq!(Velocity::symbol(copy, "v")?.si(), &copy.symbol("v"));
        assert!(Toughness::symbol(copy, "k").is_ok());
        // A symbol that does not occur is not copied.
        assert!(Length::symbol(copy, "unused").is_ok());
    }
    Ok(())
}

/// A saved formula does not turn a temperature of the reader into a time:
/// it is refused, and nothing of it is declared.
#[test]
fn json_with_another_dimension_is_refused() -> Result<(), SymplexError> {
    let writer = Context::new();
    quantities!(writer; a: Length [Positive], t: Time);
    let json = (&a / &t).si().to_json()?;

    let reader = Context::new();
    let own = Temperature::symbol(&reader, "t")?;
    let e = reader.from_json(&json).unwrap_err().to_string();
    assert!(
        e.contains("`t` is already declared as a temperature (K) in this context"),
        "{e}"
    );
    assert_eq!(own.to_string(), "t [K]");
    assert_eq!(reader.symbol("a").is_positive(), None);
    assert!(Time::symbol(&reader, "a").is_ok());
    Ok(())
}

/// The formula of a paper as text, against the typed one: they share their
/// symbols, and the typed one says what comes out.
#[test]
fn a_formula_from_text_meets_the_typed_symbols() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, c: Velocity);
    let typed = Energy::of(&m * &c.pow::<2>());
    let paper = ctx.parse("m*c^2")?;
    assert_eq!(typed.si(), &paper);
    assert_eq!(typed.to_string(), "m*c^2 [J]");
    refusal(Length::symbol(&ctx, "c"));
    Ok(())
}
