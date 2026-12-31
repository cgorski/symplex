//! Block 22 (0.64.0): the dimension of a formula, found from its symbols.
//! Every test names its oracle.
//!
//! Up to 0.63.0 `symplex::quantities` could not answer the question, and
//! `infer_dimension` of the module before it needed a map of names, knew whole
//! powers only and named the positions of two terms, not the terms.

use symplex::errors::ErrorKind;
use symplex::prelude::*;
use symplex::quantities::*;

/// Mechanics, a circuit and a gas.
fn paper() -> Result<Context, SymplexError> {
    let ctx = Context::new();
    let table = [
        ("m", Mass::dimension()),
        ("M", Mass::dimension()),
        ("m0", Mass::dimension()),
        ("m1", Mass::dimension()),
        ("g", Acceleration::dimension()),
        ("h", Length::dimension()),
        ("l", Length::dimension()),
        ("r", Length::dimension()),
        ("t", Time::dimension()),
        ("T", Time::dimension()),
        ("v", Velocity::dimension()),
        ("F", Force::dimension()),
        ("E", Energy::dimension()),
        ("k", Stiffness::dimension()),
        ("w", AngularVelocity::dimension()),
        ("I", Current::dimension()),
        ("R", Resistance::dimension()),
        ("C", Capacitance::dimension()),
        ("p", Pressure::dimension()),
        ("V", Volume::dimension()),
        ("p2", Pressure::dimension()),
        ("V2", Volume::dimension()),
        ("sigma", Pressure::dimension()),
        ("K", FractureToughness::dimension()),
        ("n", Ratio::dimension()),
        ("phi", Angle::dimension()),
        ("x", Length::dimension()),
        // Kepler's constant, m³/s².
        ("mu", DimValue([6, 0, -4, 0, 0, 0, 0])),
    ];
    for (name, dimension) in table {
        ctx.declare_dimension(name, dimension)?;
    }
    // The parser reads `x(t)` once the context has a function `x`.
    let _ = ctx.function("x")?.apply(&[ctx.symbol("t")]);
    Ok(ctx)
}

/// The dimension as text; the message, without its first words, if there is
/// none.
fn answer(ctx: &Context, formula: &str) -> String {
    let found = ctx.parse(formula).and_then(|e| dimension_of(&e));
    match found {
        Ok(dimension) => format!("[{dimension}]"),
        Err(e) => {
            let text = e.to_string();
            let start = "dimension_of: invalid argument: ";
            text.strip_prefix(start).unwrap_or(&text).to_owned()
        }
    }
}

fn all(ctx: &Context, table: &[(&str, &str)]) {
    for (formula, expected) in table {
        assert_eq!(answer(ctx, formula), *expected, "{formula}");
    }
}

/// Oracle: by hand, every row.
#[test]
fn the_rules_one_by_one() -> Result<(), SymplexError> {
    all(
        &paper()?,
        &[
            ("m*g*h + m*v^2/2", "[kg·m²/s²]"),
            ("2*pi*sqrt(l/g)", "[s]"),
            ("sigma*sqrt(pi*l)", "[kg/(√m·s²)]"),
            ("abs(l) + sqrt(r^2)", "[m]"),
            ("max(l, r, 0)", "[m]"),
            ("Piecewise(l if t > T, r if True)", "[m]"),
            ("sin(w*t + phi)*exp(-t/(R*C))", "[]"),
            ("sign(l) + atan2(l, r)", "[]"),
            ("DiracDelta(t)", "[1/s]"),
            ("Derivative(x(t), t)", "[m/s]"),
            ("m*Derivative(Derivative(x(t), t), t) + k*x(t)", "[kg·m/s²]"),
            ("Subs(Derivative(x(t), t), t, 0)", "[m/s]"),
            ("Integral(F, t)", "[kg·m/s]"),
            ("Integral(F*sin(w*t), t, 0, T)", "[kg·m/s]"),
            // An index is a number.
            ("Sum(m*j, j, 1, 3)", "[kg]"),
            ("Sum((l/r)^j, j, 0, oo)", "[]"),
            ("Product(l, j, 1, 3)", "[m³]"),
            ("Limit(F*l/r, r, 0)", "[kg·m/s²]"),
            ("Residue(F/(l - r), l, r)", "[kg·m/s²]"),
            ("LaplaceTransform(x(t), t, w)", "[m·s]"),
            ("Series(x(t), t, 0, 3)", "[m]"),
            ("RootOf(l^5 - r*l^4 - r^5, l, 0)", "[m]"),
            // Zero fits; the parser has made one of `0*t`.
            ("l + 0*t", "[m]"),
            ("0", "[]"),
        ],
    );
    Ok(())
}

/// A bound variable that nobody declared has the dimension of its bounds.
/// Oracle: by hand; the work of a spring is ½·k·l².
#[test]
fn a_bound_variable_takes_the_dimension_of_its_bounds() -> Result<(), SymplexError> {
    let ctx = paper()?;
    all(
        &ctx,
        &[
            ("Integral(k*s, s, 0, l)", "[kg·m²/s²]"),
            ("Integral(Integral(p, s, 0, l), u, r, h)", "[kg·m/s²]"),
            // The same letter for a length and for a time.
            ("Integral(k*s, s, 0, l)/Integral(F, s, 0, T)", "[m/s]"),
            ("Limit(k*s, s, l)", "[kg·m/s²]"),
        ],
    );
    let e = answer(&ctx, "Integral(k*s, s, 0, oo)");
    assert!(e.starts_with("no dimension is declared for `s`: "), "{e}");
    // A bound that is something else than the variable.
    assert_eq!(
        answer(&ctx, "Integral(k*x(t), t, 0, l)"),
        "in Integral(k*x(t), t, 0, l): the variable t is a time (s), the upper bound l is a length (m)"
    );
    Ok(())
}

/// Powers inside are exact fractions; only the result has to be in half
/// steps.  Oracle: by hand, Kepler's third law a³ = μ·T²/(4π²).
#[test]
fn a_cube_root_of_the_whole_and_of_each_factor() -> Result<(), SymplexError> {
    all(
        &paper()?,
        &[
            ("(mu*T^2/(4*pi^2))^(1/3)", "[m]"),
            ("mu^(1/3)*T^(2/3)", "[m]"),
            (
                "l^(1/3)",
                "cbrt(l) is a quantity in m^(1/3): a dimension has whole and half powers, up to 63",
            ),
            ("l^63", "[m⁶³]"),
            (
                "l^64",
                "l^64 is a quantity in m^64: a dimension has whole and half powers, up to 63",
            ),
            (
                "(l^(10^9))^(10^9)",
                "in l^1000000000000000000: the powers of a dimension are too large or \
                 too many",
            ),
        ],
    );
    Ok(())
}

/// An exponent that is a symbol: right if the powers cancel, and never a
/// guess if they do not.  Oracle: by hand, the adiabatic law p·Vⁿ = const.
#[test]
fn a_power_that_is_a_symbol() -> Result<(), SymplexError> {
    let ctx = paper()?;
    assert_eq!(answer(&ctx, "(V/V2)^n"), "[]");
    assert_eq!(answer(&ctx, "V^n*V2^(1 - n)"), "[m³]");
    assert_eq!(answer(&ctx, "(V^2)^n/V2^(2*n)"), "[]");
    let e = dimension_of(&ctx.parse("p*V^n")?).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Undetermined);
    assert_eq!(
        e.to_string(),
        "dimension_of could not be computed: the dimension of p*V^n depends on the value of an \
         exponent: it is a quantity in kg/(m·s²)·(m³)^n"
    );
    let laws = check_formulas(
        &ctx,
        &["p*V^n = p2*V2^n", "p*V^n = p2*V2^(n - 1)", "V^n = V"],
    );
    assert!(laws[0].is_ok(), "{:?}", laws[0]);
    assert!(laws[1].is_err());
    // Right for n = 1 only.
    let e = laws[2].as_ref().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Undetermined, "{e}");
    // The power of a sum's term changes along the sum.
    assert_eq!(
        answer(&ctx, "Sum(l^j, j, 1, 3)"),
        "in Sum(l^j, j=1..3): the dimension changes with `j`: a quantity in m^j"
    );
    Ok(())
}

/// The message quotes the terms and says what they are.  Up to 0.63.0
/// (`infer_dimension`): "Dimension mismatch in addition: term 0 has
/// dimension … but term 1 has dimension …".
#[test]
fn an_error_quotes_the_two_terms() -> Result<(), SymplexError> {
    all(
        &paper()?,
        &[
            (
                "m*g*h + v^2/2",
                "in g*h*m + 1/2*v^2: the term 1/2*v^2 is a quantity in m²/s², the term g*h*m is \
                 an energy (J)",
            ),
            // The odd one of several comes first.
            (
                "l + r + h + t",
                "in h + l + r + t: the term t is a time (s), the term h is a length (m), like 2 \
                 more",
            ),
            (
                "sin(w)",
                "in sin(w): the argument w is a quantity in 1/s, and must be a pure number",
            ),
            (
                "ln(m0) + ln(m1)",
                "in ln(m0): the argument m0 is a mass (kg), and must be a pure number; ln(a/b) \
                 and ln(a) - ln(b) are right if a and b have one dimension",
            ),
            (
                "m^t",
                "in m^t: the exponent t is a time (s), and must be a pure number",
            ),
            (
                "min(l, t)",
                "in min(l, t): the argument l is a length (m), the argument t is a time (s)",
            ),
            (
                "Piecewise(l if t > r, r if True)",
                "in t > r: the left side t is a time (s), the right side r is a length (m)",
            ),
            (
                "Sum(k*l, k, 1, 3)",
                "in Sum(k*l, k=1..3): the index counts, but `k` is declared as a quantity in \
                 kg/s²; use another name for the index",
            ),
        ],
    );
    Ok(())
}

/// Long terms are shortened, and a term of a million parts is not printed.
#[test]
fn a_message_stays_short() -> Result<(), SymplexError> {
    let ctx = paper()?;
    let sum = (1..200).map(|i| format!("l^{i}/r^{i}")).collect::<Vec<_>>();
    let e = answer(&ctx, &format!("t*({}) + l", sum.join(" + ")));
    assert!(e.contains(" … ") && e.chars().count() < 400, "{e}");
    let mut big = ctx.symbol("l");
    for _ in 0..25 {
        big = (&big + big.powi(2) / ctx.symbol("r")).abs();
    }
    let e = dimension_of(&(big * ctx.symbol("t") + ctx.symbol("l"))).unwrap_err();
    let text = e.to_string();
    assert!(
        text.contains("(an expression with ") && text.len() < 400,
        "{text}"
    );
    Ok(())
}

/// A difference of logarithms is one of a quotient, also with a factor in
/// front: the form in which integrals come out.  Oracle: the work of a gas at
/// one temperature, n·R·T·ln(V2/V1).
#[test]
fn logarithms_whose_units_cancel() -> Result<(), SymplexError> {
    let ctx = paper()?;
    all(
        &ctx,
        &[
            ("ln(m0) - ln(m1)", "[]"),
            ("F*l*ln(V) - F*l*ln(V2)", "[kg·m²/s²]"),
            ("F*l*(ln(V) - ln(V2))/T", "[kg·m²/s³]"),
            ("ln(V) - 3*ln(l)", "[]"),
            ("log(V, 10) - log(V2, 10)", "[]"),
            ("ln(V^n) - n*ln(V2) + 1", "[]"),
        ],
    );
    let still_wrong = [
        "ln(m0)",
        "ln(V) - ln(l)",
        "F*ln(V) - F*n*ln(V2)",
        "2*ln(V) - ln(V2)",
        "exp(ln(m0))*sin(ln(m1))",
        "(ln(V) - ln(l))^2",
        "ln(V)*ln(V2) - ln(V2)*ln(V)*2",
        "ln(ln(V))",
    ];
    for formula in still_wrong {
        let text = answer(&ctx, formula);
        assert!(text.contains("must be a pure number"), "{formula}: {text}");
    }
    let v2 = ctx.symbol_with("V2", &[Assumption::Positive])?;
    let v = ctx.symbol("V");
    let work = (ctx.symbol("E") / &v).try_integrate_definite(&v, &v2, &(2 * &v2))?;
    assert_eq!(dimension_of(&work)?, Energy::dimension());
    Ok(())
}

/// Never "a pure number": roadmap row B-C19-11, where a constant and a
/// function without an entry counted as one, and `m*c^2` was a mass.
#[test]
fn a_name_without_a_dimension_is_an_error_that_names_it() -> Result<(), SymplexError> {
    let ctx = paper()?;
    assert_eq!(
        answer(&ctx, "m*c0^2 + b*l"),
        "no dimension is declared for `b` and `c0`: declare a symbol with its kind, for a length \
         `Length::symbol(&ctx, \"b\")`, for a pure number `Ratio::symbol`, and any name, also of a \
         function or a constant, with `ctx.declare_dimension`"
    );
    let y = ctx.apply("y", &[&ctx.symbol("t")])?;
    let e = dimension_of(&(ctx.symbol("m") * &y))
        .unwrap_err()
        .to_string();
    assert!(e.contains("no dimension is declared for `y`"), "{e}");
    // Inside a function, too.
    let e = dimension_of(&y.sin()).unwrap_err().to_string();
    assert!(e.contains("no dimension is declared for `y`"), "{e}");
    ctx.declare_dimension("y", Velocity::dimension())?;
    assert_eq!(dimension_of(&y)?, Velocity::dimension());
    // A dimension is not changed.
    let e = ctx.declare_dimension("y", Length::dimension()).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidArgument);
    assert!(ctx.declare_dimension("", Length::dimension()).is_err());
    Ok(())
}

/// The constants with a name: those of nature by name and value, others by
/// what is declared for the name.  Oracle: the SI
/// brochure, table 1.
#[test]
fn constants_with_a_name() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let table = [
        (unit::SPEED_OF_LIGHT.constant(&ctx).si().clone(), "m/s"),
        (unit::STANDARD_GRAVITY.constant(&ctx).si().clone(), "m/s²"),
        (unit::ELEMENTARY_CHARGE.constant(&ctx).si().clone(), "s·A"),
        (unit::PLANCK.constant(&ctx).si().clone(), "kg·m²/s"),
        (unit::REDUCED_PLANCK.constant(&ctx).si().clone(), "kg·m²/s"),
        (unit::BOLTZMANN.constant(&ctx).si().clone(), "kg·m²/(s²·K)"),
        (unit::AVOGADRO.constant(&ctx).si().clone(), "1/mol"),
        (
            unit::GRAVITATIONAL_CONSTANT.constant(&ctx).si().clone(),
            "m³/(kg·s²)",
        ),
    ];
    for (constant, unit) in &table {
        assert_eq!(dimension_of(constant)?.to_string(), *unit, "{constant}");
    }
    // The name alone is not the constant: natural units.
    let one = ctx.physical_constant("c", ctx.int(1));
    assert!(dimension_of(&one).is_err());
    let alpha = ctx.physical_constant("alpha", ctx.rational(1, 137));
    assert!(dimension_of(&alpha).is_err());
    ctx.declare_dimension("alpha", Ratio::dimension())?;
    assert_eq!(dimension_of(&alpha)?, Ratio::dimension());
    Ok(())
}

/// Which side, and what the other one is: it tells which term is wrong.
#[test]
fn an_equation_says_which_side() -> Result<(), SymplexError> {
    let ctx = paper()?;
    let message = |formula: &str| {
        let e = check_formulas(&ctx, &[formula])
            .remove(0)
            .unwrap_err()
            .to_string();
        let start = format!("check_formulas: invalid argument: `{formula}`: ");
        e.strip_prefix(&start).map(str::to_owned).unwrap_or(e)
    };
    assert_eq!(
        message("E = m*g*h + v^2/2"),
        "the right side is inconsistent: in g*h*m + 1/2*v^2: the term 1/2*v^2 is a quantity in \
         m²/s², the term g*h*m is an energy (J); the left side E is an energy (J)"
    );
    assert_eq!(
        message("T = 2*pi*sqrt(g/l)"),
        "the left side T is a time (s), the right side 2*sqrt(g/l)*pi is a quantity in 1/s: left \
         over right is in s²"
    );
    let e = check_equation(&ctx.symbol("E"), &ctx.parse("m*v")?).unwrap_err();
    assert_eq!(
        e.to_string(),
        "check_equation: invalid argument: the left side E is an energy (J), the right side m*v \
         is a momentum (kg·m/s): left over right is in m/s"
    );
    Ok(())
}

/// One answer for each formula, not the first error.
#[test]
fn a_list_of_formulas_gets_a_list_of_answers() -> Result<(), SymplexError> {
    let ctx = paper()?;
    let right = [
        "F = m*g",
        "E = m*g*h = m*v^2/2",
        "I = C*Derivative(R*I*sin(w*t), t)",
        "K == sigma*sqrt(pi*l)",
        "l <= r",
        "F - m*g = 0",
        "0 = E - Integral(k*s, s, 0, l)",
        "ln(m0/m1)",
    ];
    let wrong = [
        "F = m*v",
        "E = m*g*h = m*v",
        "l < t",
        "0 = E - F",
        "ln(m0)",
        "F = ",
        "F ? m",
    ];
    for (formula, answer) in right.iter().zip(check_formulas(&ctx, &right)) {
        assert!(answer.is_ok(), "{formula}: {answer:?}");
    }
    let answers = check_formulas(&ctx, &wrong);
    assert_eq!(answers.len(), wrong.len());
    for (formula, answer) in wrong.iter().zip(answers) {
        assert!(answer.is_err(), "{formula}");
    }
    assert!(check_formulas(&ctx, &Vec::<String>::new()).is_empty());
    Ok(())
}

/// `E` is Euler's number and `I` the imaginary unit for `ctx.parse`, also in a
/// context where they are an energy and a current: a formula in a text means
/// those.  Oracle: E = m·c², P = R·I², and the impedance √(R² + (ωL)²).
#[test]
fn a_declared_name_is_that_symbol_in_a_text() -> Result<(), SymplexError> {
    let ctx = paper()?;
    ctx.declare_dimension("e", Charge::dimension())?;
    let right = [
        "E = m*v^2",
        "E/t = R*I^2",
        "E = e*R*I",
        "E*exp(-t/T) + 1.5e3*E + 2E-3*E",
        "I = 0",
        "v/v = i^2",
        "Derivative(x(t), t) = v",
    ];
    for (formula, answer) in right.iter().zip(check_formulas(&ctx, &right)) {
        assert!(answer.is_ok(), "{formula}: {answer:?}");
    }
    let e = check_formulas(&ctx, &["E = m*v"])
        .remove(0)
        .unwrap_err()
        .to_string();
    assert!(e.contains("the left side E is an energy (J)"), "{e}");
    // Facts alone do not decide between the symbol and Euler's number: the
    // text is refused and says how each is written (up to 0.65 the number).
    let other = Context::new();
    other.symbol_with("E", &[Assumption::Positive])?;
    let e = check_formulas(&other, &["E = 1"]).remove(0).unwrap_err();
    assert!(e.to_string().contains("exp(1) for the constant"), "{e}");
    // Where `ctx.parse` reads the constant, another formula would be checked:
    // U/i was a voltage.
    ctx.declare_dimension("i", Current::dimension())?;
    ctx.declare_dimension("U", Voltage::dimension())?;
    let u = ctx.symbol("U");
    let quotient = &u / ctx.i_unit();
    let e = dimension_of(&quotient).unwrap_err();
    assert_eq!(
        e.to_string(),
        "dimension_of: invalid argument: the imaginary unit is in -U*sqrt(-1), and `I` is declared \
         as an electric current (A), `i` as an electric current (A): if the symbol is meant, write \
         `ctx.symbol(\"I\")` where `ctx.parse` read the constant, or give the text to \
         `check_formulas`; if the constant is meant, use another name for the symbol"
    );
    let circuit = Context::new();
    circuit.declare_dimension("i", Current::dimension())?;
    let e = dimension_of(&circuit.i_unit()).unwrap_err().to_string();
    assert!(
        e.contains("and `i` is declared as an electric current (A): "),
        "{e}"
    );
    assert!(check_equation(&u, &quotient).is_err());
    assert!(Voltage::try_from_ex(&quotient).is_err());
    assert!(Ratio::try_from_ex(&ctx.e()).is_err());
    assert!(dimensionless_groups(&[&u, &quotient]).is_err());
    assert!(find_exponents(&u, &quotient, &[]).is_err());
    assert_eq!(
        dimension_of(&(&u / ctx.symbol("i")))?,
        Resistance::dimension()
    );
    assert!(check_formulas(&ctx, &["U/i = R"])[0].is_ok());
    assert!(Energy::try_from_ex(&ctx.symbol("E")).is_ok());
    // The function exp is no use of Euler's number.
    assert_eq!(dimension_of(&ctx.int(2).exp())?, Ratio::dimension());
    Ok(())
}

/// `ctx.parse` reads a name that is declared with a dimension as that symbol.
/// It was the constant: `R*i^2` with 10 Ω and 2 A gave −10 W.
#[test]
fn the_parser_reads_a_declared_letter_as_the_symbol() -> Result<(), SymplexError> {
    let ctx = Context::new();
    assert_eq!(ctx.parse("E")?, ctx.e());
    let energy = Energy::symbol(&ctx, "E")?;
    let current = Current::symbol(&ctx, "i")?;
    ctx.declare_dimension("R", Resistance::dimension())?;
    assert_eq!(&ctx.parse("E")?, energy.si());
    let power = ctx.parse("R*i^2")?;
    assert_eq!(power, ctx.symbol("R") * current.si().powi(2));
    assert_eq!(dimension_of(&power)?, Power::dimension());
    // Each letter for itself, and facts alone do not decide (up to 0.65 `E`
    // was the constant there).
    assert_eq!(ctx.parse("I^2")?, ctx.int(-1));
    let other = Context::new();
    let e = other.symbol_with("E", &[Assumption::Positive])?;
    assert!(other.parse("E").is_err());
    assert_eq!(other.parse("'E'")?, e);
    Ok(())
}

/// The signs of print.  Found by a user: `E = m·c²` was "unexpected character
/// 'Â'".  Oracle: the same formulas in ASCII.
#[test]
fn formulas_as_they_are_printed() -> Result<(), SymplexError> {
    let ctx = paper()?;
    ctx.declare_dimension("λ", Length::dimension())?;
    ctx.declare_dimension("λ₀", Length::dimension())?;
    ctx.declare_dimension("ħ", Action::dimension())?;
    let right = [
        "E = ½·m·v²",
        "E = ½ m v²",
        "E = ½ × m × v^2 − 0·E",
        "T = 2·π·√(l/g)",
        "T = 2π√(l/g)",
        "l² = πr² + π(r²) + r²√4",
        "w = 2πn/T",
        "l² = (√l)⁴",
        "v = l·T⁻¹",
        "λ/λ₀ = 1 + v/(λ·w)",
        "m·v·λ = 2·π·ħ",
        "l ≤ λ",
        "l != λ",
        "3! = 6·n",
        "Integral(k·s, s, 0, λ) = E",
    ];
    for (formula, answer) in right.iter().zip(check_formulas(&ctx, &right)) {
        assert!(answer.is_ok(), "{formula}: {answer:?}");
    }
    let message = |formula: &str| {
        let e = check_formulas(&ctx, &[formula])
            .remove(0)
            .unwrap_err()
            .to_string();
        let start = "check_formulas: invalid argument: ";
        e.strip_prefix(start).map(str::to_owned).unwrap_or(e)
    };
    assert_eq!(
        message("λ = v"),
        "`λ = v`: the left side λ is a length (m), the right side v is a velocity (m/s): left \
         over right is in s"
    );
    assert_eq!(
        message("n = sin²(phi)"),
        "`n = sin²(phi)` cannot be read at position 7: the power of a function stands behind it: \
         `sin(x)^2`"
    );
    // A charge `e` that nobody declared.
    assert_eq!(
        message("E = e·R·I"),
        "`E = e·R·I`: the left side E is an energy (J), the right side I*R*exp(1) is a voltage (V): \
         left over right is in s·A; `e` is read as Euler's number, a symbol of that name has to \
         be declared"
    );
    assert!(message("λ = ρ").contains("no dimension is declared for `ρ`"));
    assert_eq!(
        message("E = m → v"),
        "`E = m → v` cannot be read at position 6: the character `→` has no meaning in a formula"
    );
    assert_eq!(
        message("E = ½·m·"),
        "`E = ½·m·` cannot be read at position 8: expected expression, got Eof"
    );
    // Letters that somebody forgot to part, and a function without parentheses.
    assert_eq!(
        message("E = ½mv²"),
        "`E = ½mv²`: no dimension is declared for `mv`, which is one name; a product is written \
         `m*v`"
    );
    assert!(message("λ = 2V2T/λ₀λ").contains("a product is written `V2*T`"));
    assert!(message("λ = λ₀λ/mix").contains("a product is written `λ₀*λ`"));
    assert!(message("λ = mix").contains("no dimension is declared for `mix`"));
    let bare = message("n = cos phi");
    assert!(
        bare.starts_with(
            "`n = cos phi` cannot be read at position 9: 'cos' is a function and needs its \
             argument in parentheses: cos(x)"
        ),
        "{bare}"
    );
    // A bound variable needs no dimension, whatever its letters are.
    assert!(check_formulas(&ctx, &["E = Integral(k*rl, rl, 0, l)"])[0].is_ok());
    assert!(
        message("E = m(v)").starts_with(
            "`E = m(v)` cannot be read at position 8: unknown function 'm'; a product is written \
             `m*(…)`, and"
        ),
        "{}",
        message("E = m(v)")
    );
    let long = format!("E = {}m", "m + ".repeat(5_000));
    assert!(message(&long).chars().count() < 400);
    Ok(())
}

/// The checked way from an expression to a quantity.
#[test]
fn an_expression_becomes_a_quantity_if_it_is_one() -> Result<(), SymplexError> {
    let ctx = paper()?;
    let text = ctx.parse("m*g*h")?;
    assert_eq!(Energy::try_from_ex(&text)?.to_string(), "g*h*m [J]");
    assert_eq!(Torque::try_from_ex(&text)?.to_string(), "g*h*m [N·m]");
    let e = Force::try_from_ex(&text).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidArgument);
    assert_eq!(
        e.to_string(),
        "Quantity::try_from_ex: invalid argument: g*h*m is an energy (J), not a force (N)"
    );
    // A number is no length; nothing is one.
    assert!(Length::try_from_ex(&ctx.int(2)).is_err());
    assert_eq!(Length::try_from_ex(&ctx.int(0))?.to_string(), "0 [m]");
    assert_eq!(Ratio::try_from_ex(&ctx.int(2))?.number(), ctx.int(2));
    // What the typed layer makes goes through.
    let v = Velocity::symbol(&ctx, "v")?;
    let square = v.pow::<2>();
    assert!(Velocity::try_from_ex(square.si()).is_err());
    assert_eq!(Velocity::try_from_ex(v.si())?.si(), v.si());
    Ok(())
}

/// Oracle: by hand; the exponents put in make the sides agree.
#[test]
fn the_missing_exponent() -> Result<(), SymplexError> {
    let ctx = paper()?;
    let symbols: Vec<Ex> = ["a", "b", "c"].iter().map(|n| ctx.symbol(n)).collect();
    let (a, b, c) = (&symbols[0], &symbols[1], &symbols[2]);
    let find = |lhs: &str, rhs: &str, unknowns: &[&Ex]| {
        find_exponents(&ctx.parse(lhs)?, &ctx.parse(rhs)?, unknowns)
    };
    let numbers = |list: &[(i64, i64)]| {
        Exponents::Unique(list.iter().map(|&(p, q)| ctx.rational(p, q)).collect())
    };
    assert_eq!(
        find("v^a*r^b", "F/m", &[a, b])?,
        numbers(&[(2, 1), (-1, 1)])
    );
    assert_eq!(find("T", "l^a*g^b", &[a, b])?, numbers(&[(1, 2), (-1, 2)]));
    assert_eq!(find("l", "V^(2*a - 1)", &[a])?, numbers(&[(2, 3)]));
    // Several terms: each has to fit.
    assert_eq!(
        find("F*l", "m*v^a/2 + m*g^b*h^c", &[a, b, c])?,
        numbers(&[(2, 1), (1, 1), (1, 1)])
    );
    // Without a mass there is no force.
    assert_eq!(find("F", "v^a*r^b", &[a, b])?, Exponents::None);
    assert_eq!(find("F", "m*v", &[])?, Exponents::None);
    // One more unknown than equations.
    let family = find("F", "m*v^a*r^b*g^c", &[a, b, c])?;
    assert_eq!(family, Exponents::Family(vec![2 - 2 * c, c - 1, c.clone()]));
    // A power of a number says nothing.
    assert_eq!(
        find("l", "r*n^a", &[a])?,
        Exponents::Family(vec![a.clone()])
    );
    // The other exponent may be a symbol.
    assert_eq!(
        find("p*V^n", "p2*V2^a", &[a])?,
        Exponents::Unique(vec![ctx.symbol("n")])
    );
    // Refused: a product of exponents, an unknown with a dimension, a term
    // that is wrong whatever the exponent.
    let e = find("V", "V2^(a*n)", &[a]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Undetermined, "{e}");
    assert!(find("V", "V2^t", &[&ctx.symbol("t")]).is_err());
    assert!(find("V", "V2^a*(l + t)", &[a]).is_err());
    assert!(find("V", "V2^a", &[&(a + 1)]).is_err());
    Ok(())
}

/// Oracle: Buckingham's count (quantities less the rank), the textbook
/// groups, and the dimension of each group.
#[test]
fn dimensionless_groups_of_textbook_problems() -> Result<(), SymplexError> {
    let ctx = paper()?;
    ctx.declare_dimension("rho", Density::dimension())?;
    ctx.declare_dimension("eta", DynamicViscosity::dimension())?;
    let table: [(&[&str], &[&str]); 6] = [
        (&["T", "m", "l", "g"], &["T^2*g/l"]),
        (&["rho", "v", "l", "eta"], &["rho*v*l/eta"]),
        (
            &["rho", "v", "l", "eta", "F"],
            &["rho*v*l/eta", "rho*v^2*l^2/F"],
        ),
        (&["phi", "l", "r"], &["phi", "l/r"]),
        (&["m", "l", "t"], &[]),
        // A half power.
        (&["K", "sigma", "l"], &["K^2/(sigma^2*l)"]),
    ];
    for (names, expected) in table {
        let list = names
            .iter()
            .map(|n| ctx.parse(n))
            .collect::<Result<Vec<_>, _>>()?;
        let groups = dimensionless_groups(&list.iter().collect::<Vec<_>>())?;
        let expected = expected
            .iter()
            .map(|g| ctx.parse(g))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(groups, expected, "{names:?}");
        for group in &groups {
            assert_eq!(dimension_of(group)?, Ratio::dimension(), "{group}");
        }
    }
    assert!(dimensionless_groups(&[])?.is_empty());
    let l = ctx.symbol("l");
    assert!(dimensionless_groups(&[&l, &l])?.is_empty());
    assert!(dimensionless_groups(&[&l, &ctx.int(0)]).is_err());
    assert!(dimensionless_groups(&[&l, &ctx.symbol("new")]).is_err());
    Ok(())
}

/// No recursion: 100,000 levels.  And a shared part is looked at once.
#[test]
fn deep_and_shared_expressions() -> Result<(), SymplexError> {
    let ctx = paper()?;
    let l = ctx.symbol("l");
    let mut deep = l.clone();
    for _ in 0..100_000 {
        deep = (&deep / &l).sin() * &l;
    }
    assert_eq!(dimension_of(&deep)?, Length::dimension());
    // 2^200 terms if it were written out.
    let mut shared = l.clone();
    for _ in 0..200 {
        shared = (&shared + shared.powi(2) / &l).abs();
    }
    assert_eq!(dimension_of(&shared)?, Length::dimension());
    Ok(())
}

/// 118 formulas of physics books, each as printed and once with a symbol of
/// the right side squared.  Oracle: pint 0.26, which computes with units
/// (`scripts/gen_pint_formulas.py`).
#[test]
fn formulas_of_physics_books_as_pint_judges_them() -> Result<(), SymplexError> {
    let mut wrong = Vec::new();
    let mut rows = 0;
    for line in include_str!("pint_formulas.tsv").lines() {
        if line.starts_with('#') {
            continue;
        }
        let [symbols, formula, verdict] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("three columns: {line}");
        };
        let ctx = Context::new();
        for symbol in symbols.split(',') {
            let (name, halves) = symbol.split_once('=').unwrap();
            let halves: Vec<i8> = halves.split(' ').map(|h| h.parse().unwrap()).collect();
            ctx.declare_dimension(name, DimValue(halves.try_into().unwrap()))?;
        }
        let answer = check_formulas(&ctx, &[formula]).remove(0);
        if answer.is_ok() != (verdict == "ok") {
            wrong.push(format!("pint: {verdict}, here: {answer:?}: {formula}"));
        }
        rows += 1;
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(rows, 236);
    Ok(())
}
