//! Block 23 (0.65.0): generated code that knows its units.
//! Every test names its oracle.
//!
//! What is generated was also compiled and run outside of the suite: every
//! right formula of `pint_formulas.tsv` as C99 (`gcc`, `clang`, `-Wall
//! -Werror`), as plain Rust, with the types of this crate and with those of
//! uom 0.36 (`f64`, and `f32` with `no_std`), against `Quantity::compile`.

use symplex::codegen::{CodegenOptions, MathBackend, Precision, UnitAnnotation};
use symplex::matrix::Matrix;
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

/// The output of the generator, compiled into this test; it gives no warning.
#[allow(clippy::all)]
#[rustfmt::skip]
#[path = "generated.rs"]
mod generated;

fn styled(style: UnitAnnotation) -> CodegenOptions {
    CodegenOptions {
        use_mul_add: false,
        ..CodegenOptions::default().with_units(style)
    }
}

/// The reason of an error, without the name of the operation.
fn reason<T: std::fmt::Debug>(result: Result<T, SymplexError>) -> String {
    match result.unwrap_err() {
        SymplexError::InvalidArgument { reason, .. } => reason.to_string(),
        other => panic!("{other:?}"),
    }
}

/// What the C program prints; `None` where there is no `cc`.
fn run_c(name: &str, code: &str) -> Option<String> {
    let dir = std::env::temp_dir().join(format!("symplex_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (source, program) = (dir.join("a.c"), dir.join("a"));
    std::fs::write(&source, code).unwrap();
    let mut cc = std::process::Command::new("cc");
    cc.args(["-std=c99", "-Wall", "-Werror", "-o"])
        .arg(&program);
    let Ok(built) = cc.arg(&source).arg("-lm").output() else {
        eprintln!("note: no `cc`; the C code was not compiled");
        return None;
    };
    let message = String::from_utf8_lossy(&built.stderr);
    assert!(built.status.success(), "{message}\n{code}");
    let run = std::process::Command::new(&program).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    Some(String::from_utf8(run.stdout).unwrap())
}

/// The file `generated.rs` as the generator writes it today.
fn generate() -> Result<String, SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, g: Acceleration, h: Length, v: Velocity, t0: Time);
    let omega = AngularVelocity::symbol(&ctx, "omega")?;
    let typed = styled(UnitAnnotation::Symplex);
    let energy = Energy::of(&m * &g * &h + &m * &v.pow::<2>() / 2);
    let momentum = &m * &v;
    // The common part `omega*t0` is a temporary, and `t0` is used again.
    let turned = Angle::from_si(omega.si() * t0.si());
    let place =
        Length::from_si(v.si() * t0.si() * 3 + h.si() * (turned.si().sin() + turned.si().exp()));
    let root = (&m / &h).sqrt();
    let parts = [
        "// Written by `tests/quantities/code.rs`; `SYMPLEX_BLESS=1` writes it anew.\n".to_string(),
        energy.to_rust_fn_with_options("energy", (&m, &g, &h, &v), &typed)?,
        momentum.to_rust_fn_with_options("momentum", (&m, &v), &typed)?,
        place.to_rust_fn_with_options("place", (&v, &h, &omega, &t0), &typed)?,
        root.to_rust_fn_with_options("root", (&m, &h), &typed)?,
        QuantityFn::new("both", (&energy, &momentum), (&m, &g, &h, &v))?.to_rust(&typed)?,
    ];
    Ok(parts.join("\n") + "\n")
}

/// The generated text is the file that is compiled here; its functions take
/// and return quantities, and give what `Quantity::compile` gives, to the last
/// bit.  Oracle: `compile`, and for `place` the formula in plain `f64`.
///
/// `place` has an argument `t0`, the name of the first temporary: the
/// generated function said `let t0 = omega * t0;` and used that for the
/// `t0` in `3*v*t0` as well (without units too: `3*t0 + sin(t0*x) + exp(t0*x)`
/// at (2, 0.5) was 6.5597… for 9.5597…; in C it did not compile).
#[test]
fn typed_functions_are_compiled_and_agree() -> Result<(), SymplexError> {
    let text = generate()?;
    if std::env::var_os("SYMPLEX_BLESS").is_some() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/quantities/generated.rs");
        std::fs::write(path, &text).unwrap();
    }
    assert_eq!(text, include_str!("generated.rs"));

    let ctx = Context::new();
    quantities!(ctx; m: Mass, g: Acceleration, h: Length, v: Velocity);
    let energy = Energy::of(&m * &g * &h + &m * &v.pow::<2>() / 2);
    let compiled = energy.compile((&m, &g, &h, &v))?;
    let (m, g, h) = (2.5 * KILOGRAM, 1.0 * STANDARD_GRAVITY, 0.7 * METER);
    let v: Velocity<f64> = Velocity::of(13.0 * KILOMETER / (1.0 * HOUR));
    let e: Energy<f64> = generated::energy(m, g, h, v);
    assert_eq!(e, compiled.call((m, g, h, v)));
    let p: Momentum<f64> = Momentum::of(generated::momentum(m, v));
    assert_eq!(p, Momentum::of(m * v));
    assert_eq!(generated::both(m, g, h, v), (e, m * v));
    assert_eq!(generated::root(m, h), (m / h).sqrt());

    let (omega, t0) = (AngularVelocity::radians(0.5 / (1.0 * SECOND)), 2.0 * SECOND);
    let x = generated::place(v, h, omega, t0);
    let want = v.si() * 2.0 * 3.0 + 0.7 * (1f64.sin() + 1f64.exp());
    assert!((x.si() - want).abs() < 1e-14 * want, "{x} for {want}");
    Ok(())
}

/// An argument named like a temporary, `t0`, in all languages (see above);
/// the text of a function without such an argument is as it was.
#[test]
fn an_argument_may_be_called_t0() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (t0, x) = (ctx.symbol("t0"), ctx.symbol("x"));
    let u = &t0 * &x;
    let f = u.sin() + u.exp() + &t0 * 3;
    let args = ["t0", "x"];
    let c = f.to_c_fn("f", &args)?;
    assert!(c.contains("const double t_0 = t0 * x;"), "{c}");
    assert!(c.contains("fma(3.0, t0, (sin(t_0) + exp(t_0)))"), "{c}");
    let rust = f.to_rust_fn("f", &args)?;
    assert!(rust.contains("let t_0 = (t0 * x);"), "{rust}");
    assert!(
        rust.contains("3_f64.mul_add(t0, (t_0.sin() + t_0.exp()))"),
        "{rust}"
    );
    let python = f.to_python_fn("f", &args)?;
    assert!(python.contains("t_0 = t0*x\n"), "{python}");
    // sin and cos of one argument are taken together: another line.
    let g = u.sin() * 2 + u.cos() + (u.sin() * u.cos()).exp() + &t0;
    let rust = g.to_rust_fn("g", &args)?;
    assert!(rust.contains("let (t_1, t_2) = t_0.sin_cos();"), "{rust}");
    // Another name: as ever.
    let y = f.subs(&t0, &ctx.symbol("y"));
    assert!(y.to_c_fn("f", &["y", "x"])?.contains("const double t0 = "));
    Ok(())
}

/// C and Rust with the units in comments, in ASCII.  Oracle: the SI brochure.
#[test]
fn units_in_comments() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; q: Charge, r: Length, eps: Permittivity, n: Ratio, phi: Angle);
    let force = Force::of(&q * &q / (4 * &eps * &r * &r) * &n * phi.cos());
    let c = force.to_c_fn_with_options(
        "coulomb",
        (&q, &r, &eps, &n, &phi),
        &styled(UnitAnnotation::Comments),
    )?;
    let head = "double coulomb(double q /* C */, double r /* m */, double eps /* F/m */, \
                double n /* 1 */, double phi /* rad */) /* N */ {";
    assert!(c.contains(head), "{c}");
    // A half power, a unit beyond ASCII, a product without a name.
    quantities!(ctx; k: FractureToughness, u: Resistance, m: Mass);
    let product = &(&k * &u) / &m;
    let rust = product.to_rust_fn("odd", (&k, &u, &m))?;
    let head = "pub fn odd(\n    k: f64 /* Pa*m^(1/2) */,\n    u: f64 /* ohm */,\n    \
                m: f64 /* kg */,\n) -> f64 /* kg*m^(3/2)/(s^5*A^2) */ {";
    assert!(rust.contains(head), "{rust}");
    // `None` writes nothing.
    let bare =
        product.to_rust_fn_with_options("odd", (&k, &u, &m), &styled(UnitAnnotation::None))?;
    assert!(
        bare.contains("pub fn odd(k: f64, u: f64, m: f64) -> f64 {"),
        "{bare}"
    );
    Ok(())
}

/// Several results: a tuple in Rust, an array at the end in C, whose name
/// gives way to an argument.
#[test]
fn several_results() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let out = Length::symbol(&ctx, "out")?;
    quantities!(ctx; w: Length);
    let (area, volume) = (Area::of(&out * &w), Volume::of(&out * &w * &w));
    let f = QuantityFn::new("sheet", (&area, &volume), (&out, &w))?;
    let c = f.to_c(&CodegenOptions::default())?;
    let head = "void sheet(double out /* m */, double w /* m */, double out_[2] /* m^2, m^3 */) {";
    assert!(c.contains(head), "{c}");
    assert!(c.contains("out_[0] = "), "{c}");
    let rust = f.to_rust(&CodegenOptions::default())?;
    assert!(
        rust.contains("-> (f64 /* m^2 */, f64 /* m^3 */) {"),
        "{rust}"
    );
    // Without units the array says nothing.
    let bare = f.to_c(&styled(UnitAnnotation::None))?;
    assert!(
        bare.contains("void sheet(double out, double w, double out_[2]) {"),
        "{bare}"
    );
    Ok(())
}

/// C99 is compiled with `cc -std=c99 -Wall -Werror` and run (skipped where
/// there is no `cc`): two results, comments, and an argument `t0`, which was a
/// compile error in C.  Oracle: `compile`.
#[test]
fn c_is_compiled_and_agrees() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let omega = AngularVelocity::symbol(&ctx, "omega")?;
    quantities!(ctx; t0: Time, r: Length);
    let turned = Angle::from_si(omega.si() * t0.si());
    let place = &r * (turned.sin() + turned.cos().exp());
    let speed = Velocity::of(&place / &t0 + &r / &t0 * 3);
    let args = (&omega, &t0, &r);
    let f = QuantityFn::new("swing", (&place, &speed), args)?;
    let code = f.to_c(&styled(UnitAnnotation::Comments))?;
    let main = "#include <stdio.h>\nint main(void) {\n    double out[2];\n    \
                swing(0.75, 2.5, 1.25, out);\n    printf(\"%.17g %.17g\", out[0], out[1]);\n    \
                return 0;\n}\n";
    let Some(text) = run_c("swing", &format!("{code}{main}")) else {
        return Ok(());
    };
    let got: Vec<f64> = text.split(' ').map(|x| x.parse().unwrap()).collect();
    let (x, v) = compile((&place, &speed), args)?.call((
        AngularVelocity::radians(0.75 / (1.0 * SECOND)),
        2.5 * SECOND,
        1.25 * METER,
    ));
    for (got, want) in got.iter().zip([*x.si(), *v.si()]) {
        assert!(
            (got - want).abs() < 1e-14 * want.abs(),
            "{got} for {want}\n{code}"
        );
    }
    Ok(())
}

/// The types of uom: from the name, from the dimension, at both precisions.
/// Oracle: uom 0.36 compiles and runs what is written (see the top).
#[test]
fn types_of_uom() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force, r: Length, omega: AngularVelocity, m: Mass, v: Velocity);
    let chip = CodegenOptions::embedded_f32().with_units(UnitAnnotation::Uom);
    let power = Power::of(&(&f * &r) * &omega);
    let code = power.to_rust_fn_with_options("shaft", (&f, &r, &omega), &chip)?;
    let head = "pub fn shaft(\n    f: ::uom::si::f32::Force,\n    r: ::uom::si::f32::Length,\n    \
                omega: ::uom::si::f32::AngularVelocity,\n) -> ::uom::si::f32::Power {";
    assert!(code.contains(head), "{code}");
    assert!(code.contains("    let f = f.value;\n"), "{code}");
    // Two such functions stand in one file: no `use` line comes twice.
    assert!(!code.contains("use uom"), "{code}");
    let code = (&m * &v).to_rust_fn_with_options("p", (&m, &v), &styled(UnitAnnotation::Uom))?;
    let ty = ") -> ::uom::si::Quantity<::uom::si::ISQ<::uom::typenum::P1, ::uom::typenum::P1, \
              ::uom::typenum::N1, ::uom::typenum::Z0, ::uom::typenum::Z0, ::uom::typenum::Z0, \
              ::uom::typenum::Z0>, ::uom::si::SI<f64>, f64> /* kg*m/s */ {";
    assert!(code.contains(ty), "{code}");
    Ok(())
}

quantity!(Wear(WearKind) = Length / Energy);
quantity!(Odd(OddKind): "*/ x /*" = Length);

/// A kind of one's own goes by its dimension; its symbol cannot end the
/// comment.
#[test]
fn kinds_of_ones_own() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let wear = Wear::symbol(&ctx, "w")?;
    let code = wear.to_rust_fn_with_options("id", &wear, &styled(UnitAnnotation::Symplex))?;
    let ty = "w: ::symplex::quantities::Quantity<::symplex::quantities::Dim<\
              ::symplex::quantities::exponent::N1, ::symplex::quantities::exponent::N1, \
              ::symplex::quantities::exponent::P2,";
    assert!(code.contains(ty), "{code}");
    let odd = Odd::symbol(&ctx, "o")?;
    let code = odd.to_c_fn("id", &odd)?;
    assert!(
        code.contains("double id(double o /* * / x / * */) /* * / x / * */ {"),
        "{code}"
    );
    Ok(())
}

/// What cannot be written is an error that names the argument and the way
/// out.  Before, a type that the table of uom did not have (`Area`) gave
/// `use uom::si::unknown::todo;`, without an error.
#[test]
fn refusals_name_the_argument() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (uom, typed) = (styled(UnitAnnotation::Uom), styled(UnitAnnotation::Symplex));
    let single = CodegenOptions {
        precision: Precision::F32,
        ..typed.clone()
    };
    quantities!(ctx; a: Area, k: FractureToughness, phi: LuminousFlux, d: AbsorbedDose, t: Time);
    assert!(
        a.to_rust_fn_with_options("id", &a, &uom)?
            .contains("::uom::si::f64::Area")
    );
    let why = |r: Result<String, SymplexError>| reason(r);
    assert_eq!(
        why(a.to_rust_fn_with_options("id", &a, &single)),
        "the argument `a` is an Area (m²): a quantity of symplex holds an `f64`; for `f32` take \
         `UnitAnnotation::Uom`"
    );
    assert_eq!(
        why(k.to_rust_fn_with_options("id", &k, &uom)),
        "the argument `k` is a FractureToughness (Pa·√m): uom has whole powers only; take \
         `UnitAnnotation::Comments` or `Symplex`"
    );
    assert!(why(phi.to_rust_fn_with_options("id", &phi, &uom)).contains("candela for lumen"));
    assert!(why(d.to_rust_fn_with_options("id", &d, &uom)).contains("gray, sievert and J/kg"));
    // Said by a word, it is written.
    let bare = phi.clone().unnamed();
    assert!(
        bare.to_rust_fn_with_options("id", &bare, &uom)?
            .contains("::uom::typenum::P1>")
    );
    // 1/s: hertz or radians per second?  The value is meant, not the argument.
    let rate = 1 / &t;
    assert_eq!(
        why(rate.to_rust_fn_with_options("rate", &t, &uom)),
        "the result is a quantity in 1/s: say which is meant, `AngularVelocity` (rad/s) or \
         `Frequency` (Hz) or `Activity` (Bq)"
    );
    let frequency = Frequency::cycles(rate.clone());
    assert!(
        frequency
            .to_rust_fn_with_options("rate", &t, &uom)?
            .contains("::uom::si::f64::Frequency")
    );
    // C has no types.
    assert_eq!(
        why(a.to_c_fn_with_options("id", &a, &uom)),
        "C has no types with units: write `UnitAnnotation::Comments`, not `Uom`"
    );
    Ok(())
}

/// Temperatures cross as kelvin above zero in every style.  Oracle: uom's
/// `ThermodynamicTemperature` holds kelvin, `TemperatureInterval` a distance.
#[test]
fn temperatures() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Temperature, dt: TemperatureDifference, p: AbsolutePressure);
    let warmer = &t + &dt;
    let uom = styled(UnitAnnotation::Uom);
    let code = warmer.to_rust_fn_with_options("warmer", (&t, &dt), &uom)?;
    let head = "pub fn warmer(\n    t: ::uom::si::f64::ThermodynamicTemperature,\n    \
                dt: ::uom::si::f64::TemperatureInterval,\n) -> \
                ::uom::si::f64::ThermodynamicTemperature {";
    assert!(code.contains(head), "{code}");
    let why = reason(p.to_rust_fn_with_options("id", &p, &uom));
    assert!(why.contains("absolute and gauge pressure"), "{why}");
    let c = warmer.to_c_fn("warmer", (&t, &dt))?;
    assert!(
        c.contains("double warmer(double t /* K */, double dt /* K */) /* K */ {"),
        "{c}"
    );
    Ok(())
}

/// A bare expression and a matrix take units from the options: any in a
/// comment, coherent ones for a type.
#[test]
fn units_of_bare_expressions() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (f, x) = (ctx.symbol("f"), ctx.symbol("x"));
    let celsius = (&f - 32) * 5 / 9;
    let units = CodegenOptions::default()
        .param_unit("f", FAHRENHEIT)
        .param_unit("unused", METER)
        .return_unit(CELSIUS);
    let c = celsius.to_c_fn_with_options("celsius", &["f"], &units)?;
    assert!(
        c.contains("double celsius(double f /* degF */) /* degC */ {"),
        "{c}"
    );
    let typed = units.with_units(UnitAnnotation::Symplex);
    let why = reason(celsius.to_rust_fn_with_options("celsius", &["f"], &typed));
    assert!(
        why.starts_with("the argument `f` is ") && why.contains("counted in `degF`"),
        "{why}"
    );

    let rotation = Matrix::new(vec![vec![x.cos(), -x.sin()], vec![x.sin(), x.cos()]])?;
    let uom = CodegenOptions {
        math_backend: MathBackend::Libm,
        ..styled(UnitAnnotation::Uom)
    };
    let uom = uom.param_unit("x", RADIAN).return_unit(METER);
    let code = rotation.to_rust_fn_with_options("rotation", &["x"], &uom)?;
    let head = "pub fn rotation(x: ::uom::si::f64::Angle) -> [::uom::si::f64::Length; 4] {";
    assert!(code.contains(head), "{code}");
    let plain = rotation.to_rust_fn("rotation", &["x"])?;
    assert!(
        plain.contains("pub fn rotation(x: f64) -> [f64; 4] {"),
        "{plain}"
    );
    Ok(())
}

/// Names that a program cannot have.
#[test]
fn names_that_are_none() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let options = CodegenOptions::default();
    let double = Length::symbol(&ctx, "double")?;
    let kind = Length::symbol(&ctx, "type")?;
    assert!(double.to_rust_fn("id", &double).is_ok());
    assert_eq!(
        reason(double.to_c_fn("id", &double)),
        "`double` is a keyword of C: use another name"
    );
    assert!(kind.to_c_fn("id", &kind).is_ok());
    assert_eq!(
        reason(kind.to_rust_fn("id", &kind)),
        "`type` is a keyword of Rust: use another name"
    );
    let prime = Length::symbol(&ctx, "x'")?;
    let why = reason(prime.to_rust_fn("id", &prime));
    assert_eq!(
        why,
        "`x'` is no name in a program: use letters, digits and `_`"
    );
    let why = reason(QuantityFn::new("a b", &kind, &kind));
    assert!(why.starts_with("`a b` is no name"), "{why}");
    // A free symbol is the error it is for a bare expression.
    let sum = Length::of(&double + &kind);
    let free = QuantityFn::new("sum", &sum, &double)?.to_rust(&options);
    assert!(
        matches!(free, Err(SymplexError::FreeSymbol { ref name }) if name == "type"),
        "{free:?}"
    );
    Ok(())
}

fn single() -> CodegenOptions {
    CodegenOptions {
        precision: Precision::F32,
        ..styled(UnitAnnotation::Comments)
    }
}

/// Products of constants of nature in `f32`: they were multiplied when the
/// program ran, where `e*m_e` = 1.5e-49 is 0, and gave ∞ for the wavelength of
/// an electron, 0 for the Bohr radius and the Planck length.  Oracle: CODATA
/// 2022 (1.226 425 965e-10 m at 100 V is h/√(2 m_e e U) in mpmath;
/// 5.291 772 105 44(82)e-11 m; 1.616 255(18)e-35 m), and the functions run as C.
#[test]
fn constants_of_nature_in_single_precision() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; u: Voltage, nu: Frequency);
    let (h, e) = (PLANCK.constant(&ctx), ELEMENTARY_CHARGE.constant(&ctx));
    let (m, c) = (ELECTRON_MASS.constant(&ctx), SPEED_OF_LIGHT.constant(&ctx));
    let (eps, g) = (
        VACUUM_PERMITTIVITY.constant(&ctx),
        GRAVITATIONAL_CONSTANT.constant(&ctx),
    );
    let per_pi = 1 / ctx.pi();
    let wavelength = Length::of(&h / (2 * &m * &e * &u).sqrt());
    let bohr = Length::of((&eps * &h * &h / (&m * &e * &e)).scaled(&per_pi));
    let planck = Length::of((&h * &g / (2 * &c * &c * &c)).scaled(&per_pi).sqrt());
    let photon = Energy::of(&h * &nu);

    let rust = wavelength.to_rust_fn_with_options("wavelength", &u, &single())?;
    let body = "    0.0000000012264259653234233_f32 * u.powf(-0.5_f32)\n}";
    assert!(rust.contains(body), "{rust}");
    let rust = bohr.to_rust_fn_with_options("bohr", &u, &single())?;
    assert!(rust.contains("    0.0000000000529177210544"), "{rust}");

    let f = QuantityFn::new("all", (&wavelength, &bohr, &planck, &photon), (&u, &nu))?;
    let main = "#include <stdio.h>\nint main(void) {\n    float out[4];\n    \
                all(100.0f, 5e14f, out);\n    \
                printf(\"%.9g %.9g %.9g %.9g\", out[0], out[1], out[2], out[3]);\n    \
                return 0;\n}\n";
    let Some(text) = run_c("single", &format!("{}{main}", f.to_c(&single())?)) else {
        return Ok(());
    };
    let want = [
        1.226425965e-10,
        5.29177210544e-11,
        1.616255e-35,
        3.313035075e-19,
    ];
    let got: Vec<f64> = text.split(' ').map(|x| x.parse().unwrap()).collect();
    for (got, want) in got.iter().zip(want) {
        assert!((got - want).abs() < 1e-6 * want, "{got} for {want}");
    }
    Ok(())
}

/// A constant that no `f32` holds is an error that names it, in C and in
/// Rust; the functions returned ∞ and 0.  In `f64` they are written, and
/// numbers that fit leave the text as it was.
#[test]
fn constants_beyond_single_precision() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, x: Length);
    let h = PLANCK.constant(&ctx);
    let level = Energy::of(&h * &h / (8 * &m * &x * &x));
    let want = "the constant `1/8*h_P^2` = 5.4881e-68 does not fit into an `f32` (1.2e-38 to \
                3.4e38): take `Precision::F64`";
    let args = (&m, &x);
    assert_eq!(
        reason(level.to_c_fn_with_options("e", args, &single())),
        want
    );
    assert_eq!(
        reason(level.to_rust_fn_with_options("e", args, &single())),
        want
    );
    let both = QuantityFn::new("both", (&x, &level), args)?;
    assert_eq!(reason(both.to_rust(&single())), want);
    assert!(level.to_c_fn("e", args)?.contains("double e("));
    let large = m.scaled(&ctx.int(10).powi(60));
    assert!(reason(large.to_rust_fn_with_options("f", &m, &single())).contains("constant 1e60 "));
    let tiny = m.scaled(&ctx.int(10).powi(-400));
    let why = reason(tiny.to_c_fn_with_options("f", &m, &single()));
    assert!(
        why.ends_with("out of the range of an `f32`, and of an `f64` too"),
        "{why}"
    );
    // The border of the range: 1.18e-38 is a normal number, 1.17e-38 is not.
    let scaled = |digits: i64| m.scaled(&(ctx.int(digits) * ctx.int(10).powi(-40)));
    assert!(scaled(118).to_c_fn_with_options("f", &m, &single()).is_ok());
    assert!(
        scaled(117)
            .to_c_fn_with_options("f", &m, &single())
            .is_err()
    );
    // 1e-660 is no zero in any precision; √2·√3 − √6 is one.
    let y = ctx.symbol("y");
    let nothing = &y * h.si().powi(20);
    let why = reason(nothing.to_c_fn_with_options("f", &["y"], &single()));
    assert!(
        why.starts_with("the constant `h_P^20` is out of the range"),
        "{why}"
    );
    let root = |n: i64| ctx.int(n).sqrt();
    let hidden = &y + root(2) * root(3) - root(6);
    let code = hidden.to_c_fn_with_options("f", &["y"], &single())?;
    assert!(code.contains("return y"), "{code}");
    let plain = (&y * 2 * ctx.pi()).sin();
    let code = plain.to_rust_fn_with_options("f", &["y"], &single())?;
    assert!(
        code.contains("(2_f32 * y * std::f32::consts::PI).sin()"),
        "{code}"
    );
    Ok(())
}

/// Names that `<math.h>` has: `double exp(double x)` calls itself or does not
/// compile, and an argument `sin` cannot be called.  In Rust `None` is a
/// pattern.  Oracle: gcc 13 and rustc refuse what is refused here.
#[test]
fn names_of_the_c_library() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let sin = Angle::symbol(&ctx, "sin")?;
    let none = Angle::symbol(&ctx, "None")?;
    for name in [
        "exp", "round", "log", "hypot", "sinf", "fmal", "abs", "isnan",
    ] {
        let why = reason(sin.to_c_fn(name, &sin));
        assert_eq!(
            why,
            format!("C has a function `{name}` already: use another name")
        );
        assert!(
            sin.to_rust_fn(name, &sin)?
                .contains(&format!("pub fn {name}("))
        );
    }
    for name in ["expo", "gammaf", "y1", "leaf"] {
        assert!(sin.to_c_fn(name, &sin).is_ok());
    }
    let wave = sin.sin();
    assert!(reason(wave.to_c_fn("wave", &sin)).contains("calls the C function `sin`"));
    assert!(sin.cos().to_c_fn("wave", &sin)?.contains("cos(sin)"));
    assert!(wave.to_rust_fn("wave", &sin)?.contains("sin.sin()"));
    assert!(reason(none.to_rust_fn("f", &none)).contains("cannot be called `None`"));
    assert!(none.to_c_fn("f", &none).is_ok());
    Ok(())
}

/// km/h, °C and kW at the border of a function, with the conversion in the
/// formula; there was only the detour over a `Ratio`, and the comment then
/// said `/* 1 */`.  Oracle: 120 km/h = 100/3 m/s; ½·1.2·0.6·(100/3)³ W =
/// 13.333… kW; (25 + 273.15) K · 8.314 462 618 153 24 J/(mol·K) = 2478.957…
/// J/mol, 25 °C = 77 °F.
#[test]
fn units_of_ones_choice_at_the_border() -> Result<(), SymplexError> {
    const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, rho: Density, a: Area, t: Temperature, n: Amount);
    let power = Power::of(&rho * &a * &v.pow::<3>() / 2);
    let drag = QuantityFn::new("drag", &power, (&rho, &a, &v))?
        .with_unit(&power, KILOWATT)?
        .with_unit(&v, MILE.per(HOUR).named::<kind::Velocity>())?
        .with_unit(&v, KMH)?;
    let options = styled(UnitAnnotation::Comments);
    let c = drag.to_c(&options)?;
    let head = "double drag(double rho /* kg/m^3 */, double a /* m^2 */, double v /* km/h */) \
                /* kW */ {";
    assert!(c.contains(head), "{c}");
    let heat = Energy::of(MOLAR_GAS_CONSTANT.constant(&ctx) * &n * t.absolute());
    let above = Temperature::symbol_with(&ctx, "above", &[Assumption::Positive])?;
    let id = QuantityFn::new("id", &above, &above)?;
    assert!(id.clone().with_unit(&above, KELVIN).is_ok());
    assert!(reason(id.with_unit(&above, CELSIUS)).contains("declare it without assumptions"));
    let gas = QuantityFn::new("gas", (&heat, &t), (&n, &t))?
        .with_unit(&t, CELSIUS)?
        .with_unit(&heat, KILOJOULE)?;
    let gas_c = gas.to_c(&options)?;
    let head = "void gas(double n /* mol */, double t /* degC */, double out[2] /* kJ, degC */) {";
    assert!(gas_c.contains(head), "{gas_c}");
    let main = "#include <stdio.h>\nint main(void) {\n    double out[2];\n    gas(1.0, 25.0, out);\n    \
                printf(\"%.17g %.17g %.17g\", drag(1.2, 0.6, 120.0), out[0], out[1]);\n    \
                return 0;\n}\n";
    if let Some(text) = run_c("border", &format!("{c}{gas_c}{main}")) {
        let got: Vec<f64> = text.split(' ').map(|x| x.parse().unwrap()).collect();
        for (got, want) in got.iter().zip([40.0 / 3.0, 2.478_957_029_602_388, 25.0]) {
            assert!(
                (got - want).abs() < 1e-14 * want,
                "{got} for {want}\n{c}{gas_c}"
            );
        }
    }
    // A type holds SI units; what is not in the function has no unit there.
    let why = reason(drag.to_rust(&styled(UnitAnnotation::Uom)));
    let want = "the argument `v` is a Velocity (m/s): the number is counted in `km/h`, and a type \
                with a unit holds SI units; leave the unit to the caller, or take \
                `UnitAnnotation::Comments`";
    assert_eq!(why, want);
    let why = reason(drag.clone().with_unit(&t, CELSIUS));
    assert_eq!(why, "`t` is neither an argument nor a result of `drag`");
    Ok(())
}

/// An argument with the name of a helper of a fifth power: `(_p2 + y)^5` at
/// (1, 1) was 80, the last factor being the helper `_p2`.  Oracle: 2⁵ = 32;
/// the sum is bound to a name of its own before `_p2` is taken.
#[test]
fn an_argument_may_be_called_p2() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (p, y) = (ctx.symbol("_p2"), ctx.symbol("y"));
    let code = (&p + &y).powi(5).to_rust_fn("f", &["_p2", "y"])?;
    let body = "{ let _p1 = (_p2 + y); { let _p2 = _p1 * _p1; _p2 * _p2 * _p1 } }";
    assert!(code.contains(body), "{code}");
    let code = (&p + &y).powi(5).subs(&p, &ctx.symbol("x"));
    let body = "{ let _p2 = (x + y) * (x + y); _p2 * _p2 * (x + y) }";
    let code = code.to_rust_fn("f", &["x", "y"])?;
    assert!(code.contains(body), "{code}");
    Ok(())
}
