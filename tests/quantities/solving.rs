//! Block 23 (0.65.0): compiled functions with several results, systems, differential equations.
//! Every test names its oracle.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

type R = Result<(), SymplexError>;

const M_PER_S: Unit<kind::Velocity> = METER.per(SECOND).named();
const M_PER_S2: Unit<kind::Acceleration> = METER.per(SECOND.pow::<2>()).named();

/// Numbers that look random and are the same in every run (an LCG of
/// Knuth's, the upper bits).
struct Dice(u64);
impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
    fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len() as u64) as usize]
    }
    /// Between 1/8 and 8, both signs.
    fn number(&mut self) -> f64 {
        let size = 0.125 * 64f64.powf(self.below(1 << 30) as f64 / (1u64 << 30) as f64);
        if self.below(2) == 0 { size } else { -size }
    }
}

// ── Compiled functions ─────────────────────────────────────────────────────

/// Up to 0.64.0 a compiled function had one result: weight and energy were
/// two functions, and what they have in common was computed twice.
/// Oracle: 2·9.80665 = 19.6133 and 3·19.6133 = 58.8399.
#[test]
fn several_results() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, g: Acceleration, h: Length);
    let (weight, energy) = (Force::of(&m * &g), Energy::of(&m * &g * &h));
    let f = compile((&weight, &energy), (&m, &g, &h))?;
    let at = (2.0 * KILOGRAM, 1.0 * STANDARD_GRAVITY, 3.0 * METER);
    let (w, e): (Force<f64>, Energy<f64>) = f.call(at);
    assert_eq!(
        (w.to_string(), e.to_string()),
        ("19.6133 N".into(), "58.8399 J".into())
    );
    // The same functions one by one.
    assert_eq!(weight.compile((&m, &g))?.call((at.0, at.1)), w);
    assert_eq!(energy.compile((&m, &g, &h))?.call(at), e);
    Ok(())
}

/// One quantity needs no tuple, neither as an argument nor as a result; a
/// tuple of one is still a tuple.  Up to 0.64.0 `compile(&t)` did not
/// compile, and `compile((&t))` neither: the comma was missing.
/// Oracle: 300 K − 273.15 K = 26.85 °C, by hand.
#[test]
fn one_quantity_without_a_tuple() -> R {
    let ctx = Context::new();
    quantities!(ctx; t: Temperature, d: TemperatureDifference);
    let warmer = Temperature::of(&t + &d);
    let ten = warmer.subs(&d, &(ctx.int(10) * KELVINS));
    let plain: Compiled<Temperature<f64>, Temperature<f64>> = ten.compile(&t)?;
    let tuple: Compiled<(Temperature<f64>,), Temperature<f64>> = ten.compile((&t,))?;
    let both: Compiled<(Temperature<f64>,), (Temperature<f64>,)> = compile((&ten,), (&t,))?;
    let start = 16.85 * CELSIUS;
    let end = plain.call(start);
    assert_eq!(format!("{:.10}", end.in_unit(CELSIUS)), "26.8500000000");
    assert_eq!((tuple.call((start,)), both.call((start,))), (end, (end,)));
    Ok(())
}

/// Eight arguments, eight results, in their order.
/// Oracle: each result is one argument, seen by its number.
#[test]
fn eight_of_each() -> R {
    let ctx = Context::new();
    quantities!(ctx; a: Length, b: Mass, c: Time, d: Current,
        e: TemperatureDifference, f: Amount, g: LuminousIntensity, h: Angle);
    let turned = compile(
        (&h, &g, &f, &e, &d, &c, &b, &a),
        (&a, &b, &c, &d, &e, &f, &g, &h),
    )?;
    let r = turned.call((
        1.0 * METER,
        2.0 * KILOGRAM,
        3.0 * SECOND,
        4.0 * AMPERE,
        5.0 * KELVINS,
        6.0 * MOLE,
        7.0 * CANDELA,
        8.0 * RADIAN,
    ));
    let si = (
        *r.0.si(),
        *r.1.si(),
        *r.2.si(),
        *r.3.si(),
        *r.4.si(),
        *r.5.si(),
        *r.6.si(),
        *r.7.si(),
    );
    assert_eq!(si, (8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0));
    Ok(())
}

/// A formula in the symbols `x`, with a square root and a sine here and there.
fn random_formula(ctx: &Context, dice: &mut Dice, x: &[Ex]) -> Ex {
    let mut e = dice.pick(x).clone();
    for _ in 0..3 + dice.below(8) {
        let y = dice.pick(x);
        e = match dice.below(8) {
            0 => &e + y,
            1 => &e - y * dice.below(9) as i64,
            2 | 3 => &e * y,
            4 => &e / y,
            5 => (e.powi(2) + 1).sqrt(),
            6 => e.sin(),
            _ => &e * &ctx.rational(1 + dice.below(9) as i64, 7),
        };
    }
    e
}

/// The typed function computes what the bare one computes.
/// Oracle: `Ex::compile_many` of the same formulas with the same arguments,
/// bit for bit (NaN too: a formula divides by zero here and there).
#[test]
fn bit_for_bit_the_bare_function() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity, h: Length, t: Time);
    let x = [
        m.si().clone(),
        v.si().clone(),
        h.si().clone(),
        t.si().clone(),
    ];
    let names = ["m", "v", "h", "t"];
    let mut dice = Dice(23);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for _ in 0..300 {
        let e: Vec<Ex> = (0..3)
            .map(|_| random_formula(&ctx, &mut dice, &x))
            .collect();
        let raw = Ex::compile_many(&[&e[0], &e[1], &e[2]], &names)?;
        let raw_one = e[0].compile(&names)?;
        // `e * NEWTON` takes the expression for a number of newtons.
        let (f, l, p) = (
            e[0].clone() * NEWTON,
            e[1].clone() * METER,
            e[2].clone() * WATT,
        );
        let typed = compile((&f, &l, &p), (&m, &v, &h, &t))?;
        let typed_one = f.compile((&m, &v, &h, &t))?;
        for _ in 0..4 {
            let at = [dice.number(), dice.number(), dice.number(), dice.number()];
            let given = (
                at[0] * KILOGRAM,
                at[1] * M_PER_S,
                at[2] * METER,
                at[3] * SECOND,
            );
            let (f, l, p) = typed.call(given);
            assert_eq!(
                bits(&[*f.si(), *l.si(), *p.si()]),
                bits(&raw.call_vec(&at)),
                "{e:?} at {at:?}"
            );
            assert_eq!(
                bits(&[*typed_one.call(given).si()]),
                bits(&[raw_one.call(&at)]),
                "{} at {at:?}",
                e[0]
            );
        }
    }
    Ok(())
}

/// What the compiler cannot see is an error that names it.
/// Oracle: the text, read as a user reads it.
#[test]
fn compile_says_what_is_wrong() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, g: Acceleration, h: Length);
    let (weight, energy) = (Force::of(&m * &g), Energy::of(&m * &g * &h));
    let told = |e: SymplexError| e.to_string();
    assert_eq!(
        told(compile((&weight, &energy), (&m, &g, &m)).unwrap_err()),
        "compile: invalid argument: the symbol `m` is given twice"
    );
    assert_eq!(
        told(compile((&weight, &energy), (&m, &g, &h.pow::<2>())).unwrap_err()),
        "compile: invalid argument: `h^2` is not a symbol"
    );
    assert!(matches!(
        compile((&weight, &energy), (&m, &g)),
        Err(SymplexError::FreeSymbol { .. })
    ));
    // Symbols of another context have the same names and are others: up to
    // 0.64.0 they were taken for these.
    let other = Context::new();
    let m2 = Mass::symbol(&other, "m")?;
    assert_eq!(
        told(weight.compile((&m2, &g)).unwrap_err()),
        "compile: invalid argument: the quantities belong to different contexts"
    );
    assert_eq!(
        told(compile((&weight, &m2), (&m, &g)).unwrap_err()),
        "compile: invalid argument: the quantities belong to different contexts"
    );
    Ok(())
}

/// A compiled function is kept, cloned and sent like any value.
/// Oracle: v = g·t, 9.80665·2 = 19.6133.
#[test]
fn a_compiled_function_in_a_field() -> R {
    type Motion = (Length<f64>, Velocity<f64>);
    #[derive(Clone, Debug)]
    struct Fall {
        motion: Compiled<(Acceleration<f64>, Time<f64>), Motion>,
    }
    let ctx = Context::new();
    quantities!(ctx; g: Acceleration, t: Time);
    let x = Length::of(&g * &t.pow::<2>() / 2);
    let v = Velocity::of(x.diff(&t));
    let fall = Fall {
        motion: compile((&x, &v), (&g, &t))?,
    };
    let there = fall.clone();
    let (x, v) =
        std::thread::spawn(move || there.motion.call((1.0 * STANDARD_GRAVITY, 2.0 * SECOND)))
            .join()
            .expect("the thread returns");
    assert_eq!(
        (x.to_string(), v.to_string()),
        ("19.6133 m".into(), "19.6133 m/s".into())
    );
    assert!(format!("{fall:?}").contains("arity: 2"), "{fall:?}");
    assert_eq!((9.0 * M_PER_S2).to_string(), "9 m/s²");
    Ok(())
}

// ── One equation ───────────────────────────────────────────────────────────

/// `kinetic.solve_eq(&potential, &v)` is `v.solve(&kinetic.equation(&potential))`
/// now: every solver takes the same equation.
/// Oracle: v = √(2gh) = √(2·9.80665·20) = 19.8057… (mpmath).
#[test]
fn solve_one_equation() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity [Positive], g: Acceleration [Positive], h: Length [Positive]);
    let fall = Energy::of(&m * &v.pow::<2>() / 2).equation(&Energy::of(&m * &g * &h));
    assert_eq!(fall.to_string(), "1/2*m*v^2 = g*h*m");
    let found: Vec<Velocity> = v.solve(&fall)?;
    assert_eq!(found.len(), 1);
    let speed = found[0]
        .compile((&g, &h))?
        .call((1.0 * STANDARD_GRAVITY, 20.0 * METER));
    assert!(
        speed.is_close(19.805_706_248_452_74 * M_PER_S, 1e-15),
        "{speed}"
    );
    // An equation of another context is an error and no panic.
    let other = Context::new();
    let w = Velocity::symbol(&other, "v")?;
    assert_eq!(
        w.solve(&fall).unwrap_err().to_string(),
        "Quantity::solve: invalid argument: the quantities belong to different contexts"
    );
    Ok(())
}

/// Equations without a formula for the unknown, of every size: the search
/// does not depend on the unit.  The absolute tolerance of
/// `Ex::solve_numeric` takes every guess for a root where the numbers are
/// small: 1 pF instead of 4.7 pF at 10⁻¹².
/// Oracle: mpmath `findroot`, 30 digits.
#[test]
fn a_root_near_a_guess_of_every_size() -> R {
    let ctx = Context::new();
    quantities!(ctx; c: Capacitance [Positive], e: Angle, u: Voltage);
    // Two capacitors in a row, 4.7 pF and 10 pF.
    let pico = |n: i64| ctx.rational(n, 10) * PICOFARAD;
    let row = (&c * &pico(100)) / (&c + &pico(100));
    let whole = Capacitance::of((&pico(47) * &pico(100)) / (&pico(47) + &pico(100)));
    let small = Capacitance::of(row).equation(&whole);
    let found = c.root_near(&small, 1.0 * PICOFARAD)?;
    assert!(found.is_close(4.7 * PICOFARAD, 1e-14), "{found}");
    // Kepler: E − 0.3·sin E = 1.
    let part = Angle::of(e.sin().scaled(&ctx.rational(3, 10)).unnamed());
    let kepler = (&e - &part).equation(&(ctx.int(1) * RADIAN));
    let found = e.root_near(&kepler, 1.0 * RADIAN)?;
    assert!(
        found.is_close(1.288_091_313_211_837_7 * RADIAN, 1e-15),
        "{found}"
    );
    // A diode behind 1 kΩ at 5 V, from a guess where the exponential is 10⁸⁶.
    let i0 = ctx.rational(1, 1000) * MICROAMPERE;
    let diode = Current::of(&i0 * &((&u / &(ctx.int(25) * MILLIVOLT)).exp() - 1));
    let resistor = Current::of((ctx.int(5) * VOLT - &u) / (ctx.int(1) * KILOOHM));
    let drop = u.root_near(&diode.equation(&resistor), 5.0 * VOLT)?;
    assert!(
        drop.is_close(0.383_627_997_259_789_6 * VOLT, 1e-14),
        "{drop}"
    );
    Ok(())
}

/// What is no root is refused with its reason.
/// Oracle: 1/x has a pole at 0 and no zero; x² + 1 none either; x² = 4 has
/// ±2, and the length is positive.
#[test]
fn what_is_no_root_is_refused() -> R {
    let ctx = Context::new();
    quantities!(ctx; x: Length, y: Length [Positive], a: Length);
    let one = ctx.int(1) * METER;
    let why = |r: Result<Length<f64>, SymplexError>| r.unwrap_err().to_string();
    let pole = (&one / &x).equation(&Ratio::zero(&ctx));
    let told = why(x.root_near(&pole, 1.0 * METER));
    assert!(told.contains("no root found near 1 m"), "{told}");
    // 1/(x − 1) = −x has no root (x² − x + 1 > 0).  The search steps over
    // the pole at 1, sees both signs and closes in on it.
    let across = (&one / &(&x - &one)).equation(&-(&x / &one));
    let told = why(x.root_near(&across, -0.5 * METER));
    assert!(
        told.ends_with("the equation has no real value at x = 1 m"),
        "{told}"
    );
    // The same at √2, which no `f64` is: the sides jump there from −10¹⁵ to 10¹⁵.
    let far = (&x / &one).pow::<2>() - 2;
    let across = (1 / &far).equation(&-&far);
    let told = why(x.root_near(&across, 0.5 * METER));
    assert!(
        told.contains("no root found near 0.5 m: the search ended at x = 1.41421"),
        "{told}"
    );
    // exp(−x) is never 0, but its `f64` is, from x = 746 on.
    let fades = (-(&x / &one)).exp().equation(&Ratio::zero(&ctx));
    let told = why(x.root_near(&fades, 1.0 * METER));
    assert!(told.contains("no root found near 1 m"), "{told}");
    let above = (x.pow::<2>() + one.pow::<2>()).equation(&Area::zero(&ctx));
    let told = why(x.root_near(&above, 3.0 * METER));
    assert!(told.contains("no root found near 3 m"), "{told}");
    // Two sides that touch, equal to the last bit at 1 m.
    let touch = (&x - &one).pow::<2>().equation(&Area::zero(&ctx));
    assert_eq!(x.root_near(&touch, 3.0 * METER)?, 1.0 * METER);
    let four = y.pow::<2>().equation(&(ctx.int(4) * SQUARE_METER));
    assert_eq!(y.root_near(&four, 1.0 * METER)?, 2.0 * METER);
    assert_eq!(
        why(y.root_near(&four, -1.0 * METER)),
        "Quantity::root_near could not be computed: found y = -2 m, which is not positive as \
         declared; try another guess"
    );
    let open = x.equation(&a);
    assert!(matches!(
        x.root_near(&open, 1.0 * METER),
        Err(SymplexError::FreeSymbol { .. })
    ));
    Ok(())
}

// ── Systems ────────────────────────────────────────────────────────────────

/// A battery, a resistor in the line and two side by side: currents and a
/// voltage at once.
/// Oracle: by hand, R = 1 + 2·3/(2 + 3) = 2.2 Ω, i = 11/2.2 = 5 A, v = 6 V.
#[test]
fn a_circuit() -> R {
    let ctx = Context::new();
    quantities!(ctx; u: Voltage, r1: Resistance, r2: Resistance, r3: Resistance, i: Current, v: Voltage);
    let equations = [
        u.equation(&(&i * &r1 + &v)),
        i.equation(&(&v / &r2 + &v / &r3)),
    ];
    let (i, v): (Current, Voltage) = solve_system(&equations, (&i, &v))?.unique()?;
    let at = (11.0 * VOLT, 1.0 * OHM, 2.0 * OHM, 3.0 * OHM);
    let (i, v) = compile((&i, &v), (&u, &r1, &r2, &r3))?.call(at);
    assert!(
        i.is_close(5.0 * AMPERE, 1e-15) && v.is_close(6.0 * VOLT, 1e-15),
        "{i} {v}"
    );
    Ok(())
}

/// The three outcomes, and one unknown without a tuple.
/// Oracle: by hand.
#[test]
fn the_outcomes_of_a_system() -> R {
    let ctx = Context::new();
    quantities!(ctx; load: Force, a: Force, b: Force, l: Length, m: Mass);
    let both = load.equation(&(&a + &b));
    let Solution::Unique(alone) = solve_system(std::slice::from_ref(&both), &a)? else {
        panic!("one unknown, one equation");
    };
    assert_eq!(alone.to_string(), "-b + load [N]");
    let open = solve_system(std::slice::from_ref(&both), (&a, &b))?;
    let Solution::Parametric { solution, free } = open.clone() else {
        panic!("two unknowns, one equation");
    };
    assert_eq!(
        (solution.0.to_string(), solution.1.to_string()),
        ("-b + load [N]".into(), "b [N]".into())
    );
    // The free one is the symbol `b`, still a force and nothing else.
    assert_eq!(Force::try_from_ex(&free[0])?.to_string(), "b [N]");
    assert!(Energy::try_from_ex(&free[0]).is_err());
    assert_eq!(
        open.unique().unwrap_err().to_string(),
        "solve_system: infinitely many solutions (`b` can be chosen freely)"
    );
    let never = [both.clone(), load.equation(&(&a + &b + &load))];
    let never = solve_system(&never, (&a, &b))?;
    assert!(matches!(never, Solution::Inconsistent));
    assert!(matches!(
        never.unique(),
        Err(SymplexError::NoSolution { .. })
    ));
    // Not linear, given twice, no symbol, no equation.
    let refused = |r: Result<Solution<(Length, Mass)>, SymplexError>| {
        assert!(
            matches!(r, Err(SymplexError::InvalidArgument { .. })),
            "{r:?}"
        );
    };
    let area = (&l * &l).equation(&(ctx.int(4) * SQUARE_METER));
    refused(solve_system(std::slice::from_ref(&area), (&l, &m)));
    refused(solve_system(&[], (&l, &m)));
    let twice = solve_system(std::slice::from_ref(&both), (&a, &a)).unwrap_err();
    assert_eq!(
        twice.to_string(),
        "solve_system: invalid argument: the symbol `a` is given twice"
    );
    let formula = solve_system(&[both], (&a, &(&a + &b))).unwrap_err();
    assert_eq!(
        formula.to_string(),
        "solve_system: invalid argument: `a + b` is not a symbol"
    );
    Ok(())
}

/// An unknown and its solution, whose dimension is looked up.
fn answer<K: QuantityKind>(
    unknown: &Quantity<K>,
    value: &Quantity<K>,
) -> Result<(Ex, Ex), SymplexError> {
    assert_eq!(
        dimension_of(value.si())?,
        Quantity::<K>::dimension(),
        "{value}"
    );
    Ok((unknown.si().clone(), value.si().clone()))
}

/// 60 random systems of one to four unknowns, a length, a mass, a current
/// and a time; the equations are between velocities, forces, charges and
/// masses.
/// Oracle: prime numbers for the parameters and the solution put back give 0,
/// exactly; `dimension_of` of every answer is the dimension of its unknown.
/// (300 were right in a release build, 4 s; here one of four unknowns takes
/// 0.3 s.)
#[test]
fn random_systems() -> R {
    let mut dice = Dice(300);
    for round in 0..60 {
        let ctx = Context::new();
        quantities!(ctx; x: Length, m: Mass, i: Current, t: Time);
        quantities!(ctx; v: Velocity, f: Force, q: Charge, k: Stiffness, w: MassFlow, x0: Length, t0: Time);
        let mut n = || 1 + dice.below(9) as i64;
        let rows = [
            (n() * (&x / &t0) - n() * &v).equation(&(n() * (&f * &t / &(&w * &t0)))),
            (n() * (&k * &x) + n() * (&m * &v / &t0)).equation(&(n() * &f)),
            (n() * (&i * &t0)).equation(&(n() * &q - n() * (&q * &t / &t0))),
            (n() * &m + n() * (&w * &x / &v)).equation(&(n() * (&f * &t / &v))),
        ];
        let size = if round % 10 == 0 { 3 } else { round % 3 };
        let mut equations = rows[..=size].to_vec();
        if n() == 1 {
            equations.push(rows[0].clone()); // one too many, and it says nothing new
        }
        let found = match size {
            0 => vec![answer(&x, &solve_system(&equations, &x)?.unique()?)?],
            1 => {
                let (a, b) = solve_system(&equations, (&x, &m))?.unique()?;
                vec![answer(&x, &a)?, answer(&m, &b)?]
            }
            2 => {
                let (a, b, c) = solve_system(&equations, (&x, &m, &i))?.unique()?;
                vec![answer(&x, &a)?, answer(&m, &b)?, answer(&i, &c)?]
            }
            _ => {
                let (a, b, c, d) = solve_system(&equations, (&x, &m, &i, &t))?.unique()?;
                vec![
                    answer(&x, &a)?,
                    answer(&m, &b)?,
                    answer(&i, &c)?,
                    answer(&t, &d)?,
                ]
            }
        };
        let parameters = [
            v.si(),
            f.si(),
            q.si(),
            k.si(),
            w.si(),
            x0.si(),
            t0.si(),
            t.si(),
        ];
        let numbers = |e: &Ex| {
            let primes = [2, 3, 5, 7, 11, 13, 17, 19];
            let known = parameters.iter().zip(primes);
            let known = known.filter(|(s, _)| found.iter().all(|(u, _)| u != **s));
            known
                .fold(e.clone(), |e, (s, p)| e.subs(s, &ctx.int(p)))
                .eval()
        };
        for e in &equations {
            let left = found
                .iter()
                .fold(numbers(&e.to_expr()), |left, (unknown, value)| {
                    left.subs(unknown, &numbers(value))
                });
            assert!(
                left.eval().is_zero_structural(),
                "round {round}, {e}: {left}"
            );
        }
    }
    Ok(())
}

// ── Differential equations ─────────────────────────────────────────────────

/// Force = mass times acceleration, with an unknown x(t).  Up to 0.64.0 an
/// unknown function had no kind.
/// Oracle: by hand; `dimension_of` of the answer.
#[test]
fn a_mass_on_a_spring() -> R {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass [Positive], k: Stiffness [Positive], x0: Length, v0: Velocity);
    let x = Length::function(&ctx, "x", &t)?;
    let newton = Force::of(&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    let start = Time::zero(&ctx);
    let motion = x.solve_ode(
        &newton,
        &t,
        &[Initial::value(&start, &x0), Initial::slope(&start, &v0)],
    )?;
    assert_eq!(dimension_of(motion.si())?, Length::dimension());
    let speed = Velocity::of(motion.diff(&t));
    assert_eq!(motion.subs(&t, &start).simplify().to_string(), "x0 [m]");
    assert_eq!(speed.subs(&t, &start).simplify().to_string(), "v0 [m/s]");
    // 2 kg, 8 N/m: 2 rad/s; x = 0.3·cos 2t + 0.1·sin 2t, at π/4 s: 0.1.
    let (x_at, v_at) = compile((&motion, &speed), (&t, &m, &k, &x0, &v0))?.call((
        std::f64::consts::FRAC_PI_4 * SECOND,
        2.0 * KILOGRAM,
        Stiffness::of(8.0 * NEWTON / (1.0 * METER)),
        0.3 * METER,
        0.2 * M_PER_S,
    ));
    assert!(x_at.is_close(0.1 * METER, 1e-14), "{x_at}");
    assert!(v_at.is_close(-0.6 * M_PER_S, 1e-14), "{v_at}");
    // The general solution: its constants have no declared dimension.
    let any = x.solve_ode(&newton, &t, &[])?;
    assert_eq!(
        any.to_string(),
        "C1*cos(t*sqrt(k/m)) + C2*sin(t*sqrt(k/m)) [m]"
    );
    let e = dimension_of(any.si()).unwrap_err().to_string();
    assert!(e.contains("C1"), "{e}");
    Ok(())
}

/// Without `[Positive]` the answer is right and has no cosine.
/// Oracle: 0.3·cos 2t as above.
#[test]
fn a_spring_whose_sign_is_open() -> R {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass, k: Stiffness, x0: Length);
    let x = Length::function(&ctx, "x", &t)?;
    let newton = Force::of(&m * &x.diff(&t).diff(&t)).equation(&-(&k * &x));
    let start = Time::zero(&ctx);
    let conditions = [
        Initial::value(&start, &x0),
        Initial::slope(&start, &Velocity::zero(&ctx)),
    ];
    let motion = x.solve_ode(&newton, &t, &conditions)?;
    assert!(motion.to_string().contains("exp("), "{motion}");
    let known = motion
        .subs(&m, &(ctx.int(2) * KILOGRAM))
        .subs(&k, &(ctx.int(8) * NEWTON / (ctx.int(1) * METER)))
        .subs(&x0, &(ctx.rational(3, 10) * METER))
        .subs(&t, &(ctx.int(1) * SECOND));
    // 0.3·cos 2 = −0.12484405096414…
    let at = known.si().eval_f64()?;
    assert!((at + 0.124_844_050_964_142_72).abs() < 1e-15, "{at}");
    Ok(())
}

/// Seven equations of physics, compiled and called with numbers in the units
/// of their field.
/// Oracle: `mpmath.odefun` (Taylor series, 30 digits) of the same equation
/// with the same numbers.
#[test]
fn equations_of_physics() -> R {
    let ctx = Context::new();
    quantities!(ctx; t: Time, m: Mass [Positive], c: Damping [Positive], k: Stiffness [Positive], x0: Length);
    let start = Time::zero(&ctx);

    // A weakly damped oscillator.  With open numbers the answer has
    // √(c² − 4km), which is not real here, and compiled it is NaN: the
    // numbers go in before it is solved, or the exact answer is evaluated.
    let x = Length::function(&ctx, "x", &t)?;
    let none = Force::zero(&ctx);
    let ode = (&m * &x.diff(&t).diff(&t) + &c * &x.diff(&t) + &k * &x).equation(&none);
    let conditions = [
        Initial::value(&start, &x0),
        Initial::slope(&start, &Velocity::zero(&ctx)),
    ];
    let (two, one, five) = (
        ctx.int(2) * KILOGRAM,
        ctx.int(1) * KILOGRAM / (ctx.int(1) * SECOND),
        ctx.int(5) * NEWTON / (ctx.int(1) * METER),
    );
    let open = x.solve_ode(&ode, &t, &conditions)?;
    let exact = open
        .subs(&m, &two)
        .subs(&c, &one)
        .subs(&k, &five)
        .subs(&t, &(ctx.rational(17, 10) * SECOND))
        .subs(&x0, &(ctx.int(30) * CENTIMETER));
    let exact = exact.si().eval_f64()?;
    assert!((exact + 0.158_575_562_333_441_42).abs() < 1e-15, "{exact}");
    let ode = (&two * &x.diff(&t).diff(&t) + &one * &x.diff(&t) + &five * &x).equation(&none);
    let motion = x.solve_ode(&ode, &t, &conditions)?;
    let speed = Velocity::of(motion.diff(&t));
    let (at, v) = compile((&motion, &speed), (&t, &x0))?.call((1.7 * SECOND, 30.0 * CENTIMETER));
    assert!(
        at.is_close(-0.158_575_562_333_441_42 * METER, 1e-14),
        "{at}"
    );
    assert!(
        v.is_close(-0.147_103_198_619_205_35 * M_PER_S, 1e-14),
        "{v}"
    );

    // A pot of water cools: temperatures are places on a scale, their
    // difference drives the heat.
    quantities!(ctx; cp: SpecificHeatCapacity [Positive], h: HeatTransferCoefficient [Positive], area: Area [Positive]);
    quantities!(ctx; room: Temperature, hot: Temperature);
    let y = Temperature::function(&ctx, "y", &t)?;
    let ode = (&m * &cp * &y.diff(&t)).equation(&-(&h * &area * &(&y - &room)));
    let cooling = y.solve_ode(&ode, &t, &[Initial::value(&start, &hot)])?;
    let after = cooling
        .compile((&t, &m, &cp, &h, &area, &room, &hot))?
        .call((
            30.0 * MINUTE,
            500.0 * GRAM,
            SpecificHeatCapacity::of(4186.0 * JOULE / (1.0 * KILOGRAM * (1.0 * KELVINS))),
            HeatTransferCoefficient::of(12.0 * WATT / (1.0 * SQUARE_METER * (1.0 * KELVINS))),
            0.06 * SQUARE_METER,
            20.0 * CELSIUS,
            90.0 * CELSIUS,
        ));
    let after = after.in_unit(CELSIUS);
    assert!((after - 57.685_988_289_929_59).abs() < 1e-12, "{after}");

    // A coil on an alternating voltage.
    quantities!(ctx; r: Resistance [Positive], l: Inductance [Positive], u: Voltage);
    let w = AngularVelocity::symbol_with(&ctx, "omega", &[Assumption::Positive])?;
    let i = Current::function(&ctx, "i", &t)?;
    let ode = (&l * &i.diff(&t) + &r * &i).equation(&(&u * &(&w * &t).cos()));
    let current = i.solve_ode(&ode, &t, &[Initial::value(&start, &Current::zero(&ctx))])?;
    let at = current.compile((&t, &l, &r, &u, &w))?.call((
        10.0 * MILLISECOND,
        20.0 * MILLIHENRY,
        4.0 * OHM,
        10.0 * VOLT,
        AngularVelocity::radians(300.0 / (1.0 * SECOND)),
    ));
    assert!(
        at.is_close(-0.702_805_975_190_197_9 * AMPERE, 1e-13),
        "{at}"
    );

    // A tank runs out: not linear.
    quantities!(ctx; hole: Area [Positive], g: Acceleration [Positive], h0: Length [Positive]);
    let level = Length::function(&ctx, "level", &t)?;
    let ode = (&area * &level.diff(&t)).equation(&-(&hole * &(2 * (&g * &level)).sqrt()));
    let level = level.solve_ode(&ode, &t, &[Initial::value(&start, &h0)])?;
    let at = level.compile((&t, &area, &hole, &g, &h0))?.call((
        100.0 * SECOND,
        0.05 * SQUARE_METER,
        1e-4 * SQUARE_METER,
        1.0 * STANDARD_GRAVITY,
        80.0 * CENTIMETER,
    ));
    assert!(at.is_close(0.203_904_750_061_890_3 * METER, 1e-14), "{at}");

    // Growth with a limit.
    quantities!(ctx; n0: Amount [Positive], most: Amount [Positive], tau: Time [Positive]);
    let n = Amount::function(&ctx, "n", &t)?;
    let ode = (&tau * &n.diff(&t)).equation(&(&n * &(1 - &n / &most)));
    let n = n.solve_ode(&ode, &t, &[Initial::value(&start, &n0)])?;
    let at = n.compile((&t, &tau, &most, &n0))?.call((
        9.0 * SECOND,
        1.0 / 0.3 * SECOND,
        50.0 * MOLE,
        2.0 * MOLE,
    ));
    assert!(at.is_close(19.135_589_502_220_906 * MOLE, 1e-14), "{at}");

    // The wall of a pipe, with a temperature on each side: two points.
    quantities!(ctx; s: Length [Positive], r1: Length [Positive], r2: Length [Positive], inside: Temperature, outside: Temperature);
    let y = Temperature::function(&ctx, "wall", &s)?;
    let ode = (&s * &y.diff(&s).diff(&s)).equation(&-y.diff(&s));
    let wall = y.solve_ode(
        &ode,
        &s,
        &[Initial::value(&r1, &inside), Initial::value(&r2, &outside)],
    )?;
    let at = wall.compile((&s, &r1, &r2, &inside, &outside))?.call((
        3.0 * CENTIMETER,
        2.0 * CENTIMETER,
        5.0 * CENTIMETER,
        90.0 * CELSIUS,
        30.0 * CELSIUS,
    ));
    assert!(
        (at.in_unit(CELSIUS) - 63.449_577_039_014_41).abs() < 1e-11,
        "{at}"
    );

    // A rope around a post: the variable is an angle.
    quantities!(ctx; turn: Angle, mu: Ratio, f0: Force);
    let f = Force::function(&ctx, "f", &turn)?;
    let rope = f.solve_ode(
        &f.diff(&turn).equation(&(&mu * &f)),
        &turn,
        &[Initial::value(&Angle::zero(&ctx), &f0)],
    )?;
    let at = rope.compile((&turn, &mu, &f0))?.call((
        1.5 * REVOLUTION,
        Ratio::of(1.0 * METER / (4.0 * METER)),
        100.0 * NEWTON,
    ));
    assert!(at.is_close(1_055.072_407_419_776_2 * NEWTON, 1e-14), "{at}");
    Ok(())
}

/// The conditions of a beam stand at both ends, and up to the third
/// derivative.
/// Oracle: the tables of beams, q·l⁴/(8·E·I) at the tip and 5·q·l⁴/(384·E·I)
/// in the middle.
#[test]
fn beams() -> R {
    quantity!(Bending(BendingKind) = Force * Area);
    quantity!(Load(LoadKind) = Force / Length);
    let ctx = Context::new();
    quantities!(ctx; s: Length, l: Length [Positive], ei: Bending [Positive], q: Load);
    let y = Length::function(&ctx, "y", &s)?;
    let bent = y.diff(&s).diff(&s).diff(&s).diff(&s);
    let ode = q.equation(&(&ei * &bent));
    let (left, flat) = (Length::zero(&ctx), Ratio::zero(&ctx));
    let (no_moment, no_shear) = (&flat / &l, &flat / &l.pow::<2>());
    let clamped = y.solve_ode(
        &ode,
        &s,
        &[
            Initial::value(&left, &left),
            Initial::slope(&left, &flat),
            Initial::derivative::<2>(&l, &no_moment),
            Initial::derivative::<3>(&l, &no_shear),
        ],
    )?;
    let expect = |found: &Length, top: i64, bottom: i64| {
        let table = (&q * &l.pow::<4>() / &ei).scaled(&ctx.rational(top, bottom));
        assert!(
            (found - &table).simplify().si().is_zero_structural(),
            "{found}"
        );
    };
    expect(&clamped.subs(&s, &l), 1, 8);
    let on_two = y.solve_ode(
        &ode,
        &s,
        &[
            Initial::value(&left, &left),
            Initial::derivative::<2>(&left, &no_moment),
            Initial::value(&l, &left),
            Initial::derivative::<2>(&l, &no_moment),
        ],
    )?;
    expect(&on_two.subs(&s, &(&l / 2)), 5, 384);
    Ok(())
}

/// What is no ordinary differential equation for the unknown is refused, with
/// the names of the user.
/// Oracle: the text, read as a user reads it.
#[test]
fn an_unknown_that_is_none() -> R {
    let ctx = Context::new();
    quantities!(ctx; t: Time, s: Length, tau: Time [Positive], x1: Length);
    let start = Time::zero(&ctx);
    let told = |r: Result<Length, SymplexError>| r.map(|q| q.to_string()).unwrap_err().to_string();
    // A symbol does not depend on t: its derivative is 0.
    let still = (&tau * &x1.diff(&t)).equation(&-&x1);
    assert_eq!(
        told(x1.solve_ode(&still, &t, &[])),
        "Quantity::solve_ode: invalid argument: `x1` is a symbol and does not depend on `t`: make \
         the unknown `x1(t)` with `function(&ctx, \"x1\", &t)`"
    );
    let x = Length::function(&ctx, "x", &t)?;
    let decay = (&tau * &x.diff(&t)).equation(&-&x);
    let by_length = told(x.solve_ode(&decay, &s, &[]));
    assert!(
        by_length.contains("`x(t)` is not a function of the variable `s`"),
        "{by_length}"
    );
    let late = x.subs(&t, &(&t - &tau));
    let delay = (&tau * &x.diff(&t)).equation(&-&late);
    let told_delay = told(x.solve_ode(&delay, &t, &[]));
    assert!(
        told_delay.contains("a delay or functional equation"),
        "{told_delay}"
    );
    // Two different starts.
    let two = [
        Initial::value(&start, &s),
        Initial::value(&start, &(2 * &s)),
    ];
    let e = x.solve_ode(&decay, &t, &two).unwrap_err();
    assert!(matches!(e, SymplexError::NoSolution { .. }), "{e}");
    // The name of a function that exists; a name of another dimension.
    let named = |name: &str| told(Length::function(&ctx, name, &t));
    assert_eq!(
        named("C"),
        "Quantity::function: invalid argument: `C` is the name of a built-in function (capitals \
         make no difference); give the unknown another one, `C1`"
    );
    assert!(
        named("tau").contains("`tau` is already declared as a time (s)"),
        "{}",
        named("tau")
    );
    // Another context.
    let other = Context::new();
    let t2 = Time::symbol(&other, "t")?;
    let mixed = "invalid argument: the quantities belong to different contexts";
    assert_eq!(
        told(Length::function(&ctx, "z", &t2)),
        format!("Quantity::function: {mixed}")
    );
    assert_eq!(
        told(x.solve_ode(&decay, &t2, &[])),
        format!("Quantity::solve_ode: {mixed}")
    );
    Ok(())
}

/// The pages say how to get past four places where a user from outside was
/// stopped; here the advice is run.  The driven oscillator at its resonance
/// had an answer with `I` that `compile` refused; by hand it is
/// `a·t·sin(w·t)/(2w)`, 0.0470400026866224 m at 1 s, 3/s, 2 m/s² (Python).
#[test]
fn what_the_pages_advise() -> R {
    let ctx = Context::new();
    quantities!(ctx; t: Time [Real], w: AngularVelocity [Positive], a: Acceleration [Real]);
    let (x, y) = (
        Length::function(&ctx, "x", &t)?,
        Length::function(&ctx, "y", &t)?,
    );
    let ode = (x.diff(&t).diff(&t) + &w * &w * &x).equation(&(&a * (&w * &t).cos()));
    let (start, rest) = (Time::zero(&ctx), Velocity::zero(&ctx));
    let conditions = [
        Initial::value(&start, &Length::zero(&ctx)),
        Initial::slope(&start, &rest),
    ];
    let motion = x.solve_ode(&ode, &t, &conditions)?;
    let motion = motion.rewrite(|e| e.expand_complex().simplify());
    assert_eq!(motion.to_string(), "a*t*sin(t*w)/(2*w) [m]");
    let f = motion.compile((&t, &w, &a))?;
    let at = f.call((
        1.0 * SECOND,
        AngularVelocity::radians(3.0 / (1.0 * SECOND)),
        Acceleration::of(2.0 * (METER / SECOND.pow::<2>())),
    ));
    assert!(at.is_close(0.047_040_002_686_622_4 * METER, 1e-14), "{at}");

    // An equation for another unknown: "could not solve ODE" up to now.
    let error = y.solve_ode(&ode, &t, &[]).unwrap_err();
    assert!(matches!(error, SymplexError::InvalidArgument { .. }));
    assert!(
        error
            .to_string()
            .contains("does not contain the unknown `y(t)`")
    );

    // No length declared positive is -4 m, and 1 m is never 2 m.
    quantities!(ctx; l: Length [Positive]);
    let metres = |n: i64| ctx.int(n) * METER;
    assert!(l.solve(&l.equation(&metres(-4)))?.is_empty());
    assert!(l.solve(&metres(1).equation(&metres(2))).is_err());

    let pi = Ratio::from_si(ctx.pi());
    quantities!(ctx; mu: DynamicViscosity, q: VolumeFlow, r: Length);
    let drop = symplex::dim!(ctx, Pressure: 8 * mu * l * q / (pi * r^4));
    assert_eq!(drop.to_string(), "8*l*mu*q*r^(-4)/pi [Pa]");
    Ok(())
}
