//! Block 23 (0.65.0): vectors and matrices of quantities.
//! Every test names its oracle.

use symplex::codegen::CodegenOptions;
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};
use symplex::robotics::{DhParams, fk_position_typed};

type R<T = ()> = Result<T, SymplexError>;

/// The work, the torque and the length of forces: story 26 of the plan of the
/// units.  By hand: (3, 4, 0) x (0, -2, 0) = (0, 0, -6).
#[test]
fn a_crane() {
    let arm = [3.0, 4.0, 0.0] * METER;
    let load = [0.0, -2.0, 0.0] * KILONEWTON;
    let torque: Vector3<Torque<f64>> = Vector3::of(arm.cross(&load));
    assert_eq!(torque.in_unit(KILONEWTON * METER), [0.0, 0.0, -6.0]);
    assert_eq!(Energy::of(load.dot(&arm)), -8.0 * KILOJOULE);
    assert_eq!(arm.norm(), 5.0 * METER);
    // cos = -8 / (5 * 2)
    let angle = arm.angle_to(&load).in_unit(DEGREE);
    assert!((angle - 143.130_102_354_155_98).abs() < 1e-12, "{angle}");
}

/// Two joints of 1 m at 90 degrees each: the tip of the arm is at (-1, 1, 0).
/// By hand.
#[test]
fn the_tip_of_a_robot_is_a_vector_of_lengths() -> R {
    let ctx = Context::new();
    quantities!(ctx; q1: Angle, q2: Angle, l: Length);
    let (no_offset, no_twist) = (Length::zero(&ctx), Angle::zero(&ctx));
    let joint = |theta| DhParams {
        theta,
        d: &no_offset,
        a: &l,
        alpha: &no_twist,
    };
    let tip: Vector3<Length> = fk_position_typed(&[joint(&q1), joint(&q2)]);
    let (quarter, one) = (Angle::from_si(ctx.pi() / 2), ctx.int(1) * METER);
    let at = tip
        .map(|c| c.subs(&q1, &quarter).subs(&q2, &quarter).subs(&l, &one))
        .eval_f64()?;
    assert!(
        (at - [-1.0, 1.0, 0.0] * METER).norm() < 1e-15 * METER,
        "{at}"
    );
    // The torque of a weight at the tip, about the base.
    let weight = Vector3::new(
        Force::zero(&ctx),
        Force::symbol(&ctx, "W")?,
        Force::zero(&ctx),
    );
    let torque = Vector3::<Torque>::of(tip.cross(&weight));
    assert_eq!(dimension_of(torque.z.si())?, Torque::dimension());
    Ok(())
}

// ── The table of `scripts/gen_space_table.py` ──────────────────────────────

/// The cases of one sort: the cells after its name.
fn cases(sort: &str) -> Vec<Vec<&'static str>> {
    let of = |line: &'static str| {
        let mut cells = line.split('\t');
        (cells.next() == Some(sort)).then(|| cells.collect())
    };
    let found: Vec<_> = include_str!("space.tsv").lines().filter_map(of).collect();
    assert!(!found.is_empty(), "no case for {sort}");
    found
}

fn three(cell: &str) -> [f64; 3] {
    let numbers: Vec<f64> = cell.split(';').map(|n| n.parse().unwrap()).collect();
    numbers.try_into().unwrap()
}

/// How many `f64` lie between two of them.
fn places(a: f64, b: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    let one = f64::from_bits(b.abs().to_bits() + 1) - b.abs();
    ((a - b) / one).abs()
}

/// Oracle: numpy 2 (`cross`, `sum(a*b)`, `linalg.norm`), to 4 units in the last
/// place; the angle from mpmath at 60 digits, also for vectors that are parallel
/// to 14 digits and for lengths of 10^150.
#[test]
fn products_and_lengths_are_those_of_numpy() {
    for case in cases("vector") {
        let (a, b) = (three(case[0]) * METER, three(case[1]) * NEWTON);
        let torque = Vector3::<Torque<f64>>::of(a.cross(&b)).in_unit(NEWTON * METER);
        for (found, expected) in torque.iter().zip(three(case[2])) {
            assert!(places(*found, expected) <= 4.0, "{found} {case:?}");
        }
        let single = |cell: usize| case[cell].parse::<f64>().unwrap();
        let work = Energy::of(a.dot(&b)).in_unit(JOULE);
        assert!(places(work, single(3)) <= 4.0, "{work} {case:?}");
        let length = a.norm().in_unit(METER);
        assert!(places(length, single(4)) <= 4.0, "{length} {case:?}");
        let angle = a.angle_to(&b).in_unit(RADIAN);
        assert!(
            (angle - single(5)).abs() <= 4.0 * f64::EPSILON,
            "{angle} {case:?}"
        );
    }
}

/// Oracle: SymPy, `Matrix.cross` and `Matrix.dot`.
#[test]
fn symbolic_products_are_those_of_sympy() -> R {
    for case in cases("cross") {
        let ctx = Context::new();
        let read = |cell: &str| -> R<Vec<Ex>> { cell.split(';').map(|e| ctx.parse(e)).collect() };
        let vector = |cell: &str| -> R<Vector3<Ex>> {
            let [x, y, z] = <[Ex; 3]>::try_from(read(cell)?).unwrap();
            Ok(Vector3::new(x, y, z))
        };
        let a = vector(case[0])?.map(|e| Length::from_si(e.clone()));
        let b = vector(case[1])?.map(|e| Force::from_si(e.clone()));
        let expected = vector(case[2])?.map(|e| Torque::from_si(e.clone()));
        let found = Vector3::<Torque>::of(a.cross(&b));
        assert!(found.x.equals(&expected.x).is_true(), "{found} {case:?}");
        assert!(found.y.equals(&expected.y).is_true(), "{found} {case:?}");
        assert!(found.z.equals(&expected.z).is_true(), "{found} {case:?}");
        let work = Energy::from_si(ctx.parse(case[3])?);
        assert!(Energy::of(a.dot(&b)).equals(&work).is_true(), "{case:?}");
    }
    Ok(())
}

/// Oracle: SymPy, `Matrix.jacobian`; the dimensions are those of energy over
/// length, time and mass.
#[test]
fn jacobians_are_those_of_sympy() -> R {
    for case in cases("jacobian") {
        let ctx = Context::new();
        quantities!(ctx; x: Length, y: Time, z: Mass);
        let read = |cell: &str| -> R<Vec<Ex>> { cell.split(';').map(|e| ctx.parse(e)).collect() };
        let [f, g, h] = <[Ex; 3]>::try_from(read(case[0])?).unwrap();
        let energies = Vector3::new(f, g, h).map(|e| Energy::from_si(e.clone()));
        let found = QuantityMatrix::jacobian(&energies, (&x, &y, &z))?;
        for (k, expected) in read(case[1])?.iter().enumerate() {
            let entry = found.entry(k / 3, k % 3).unwrap();
            assert!(
                entry.si().equals(expected) == Some(true),
                "{found} {case:?}"
            );
            let by = [Length::dimension(), Time::dimension(), Mass::dimension()][k % 3];
            assert_eq!(Some(entry.dimension()), Energy::dimension().checked_div(by));
        }
    }
    Ok(())
}

fn dimension(cell: &str) -> DimValue {
    let halves: Vec<i8> = cell.split(',').map(|n| n.parse().unwrap()).collect();
    DimValue(halves.try_into().unwrap())
}

type Entries = Vec<Vec<AnyQuantity<Ex>>>;

fn entries(ctx: &Context, cell: &str) -> Entries {
    let entry = |text: &str| {
        let (number, dim) = text.split_once('@').unwrap();
        let (p, q) = number.split_once('/').unwrap_or((number, "1"));
        let value = ctx.rational(p.parse().unwrap(), q.parse().unwrap());
        AnyQuantity::from_si(value, dimension(dim))
    };
    let row = |row: &str| row.split(' ').map(entry).collect();
    cell.split(';').map(row).collect()
}

fn all_of(m: &QuantityMatrix) -> Entries {
    let (rows, columns) = (m.rows().len(), m.columns().len());
    let row = |i| (0..columns).map(|j| m.entry(i, j).unwrap()).collect();
    (0..rows).map(row).collect()
}

fn in_a_column(list: Vec<AnyQuantity<Ex>>) -> Entries {
    list.into_iter().map(|q| vec![q]).collect()
}

/// What the library makes of a case.
fn answer(ctx: &Context, operation: &str, operands: &[&str]) -> R<Entries> {
    let a = QuantityMatrix::new(entries(ctx, operands[0]))?;
    let second = || entries(ctx, operands[1]);
    let column = || -> Vec<AnyQuantity<Ex>> { second().into_iter().flatten().collect() };
    Ok(match operation {
        "new" => all_of(&a),
        "mul" => all_of(&a.try_mul(&QuantityMatrix::new(second())?)?),
        "add" => all_of(&a.try_add(&QuantityMatrix::new(second())?)?),
        "apply" => in_a_column(a.try_apply(&column())?),
        "solve" => in_a_column(a.solve(&column())?),
        "inv" => all_of(&a.inv()?),
        "det" => vec![vec![a.det()?]],
        "transpose" => all_of(&a.transpose()),
        other => panic!("{other}"),
    })
}

/// Oracle: the calculator in `scripts/gen_space_table.py`, which forms every sum
/// that an operation writes down and asks for one dimension in each, with exact
/// fractions.  Half of the cases have one entry with a wrong dimension.
#[test]
fn matrices_are_refused_or_computed_as_the_calculator_says() {
    let operations = [
        "new",
        "mul",
        "add",
        "apply",
        "solve",
        "inv",
        "det",
        "transpose",
    ];
    let (mut refused, mut computed) = (0, 0);
    for operation in operations {
        for case in cases(operation) {
            let ctx = Context::new();
            let (expected, operands) = case.split_last().unwrap();
            match answer(&ctx, operation, operands) {
                Err(e) => {
                    refused += 1;
                    assert_eq!(*expected, "refused", "{e}: {operation} {case:?}");
                }
                Ok(found) => {
                    computed += 1;
                    assert_ne!(*expected, "refused", "{found:?}: {operation} {case:?}");
                    let expected = entries(&ctx, expected);
                    assert_eq!(found.len(), expected.len(), "{operation} {case:?}");
                    for (q, e) in found.iter().flatten().zip(expected.iter().flatten()) {
                        assert_eq!(q.si(), e.si(), "{operation} {case:?}");
                        assert_eq!(q.dimension(), e.dimension(), "{operation} {case:?}");
                    }
                }
            }
        }
    }
    assert!(refused > 10 && computed > 30, "{refused} {computed}");
}

/// Oracle: as before for the dimensions; the values from SymPy, `eigenvals`.
#[test]
fn eigenvalues_exist_where_the_calculator_says() -> R {
    for case in cases("eigen") {
        let ctx = Context::new();
        let found = QuantityMatrix::new(entries(&ctx, case[0])).and_then(|a| a.eigenvals());
        if case[1] == "refused" {
            assert!(found.is_err(), "{case:?}");
            continue;
        }
        let mut expected: Vec<(f64, f64)> = Vec::new();
        for text in case[1].split(' ') {
            let (value, dim) = text.split_once('@').unwrap();
            let (re, im) = value.split_once(':').unwrap();
            expected.push((re.parse().unwrap(), im.parse().unwrap()));
            assert_eq!(found.clone()?[0].dimension(), dimension(dim), "{case:?}");
        }
        for q in found?.iter() {
            let z = q.si().eval_complex64()?;
            let near = |e: &(f64, f64)| (e.0 - z.re).hypot(e.1 - z.im) < 1e-9;
            let at = expected.iter().position(near);
            expected.remove(at.unwrap_or_else(|| panic!("{z}: {case:?}")));
        }
        assert!(expected.is_empty(), "{case:?}");
    }
    Ok(())
}

// ── Rules and texts ────────────────────────────────────────────────────────

/// By hand.  Sums, multiples, `+=`, the resultant; by value and by reference.
#[test]
#[allow(clippy::op_ref)] // the operators by reference are what is tested
fn operators_of_a_vector() {
    let (a, b) = ([1.0, 2.0, 3.0] * NEWTON, [4.0, 5.0, 6.0] * NEWTON);
    assert_eq!(a + b, [5.0, 7.0, 9.0] * NEWTON);
    assert_eq!(&a - &b, [-3.0, -3.0, -3.0] * NEWTON);
    assert_eq!(a - &b, -(&b - a));
    assert_eq!(2.0 * a, a * 2.0);
    assert_eq!(&a / 2.0, [0.5, 1.0, 1.5] * NEWTON);
    let (l, t) = (2.0 * METER, 4.0 * SECOND);
    assert_eq!(l * a, a * l);
    assert_eq!(&l * &a, [2.0, 4.0, 6.0] * (NEWTON * METER));
    assert_eq!(a / t, &a / &t);
    assert_eq!((a / t).z, 0.75 * (NEWTON / SECOND));
    let mut sum = a;
    sum += b;
    sum -= a;
    assert_eq!(sum, b);
    // An unnamed product adds to a named vector and is compared with it.
    sum += [1.0, 0.0, 0.0] * KILOGRAM * (1.0 * STANDARD_GRAVITY);
    assert_eq!(sum.x, 13.80665 * NEWTON);
    assert_eq!([a, b].iter().sum::<Vector3<Force<f64>>>(), a + b);
    assert_eq!([a, b].into_iter().sum::<Vector3<Force<f64>>>(), a + b);
    assert_eq!(Vector3::<Force<f64>>::default().norm(), Force::ZERO);
    assert_eq!(<[Force<f64>; 3]>::from(a)[1], 2.0 * NEWTON);
    assert_eq!(a.scaled(&3.0), 3.0 * a);
    let mut damped = a;
    damped *= 3.0;
    damped /= 2.0;
    assert_eq!(damped, [1.5, 3.0, 4.5] * NEWTON);
    // |a| = 3.74: 1e-3 beside it is 2.7e-4 of the length.
    let near = a + [1e-3, 0.0, 0.0] * NEWTON;
    assert!(near.is_close(a, 2.7e-4) && !near.is_close(a, 2.6e-4));
    assert!(a.is_close(a, 0.0) && !(f64::NAN * a).is_close(a, 1.0));
    // Before, a vector in 1/s had no way to its name but one for each component.
    let (r, v) = ([2.0, 0.0, 0.0] * METER, [0.0, 6.0, 0.0] * (METER / SECOND));
    let turning = Vector3::<AngularVelocity<f64>>::radians(r.cross(&v) / r.dot(&r));
    assert_eq!(turning, [0.0, 0.0, 3.0] * RADIAN_PER_SECOND);
    let faster = Vector3::<AngularAcceleration<f64>>::radians(turning / t);
    assert_eq!(faster.z.to_string(), "0.75 rad/s²");
}

/// By hand.  Three places on a scale: a difference, and a sum with one.
#[test]
fn a_vector_of_temperatures() {
    let before = [20.0, 21.0, 22.0] * CELSIUS;
    let after = before + [1.0, 0.0, -2.0] * KELVINS;
    let change: Vector3<TemperatureDifference<f64>> = after - before;
    assert!((change - [1.0, 0.0, -2.0] * KELVINS).norm() < 1e-12 * KELVINS);
    assert_eq!(after.in_unit(CELSIUS).map(f64::round), [21.0, 21.0, 20.0]);
}

/// Lengths of 10^300 and of 10^-300, whose squares are no `f64`, and a vector
/// without a direction.  By hand: 3-4-5, and 45 degrees.
#[test]
fn vectors_at_the_ends_of_the_range() {
    for size in [1e300, 1e155, 1.0, 1e-155, 1e-300] {
        let (a, b) = (
            [3.0 * size, 4.0 * size, 0.0] * METER,
            [size, 0.0, 0.0] * METER,
        );
        assert!(a.norm().is_close(5.0 * size * METER, 1e-15), "{size:e}");
        let up = [size, size, 0.0] * METER;
        assert_eq!(b.angle_to(&up).in_unit(DEGREE), 45.0, "{size:e}");
    }
    let tiny = [1.0, 1e-300, 0.0] * METER;
    let angle = tiny.angle_to(&([1.0, 0.0, 0.0] * METER));
    assert!(angle.is_close(1e-300 * RADIAN, 1e-15), "{angle}");
    let (none, x) = (Vector3::<Length<f64>>::ZERO, [-1.0, 0.0, 0.0] * METER);
    assert_eq!(none.norm(), Length::ZERO);
    assert!(none.angle_to(&x).si().is_nan() && x.angle_to(&none).si().is_nan());
    let broken = [f64::NAN, 1.0, 0.0] * METER;
    assert!(broken.norm().si().is_nan() && broken.angle_to(&x).si().is_nan());
    let endless = [f64::INFINITY, 1.0, 0.0] * METER;
    assert_eq!(*endless.norm().si(), f64::INFINITY);
}

/// By hand.
#[test]
fn texts_and_files_of_a_vector() -> R {
    let v = [1.0, 2.5, -1.0 / 3.0] * (METER / SECOND.pow::<2>());
    assert_eq!(format!("{v:.2}"), "(1.00, 2.50, -0.33) m/s²");
    assert_eq!(format!("{v:#.1}"), "(1.0, 2.5, -0.3) m/s^2");
    let r = [3.0, 4.0, 0.0] * METER;
    assert_eq!(format!("[{r:>14}] {r:?}"), "[   (3, 4, 0) m] (3, 4, 0) m");
    assert_eq!((r / (1.0 * METER)).to_string(), "(3, 4, 0)");

    let text = serde_json::to_string(&r).unwrap();
    let written = r#"{"x":{"value":3.0,"unit":"m"},"y":{"value":4.0,"unit":"m"},"z":{"value":0.0,"unit":"m"}}"#;
    assert_eq!(text, written);
    let read = serde_json::from_str::<Vector3<Length<f64>>>;
    assert_eq!(read(&text).unwrap(), r);
    assert_eq!(
        read(r#"{"x": "300 cm", "z": "0 m", "y": "4 m"}"#).unwrap(),
        r
    );
    let wrong = read(r#"["3 m", "4 s", "0 m"]"#).unwrap_err().to_string();
    assert!(
        wrong.contains("is a Time (s), expected a Length (m)"),
        "{wrong}"
    );
    assert!(read(r#"["3 m", "4 m"]"#).is_err());
    assert!(read(r#"["3 m", "4 m", "0 m", "1 m"]"#).is_err());

    let ctx = Context::new();
    assert!(Vector3::<Length>::symbol(&ctx, "").is_err());
    Vector3::<Length>::symbol(&ctx, "r")?;
    let e = Vector3::<Force>::symbol(&ctx, "r").unwrap_err().to_string();
    assert!(
        e.contains("`r_x` is already declared as a length (m)"),
        "{e}"
    );
    Ok(())
}

/// A vector beside a quantity as argument, result and unknown.  By hand: a lamp
/// of weight G on two ropes along (-3, 4, 0)/5 and (4, 3, 0)/5: 4/5 G and 3/5 G.
#[test]
#[allow(non_snake_case)] // the letters of physics
fn vectors_in_compiled_functions_and_systems() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, t: Time, v: Vector3<Velocity>, F: Vector3<Force>);
    let (way, energy) = (
        Vector3::<Length>::of(&v * &t),
        Energy::of(&m * &v.dot(&v) / 2),
    );
    let f: Compiled<_, (Vector3<Length<f64>>, Energy<f64>)> =
        compile((&way, &energy), (&m, &v, &t))?;
    let speed = Vector3::of([3.0, 0.0, 4.0] * (METER / SECOND));
    let (way, energy) = f.call((2.0 * KILOGRAM, speed, 10.0 * SECOND));
    assert_eq!(way, [30.0, 0.0, 40.0] * METER);
    assert_eq!(energy, 25.0 * JOULE);

    quantities!(ctx; A: Force, B: Force, G: Force);
    let fifth = |n: i64| Ratio::from_si(ctx.rational(n, 5));
    let ropes = [
        F.x.equation(&(&A * &fifth(-3) + &B * &fifth(4))),
        F.y.equation(&(&A * &fifth(4) + &B * &fifth(3) - &G)),
        F.z.equation(&Force::zero(&ctx)),
        F.x.equation(&Force::zero(&ctx)),
        F.y.equation(&Force::zero(&ctx)),
    ];
    let (rest, a, b) = solve_system(&ropes, (&F, &A, &B))?.unique()?;
    assert_eq!(rest.to_string(), "(0, 0, 0) [N]");
    assert!(a.equals(&(&G * &fifth(4))).is_true() && b.equals(&(&G * &fifth(3))).is_true());
    Ok(())
}

/// By hand.  Before, a vector had no `subs`, and went into a matrix and came out
/// of it only one component after the other.
#[test]
fn a_vector_in_the_place_of_a_vector() -> R {
    let ctx = Context::new();
    quantities!(ctx; r: Vector3<Length>, m: Mass, s: Length);
    // All at once: one after the other x and y would both become r_x.
    let turned = Vector3::new(r.y.clone(), r.x.clone(), -&r.z);
    assert_eq!(r.subs(&r, &turned).to_string(), "(r_y, r_x, -r_z) [m]");
    assert_eq!(
        turned.subs(&r.x, &s).to_string(),
        "(r_y, s, -r_z) [m]",
        "one component"
    );
    // A point in the plane z = 2 m.  Before: (243, 12, 60) m², because the 2 was
    // replaced in the exponent and in the factor as well.
    let (x, y) = (&r.x, &r.y);
    let plane = Vector3::new(x.clone(), y.clone(), ctx.int(2) * METER);
    let at = Vector3::from([3, 4, 5].map(|n| ctx.int(n) * METER));
    let areas = Vector3::new(Area::of(x * x), Area::of(x * y), Area::of(2 * x * y));
    assert_eq!(areas.subs(&plane, &at).to_string(), "(9, 12, 24) [m²]");
    // Before: r_x^5.
    let same = areas.x.subs(&(ctx.int(2) * METER), &(ctx.int(5) * METER));
    assert_eq!(same.to_string(), "r_x^2 [m²]");
    // One symbol twice: the last, as the page says.
    let twice = Vector3::new(x.clone(), x.clone(), y.clone());
    assert_eq!(areas.y.subs(&twice, &at).to_string(), "20 [m²]");
    // The start of a motion has no symbol and is no number.
    let start = Length::function(&ctx, "q", &(ctx.int(0) * SECOND))?;
    let place = Length::of(&start * 2).subs(&start, &(ctx.int(7) * METER));
    assert_eq!(place.to_string(), "14 [m]");
    // A quantity made of a vector takes a vector.
    assert_eq!(Area::of(r.dot(&r)).subs(&r, &at).to_string(), "50 [m²]");
    let squares = areas.compile(&r)?.call([3.0, 4.0, 5.0] * METER);
    assert_eq!(squares, [9.0, 12.0, 24.0] * SQUARE_METER);
    // The square of the distance from the origin: its gradient is 2r.
    let square = Area::of(r.dot(&r));
    let gradient = QuantityMatrix::jacobian(&square, &r)?;
    let at = Vector3::from([1, 2, 3].map(|n| ctx.int(n) * METER));
    let gradient: Vector3<Length> = {
        let row = gradient.subs(&r, &at);
        let one = Ratio::from_si(ctx.int(1));
        row.transpose().try_apply(&[one.into()])?.try_into()?
    };
    assert_eq!(gradient.to_string(), "(2, 4, 6) [m]");

    let mixed = vec![m.clone().into(), s.clone().into(), m.clone().into()];
    let e = Vector3::<Mass>::try_from(mixed).unwrap_err().to_string();
    assert!(
        e.ends_with("component y is a Length (m), expected a Mass (kg)"),
        "{e}"
    );
    let e = Vector3::<Mass>::try_from(vec![m.into()]).unwrap_err();
    assert!(
        e.to_string()
            .ends_with("a vector has three components, not 1"),
        "{e}"
    );
    Ok(())
}

/// A vector in a generated function: three numbers with the unit of the vector.
/// By hand.
#[test]
fn vectors_in_generated_functions() -> R {
    let ctx = Context::new();
    quantities!(ctx; f: Vector3<Force>, r: Vector3<Length>);
    let work = Energy::of(f.dot(&r)).to_rust_fn("work", (&f, &r))?;
    for line in [
        "f_x: f64 /* N */,",
        "r_z: f64 /* m */,",
        ") -> f64 /* J */ {",
    ] {
        assert!(work.contains(line), "{work}");
    }
    let torque = Vector3::<Torque>::of(r.cross(&f));
    let code = QuantityFn::new("torque", &torque, (&r, &f))?.to_c(&CodegenOptions::default())?;
    assert!(code.contains("double out[3] /* N*m, N*m, N*m */"), "{code}");
    Ok(())
}

/// By hand.  Two meshes of a circuit with 1, 2 and 2 ohm at 12 V: 6 A and 3 A.
/// The inertia tensor (3, -1; -1, 3; 5): principal moments 2, 4 and 5.
#[test]
fn a_circuit_and_a_turning_body() -> R {
    let ctx = Context::new();
    let ohm = |n: i64| AnyQuantity::from(ctx.int(n) * OHM);
    let meshes = QuantityMatrix::new(vec![vec![ohm(3), ohm(-2)], vec![ohm(-2), ohm(4)]])?;
    let source = [(ctx.int(12) * VOLT).into(), Voltage::zero(&ctx).into()];
    let currents = meshes.solve(&source)?;
    assert_eq!(
        currents[0].try_into_kind::<kind::Current>()?.to_string(),
        "6 [A]"
    );
    assert_eq!(
        currents[1].try_into_kind::<kind::Current>()?.to_string(),
        "3 [A]"
    );
    let back = meshes.try_apply(&currents)?;
    assert_eq!(
        back[0].try_into_kind::<kind::Voltage>()?.to_string(),
        "12 [V]"
    );

    let i = |n: i64| AnyQuantity::from(ctx.int(n) * (KILOGRAM * SQUARE_METER));
    let inertia = QuantityMatrix::new(vec![
        vec![i(3), i(-1), i(0)],
        vec![i(-1), i(3), i(0)],
        vec![i(0), i(0), i(5)],
    ])?;
    let mut moments = Vec::new();
    for q in inertia.eigenvals()? {
        moments.push(*q.try_into_kind::<kind::MomentOfInertia>()?.eval_f64()?.si());
    }
    moments.sort_by(f64::total_cmp);
    assert_eq!(moments, [2.0, 4.0, 5.0]);
    Ok(())
}

/// The words of the errors of a matrix.  A user reads them before the
/// documentation.
#[test]
#[allow(non_snake_case)] // the letters of physics
fn errors_of_a_matrix_name_the_place() -> R {
    let ctx = Context::new();
    quantities!(ctx; k: Stiffness, F: Force, E: Energy, M: Torque, v: Velocity, x: Length, q: Angle);
    let new = |entries: Entries| QuantityMatrix::new(entries);
    let ends = |e: SymplexError, words: &str| {
        let e = e.to_string();
        assert!(e.ends_with(words), "{e}");
    };
    let beam = new(vec![
        vec![k.clone().into(), F.clone().into()],
        vec![F.clone().into(), M.clone().into()],
    ])?;

    let e = new(vec![
        vec![k.clone().into(), F.clone().into()],
        vec![F.clone().into()],
    ]);
    ends(e.unwrap_err(), "row 1 has length 1 but expected 2");
    ends(new(vec![]).unwrap_err(), "must have at least one row");
    let place = AnyQuantity::from(ctx.int(20) * CELSIUS);
    let e = new(vec![vec![k.clone().into(), place.clone()]])
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("entry (0, 1): a Temperature (K) is a place on a scale"),
        "{e}"
    );
    let other = Context::new();
    let foreign = AnyQuantity::from(other.int(1) * NEWTON);
    ends(
        new(vec![vec![k.clone().into(), foreign.clone()]]).unwrap_err(),
        "the quantities belong to different contexts",
    );

    ends(
        beam.get::<kind::Force>(2, 0).unwrap_err(),
        "there is no entry (2, 0) in a 2×2 matrix",
    );
    // A torque stays a torque.
    let e = beam.get::<kind::Energy>(1, 1).unwrap_err().to_string();
    assert!(
        e.contains("entry (1, 1) is a Torque (N·m), expected an Energy (J)"),
        "{e}"
    );
    assert!(beam.transpose().get::<kind::Torque>(1, 1).is_ok());
    let energies = new(vec![
        vec![k.clone().into(), F.clone().into()],
        vec![F.clone().into(), E.clone().into()],
    ])?;
    ends(
        beam.try_add(&energies).unwrap_err(),
        "entries (1, 1): a Torque (N·m) and an Energy (J) cannot be added",
    );
    assert_eq!(
        beam.try_sub(&beam)?.get::<kind::Torque>(1, 1)?.to_string(),
        "0 [N·m]"
    );
    ends(
        beam.try_add(&new(vec![vec![k.clone().into()]])?)
            .unwrap_err(),
        "a 2×2 and a 1×1 matrix have different shapes",
    );

    ends(
        beam.try_apply(&[x.clone().into(), v.clone().into()])
            .unwrap_err(),
        "quantity 1 is a Velocity (m/s); beside quantity 0, a Length (m), column 1 of the \
         matrix asks for a pure number",
    );
    ends(
        beam.solve(&[F.clone().into(), F.clone().into()])
            .unwrap_err(),
        "quantity 1 is a Force (N); beside quantity 0, a Force (N), row 1 of the matrix asks \
         for a quantity in kg·m²/s²",
    );
    ends(
        beam.try_apply(&[x.clone().into()]).unwrap_err(),
        "1 quantities for a matrix with 2 columns",
    );
    assert!(beam.try_apply(&[x.clone().into(), foreign]).is_err());
    assert!(beam.try_apply(&[place, q.clone().into()]).is_err());
    ends(
        beam.try_mul(&beam).unwrap_err(),
        "row 1 of the second matrix does not fit column 1 of the first: entry (0, 0) would be \
         the sum of a quantity in kg²/s⁴ and a quantity in kg²·m²/s⁴",
    );
    ends(
        beam.eigenvals().unwrap_err(),
        "entry (0, 0) is a quantity in kg/s², and entry (1, 1) is a quantity in kg·m²/s²: a \
         matrix has eigenvalues if its diagonal has one dimension, which is theirs",
    );
    let unit = beam.inv()?.try_mul(&beam)?.rewrite(|e| e.simplify());
    assert_eq!(*unit.si(), Matrix::identity(&ctx, 2)?);
    assert_eq!(unit.entry(0, 1).unwrap().dimension().to_string(), "m");
    let at = beam.subs(&F, &(ctx.int(3) * NEWTON));
    assert_eq!(at.get::<kind::Force>(0, 1)?.to_string(), "3 [N]");
    ends(
        QuantityMatrix::jacobian(&E, (&x, &x)).unwrap_err(),
        "the symbol `x` is given twice",
    );
    Ok(())
}

/// The dimension of an entry can leave the range of the half steps (±63) where
/// the entries of the operands do not: an error, and no other dimension.
#[test]
fn powers_beyond_the_range_are_errors() -> R {
    let ctx = Context::new();
    let q = |halves: i8| AnyQuantity::from_si(ctx.int(1), DimValue([halves, 0, 0, 0, 0, 0, 0]));
    let high = QuantityMatrix::new(vec![vec![q(100)]])?;
    assert_eq!(
        high.transpose().entry(0, 0).unwrap().dimension(),
        q(100).dimension()
    );
    assert_eq!(
        high.inv()?.entry(0, 0).unwrap().dimension(),
        q(-100).dimension()
    );
    assert!(high.try_mul(&high).is_err());
    assert!(high.try_apply(&[q(100)]).is_err());
    assert!(high.solve(&[q(-100)]).is_err());
    assert!(QuantityMatrix::new(vec![vec![q(100), q(-100)]]).is_err());
    assert!(QuantityMatrix::new(vec![vec![q(i8::MIN)]]).is_err());
    let two = QuantityMatrix::new(vec![vec![q(100), q(100)], vec![q(100), q(100)]])?;
    assert!(two.det().is_err());
    Ok(())
}
