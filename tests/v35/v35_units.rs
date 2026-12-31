//! The units re-hunt (0.46): the arithmetic of dimensions beyond the range of
//! an exponent, and exact conversion factors.  Written for `symplex::units`,
//! moved to `symplex::quantities` in 0.65.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

/// The arithmetic of dimensions refuses what leaves its range.  The first
/// form (`ConstDim`, up to 0.45) panicked in a debug build ("attempt to add
/// with overflow") and wrapped in a release build: `L^100 · L^100` was
/// `L^-56`.  Since 0.65 there is no saturating form beside the checked one,
/// and a power counts in half steps, ±63 at most.  Oracle: plain integer
/// arithmetic (`40 + 40 = 80 > 63`).
#[test]
fn arithmetic_of_dimensions_refuses_beyond_its_range() {
    // Half steps: the powers 40, 0, -3 of length, mass and time.
    let a = DimValue([80, 0, -6, 0, 0, 0, 2]);
    let b = DimValue([80, 4, 0, 0, 0, 0, 0]);
    assert_eq!(a.checked_mul(b), None);
    assert_eq!(a.checked_div(b), Some(DimValue([0, -4, -6, 0, 0, 0, 2])));
    let inverse = DimValue([-80, 0, 0, 0, 0, 0, 0]);
    assert_eq!(inverse.checked_div(b), None);
    // −1/2 − (−127/2) = 63 fits: refused only when the true power leaves the range.
    let (one, most) = (
        DimValue([-1, 0, 0, 0, 0, 0, 0]),
        DimValue([-127, 0, 0, 0, 0, 0, 0]),
    );
    assert_eq!(
        one.checked_div(most),
        Some(DimValue([126, 0, 0, 0, 0, 0, 0]))
    );
    let big = Length::dimension().checked_pow(50).unwrap();
    assert_eq!(big.checked_pow(2), None);
    assert_eq!(big.checked_pow(-2), None);
    assert_eq!(
        big.checked_pow(-1),
        Some(DimValue([-100, 0, 0, 0, 0, 0, 0]))
    );
    // In range the forms agree with the kinds.
    assert_eq!(
        Mass::dimension().checked_mul(Acceleration::dimension()),
        Some(Force::dimension())
    );
    assert_eq!(
        Energy::dimension().checked_div(Time::dimension()),
        Some(Power::dimension())
    );
    assert_eq!(
        Length::dimension().checked_pow(-2),
        Some(DimValue([-4, 0, 0, 0, 0, 0, 0]))
    );
    assert_eq!(
        Voltage::dimension().checked_div(Current::dimension()),
        Some(Resistance::dimension())
    );
}

/// Every conversion constructor, against the factor written from the
/// definitions (inch = 0.0254 m, pound = 0.45359237 kg, g_n = 9.80665 m/s²,
/// thermochemical calorie = 4.184 J, IT BTU = 1055.05585262 J, US gallon
/// = 231 in³, imperial gallon = 4.54609 L, atm = 101325 Pa, hp = 550
/// ft·lbf/s; NIST SP 811 appendix B).  The hunter found no wrong factor in
/// 0.45 (93 units); this pins the derived ones exactly.
#[test]
fn conversion_factors_match_the_definitions() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let check = |got: Ex, want: &str, label: &str| {
        let want = ctx.parse(want).unwrap();
        assert_eq!(
            (&got - &want).simplify().is_zero(),
            Some(true),
            "{label}: got {got}, want {want}"
        );
    };
    check((&one * MILE).si().clone(), "5280*12*254/10000", "mile");
    check(
        (&one * SLUG).si().clone(),
        "45359237/100000000*980665/100000/(12*254/10000)",
        "slug",
    );
    check(
        (&one * HORSEPOWER).si().clone(),
        "550*12*254/10000*45359237/100000000*980665/100000",
        "hp",
    );
    check(
        (&one * PSI).si().clone(),
        "45359237/100000000*980665/100000/(254/10000)^2",
        "psi",
    );
    check(
        (&one * US_TABLESPOON).si().clone(),
        "231*(254/10000)^3/256",
        "tbsp",
    );
    check((&one * BTU).si().clone(), "105505585262/100000000", "BTU");
    check(
        (&one * FOOT_POUND).si().clone(),
        "12*254/10000*45359237/100000000*980665/100000",
        "ft lbf",
    );
    check((&one * RPM).si().clone(), "2*pi/60", "rpm");
    check((ctx.int(-40) * FAHRENHEIT).si().clone(), "4663/20", "-40 F");
    check((ctx.int(-40) * CELSIUS).si().clone(), "4663/20", "-40 C");
}
