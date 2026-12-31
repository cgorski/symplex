//! `quantity!` and `Unit` from outside of the library.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

quantity!(/** The rate of change of a jerk. */ pub Snap(SnapKind) = Length / Time^4);
quantity!(pub Toughness(ToughnessKind) = Pressure * sqrt(Length));
quantity!(pub Stokes(StokesKind): "St" = Length^2 / Time);
quantity!(pub RootMass(RootMassKind) = sqrt(Mass) / sqrt(Length) * Time^2);
quantity!(Bits(BitsKind): "bit" = Ratio);
// A formula may use another kind of one's own.
quantity!(SnapPerBit(SnapPerBitKind) = Snap / Bits);

const FURLONG: Unit<kind::Length> = FOOT.multiple("fur", 660, 1);
const BIT: Unit<BitsKind> = Unit::new("bit", 1, 1);
const MEBIBYTE: Unit<BitsKind> = BIT.multiple("MiB", 8 * 1024 * 1024, 1);

/// `use symplex::quantities::*` brought a hidden module `num` along: `num::…`
/// was an ambiguous name beside `symplex::*`, and in a program with the crate
/// `num` it was looked up in the wrong place.
#[test]
fn a_glob_import_leaves_num_alone() {
    mod user {
        use symplex::quantities::*;
        use symplex::*;
        pub fn three() -> num::Integer {
            let _: Length<f64> = 3.0 * unit::METER;
            num::Integer::from(3)
        }
    }
    assert_eq!(user::three().to_string(), "3");
}

#[test]
fn dimensions_of_formulas() {
    assert_eq!(Snap::dimension(), DimValue([2, 0, -8, 0, 0, 0, 0]));
    assert_eq!(Toughness::dimension(), FractureToughness::dimension());
    assert_eq!(Stokes::dimension(), KinematicViscosity::dimension());
    assert_eq!(RootMass::dimension(), DimValue([-1, 1, 4, 0, 0, 0, 0]));
    assert_eq!(SnapPerBit::dimension(), Snap::dimension());
    assert_eq!(<SnapKind as QuantityKind>::NAME, "Snap");
}

#[test]
fn text() {
    let s = Snap::of(3.0 * METER / (1.0 * SECOND).pow::<4>());
    assert_eq!(
        (s.to_string().as_str(), s.kind_name()),
        ("3 m/s⁴", Some("Snap"))
    );
    assert_eq!(
        Stokes::of(3.0 * SQUARE_METER / (2.0 * SECOND)).to_string(),
        "1.5 St"
    );
    assert_eq!((2.0 * MEBIBYTE).to_string(), "16777216 bit");
}

#[test]
fn units_of_ones_own() {
    let ctx = Context::new();
    assert_eq!(
        (ctx.int(5) * FURLONG).in_unit(METER),
        ctx.rational(25_146, 25)
    );
    assert_eq!(FURLONG.to_string(), "fur");
    let speed = 1.0 * (FURLONG / DAY.multiple("fortnight", 14, 1));
    assert_eq!(
        (FURLONG / DAY.multiple("fortnight", 14, 1)).to_string(),
        "fur/fortnight"
    );
    // 201.168 / 1209600
    assert!((*speed.si() - 1.663_095_238_095_238e-4).abs() < 1e-18);
}

#[test]
fn units_that_are_not_written_in_the_source() {
    let good = Unit::<kind::Length>::try_with_factor("ell", 1143, 1000, 0, 0);
    assert_eq!((2.0 * good.unwrap()).to_string(), "2.286 m");
    for (num, den) in [(0, 1), (1, 0), (-1, 1), (1, -1), (i64::MIN, 1)] {
        let bad = Unit::<kind::Length>::try_with_factor("bad", num, den, 0, 0);
        assert!(matches!(bad, Err(SymplexError::InvalidArgument { .. })));
    }
}

#[test]
#[should_panic(expected = "a unit has a positive factor")]
fn a_unit_of_nothing() {
    let _ = Unit::<kind::Length>::new("nothing", std::hint::black_box(0), 1);
}

/// A scale of one's own: heights above the sea.
struct AltitudeKind;
impl QuantityKind for AltitudeKind {
    type Dim = <kind::Length as QuantityKind>::Dim;
    type Class = class::Absolute;
    const NAME: &'static str = "Altitude";
    const UNIT: &'static [(&'static str, i8)] = &[("m", 2)];
}
impl Point for AltitudeKind {
    type Difference = kind::Length;
    type AboveZero = kind::Length;
}
type Altitude<V = Ex> = Quantity<AltitudeKind, V>;

/// It follows the rules of a temperature;
/// `tests/ui_quantities/own_scale_in_a_product.rs` is what must not compile.
#[test]
fn a_scale_of_ones_own() {
    let hut = Altitude::above_zero(2_100.0 * METER);
    let peak: Altitude<f64> = hut + 0.8 * KILOMETER;
    let climb: Length<f64> = peak - hut;
    assert_eq!(
        (peak.to_string().as_str(), climb),
        ("2900 m", 800.0 * METER)
    );
    assert_eq!(peak.absolute().in_unit(KILOMETER), 2.9);
    let ctx = Context::new();
    let hut = Altitude::above_zero(ctx.int(2) * KILOMETER);
    assert_eq!((hut.absolute() / 2).to_string(), "1000 [m]");
}
