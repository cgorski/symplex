//! A scale of one's own follows the rule of a temperature.

use symplex::quantities::{class, kind, unit::*, Point, Quantity, QuantityKind};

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

fn main() {
    let peak = Quantity::<AltitudeKind, f64>::above_zero(2.9 * KILOMETER);
    let _ = peak * 2.0;
}
