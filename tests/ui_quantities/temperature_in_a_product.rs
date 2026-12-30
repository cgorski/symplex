//! Water heated by 20 °C: a temperature on the scale is no factor.

use symplex::quantities::unit::*;

fn main() {
    let c = 4186.0 * (JOULE / (KILOGRAM * CELSIUS));
    let _ = 1.0 * KILOGRAM * c * (20.0 * CELSIUS);
}
