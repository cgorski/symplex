//! Kelvin above zero are not read in °C.

use symplex::quantities::unit::*;

fn main() {
    let _ = (20.0 * CELSIUS).absolute().in_unit(CELSIUS);
}
