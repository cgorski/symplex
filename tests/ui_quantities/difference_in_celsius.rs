//! A difference in the unit of the scale.

use symplex::quantities::unit::*;

fn main() {
    let lift = 20.0 * CELSIUS - 15.0 * CELSIUS;
    let _ = lift.in_unit(CELSIUS);
}
