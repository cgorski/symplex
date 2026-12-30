//! A place on the scale in the unit of the distances.

use symplex::quantities::unit::*;

fn main() {
    let _ = (20.0 * CELSIUS).in_unit(KELVINS);
}
