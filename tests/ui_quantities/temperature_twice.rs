//! Twice 20 °C is not 40 °C.

use symplex::quantities::unit::*;

fn main() {
    let _ = 2.0 * (20.0 * CELSIUS);
}
