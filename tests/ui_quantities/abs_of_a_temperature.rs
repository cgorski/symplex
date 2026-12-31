//! A place on a scale has no absolute value, as it has no minus.

use symplex::quantities::unit::*;

fn main() {
    let _ = (-20.0 * CELSIUS).abs();
}
