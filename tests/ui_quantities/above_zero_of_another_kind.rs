//! A temperature that high above zero needs a difference.

use symplex::quantities::{unit::*, *};

fn main() {
    let _ = Temperature::above_zero(1.0 * METER);
}
