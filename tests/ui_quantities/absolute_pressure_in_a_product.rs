//! The gas law takes the pressure above the vacuum, by a word.

use symplex::quantities::{unit::*, *};

fn main() {
    let p = AbsolutePressure::above_zero(2.0 * BAR);
    let _ = p * (1.0 * LITER);
}
