//! A place on a scale is not made by `of`: `above_zero`, or a sum.

use symplex::quantities::{unit::*, *};

fn main() {
    let rise = 20.0 * WATT / (2.0 * (WATT / KELVINS));
    let _ = Temperature::of(rise);
}
