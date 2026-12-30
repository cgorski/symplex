//! A list of places has no sum.

use symplex::quantities::{unit::*, *};

fn main() {
    let list = [1.0 * KELVIN, 2.0 * KELVIN];
    let _: Temperature<f64> = list.iter().sum();
}
