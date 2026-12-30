//! An unnamed distance minus a place.

use symplex::quantities::unit::*;

fn main() {
    let rise = 20.0 * WATT / (2.0 * (WATT / KELVINS));
    let _ = rise - 300.0 * KELVIN;
}
