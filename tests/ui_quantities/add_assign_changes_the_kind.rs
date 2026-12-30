//! `+=` of an absolute temperature to a difference: the sum is no difference.

use symplex::quantities::unit::*;

fn main() {
    let mut d = 1.0 * KELVINS;
    d += 1.0 * KELVIN;
}
