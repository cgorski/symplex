//! A temperature on the left of a product.

use symplex::quantities::unit::*;

fn main() {
    let t = 20.0 * CELSIUS;
    let _ = t * (1.0 * BOLTZMANN);
}
