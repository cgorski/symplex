//! The length of a vector is made of products.

use symplex::quantities::unit::*;

fn main() {
    let _ = ([20.0, 21.0, 22.0] * CELSIUS).norm();
}
