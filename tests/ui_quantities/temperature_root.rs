//! A temperature has no root.

use symplex::quantities::unit::*;

fn main() {
    let _ = (20.0 * CELSIUS).sqrt();
}
