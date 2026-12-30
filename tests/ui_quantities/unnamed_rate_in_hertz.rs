//! 1/s can be turns or radians.

use symplex::quantities::unit::*;

fn main() {
    let tau = 0.47 * SECOND;
    let _ = (1.0 / tau).in_unit(HERTZ);
}
