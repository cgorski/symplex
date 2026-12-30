//! rad/s read in Hz: a factor 2π apart.

use symplex::quantities::unit::*;

fn main() {
    let _ = (60.0 * RPM).in_unit(HERTZ);
}
