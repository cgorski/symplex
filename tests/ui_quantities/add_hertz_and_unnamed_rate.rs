//! A twin plus an unnamed 1/s.

use symplex::quantities::unit::*;

fn main() {
    let _ = 1.0 * HERTZ + 1.0 / (1.0 * SECOND);
}
