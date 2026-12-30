//! A place on the temperature scale has no opposite.

use symplex::quantities::unit::*;

fn main() {
    let t = 5.0 * CELSIUS;
    let _ = -t;
}
