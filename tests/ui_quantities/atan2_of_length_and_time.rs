//! The angle between a length and a time.

use symplex::quantities::unit::*;

fn main() {
    let _ = (1.0 * METER).atan2(&(1.0 * SECOND));
}
