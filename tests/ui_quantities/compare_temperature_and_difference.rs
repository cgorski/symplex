//! A place compared with a distance.

use symplex::quantities::unit::*;

fn main() {
    let _ = 300.0 * KELVIN < 10.0 * KELVINS;
}
