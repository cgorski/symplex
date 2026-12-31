//! A vector has one kind.

use symplex::quantities::{Vector3, unit::*};

fn main() {
    let _ = Vector3::new(1.0 * METER, 2.0 * METER, 3.0 * SECOND);
}
