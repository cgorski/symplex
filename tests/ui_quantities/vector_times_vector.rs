//! Two vectors have two products, and `*` is neither.

use symplex::quantities::unit::*;

fn main() {
    let (force, way) = ([3.0, 4.0, 0.0] * NEWTON, [1.0, 0.0, 0.0] * METER);
    let _ = force * way;
}
