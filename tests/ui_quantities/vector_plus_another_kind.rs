//! A force and a lever arm have no sum.

use symplex::quantities::unit::*;

fn main() {
    let (force, arm) = ([3.0, 4.0, 0.0] * NEWTON, [1.0, 0.0, 0.0] * METER);
    let _ = force + arm;
}
