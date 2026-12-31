//! A lever arm times a force is a torque and no force.

use symplex::quantities::{Force, Vector3, unit::*};

fn main() {
    let (arm, load) = ([1.0, 0.0, 0.0] * METER, [0.0, 5.0, 0.0] * NEWTON);
    let _ = Vector3::<Force<f64>>::of(arm.cross(&load));
}
