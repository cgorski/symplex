//! The arguments of a function in the wrong order.

use symplex::quantities::{Force, Length, Torque, Vector3, unit::*};

fn torque(arm: Vector3<Length<f64>>, load: Vector3<Force<f64>>) -> Vector3<Torque<f64>> {
    Vector3::of(arm.cross(&load))
}

fn main() {
    let _ = torque([0.0, 5.0, 0.0] * NEWTON, [1.0, 0.0, 0.0] * METER);
}
