//! `Velocity` without a parameter is the exact one, and needs a context.

use symplex::quantities::Velocity;

fn main() {
    let v = "90 km/h".parse::<Velocity>();
}
