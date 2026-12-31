//! Where a unit is wanted at run time, a text or a unit is taken.

use symplex::quantities::AnyQuantity;

fn show(force: &AnyQuantity) {
    let _ = force.in_unit(5.0);
}

fn main() {}
