//! An exact `AnyQuantity` needs a context.

use symplex::prelude::Ex;
use symplex::quantities::AnyQuantity;

fn main() {
    let q: AnyQuantity<Ex> = "3 kg".parse().unwrap();
}
