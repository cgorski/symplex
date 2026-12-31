//! `AnyQuantity` without a parameter is the exact one, and needs a context.

use symplex::quantities::AnyQuantity;

fn main() {
    let q: AnyQuantity = "3 kg".parse().unwrap();
}
