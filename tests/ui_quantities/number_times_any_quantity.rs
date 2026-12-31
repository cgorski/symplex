//! A plain number goes in with `try_scaled`.

use symplex::quantities::AnyQuantity;

fn half(force: &AnyQuantity) {
    let _ = force * 0.5;
    let _ = 0.5 * force;
}

fn main() {}
