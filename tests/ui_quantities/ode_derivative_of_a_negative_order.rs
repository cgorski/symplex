//! A derivative has no negative order.

use symplex::quantities::*;

fn main() {
    let ctx = symplex::prelude::Context::new();
    let zero = Time::zero(&ctx);
    let _ = Initial::<kind::Length, kind::Time>::derivative::<-1>(&zero, &(Length::zero(&ctx) * &zero));
}
