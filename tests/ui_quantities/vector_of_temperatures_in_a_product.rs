//! Three temperatures are three places on a scale and enter no product.

use symplex::quantities::unit::*;

fn main() {
    let (inside, normal) = ([20.0, 21.0, 22.0] * CELSIUS, [1.0, 0.0, 0.0] * METER);
    let _ = inside.dot(&normal);
}
