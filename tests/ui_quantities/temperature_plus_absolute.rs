//! A place plus what another one is above zero: 586 K would be no temperature.

use symplex::quantities::unit::*;

fn main() {
    let (a, b) = (20.0 * CELSIUS, 20.0 * CELSIUS);
    let _ = a + b.absolute();
}
