//! 20 °C are 293.15 kelvin above zero, and never "293.15 °C".

use symplex::prelude::*;
use symplex::quantities::unit::*;

fn main() {
    let ctx = Context::new();
    let _ = (ctx.int(20) * CELSIUS).absolute().show(CELSIUS_DEGREES, 5);
}
