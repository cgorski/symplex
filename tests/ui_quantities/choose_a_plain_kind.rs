//! `choose` is for the kinds that leave a choice.

use symplex::quantities::{unit::*, *};

fn main() {
    let _ = Energy::choose(1.0 * NEWTON * (1.0 * METER));
}
