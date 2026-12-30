//! A kind of one's own is checked like the others.

use symplex::quantities::{unit::*, *};

quantity!(pub Wear(WearKind) = Length / Energy);

fn main() {
    let _ = Wear::of(1.0 * METER);
}
