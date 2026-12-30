//! A name is given by `of`.

use symplex::quantities::{unit::*, *};

fn main() {
    let _: Velocity<f64> = (100.0 * METER / (9.58 * SECOND)).into();
}
