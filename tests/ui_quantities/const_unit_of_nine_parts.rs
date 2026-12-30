//! Nine different units in one product, in a `const`: a compile error with the reason.

use symplex::quantities::{unit::*, *};

const NINE: Unit<kind::Ratio> = PERCENT
    .times(PER_MILLE)
    .times(PPM)
    .times(RADIAN)
    .times(DEGREE)
    .times(ARCMINUTE)
    .times(ARCSECOND)
    .times(REVOLUTION)
    .times(METER)
    .per(FOOT)
    .named();

fn main() {
    let _ = 1.0 * NINE;
}
