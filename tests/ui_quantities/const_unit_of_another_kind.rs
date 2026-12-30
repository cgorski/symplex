//! km/h declared a unit of length.

use symplex::quantities::{unit::*, *};

const KMH: Unit<kind::Length> = KILOMETER.per(HOUR).named();

fn main() {}
