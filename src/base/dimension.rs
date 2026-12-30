//! The dimension of a physical quantity as a value.

/// The powers of the seven base quantities, counted in **half steps**: `2`
/// is the first power, `1` the square root, `-4` the inverse square.
///
/// The order is length, mass, time, electric current, temperature, amount of
/// substance, luminous intensity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DimValue(pub [i8; 7]);
