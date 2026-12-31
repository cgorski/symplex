//! The two tables of the library: the kinds and the units.  Everything that
//! knows a kind or a factor reads it from here.

use super::any::AnyUnit;
use super::dim::Dim;
use super::exponent::*;
use super::kinds::{Point, QuantityKind, class};
use super::quantity::Quantity;
use super::units::{Part, Unit};
use crate::api::expr::Ex;
use crate::base::dimension::DimValue;

/// A row of the table of kinds.
pub struct KindInfo {
    /// `"Force"`
    pub name: &'static str,
    /// Its dimension.
    pub dim: DimValue,
    /// The coherent SI unit: symbols with their powers in half steps; empty
    /// if it has no special name.
    pub unit: &'static [(&'static str, i8)],
    /// Does its dimension leave a choice (rad/s or Hz)?  An unnamed product is
    /// not taken for it.
    pub is_choice: bool,
}

/// A row of the table of units.
pub struct UnitInfo {
    /// `"KILOMETER"`
    pub name: &'static str,
    /// The name of its kind, `"Length"`.
    pub kind: &'static str,
    /// Its dimension.
    pub dim: DimValue,
    /// Symbol and factor.
    pub part: Part,
    /// The unit itself, with its zero and its kind.
    pub any: fn() -> AnyUnit,
}

/// One row per kind: the class, the name, the powers of length, mass, time,
/// current, temperature, amount and luminous intensity, and the special name
/// of the unit with its powers in half steps (empty: from the dimension).
///
/// A new kind can change how an unnamed product prints: a special unit is
/// used only while exactly one kind has the dimension.
macro_rules! kinds {
    ($($(#[$doc:meta])* $class:ident $(($Difference:ident, $AboveZero:ident))? $Name:ident [$($e:ident)*] [$($u:expr),*];)*) => {
        /// The kinds: the labels `K` of [`Quantity<K, V>`](crate::quantities::Quantity).
        ///
        /// Each has an alias of the same name one level up:
        /// [`Force`](crate::quantities::Force) is `Quantity<kind::Force>`.  The labels are for
        /// types that name a kind, `Unit<kind::Force>`.
        pub mod kind {
            use super::*;
            $(
                #[doc = concat!("The kind of a [`", stringify!($Name), "`](crate::quantities::", stringify!($Name), ").")]
                pub struct $Name;
                impl QuantityKind for $Name {
                    type Dim = Dim<$($e),*>;
                    type Class = kinds!(@class $class);
                    const NAME: &'static str = stringify!($Name);
                    const UNIT: &'static [(&'static str, i8)] = &[$($u),*];
                }
                $(
                    impl Point for $Name {
                        type Difference = $Difference;
                        type AboveZero = $AboveZero;
                    }
                )?
            )*
        }
        /// The aliases, `Force` for `Quantity<kind::Force>`.
        pub mod names {
            use super::{Ex, Quantity, kind};
            $(
                $(#[$doc])*
                pub type $Name<V = Ex> = Quantity<kind::$Name, V>;
            )*
        }
        /// Every kind of the library.
        pub static KINDS: &[KindInfo] = &[$(
            KindInfo {
                name: stringify!($Name),
                dim: <kind::$Name as QuantityKind>::DIM,
                unit: <kind::$Name as QuantityKind>::UNIT,
                is_choice: kinds!(@choice $class),
            }
        ),*];
    };
    (@class plain) => { class::Plain };
    (@class twin) => { class::Twin };
    (@class point) => { class::Absolute };
    (@choice twin) => { true };
    (@choice $other:ident) => { false };
}

kinds! {
    /// A pure number: a ratio of two quantities of one kind.
    plain Ratio [Z0 Z0 Z0 Z0 Z0 Z0 Z0] [];
    /// A plane angle, in radians.
    plain Angle [Z0 Z0 Z0 Z0 Z0 Z0 Z0] [("rad", 2)];
    /// A solid angle, in steradians.
    plain SolidAngle [Z0 Z0 Z0 Z0 Z0 Z0 Z0] [("sr", 2)];
    /// A length.
    plain Length [P1 Z0 Z0 Z0 Z0 Z0 Z0] [];
    /// A mass.
    plain Mass [Z0 P1 Z0 Z0 Z0 Z0 Z0] [];
    /// A duration.
    plain Time [Z0 Z0 P1 Z0 Z0 Z0 Z0] [];
    /// An electric current.
    plain Current [Z0 Z0 Z0 P1 Z0 Z0 Z0] [];
    /// A difference of two temperatures: a kelvin here is a step, not a place on the scale.
    plain TemperatureDifference [Z0 Z0 Z0 Z0 P1 Z0 Z0] [];
    /// A place on the absolute temperature scale.  Two of them have a difference and no sum.
    point(TemperatureDifference, ThermodynamicTemperature) Temperature [Z0 Z0 Z0 Z0 P1 Z0 Z0] [];
    /// A temperature as the kelvin above absolute zero, the `T` of the gas law and of radiation: what
    /// [`absolute`](crate::quantities::Quantity::absolute) gives, for products and powers.  It is read in °C as a
    /// [`Temperature`], made by [`above_zero`](crate::quantities::Quantity::above_zero).
    plain ThermodynamicTemperature [Z0 Z0 Z0 Z0 P1 Z0 Z0] [];
    /// An amount of substance.
    plain Amount [Z0 Z0 Z0 Z0 Z0 P1 Z0] [];
    /// A luminous intensity.
    plain LuminousIntensity [Z0 Z0 Z0 Z0 Z0 Z0 P1] [];
    /// A luminous flux, in lumens.
    plain LuminousFlux [Z0 Z0 Z0 Z0 Z0 Z0 P1] [("lm", 2)];
    /// An area.
    plain Area [P2 Z0 Z0 Z0 Z0 Z0 Z0] [];
    /// A volume.
    plain Volume [P3 Z0 Z0 Z0 Z0 Z0 Z0] [];
    /// A wavenumber: waves, or radians, per length.
    plain Wavenumber [N1 Z0 Z0 Z0 Z0 Z0 Z0] [];
    /// A velocity.
    plain Velocity [P1 Z0 N1 Z0 Z0 Z0 Z0] [];
    /// An acceleration.
    plain Acceleration [P1 Z0 N2 Z0 Z0 Z0 Z0] [];
    /// The rate of change of an acceleration.
    plain Jerk [P1 Z0 N3 Z0 Z0 Z0 Z0] [];
    /// An angular velocity, in radians per second.  Differs from a [`Frequency`] by the factor 2π.
    twin AngularVelocity [Z0 Z0 N1 Z0 Z0 Z0 Z0] [("rad", 2), ("s", -2)];
    /// A frequency: cycles per second.  Differs from an [`AngularVelocity`] by the factor 2π.
    twin Frequency [Z0 Z0 N1 Z0 Z0 Z0 Z0] [("Hz", 2)];
    /// The activity of a radioactive source: decays per second.
    twin Activity [Z0 Z0 N1 Z0 Z0 Z0 Z0] [("Bq", 2)];
    /// An angular acceleration, in radians per second squared.
    twin AngularAcceleration [Z0 Z0 N2 Z0 Z0 Z0 Z0] [("rad", 2), ("s", -4)];
    /// A force.
    plain Force [P1 P1 N2 Z0 Z0 Z0 Z0] [("N", 2)];
    /// An energy, a work or a heat.
    plain Energy [P2 P1 N2 Z0 Z0 Z0 Z0] [("J", 2)];
    /// A torque: a force times a lever arm.  Not an [`Energy`], although the dimensions agree.
    plain Torque [P2 P1 N2 Z0 Z0 Z0 Z0] [("N", 2), ("m", 2)];
    /// A power.
    plain Power [P2 P1 N3 Z0 Z0 Z0 Z0] [("W", 2)];
    /// A pressure difference, a mechanical stress or an elastic modulus.
    plain Pressure [N1 P1 N2 Z0 Z0 Z0 Z0] [("Pa", 2)];
    /// A pressure above the vacuum.  Two of them have a difference and no sum.
    point(Pressure, Pressure) AbsolutePressure [N1 P1 N2 Z0 Z0 Z0 Z0] [("Pa", 2)];
    /// An energy per volume.
    plain EnergyDensity [N1 P1 N2 Z0 Z0 Z0 Z0] [("J", 2), ("m", -6)];
    /// The stiffness of a spring: force per length.
    plain Stiffness [Z0 P1 N2 Z0 Z0 Z0 Z0] [("N", 2), ("m", -2)];
    /// A surface tension: force per length.
    plain SurfaceTension [Z0 P1 N2 Z0 Z0 Z0 Z0] [("N", 2), ("m", -2)];
    /// A viscous damping coefficient: force per velocity.
    plain Damping [Z0 P1 N1 Z0 Z0 Z0 Z0] [];
    /// A mass flow rate.
    plain MassFlow [Z0 P1 N1 Z0 Z0 Z0 Z0] [];
    /// A volume flow rate.
    plain VolumeFlow [P3 Z0 N1 Z0 Z0 Z0 Z0] [];
    /// A momentum.
    plain Momentum [P1 P1 N1 Z0 Z0 Z0 Z0] [];
    /// An angular momentum.
    plain AngularMomentum [P2 P1 N1 Z0 Z0 Z0 Z0] [("J", 2), ("s", 2)];
    /// An action: energy times time, the kind of Planck's constant.
    plain Action [P2 P1 N1 Z0 Z0 Z0 Z0] [("J", 2), ("s", 2)];
    /// A moment of inertia.
    plain MomentOfInertia [P2 P1 Z0 Z0 Z0 Z0 Z0] [];
    /// A mass per volume.
    plain Density [N3 P1 Z0 Z0 Z0 Z0 Z0] [];
    /// A volume per mass.
    plain SpecificVolume [P3 N1 Z0 Z0 Z0 Z0 Z0] [];
    /// A dynamic viscosity.
    plain DynamicViscosity [N1 P1 N1 Z0 Z0 Z0 Z0] [("Pa", 2), ("s", 2)];
    /// A kinematic viscosity: dynamic viscosity per density.
    plain KinematicViscosity [P2 Z0 N1 Z0 Z0 Z0 Z0] [];
    /// A diffusion coefficient or a thermal diffusivity.
    plain Diffusivity [P2 Z0 N1 Z0 Z0 Z0 Z0] [];
    /// An electric charge.
    plain Charge [Z0 Z0 P1 P1 Z0 Z0 Z0] [("C", 2)];
    /// A voltage.
    plain Voltage [P2 P1 N3 N1 Z0 Z0 Z0] [("V", 2)];
    /// An electric resistance, or the magnitude of an impedance.
    plain Resistance [P2 P1 N3 N2 Z0 Z0 Z0] [("Ω", 2)];
    /// An electric conductance.
    plain Conductance [N2 N1 P3 P2 Z0 Z0 Z0] [("S", 2)];
    /// A capacitance.
    plain Capacitance [N2 N1 P4 P2 Z0 Z0 Z0] [("F", 2)];
    /// An inductance.
    plain Inductance [P2 P1 N2 N2 Z0 Z0 Z0] [("H", 2)];
    /// A magnetic flux.
    plain MagneticFlux [P2 P1 N2 N1 Z0 Z0 Z0] [("Wb", 2)];
    /// A magnetic flux density, the field `B`.
    plain MagneticFluxDensity [Z0 P1 N2 N1 Z0 Z0 Z0] [("T", 2)];
    /// An electric field strength.
    plain ElectricField [P1 P1 N3 N1 Z0 Z0 Z0] [("V", 2), ("m", -2)];
    /// An electric resistivity.
    plain Resistivity [P3 P1 N3 N2 Z0 Z0 Z0] [("Ω", 2), ("m", 2)];
    /// A permittivity.
    plain Permittivity [N3 N1 P4 P2 Z0 Z0 Z0] [("F", 2), ("m", -2)];
    /// A magnetic permeability.
    plain Permeability [P1 P1 N2 N2 Z0 Z0 Z0] [("H", 2), ("m", -2)];
    /// A heat capacity.
    plain HeatCapacity [P2 P1 N2 Z0 N1 Z0 Z0] [("J", 2), ("K", -2)];
    /// An entropy.
    plain Entropy [P2 P1 N2 Z0 N1 Z0 Z0] [("J", 2), ("K", -2)];
    /// A heat capacity per mass.
    plain SpecificHeatCapacity [P2 Z0 N2 Z0 N1 Z0 Z0] [("J", 2), ("kg", -2), ("K", -2)];
    /// A thermal conductivity.
    plain ThermalConductivity [P1 P1 N3 Z0 N1 Z0 Z0] [("W", 2), ("m", -2), ("K", -2)];
    /// A heat transfer coefficient.
    plain HeatTransferCoefficient [Z0 P1 N3 Z0 N1 Z0 Z0] [("W", 2), ("m", -4), ("K", -2)];
    /// A power per area: a heat flux, sunshine, the intensity of a wave.
    plain HeatFlux [Z0 P1 N3 Z0 Z0 Z0 Z0] [("W", 2), ("m", -4)];
    /// A mass per amount of substance.
    plain MolarMass [Z0 P1 Z0 Z0 Z0 N1 Z0] [];
    /// An amount of substance per volume.
    plain Concentration [N3 Z0 Z0 Z0 Z0 P1 Z0] [];
    /// A catalytic activity.  An unnamed mol/s is printed as such: it can be a [`MolarFlow`].
    plain CatalyticActivity [Z0 Z0 N1 Z0 Z0 P1 Z0] [("kat", 2)];
    /// A molar flow rate.
    plain MolarFlow [Z0 Z0 N1 Z0 Z0 P1 Z0] [];
    /// An illuminance: light that falls on an area.  An unnamed cd/m² is printed as such: it can be a [`Luminance`].
    plain Illuminance [N2 Z0 Z0 Z0 Z0 Z0 P1] [("lx", 2)];
    /// A luminance: light that an area sends in a direction, in cd/m².
    plain Luminance [N2 Z0 Z0 Z0 Z0 Z0 P1] [];
    /// An energy per mass.
    plain SpecificEnergy [P2 Z0 N2 Z0 Z0 Z0 Z0] [("J", 2), ("kg", -2)];
    /// An absorbed dose of radiation.  Not a [`DoseEquivalent`], although the dimensions agree.
    twin AbsorbedDose [P2 Z0 N2 Z0 Z0 Z0 Z0] [("Gy", 2)];
    /// An equivalent dose of radiation: an absorbed dose weighted by its effect.
    twin DoseEquivalent [P2 Z0 N2 Z0 Z0 Z0 Z0] [("Sv", 2)];
    /// A fracture toughness: stress times the root of a length, MPa·√m.
    plain FractureToughness [N1_2 P1 N2 Z0 Z0 Z0 Z0] [("Pa", 2), ("m", 1)];
    /// A noise density: voltage per root of a frequency, V/√Hz.
    plain VoltageNoise [P2 P1 N5_2 N1 Z0 Z0 Z0] [("V", 2), ("Hz", -1)];
}

/// Dimensions of constants that are no kind.
mod dim {
    use super::*;
    pub type Gravitation = Dim<P3, N1, N2, Z0, Z0, Z0, Z0>;
    pub type PerAmount = Dim<Z0, Z0, Z0, Z0, Z0, N1, Z0>;
    pub type PerAmountKelvin = Dim<P2, P1, N2, Z0, N1, N1, Z0>;
}

/// One row per unit: the name, the kind, the symbol, and the factor to the
/// coherent SI unit as `num/den`, a power of ten `e`, a power of π `pi`, for
/// a scale `+` its zero in SI units, and for a measured constant its value
/// with the uncertainty of the last digits.  A doc comment above a row starts
/// with an empty line and follows the generated one.
///
/// No symbol may stand for two factors (a test checks it).  A unit whose
/// symbol would be a formula is a product and stands apart: as a part of its
/// own, the square of a `rad/s` would read `rad/s²`.
macro_rules! units {
    (products { $($(#[$about:meta])* $Product:ident $PK:ident = $product:expr;)* }
     $($(#[$more:meta])* $Name:ident $K:ident $(:: $Dim:ident)? $sym:literal $num:literal/$den:literal $(e $ten:literal)? $(pi $pi:literal)? $(+ $zero:literal/$zero_den:literal)? $(measured $value:literal)?;)*) => {
        /// The units: `x * KILOMETER` makes a quantity, `q.in_unit(KILOMETER)` reads one.
        ///
        /// Exact definitions, except for the constants that are marked as measured
        /// ([`Unit::is_exact`](crate::quantities::Unit::is_exact)).  More come with products
        /// (`KILOMETER / HOUR`) and with [`Unit::new`](crate::quantities::Unit::new).
        pub mod unit {
            use super::*;
            $(
                #[doc = concat!("A unit of [`", stringify!($PK), "`](crate::quantities::", stringify!($PK), "), as a product: `", stringify!($product), "`.")]
                $(#[$about])*
                pub const $Product: Unit<kind::$PK> = $product;
            )*
            $(
                #[doc = concat!("`", $sym, "`", units!(@doc $K $(:: $Dim)?), ".")]
                $(#[$more])*
                $(#[doc = concat!("\n\n**Measured**, not a definition: ", $value, " (CODATA 2022).")])?
                pub const $Name: Unit<units!(@kind $K $(:: $Dim)?)> =
                    Unit::with_factor($sym, $num, $den, 0 $(+ $ten)?, 0 $(+ $pi)?)
                        $(.with_zero_at($zero, $zero_den))?
                        $(.measured_as($value))?;
            )*
        }
        /// Every unit of the library.
        pub static UNITS: &[UnitInfo] = &[$(
            UnitInfo {
                name: stringify!($Name),
                kind: units!(@name $K $(:: $Dim)?),
                dim: <units!(@kind $K $(:: $Dim)?) as QuantityKind>::DIM,
                part: Part {
                    sym: $sym,
                    num: $num,
                    den: $den,
                    ten: 0 $(+ $ten)?,
                    pi: 0 $(+ $pi)?,
                    halves: 2,
                    measured: units!(@measured $($value)?),
                    prefix: 0,
                },
                any: || AnyUnit::from(unit::$Name),
            }
        ),*];
    };
    (@kind $K:ident) => { kind::$K };
    (@kind $dim:ident :: $Dim:ident) => { $dim::$Dim };
    (@name $K:ident) => { stringify!($K) };
    (@name $dim:ident :: $Dim:ident) => { "" };
    (@doc $K:ident) => { concat!(", a unit of [`", stringify!($K), "`](crate::quantities::", stringify!($K), ")") };
    (@doc $dim:ident :: $Dim:ident) => { ", a constant whose dimension has no name" };
    (@measured) => { false };
    (@measured $value:literal) => { true };
}

units! {
    products {
        SQUARE_METER Area = METER.pow::<2>().named();
        CUBIC_METER Volume = METER.pow::<3>().named();
        RADIAN_PER_SECOND AngularVelocity = RADIAN.per(SECOND).choose();
        /// The unit of a pure number, where a unit is asked for:
        /// `Column::new("count", ONE, numbers)`.  It is written as nothing.
        ONE Ratio = METER.per(METER).named();
    }
    // Length
    METER Length "m" 1/1;
    KILOMETER Length "km" 1/1 e 3;
    CENTIMETER Length "cm" 1/1 e -2;
    MILLIMETER Length "mm" 1/1 e -3;
    MICROMETER Length "µm" 1/1 e -6;
    NANOMETER Length "nm" 1/1 e -9;
    ANGSTROM Length "Å" 1/1 e -10;
    FEMTOMETER Length "fm" 1/1 e -15;
    INCH Length "in" 127/5000;
    FOOT Length "ft" 381/1250;
    US_SURVEY_FOOT Length "ftUS" 1200/3937;
    YARD Length "yd" 1143/1250;
    MILE Length "mi" 201168/125;
    NAUTICAL_MILE Length "nmi" 1852/1;
    FATHOM Length "ftm" 1143/625;
    THOU Length "thou" 127/5 e -6;
    ASTRONOMICAL_UNIT Length "au" 149597870700/1;
    LIGHT_YEAR Length "ly" 94607304725808/1 e 2;
    PARSEC Length "pc" 969394202136/1 e 5 pi -1;
    // Mass
    KILOGRAM Mass "kg" 1/1;
    GRAM Mass "g" 1/1 e -3;
    MILLIGRAM Mass "mg" 1/1 e -6;
    TONNE Mass "t" 1/1 e 3;
    POUND Mass "lb" 45359237/1 e -8;
    OUNCE Mass "oz" 45359237/16 e -8;
    SHORT_TON Mass "short_ton" 45359237/50000;
    LONG_TON Mass "long_ton" 317514659/312500;
    // Not "gr": on many packages that is a gram.
    GRAIN Mass "grain" 6479891/1 e -11;
    SLUG Mass "slug" 8896443230521/6096 e -8;
    UNIFIED_MASS_UNIT Mass "u" 166053906892/1 e -38 measured "1.660 539 068 92(52)·10⁻²⁷ kg";
    ///
    /// The unified mass unit under the name that chemists use, for `kDa`.
    DALTON Mass "Da" 166053906892/1 e -38 measured "1.660 539 068 92(52)·10⁻²⁷ kg";
    ELECTRON_MASS Mass "m_e" 91093837139/1 e -41 measured "9.109 383 7139(28)·10⁻³¹ kg";
    PROTON_MASS Mass "m_p" 167262192595/1 e -38 measured "1.672 621 925 95(52)·10⁻²⁷ kg";
    NEUTRON_MASS Mass "m_n" 167492750056/1 e -38 measured "1.674 927 500 56(85)·10⁻²⁷ kg";
    // Time
    SECOND Time "s" 1/1;
    MILLISECOND Time "ms" 1/1 e -3;
    MICROSECOND Time "µs" 1/1 e -6;
    NANOSECOND Time "ns" 1/1 e -9;
    MINUTE Time "min" 60/1;
    HOUR Time "h" 3600/1;
    DAY Time "d" 86400/1;
    WEEK Time "wk" 604800/1;
    JULIAN_YEAR Time "a" 31557600/1;
    // Angles and ratios
    RADIAN Angle "rad" 1/1;
    MILLIRADIAN Angle "mrad" 1/1 e -3;
    DEGREE Angle "°" 1/180 pi 1;
    ARCMINUTE Angle "′" 1/10800 pi 1;
    ARCSECOND Angle "″" 1/648000 pi 1;
    ///
    /// **An angle, 2π, and not the number 1.**  `3000.0 * (REVOLUTION /
    /// MINUTE)` counts radians: as `Frequency::cycles(…)` it is 314 Hz.  Right
    /// are `(3000.0 * RPM).to_frequency()` and `Frequency::cycles(3000.0 / (1.0
    /// * MINUTE))`, 50 Hz.
    REVOLUTION Angle "rev" 2/1 pi 1;
    STERADIAN SolidAngle "sr" 1/1;
    PERCENT Ratio "%" 1/100;
    PER_MILLE Ratio "‰" 1/1000;
    PPM Ratio "ppm" 1/1 e -6;
    // Motion
    KNOT Velocity "kn" 463/900;
    SPEED_OF_LIGHT Velocity "c" 299792458/1;
    STANDARD_GRAVITY Acceleration "g₀" 980665/1 e -5;
    // Force
    NEWTON Force "N" 1/1;
    KILONEWTON Force "kN" 1/1 e 3;
    DYNE Force "dyn" 1/1 e -5;
    POUND_FORCE Force "lbf" 8896443230521/2 e -12;
    KILOGRAM_FORCE Force "kgf" 980665/1 e -5;
    // Energy
    JOULE Energy "J" 1/1;
    MILLIJOULE Energy "mJ" 1/1 e -3;
    KILOJOULE Energy "kJ" 1/1 e 3;
    WATT_HOUR Energy "Wh" 3600/1;
    KILOWATT_HOUR Energy "kWh" 36/1 e 5;
    CALORIE Energy "cal_th" 4184/1000;
    KILOCALORIE Energy "kcal_th" 4184/1;
    ///
    /// The one of the International Steam Table, 1055.055 852 62 J.  ISO 80000
    /// rounds it to 1055.056 J.
    BTU Energy "Btu" 52752792631/5 e -7;
    ERG Energy "erg" 1/1 e -7;
    FOOT_POUND Energy "ft_lbf" 3389544870828501/25 e -14;
    ELECTRONVOLT Energy "eV" 1602176634/1 e -28;
    MILLIELECTRONVOLT Energy "meV" 1602176634/1 e -31;
    KILOELECTRONVOLT Energy "keV" 1602176634/1 e -25;
    MEGAELECTRONVOLT Energy "MeV" 1602176634/1 e -22;
    GIGAELECTRONVOLT Energy "GeV" 1602176634/1 e -19;
    // Power
    WATT Power "W" 1/1;
    MILLIWATT Power "mW" 1/1 e -3;
    KILOWATT Power "kW" 1/1 e 3;
    MEGAWATT Power "MW" 1/1 e 6;
    HORSEPOWER Power "hp" 37284993579113511/5 e -13;
    METRIC_HORSEPOWER Power "PS" 588399/800;
    // Pressure
    PASCAL Pressure "Pa" 1/1;
    MILLIPASCAL Pressure "mPa" 1/1 e -3;
    KILOPASCAL Pressure "kPa" 1/1 e 3;
    MEGAPASCAL Pressure "MPa" 1/1 e 6;
    GIGAPASCAL Pressure "GPa" 1/1 e 9;
    BAR Pressure "bar" 1/1 e 5;
    MILLIBAR Pressure "mbar" 1/1 e 2;
    ATMOSPHERE Pressure "atm" 101325/1;
    PSI Pressure "psi" 8896443230521/129032 e -4;
    TORR Pressure "Torr" 20265/152;
    ///
    /// The conventional one, 133.322 387 415 Pa, of blood pressure: larger than
    /// a torr by a seventh of a millionth.
    MILLIMETER_OF_MERCURY Pressure "mmHg" 133322387415/1 e -9;
    // Temperature
    CELSIUS Temperature "°C" 1/1 + 27315/100;
    FAHRENHEIT Temperature "°F" 5/9 + 45967/180;
    KELVIN Temperature "K" 1/1;
    ///
    /// A place on the scale that begins at absolute zero and has the degrees
    /// of Fahrenheit: 0 °F are 459.67 °R.  A difference is measured in
    /// [`FAHRENHEIT_DEGREES`].
    RANKINE Temperature "°R" 5/9;
    KELVINS TemperatureDifference "K" 1/1;
    CELSIUS_DEGREES TemperatureDifference "°C" 1/1;
    FAHRENHEIT_DEGREES TemperatureDifference "°F" 5/9;
    // Electricity and magnetism
    AMPERE Current "A" 1/1;
    MILLIAMPERE Current "mA" 1/1 e -3;
    MICROAMPERE Current "µA" 1/1 e -6;
    VOLT Voltage "V" 1/1;
    MILLIVOLT Voltage "mV" 1/1 e -3;
    NANOVOLT Voltage "nV" 1/1 e -9;
    KILOVOLT Voltage "kV" 1/1 e 3;
    OHM Resistance "Ω" 1/1;
    KILOOHM Resistance "kΩ" 1/1 e 3;
    MEGOHM Resistance "MΩ" 1/1 e 6;
    MILLIOHM Resistance "mΩ" 1/1 e -3;
    COULOMB Charge "C" 1/1;
    AMPERE_HOUR Charge "Ah" 3600/1;
    MILLIAMPERE_HOUR Charge "mAh" 36/1 e -1;
    ELEMENTARY_CHARGE Charge "e" 1602176634/1 e -28;
    FARAD Capacitance "F" 1/1;
    MICROFARAD Capacitance "µF" 1/1 e -6;
    NANOFARAD Capacitance "nF" 1/1 e -9;
    PICOFARAD Capacitance "pF" 1/1 e -12;
    HENRY Inductance "H" 1/1;
    MILLIHENRY Inductance "mH" 1/1 e -3;
    MICROHENRY Inductance "µH" 1/1 e -6;
    WEBER MagneticFlux "Wb" 1/1;
    TESLA MagneticFluxDensity "T" 1/1;
    GAUSS MagneticFluxDensity "Gs" 1/1 e -4;
    SIEMENS Conductance "S" 1/1;
    // Per second
    ///
    /// **Turns per second, and a product does not know it any more.**  In
    /// `(f * t).sin()`, `Power::of(f * torque)` and `Velocity::of(f * radius)`
    /// a frequency compiles and is wrong by 2π.  Right is
    /// `f.to_angular_velocity()` in the place of `f`.
    HERTZ Frequency "Hz" 1/1;
    KILOHERTZ Frequency "kHz" 1/1 e 3;
    MEGAHERTZ Frequency "MHz" 1/1 e 6;
    GIGAHERTZ Frequency "GHz" 1/1 e 9;
    ///
    /// Beats per minute, of a heart or in music.
    BPM Frequency "bpm" 1/60;
    RPM AngularVelocity "rpm" 1/30 pi 1;
    BECQUEREL Activity "Bq" 1/1;
    CURIE Activity "Ci" 37/1 e 9;
    // Area and volume
    HECTARE Area "ha" 1/1 e 4;
    ACRE Area "acre" 316160658/78125;
    BARN Area "b" 1/1 e -28;
    LITER Volume "L" 1/1 e -3;
    MILLILITER Volume "mL" 1/1 e -6;
    US_GALLON Volume "gal_US" 473176473/125 e -9;
    US_QUART Volume "qt_US" 473176473/5 e -11;
    US_PINT Volume "pt_US" 473176473/1 e -12;
    US_FLUID_OUNCE Volume "floz_US" 473176473/16 e -12;
    US_TABLESPOON Volume "tbsp_US" 473176473/32 e -12;
    IMPERIAL_GALLON Volume "gal_imp" 454609/1 e -8;
    // Amount, light, radiation
    MOLE Amount "mol" 1/1;
    KATAL CatalyticActivity "kat" 1/1;
    CANDELA LuminousIntensity "cd" 1/1;
    LUMEN LuminousFlux "lm" 1/1;
    LUX Illuminance "lx" 1/1;
    GRAY AbsorbedDose "Gy" 1/1;
    SIEVERT DoseEquivalent "Sv" 1/1;
    // Constants of nature (CODATA 2022)
    PLANCK Action "ℎ" 662607015/1 e -42;
    REDUCED_PLANCK Action "ħ" 662607015/2 e -42 pi -1;
    BOLTZMANN HeatCapacity "k_B" 1380649/1 e -29;
    GRAVITATIONAL_CONSTANT dim::Gravitation "G_N" 667430/1 e -16 measured "6.674 30(15)·10⁻¹¹ m³/(kg·s²)";
    AVOGADRO dim::PerAmount "N_A" 602214076/1 e 15;
    MOLAR_GAS_CONSTANT dim::PerAmountKelvin "R" 831446261815324/1 e -14;
    VACUUM_PERMITTIVITY Permittivity "ε₀" 88541878188/1 e -22 measured "8.854 187 8188(14)·10⁻¹² F/m";
    VACUUM_PERMEABILITY Permeability "μ₀" 125663706127/1 e -17 measured "1.256 637 061 27(20)·10⁻⁶ H/m";
}
