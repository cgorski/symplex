#!/usr/bin/env python3
"""Writes tests/quantities/pint_factors.tsv: the factor of every unit of
`symplex::quantities::unit` to the coherent SI unit, computed by pint in exact
fractions.  tests/quantities/unit_factors.rs compares the library with it.

    pip install pint==0.26.2
    python3 scripts/gen_pint_factors.py > tests/quantities/pint_factors.tsv

This file knows nothing of the table in src/quantities/tables.rs: the left
column is the name of the constant, the second is what a reader of pint's
documentation would write for it.  A new unit needs a line here; the test
fails until it has one.

pint has no symbolic pi, only a decimal of 50 digits.  The units with pi in
their definition are listed with its power; dividing by pint's own decimal
leaves a fraction, which is exact because the decimal cancels.
"""
import sys
from fractions import Fraction as F

import pint

# name, pint's expression, the power of pi, a remark ("differs: ..." where the
# library deliberately has another value than pint).
UNITS = """
METER | meter
KILOMETER | kilometer
CENTIMETER | centimeter
MILLIMETER | millimeter
MICROMETER | micrometer
NANOMETER | nanometer
ANGSTROM | angstrom
FEMTOMETER | femtometer
INCH | inch
FOOT | foot
US_SURVEY_FOOT | survey_foot
YARD | yard
MILE | mile
NAUTICAL_MILE | nautical_mile
FATHOM | 6 * foot | 0 | pint's fathom is 6 US survey feet; the international one is meant
THOU | thou
ASTRONOMICAL_UNIT | astronomical_unit
LIGHT_YEAR | light_year
PARSEC | parsec | 0 | differs: pint takes the tangent of a second of arc; the library has the definition of the IAU of 2015, 648000/pi au
KILOGRAM | kilogram
GRAM | gram
MILLIGRAM | milligram
TONNE | metric_ton
POUND | pound
OUNCE | ounce
SHORT_TON | short_ton
LONG_TON | long_ton
GRAIN | grain
SLUG | slug
UNIFIED_MASS_UNIT | unified_atomic_mass_unit
DALTON | dalton
ELECTRON_MASS | electron_mass
PROTON_MASS | proton_mass
NEUTRON_MASS | neutron_mass
SECOND | second
MILLISECOND | millisecond
MICROSECOND | microsecond
NANOSECOND | nanosecond
MINUTE | minute
HOUR | hour
DAY | day
WEEK | week
JULIAN_YEAR | julian_year
RADIAN | radian
MILLIRADIAN | milliradian
DEGREE | degree | 1
ARCMINUTE | arcminute | 1
ARCSECOND | arcsecond | 1
REVOLUTION | revolution | 1
STERADIAN | steradian
PERCENT | percent
PER_MILLE | permille
PPM | ppm
KNOT | knot
SPEED_OF_LIGHT | speed_of_light
STANDARD_GRAVITY | standard_gravity
NEWTON | newton
KILONEWTON | kilonewton
DYNE | dyne
POUND_FORCE | force_pound
KILOGRAM_FORCE | force_kilogram
JOULE | joule
MILLIJOULE | millijoule
KILOJOULE | kilojoule
WATT_HOUR | watt_hour
KILOWATT_HOUR | kilowatt_hour
CALORIE | calorie
KILOCALORIE | kilocalorie
BTU | Btu_it | 0 | the international-table Btu; pint's british_thermal_unit is the one of ISO, 1055.056 J
ERG | erg
FOOT_POUND | foot_pound
ELECTRONVOLT | electron_volt
MILLIELECTRONVOLT | millielectron_volt
KILOELECTRONVOLT | kiloelectron_volt
MEGAELECTRONVOLT | megaelectron_volt
GIGAELECTRONVOLT | gigaelectron_volt
WATT | watt
MILLIWATT | milliwatt
KILOWATT | kilowatt
MEGAWATT | megawatt
HORSEPOWER | horsepower
METRIC_HORSEPOWER | metric_horsepower
PASCAL | pascal
MILLIPASCAL | millipascal
KILOPASCAL | kilopascal
MEGAPASCAL | megapascal
GIGAPASCAL | gigapascal
BAR | bar
MILLIBAR | millibar
ATMOSPHERE | standard_atmosphere
PSI | pound_force_per_square_inch
TORR | torr
MILLIMETER_OF_MERCURY | millimeter_Hg
CELSIUS | delta_degree_Celsius
FAHRENHEIT | delta_degree_Fahrenheit
KELVIN | kelvin
RANKINE | degree_Rankine
KELVINS | kelvin
CELSIUS_DEGREES | delta_degree_Celsius
FAHRENHEIT_DEGREES | delta_degree_Fahrenheit
AMPERE | ampere
MILLIAMPERE | milliampere
MICROAMPERE | microampere
VOLT | volt
MILLIVOLT | millivolt
NANOVOLT | nanovolt
KILOVOLT | kilovolt
OHM | ohm
KILOOHM | kiloohm
MEGOHM | megaohm | 0 | pint has it under this name only
MILLIOHM | milliohm
COULOMB | coulomb
AMPERE_HOUR | ampere_hour
MILLIAMPERE_HOUR | milliampere_hour
ELEMENTARY_CHARGE | elementary_charge
FARAD | farad
MICROFARAD | microfarad
NANOFARAD | nanofarad
PICOFARAD | picofarad
HENRY | henry
MILLIHENRY | millihenry
MICROHENRY | microhenry
WEBER | weber
TESLA | tesla
GAUSS | tesla / 10000 | 0 | pint's gauss is the unit of the Gaussian system, of another dimension; the SI value is written out
SIEMENS | siemens
HERTZ | 1 / second | 0 | pint has 1 Hz = 1/s as well
KILOHERTZ | 1000 / second
MEGAHERTZ | 1000000 / second
GIGAHERTZ | 1000000000 / second
BPM | beats_per_minute
RPM | revolution / minute | 1
RADIAN_PER_SECOND | radian / second | 0 | pint has no name for it
BECQUEREL | becquerel
CURIE | curie
SQUARE_METER | meter ** 2
CUBIC_METER | meter ** 3
HECTARE | hectare
ACRE | 43560 * foot ** 2 | 0 | pint's acre is made of US survey feet; the international one is meant
BARN | barn
LITER | liter
MILLILITER | milliliter
US_GALLON | gallon
US_QUART | quart
US_PINT | pint
US_FLUID_OUNCE | fluid_ounce
US_TABLESPOON | tablespoon
IMPERIAL_GALLON | imperial_gallon
MOLE | mole
KATAL | katal
CANDELA | candela
LUMEN | lumen
LUX | lux
GRAY | gray
SIEVERT | sievert
PLANCK | planck_constant
REDUCED_PLANCK | dirac_constant | -1
BOLTZMANN | boltzmann_constant
GRAVITATIONAL_CONSTANT | newtonian_constant_of_gravitation
AVOGADRO | avogadro_constant
MOLAR_GAS_CONSTANT | molar_gas_constant
VACUUM_PERMITTIVITY | vacuum_permittivity | 0 | differs: pint computes it from the measured fine-structure constant; CODATA rounds it to 11 digits
VACUUM_PERMEABILITY | vacuum_permeability | 0 | differs: pint computes it from the measured fine-structure constant; CODATA rounds it to 12 digits
"""


def main():
    r = pint.UnitRegistry(non_int_type=F)
    pi = r.Quantity(F(1), "pi").to_base_units().magnitude
    print(f"# Written by scripts/gen_pint_factors.py with pint {pint.__version__}; do not edit.")
    print("# unit\tpint\tnumerator\tdenominator\tpower of pi\tremark")
    bad = 0
    for line in UNITS.strip().splitlines():
        f = [x.strip() for x in line.split("|")] + ["", ""]
        name, expr, power, remark = f[0], f[1], int(f[2] or 0), f[3]
        try:
            q = r.parse_expression(expr)
            q = q if hasattr(q, "to_base_units") else r.Quantity(F(q), "")
            m = q.to_base_units().magnitude
        except Exception as e:  # noqa: BLE001
            print(f"{name}: {expr}: {type(e).__name__}: {e}", file=sys.stderr)
            bad += 1
            continue
        if isinstance(m, float) and remark.startswith("differs"):
            m = F(repr(m))
        if not isinstance(m, (F, int)):
            print(f"{name}: {expr}: not a fraction: {m!r}", file=sys.stderr)
            bad += 1
            continue
        m = F(m) / pi ** power
        print(f"{name}\t{expr}\t{m.numerator}\t{m.denominator}\t{power}\t{remark}")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
