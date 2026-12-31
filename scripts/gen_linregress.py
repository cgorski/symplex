#!/usr/bin/env python3
"""Write tests/quantities/linregress.tsv: what scipy.stats.linregress says of
200 random tables of measurements in random units.

    python scripts/gen_linregress.py > tests/quantities/linregress.tsv

The numbers are in SI units: the slope and its error times the factors of the
two units, the intercept (at x = 0 in the unit of x) with the zero of the scale
of y.  The factors are exact fractions, by definition of the units.
"""

import random
from fractions import Fraction as F

import scipy
from scipy.stats import linregress

INCH, POUND = F(254, 10000), F(45359237, 10**8) * F(980665, 10**5)
# kind: {unit: (factor, zero of the scale in SI units)}
UNITS = {
    "Time": {"s": (F(1), 0), "ms": (F(1, 1000), 0), "min": (F(60), 0), "h": (F(3600), 0)},
    "Length": {
        "m": (F(1), 0), "mm": (F(1, 1000), 0), "km": (F(1000), 0),
        "in": (INCH, 0), "ft": (12 * INCH, 0),
    },
    "Temperature": {
        "K": (F(1), 0), "°C": (F(1), F(27315, 100)), "°F": (F(5, 9), F(45967, 100) * F(5, 9)),
    },
    "Resistance": {"ohm": (F(1), 0), "kohm": (F(1000), 0)},
    "Force": {"N": (F(1), 0), "kN": (F(1000), 0), "lbf": (POUND, 0)},
    "Volume": {"L": (F(1, 1000), 0), "mL": (F(1, 10**6), 0), "m^3": (F(1), 0)},
    "Pressure": {"Pa": (F(1), 0), "bar": (F(10**5), 0), "psi": (POUND / INCH**2, 0)},
}
PAIRS = [
    ("Time", "Length"), ("Time", "Temperature"), ("Temperature", "Resistance"),
    ("Length", "Force"), ("Volume", "Pressure"),
]


def main():
    rng = random.Random(23)
    print(f"# scipy {scipy.__version__}, scripts/gen_linregress.py")
    print("# kinds\tx\ty\tunit of x\tunit of y\tslope\tslope_error\tat zero\terror at zero\tr\tresidual_error")
    for i in range(200):
        kind_x, kind_y = PAIRS[i % len(PAIRS)]
        unit_x, (fx, _) = rng.choice(sorted(UNITS[kind_x].items()))
        unit_y, (fy, zero_y) = rng.choice(sorted(UNITS[kind_y].items()))
        n = rng.randint(3, 12)
        start, step = rng.choice([0, 0, 10, 300]), 10 ** rng.uniform(-1, 1)
        x = [round(start + step * (k + rng.uniform(-0.3, 0.3)), 3) for k in range(n)]
        rng.shuffle(x)
        a, b = rng.uniform(-50, 50), rng.uniform(-5, 5)
        noise = abs(b) * step * 10 ** rng.uniform(-2, 0.5)
        y = [round(a + b * v + rng.gauss(0, noise), 3) for v in x]
        fit = linregress(x, y)
        left = [w - (fit.intercept + fit.slope * v) for v, w in zip(x, y)]
        residual = (sum(e * e for e in left) / (n - 2)) ** 0.5
        per = float(fy / fx)
        row = [
            fit.slope * per, fit.stderr * per,
            float(F(float(fit.intercept)) * fy + zero_y), fit.intercept_stderr * float(fy),
            fit.rvalue, residual * float(fy),
        ]
        numbers = [" ".join(map(str, x)), " ".join(map(str, y)), unit_x, unit_y]
        print("\t".join([f"{kind_x} {kind_y}", *numbers, *(repr(float(v)) for v in row)]))


main()
