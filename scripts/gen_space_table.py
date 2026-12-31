#!/usr/bin/env python3
"""The answers that `tests/quantities/space.rs` compares with: vectors and matrices of quantities.

    python3 scripts/gen_space_table.py > tests/quantities/space.tsv
    python3 scripts/gen_space_table.py 2000 200 500 7 > large.tsv     # vectors, formulas, matrices, seed

Needs numpy, mpmath and SymPy.  One case per line, separated by tabs:

vector    a, b, then numpy's cross, sum(a*b), norm(a); then the angle at 60 digits (mpmath)
cross     a, b, a x b, a . b                as formulas in x, y, z (SymPy)
jacobian  f, the derivatives row by row     (SymPy)
<matrix>  the operands, and `refused` or the answer

The matrices have a calculator of their own, which works from the definitions and not from the rule of the
library (a dimension for each row and each column): every sum that an operation writes down is formed, and all its
terms must have one dimension.  A dimension is seven powers in half steps; a number is an exact fraction.
"""
import itertools
import random
import sys
from fractions import Fraction

import mpmath
import numpy
import sympy

# ---- vectors ---------------------------------------------------------------------------------------------------


def vector_case(i, rng):
    def component(size):
        return rng.choice([0.0, 1, 1, 1, 1]) * rng.uniform(-10, 10) * 10.0**size

    size_a, size_b = rng.uniform(-150, 150), rng.uniform(-150, 150)
    if i % 3:  # sizes of every day
        size_a, size_b = rng.uniform(-6, 6), rng.uniform(-6, 6)
    a, b = [component(size_a) for _ in range(3)], [component(size_b) for _ in range(3)]
    if i % 5 == 0:  # nearly parallel, or nearly opposite
        s = rng.choice([-1, 1]) * 10.0 ** rng.uniform(-3, 3)
        b = [x * s * (1 + rng.uniform(-1, 1) * 10.0 ** rng.uniform(-14, -2)) for x in a]
    if not any(a) or not any(b):
        return vector_case(i, rng)
    with numpy.errstate(all="ignore"):
        cross, norm = numpy.cross(a, b), numpy.linalg.norm(a)
        dot = numpy.sum(numpy.array(a) * numpy.array(b))
    p, q = [mpmath.mpf(x) for x in a], [mpmath.mpf(x) for x in b]
    exact = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
    angle = mpmath.atan2(mpmath.sqrt(sum(x * x for x in exact)), sum(x * y for x, y in zip(p, q)))
    show = lambda v: ";".join(repr(float(x)) for x in v)
    return ["vector", show(a), show(b), show(cross), repr(float(dot)), repr(float(norm)), repr(float(angle))]


# ---- formulas --------------------------------------------------------------------------------------------------

XYZ = sympy.symbols("x y z", real=True)


def formula(rng):
    def term():
        x, y, z = XYZ
        e = sympy.Integer(rng.randint(-5, 5))
        for v in XYZ:
            e *= v ** rng.choice([0, 0, 1, 2])
        functions = [sympy.sin(x), sympy.cos(y), sympy.exp(z), sympy.sqrt(x**2 + 1), 1 / (y**2 + 2)]
        return e * rng.choice([1, 1, 1, *functions])

    return sum((term() for _ in range(rng.randint(0, 2))), sympy.Integer(0))


def formula_case(i, rng):
    show = lambda v: ";".join(str(e).replace("**", "^") for e in v)
    a = sympy.Matrix([formula(rng) for _ in range(3)])
    if i % 2:
        return ["jacobian", show(a), show(list(a.jacobian(XYZ)))]
    b = sympy.Matrix([formula(rng) for _ in range(3)])
    return ["cross", show(a), show(b), show(a.cross(b)), show([a.dot(b)])]


# ---- matrices --------------------------------------------------------------------------------------------------


class Refused(Exception):
    pass


def mul(a, b):
    return (a[0] * b[0], tuple(x + y for x, y in zip(a[1], b[1])))


def inverse(d):
    return tuple(-x for x in d)


def add(terms):
    """The sum of quantities: they must have one dimension."""
    terms = list(terms)
    if len({d for _, d in terms}) != 1:
        raise Refused
    return (sum(v for v, _ in terms), terms[0][1])


def is_matrix(m):
    """Can it be applied to a column at all?  Is there an `x` for which every row is a sum of one dimension?"""
    x = [inverse(d) for _, d in m[0]]
    for row in m:
        add(mul(e, (1, d)) for e, d in zip(row, x))


def product(a, b):
    if len(a[0]) != len(b):
        raise Refused
    return [[add(mul(row[k], b[k][j]) for k in range(len(b))) for j in range(len(b[0]))] for row in a]


def determinant(a):
    n = len(a)
    if n != len(a[0]):
        raise Refused
    terms = []
    for p in itertools.permutations(range(n)):
        sign = (-1) ** sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
        t = (Fraction(sign), (0,) * 7)
        for i in range(n):
            t = mul(t, a[i][p[i]])
        terms.append(t)
    return add(terms)


def minor(a, i, j):
    return [[e for l, e in enumerate(row) if l != j] for k, row in enumerate(a) if k != i]


def invert(a):
    """By Cramer's rule."""
    det = determinant(a)
    if det[0] == 0:
        raise Refused
    over = (1 / det[0], inverse(det[1]))
    n = len(a)
    if n == 1:
        return [[over]]
    return [[mul(mul(determinant(minor(a, j, i)), over), ((-1) ** (i + j), (0,) * 7)) for j in range(n)] for i in range(n)]


def eigenvalues(a):
    """Is there a dimension of `l` and of each `v[j]` with a[i][j]*v[j] ~ l*v[i] for all i, j?  The values: SymPy."""
    n = len(a)
    if n != len(a[0]):
        raise Refused
    l = a[0][0][1]
    v = [tuple(x - y for x, y in zip(l, a[0][j][1])) for j in range(n)]
    for i in range(n):
        add([mul(a[i][j], (1, v[j])) for j in range(n)] + [(0, tuple(x + y for x, y in zip(l, v[i])))])
    values = sympy.Matrix(n, n, lambda i, j: sympy.Rational(a[i][j][0].numerator, a[i][j][0].denominator)).eigenvals()
    parts = [sympy.N(x, 30).as_real_imag() for x in values]
    return [[(f"{float(re)!r}:{float(im)!r}", l) for re, im in parts]]


def dimension(rng, largest=3):
    d = [0] * 7
    for _ in range(rng.randint(0, 3)):
        d[rng.randrange(7)] = rng.randint(-largest, largest)
    return tuple(d)


def random_matrix(rng, rows, columns):
    return [
        [(Fraction(rng.randint(-6, 6), rng.choice([1, 1, 2, 3])), tuple(r - c for r, c in zip(rd, cd))) for cd in columns]
        for rd in rows
    ]


def times_unit(dims, by):
    return [tuple(x + y for x, y in zip(d, by)) for d in dims]


def damage(rng, m):
    """Another dimension for one entry."""
    row = rng.choice(m)
    j = rng.randrange(len(row))
    d = list(row[j][1])
    d[rng.randrange(7)] += rng.choice([-2, -1, 1, 2])
    row[j] = (row[j][0], tuple(d))


def matrix_case(i, rng):
    op = ["new", "mul", "apply", "add", "solve", "inv", "det", "eigen", "transpose"][i % 9]
    n, m, k = rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4)
    if op in ("solve", "inv", "det", "eigen"):
        n = m = rng.randint(1, 3)
    some = lambda count: [dimension(rng) for _ in range(count)]
    rows, columns = some(n), some(m)
    if op == "eigen" and rng.random() < 0.7:
        rows = times_unit(columns, dimension(rng))
    a = random_matrix(rng, rows, columns)
    operands = [a]
    if op == "mul":
        operands.append(random_matrix(rng, times_unit(columns, dimension(rng)), some(k)))
    elif op == "apply":
        operands.append(random_matrix(rng, times_unit(columns, dimension(rng)), [(0,) * 7]))
    elif op == "solve":
        operands.append(random_matrix(rng, times_unit(rows, dimension(rng)), [(0,) * 7]))
    elif op == "add":
        operands.append(random_matrix(rng, rows, columns))
    if (i // 9) % 2:
        damage(rng, rng.choice(operands))
    try:
        for x in operands:
            is_matrix(x)
        if op == "new":
            answer = a
        elif op in ("mul", "apply"):
            answer = product(*operands)
        elif op == "add":
            answer = [[add(pair) for pair in zip(r, s)] for r, s in zip(*operands)]
        elif op == "solve":
            answer = product(invert(a), operands[1])
        elif op == "inv":
            answer = invert(a)
        elif op == "det":
            answer = [[determinant(a)]]
        elif op == "transpose":
            answer = [list(column) for column in zip(*a)]
        else:
            answer = eigenvalues(a)
    except Refused:
        answer = None
    show = lambda m: ";".join(" ".join(f"{str(v).replace('**', '^').replace(' ', '')}@{','.join(map(str, d))}" for v, d in row) for row in m)
    return [op, *map(show, operands), "refused" if answer is None else show(answer)]


def main():
    vectors, formulas, matrices, seed = [int(x) for x in sys.argv[1:]] or [60, 24, 90, 23]
    mpmath.mp.dps = 60
    rng = random.Random(seed)
    for count, case in ((vectors, vector_case), (formulas, formula_case), (matrices, matrix_case)):
        for i in range(count):
            print("\t".join(case(i, rng)))


main()
