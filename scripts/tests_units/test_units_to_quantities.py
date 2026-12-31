"""Tests of units_to_quantities.py:  python3 -m unittest discover -s scripts/tests_units

Each case is a line or two of an old program and what becomes of it.  `HEAD` declares what the lines use.
"""
import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import units_to_quantities as u

UNITS = u.table()
HEAD = '''use symplex::units::*;
fn f(ctx: &Context, m: Mass, a: Acceleration, l: &Length, t: Time, w: AngularVelocity, e: Energy, raw: &Ex, r: Dimensionless) {
'''


def body(lines, head=HEAD):
    """(the new lines, the notes) of `lines` inside of a function that knows the names of HEAD."""
    new, _, notes = u.rewrite(head + lines + '\n}\n', UNITS)
    first = head.count('\n')
    return '\n'.join(new.split('\n')[first:-2]), [(kind, line - first, why) for kind, line, _, why in notes]


class Rewritten(unittest.TestCase):
    CASES = [
        # symbols, numbers, expressions
        ('let x = Length::symbol(&ctx, "x");', 'let x = Length::symbol(&ctx, "x").unwrap();'),
        ('let x = Length::constant(&ctx, 5);', 'let x = ctx.int(5) * METER;'),
        ('let x = Voltage::rational(&ctx, 12, 10).eval();', 'let x = (ctx.rational(12, 10) * VOLT).rewrite(|e| e.eval());'),
        ('let x = Velocity::constant(&ctx, 5);', 'let x = Velocity::from_si(ctx.int(5));'),
        ('let x = Dimensionless::from_ex(ctx.pi());', 'let x = Ratio::from_si(ctx.pi());'),
        ('let x = Force::from_ex(raw);', 'let x = Force::from_si(raw);'),
        ('let x = Force::from_ex(&raw);', 'let x = Force::from_si(raw.clone());'),
        ('let x = Force::from_ex(expr!(ctx, raw));', 'let x = Force::from_si(expr!(ctx, raw).clone());'),
        ('let x = Force::from_ex(expr!(ctx, 2 * raw));', 'let x = Force::from_si(expr!(ctx, 2 * raw));'),
        # units
        ('let x = Length::kilometers(&ctx.int(3));', 'let x = ctx.int(3) * KILOMETER;'),
        ('let x = Length::kilometers(raw);', 'let x = raw * KILOMETER;'),
        ('let x = Velocity::miles_per_hour(&ctx.int(60));', 'let x = Velocity::of(ctx.int(60) * (MILE / HOUR));'),
        ('let x = AngularVelocity::degrees_per_second(raw);', 'let x = AngularVelocity::radians(raw * (DEGREE / SECOND));'),
        ('let x = Frequency::rpm(raw);', 'let x = (raw * RPM).to_frequency();'),
        ('let x = Temperature::from_celsius(raw);', 'let x = raw * CELSIUS;'),
        ('g(Length::meters(&(raw + 1)).inner());', 'g(((raw + 1) * METER).si());'),
        ('xs.iter().map(Length::feet);', 'xs.iter().map(|x: &Ex| x * FOOT);'),
        ('xs.iter().map(Velocity::knots);', 'xs.iter().map(|x: &Ex| x * KNOT);'),
        ('xs.iter().map(Velocity::meters_per_second);', 'xs.iter().map(|x: &Ex| Velocity::of(x * (METER / SECOND)));'),
        # another form, a number, a bare expression
        ('let x = e.expand().simplify();', 'let x = e.rewrite(|e| e.expand()).simplify();'),
        ('let x = e.expand().factor(&m);', 'let x = e.rewrite(|e| e.expand().factor(m.si()));'),
        ('let x: f64 = e.eval_f64().unwrap();', 'let x: f64 = e.si().eval_f64().unwrap();'),
        ('let x = e.inner() * m.inner();', 'let x = e.si() * m.si();'),
        ('let x = e.into_inner();', 'let x = e.si().clone();'),
        ('let x = e.to_latex();', 'let x = e.si().to_latex();'),
        ('let x = e.diff(&raw);', 'let x = e.si().diff(&raw);'),
        ('let x = e.diff(&t).diff(&t);', 'let x = e.si().diff(t.si()).diff(t.si());'),
        ('let x = m.as_qty();', 'let x = m.clone().unnamed();'),
        # calculus by the tables of the old module, or by the type that the line says
        ('let v = l.diff_wrt(&t);', 'let v = Velocity::of(l.diff(&t));'),
        ('let p: Power = e.diff_wrt(&t);', 'let p: Power = Power::of(e.diff(&t));'),
        ('let x = w.integrate_wrt(&t);', 'let x = Angle::of(w.integrate(&t));'),
        ('let x = l.diff_wrt(&t).diff_wrt(&t).eval();', 'let x = Acceleration::of(Velocity::of(l.diff(&t)).diff(&t)).rewrite(|e| e.eval());'),
        ('let x = symplex::assert_dim!(l.diff_wrt(&t), Velocity);', 'let x = Velocity::of(Velocity::of(l.diff(&t)));'),
        # a value for a symbol: the unit is the one the old module kept
        ('let x = e.subs(&m, &ctx.int(3));', 'let x = e.subs(&m, &(ctx.int(3) * KILOGRAM));'),
        ('let x = e.subs(&m, &raw).subs(&a, &ctx.int(2)).eval();',
         'let x = e.subs(&m, &(&raw * KILOGRAM)).subs(&a, &Acceleration::from_si(ctx.int(2))).rewrite(|e| e.eval());'),
        ('let x = e.subs(&raw, &ctx.int(3)).eval();', 'let x = e.rewrite(|e| e.subs(&raw, &ctx.int(3)).eval());'),
        ('let x = e.subs(&m, &m);', 'let x = e.subs(&m, &m);'),
        # other names of one dimension
        ('let x = Torque::from_energy(e);', 'let x = Torque::of(e.unnamed());'),
        ('let x = Torque::from_energy(Energy::joules(raw));', 'let x = Torque::of((raw * JOULE).unnamed());'),
        ('let x = raw.subs(raw, Angle::degrees(raw));', 'let x = raw.subs(raw, (raw * DEGREE).si());'),
        ('let x = Frequency::from(w);', 'let x = w.to_frequency();'),
        ('let x: Torque = e.into();', 'let x: Torque = Torque::of(e.unnamed());'),
        ('let x: Frequency = w.into();', 'let x: Frequency = w.to_frequency();'),
        # constants and dimensions
        ('let c = constants::speed_of_light(&ctx);', 'let c = SPEED_OF_LIGHT.constant(&ctx);'),
        ('let d = ConstDim::MOMENT_OF_INERTIA;', 'let d = MomentOfInertia::dimension();'),
        ('let n = Force::dim_name_str();', 'let n = <kind::Force as QuantityKind>::NAME;'),
        ('let d = ConstDim::MASS.mul(ConstDim::LENGTH);', 'let d = Mass::dimension().checked_mul(Length::dimension()).unwrap();'),
        # `dim!` stays; its result has a type
        ('let x = dim!(ctx, AngularVelocity: 2 * w - w / 3);', 'let x = dim!(ctx, AngularVelocity: 2 * w - w / 3);'),
        ('let x = symplex::dim!(ctx, Dimensionless: r * r).eval();', 'let x = symplex::dim!(ctx, Ratio: r * r).rewrite(|e| e.eval());'),
    ]

    def test_cases(self):
        for old, new in self.CASES:
            with self.subTest(old): self.assertEqual(body(old)[0], new)

    def test_nothing_is_left_of_them(self):
        for old, _ in self.CASES:
            with self.subTest(old): self.assertEqual([n for n in body(old)[1] if n[0] == 'LEFT'], [])


class Left(unittest.TestCase):
    """What would compile and mean something else, or needs a decision: it stays, and the line is listed."""
    CASES = [
        ('let x = unknown.subs(&m, &ctx.int(3)).into_inner();', 'type before it'),
        ('let x = e.subs(&m, &unknown());', 'two quantities'),
        ('if e.equals(&e) {}', 'Truth'),
        ('if e.is_zero() {}', 'not known'),
        ('let x = dim!(ctx, AngularVelocity: 1 / t);', 'radians'),
        ('let x = dim!(ctx, Frequency: 1 / t);', 'cycles'),
        ('let x = dim!(ctx, AngularVelocity: r * w);', 'radians'),
        ('let x = dim!(ctx, Torque: 2 * e);', 'unnamed()'),
        ('let x = dim!(ctx, Length: l^(1/3));', 'pure number'),
        ('let x = dim!(ctx, Dimensionless: r^13);', 'pure number'),
        ('let x: Qty<ForceDim> = y;', 'Times<A, B>'),
        ('let x = infer_dimension(raw, &map);', 'dimension_of'),
        ('let x = Force::checked_from_ex(raw, &map);', 'try_from_ex'),
        ('assert_eq!(r.to_string(), "3 [1]");', 'without the `[1]`'),
        ('macro_rules! m { ($q:expr) => { $q.eval_f64() } }', 'macro'),
        ('let x: Force = unknown.into();', 'unnamed()'),
    ]

    def test_cases(self):
        for old, why in self.CASES:
            with self.subTest(old):
                notes = [n for n in body(old)[1] if n[0] == 'LEFT']
                self.assertTrue(any(why in n[2] and n[1] == 1 for n in notes), notes)

    def test_the_lines_that_stay(self):
        for line in ('let x = e.subs(&m, &unknown());', 'if e.equals(&e) {}', 'let x = dim!(ctx, AngularVelocity: 1 / t);'):
            with self.subTest(line): self.assertEqual(body(line)[0], line)

    def test_one_name_for_two_types(self):
        notes = body('let x = Length::symbol(&ctx, "T");\nlet y = Time::symbol(&ctx, "T");')[1]
        self.assertTrue(any(n[1] == 2 and 'already' in n[2] for n in notes), notes)

    def test_a_number_in_si_units_is_shown(self):
        self.assertEqual([n[:2] for n in body('let x = e.subs(&m, &ctx.int(3));')[1]], [('LOOK', 1)])

    def test_a_temperature_in_a_product(self):
        old = 'let k = Temperature::symbol(&ctx, "T");\nlet x = dim!(ctx, Energy: r * k);'
        self.assertTrue(any(n[1] == 2 and '`k.absolute()`' in n[2] for n in body(old)[1]))


class Blocks(unittest.TestCase):
    def test_only_where_the_old_module_is_imported(self):
        old = 'fn a() { use symplex::units::*; let x = Mass::constant(&ctx, 1); }\nfn b() { let x = Mass::constant(&ctx, 1); }\n'
        new = 'fn a() { use symplex::quantities::unit::*; let x = ctx.int(1) * KILOGRAM; }\nfn b() { let x = Mass::constant(&ctx, 1); }\n'
        self.assertEqual(u.rewrite(old, UNITS)[0], new)

    def test_a_name_has_the_type_of_its_block(self):
        old = '{ let x = Mass::constant(&ctx, 1); { let x = raw; x.eval(); } x.eval(); }'
        self.assertEqual(body(old)[0], '{ let x = ctx.int(1) * KILOGRAM; { let x = raw; x.eval(); } x.rewrite(|e| e.eval()); }')

    def test_fields_and_functions(self):
        head = 'use symplex::units::*;\nstruct Car { mass: Mass }\nfn speed(c: &Car) -> Velocity { todo!() }\nfn f(car: &Car) {\n'
        self.assertEqual(body('car.mass.expand(); speed(car).eval();', head)[0], 'car.mass.rewrite(|e| e.expand()); speed(car).rewrite(|e| e.eval());')

    def test_text_and_comments_stay(self):
        line = '// m.eval() of a Dimensionless\nprintln!("Dimensionless {}", 1); /* e.inner() */'
        self.assertEqual(body(line)[0], line)

    def test_imports(self):
        for old, new in [('use symplex::units::*;\n', 'use symplex::quantities::*;\n'),
                         ('use symplex::units::{Dimensionless, Force, DiffWrt};\n', 'use symplex::quantities::{Ratio, Force};\n'),
                         ('use symplex::units::constants;\nuse symplex::units::*;\n', 'use symplex::quantities::*;\n'),
                         ('use symplex::units::Mass;\nuse symplex::units::Force;\n', 'use symplex::quantities::Mass;\nuse symplex::quantities::Force;\n'),
                         ('use symplex::units::*;\nlet x = Mass::grams(y);\n', 'use symplex::quantities::unit::*;\nlet x = y * GRAM;\n'),
                         ('use symplex::{prelude::*, units::*};\n', 'use symplex::{prelude::*, quantities::{unit::*, *}};\n')]:
            with self.subTest(old): self.assertEqual(u.rewrite(old, UNITS)[0], new)

    def test_another_ratio(self):
        old = 'use num_rational::Ratio;\nuse symplex::units::*;\nlet x = Dimensionless::from_ex(y);\n'
        new = 'use num_rational::Ratio;\nuse symplex::quantities::*;\nlet x = symplex::quantities::Ratio::from_si(y);\n'
        self.assertEqual(u.rewrite(old, UNITS)[0], new)

    def test_imports_of_the_module(self):
        old = 'use symplex::units;\nlet x = units::Length::meters(y);\nfn f(x: units::Dimensionless) {}\n'
        new = 'let x = y * symplex::quantities::unit::METER;\nfn f(x: symplex::quantities::Ratio) {}\n'
        self.assertEqual(u.rewrite(old, UNITS)[0], new)
        self.assertEqual(u.rewrite('use symplex::units as u;\n', UNITS)[2][0][:2], ('LEFT', 1))

    def test_a_written_path(self):
        self.assertEqual(u.rewrite('let x = symplex::units::Length::meters(&y);', UNITS)[0],
                         'let x = &y * symplex::quantities::unit::METER;')

    def test_a_second_run_changes_nothing(self):
        text = HEAD + '\n'.join(old for old, _ in Rewritten.CASES + Left.CASES) + '\n}\n'
        once = u.rewrite(text, UNITS)[0]
        self.assertEqual(u.rewrite(once, UNITS)[0], once)

    def test_the_table(self):
        self.assertEqual(len(UNITS), 122)
        for (ty, fn), unit in UNITS.items():
            with self.subTest(ty + '::' + fn): self.assertIn(ty, u.TYPES)


if __name__ == '__main__':
    unittest.main()
