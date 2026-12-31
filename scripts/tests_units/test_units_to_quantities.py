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
        # a quantity in the argument says what stands before the dot
        ('let x = unknown.subs(&m, &ctx.int(3)).into_inner();', 'let x = unknown.subs(&m, &(ctx.int(3) * KILOGRAM)).si().clone();'),
        ('println!("{}", unknown().diff(&t));', 'println!("{}", unknown().si().diff(t.si()));'),
        # a product without a name printed no unit
        ('println!("{} {}", &m * &a, m);', 'println!("{} {}", (&m * &a).si(), m);'),
        ('let p = &m * &a; let s = format!("{x:>9}", x = &p); p.to_string()', 'let p = &m * &a; let s = format!("{x:>9}", x = p.si()); p.si().to_string()'),
        ('println!("{}", (unknown() * &a).eval_f64()?);', 'println!("{}", (unknown() * &a).si().eval_f64()?);'),
        ('println!("{}", constants::planck_constant(&ctx));', 'println!("{}", PLANCK.constant(&ctx));'),
        ('xs.iter().map(Mass::eval_f64);', 'xs.iter().map(|q: &Mass| q.si().eval_f64());'),
        # names of the program
        ('let e = ctx.symbol("e"); let x = m.subs(&e, &ctx.int(2));', 'let e = ctx.symbol("e"); let x = m.rewrite(|form| form.subs(&e, &ctx.int(2)));'),
        ('const MILE: i64 = 1609; let x = Length::miles(raw);', 'const MILE: i64 = 1609; let x = raw * symplex::quantities::unit::MILE;'),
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
        ('let x = unknown.into_inner();', 'type before it'),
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
        ('let o = CodegenOptions::default().with_uom();', 'UnitAnnotation::Uom'),
        ('let o = CodegenOptions::default().param_unit("V", "ElectricPotential");', '"V", VOLT'),
        ('let o = CodegenOptions::default().return_unit_type("Torque");', '.return_unit('),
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


class Look(unittest.TestCase):
    """The type is not known, and with a quantity the line compiles and prints something else."""
    CASES = [
        ('println!("{:.1} W", unknown(&ctx).eval_f64()?);', '`.si().eval_f64()`'),
        ('let s = list[0].eval_f64()?;', '`.si().eval_f64()`'),
        ('let s = unknown()?.eval_f64()?;', '`.si().eval_f64()`'),
        ('let s = v.iter().map(|m| m.eval_f64().unwrap());', '`.si().eval_f64()`'),
        ('for m in &list { println!("{}", m.eval_f64()?); }', '`.si().eval_f64()`'),
        ('if let Some(m) = list.first() { println!("{}", m.eval_f64()?); }', '`.si().eval_f64()`'),
        ('match x { Some(m) => println!("{}", m.eval_f64()?), None => {} }', '`.si().eval_f64()`'),
        ('println!("{}", unknown().to_latex());', '`.si().to_latex()`'),
        ('println!("{}", unknown().diff(&raw));', '`.si().diff(..)`'),
        ('println!("{}", unknown().integrate(&raw));', '`.si().integrate(..)`'),
        ('println!("{}", unknown().equals(&y));', '`.equals(..).is_true()`'),
        ('let p = &m * &a; println!("{p}");', 'printed no unit'),
        ('println!("{}", unknown() * &a);', 'printed no unit'),
        ('show(&m * &a);', 'printed no unit'),
        ('println!("{}", ConstDim::FORCE);', 'base units'),
    ]

    def test_cases(self):
        for old, why in self.CASES:
            with self.subTest(old):
                notes = body(old)[1]
                self.assertTrue(any(n[0] == 'LOOK' and why in n[2] and n[1] == 1 for n in notes), notes)

    def test_what_is_known_is_not_listed(self):
        for old in ('let x = ctx.int(3).eval_f64()?;', 'let x = raw.eval_f64()?;', 'let x = raw.diff(&raw).to_latex();', 'let x = ctx.parse("x")?.eval_f64()?;'):
            with self.subTest(old): self.assertEqual(body(old), (old, []))

    def test_expressions_are_not_listed(self):
        plain = 'syms!(ctx; x);\nlet d = expr!(ctx, sin(x)).diff(&x); d.eval_f64()?; x.powi(2).exp().integrate(&x); x.airyai().diff(&x);\nlet m = matrix![[x]]; m.get(0, 0).eval_f64()?; m.to_latex();\n'
        for old in ('use symplex::units::*;\nfn f() {\n' + plain + '}\n', 'fn a() { use symplex::units::*; }\nfn f() {\n' + plain + '}\n'):
            with self.subTest(old): self.assertEqual(u.rewrite(old, UNITS)[2], [])

    def test_what_the_file_says_of_its_functions(self):
        head = ('use symplex::units::*;\nimpl B { fn moment(&self) -> Torque { todo!() } fn load(&self) -> Result<Force, E> { todo!() } }\n'
                "fn sum<'a, I: Iterator<Item = &'a Mass>>(it: I) -> Mass { todo!() }\nfn f(b: &B, o: Option<Length>) {\n")
        for old, new in [('json!({ "nm": b.moment().eval_f64()? });', 'json!({ "nm": b.moment().si().eval_f64()? });'),
                         ('bs.iter().map(|b| b.moment().eval_f64().unwrap());', 'bs.iter().map(|b| b.moment().si().eval_f64().unwrap());'),
                         ('let all = sum(xs); println!("{}", all.eval_f64()?);', 'let all = sum(xs); println!("{}", all.si().eval_f64()?);'),
                         ('b.load()?.eval_f64()?;', 'b.load()?.si().eval_f64()?;'),
                         ('b.load().unwrap().to_latex();', 'b.load().unwrap().si().to_latex();')]:
            with self.subTest(old): self.assertEqual(body(old, head), (new, []))
        self.assertEqual([n[0] for n in body('o.as_ref().map(|l| l.eval_f64().unwrap());', head)[1]], ['LOOK'])
        self.assertIn('o.as_ref()', body('o.as_ref().map(|l| l.eval_f64().unwrap());', head)[0])

    def test_one_name_for_two_quantities(self):
        old = 'use symplex::units::*;\nfn a(c: &Context) { let t = Time::symbol(c, "T"); }\nfn b(c: &Context) { let t = Temperature::symbol(c, "T"); }\n'
        self.assertEqual([(n[0], n[1]) for n in u.rewrite(old, UNITS)[2]], [('LOOK', 3)])

    def test_a_whole_power_is_no_root(self):
        self.assertEqual(body('let x = dim!(ctx, MomentOfInertia: m * l^2 / 3);')[1], [])
        self.assertEqual(body('let x = dim!(ctx, MomentOfInertia: m * l^(4/2) / 3);')[1], [])

    def test_a_quantity_that_left_the_block_of_the_import(self):
        old = 'fn f() {\nlet v = { use symplex::units::Velocity; Velocity::constant(&ctx, 20) };\nprintln!("{} m/s", v.eval_f64()?);\n}\n'
        self.assertEqual([(n[0], n[1]) for n in u.rewrite(old, UNITS)[2]], [('LOOK', 3)])

    def test_a_field_or_a_method_of_another_file(self):
        here = 'use symplex::units::*;\nstruct Motor { torque: Torque }\nimpl Motor { fn power(&self) -> Power { todo!() } }\n'
        there = 'fn g(m: &Motor) { println!("{}", m.power().eval_f64()?); }\n'
        self.assertEqual(u.quantities_of(here), {'torque', 'power'})
        self.assertEqual(u.rewrite(there, UNITS), (there, {}, []))
        self.assertEqual([n[:2] for n in u.rewrite(there, UNITS, frozenset(u.quantities_of(here)))[2]], [('LOOK', 1)])
        noted = '// the units are SI\n' + there
        self.assertEqual([n[:2] for n in u.rewrite(noted, UNITS, frozenset({'power'}))[2]], [('LOOK', 2)])
        self.assertEqual(u.quantities_of('// was symplex::units\nfn power() -> Power {}\n'), set())
        same = 'use symplex::units::*;\nstruct Raw { torque: Ex }\nfn g(m: &Motor) { println!("{}", m.torque.eval_f64()?); }\n'
        self.assertEqual([n[:2] for n in u.rewrite(same, UNITS, frozenset({'torque'}))[2]], [('LOOK', 3)])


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
                         ('use symplex::{prelude::*, units::*};\n', 'use symplex::{prelude::*, quantities::{unit::*, *}};\n'),
                         ('use symplex::{prelude::*, units::{self, constants, Length}};\n', 'use symplex::{prelude::*, quantities::{unit::*, Length}};\n'),
                         ('use symplex::units::Acceleration as Acc;\nlet x = Acc::standard_gravity(&y);\n',
                          'use symplex::quantities::{unit::*, Acceleration};\nlet x = &y * STANDARD_GRAVITY;\n'),
                         ('use symplex::units::constants as nature;\nlet c = nature::speed_of_light(&ctx);\n',
                          'use symplex::quantities::unit::*;\nlet c = SPEED_OF_LIGHT.constant(&ctx);\n')]:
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

    def test_a_second_run_does_not_doubt_the_first(self):
        old = ('use symplex::units::*;\nuse symplex::units::conv_factors;\nfn f(m: &Mass, t: &Time, l: &Length) {\n'
               'm.eval_f64()?; m.to_latex(); l.diff(&t); m.inner().eval_f64()?;\n}\n')
        once = u.rewrite(old, UNITS)[0]
        self.assertEqual([n[2:] for n in u.rewrite(once, UNITS)[2] if 'type before' in n[3]], [])

    def test_the_table(self):
        self.assertEqual(len(UNITS), 122)
        for (ty, fn), unit in UNITS.items():
            with self.subTest(ty + '::' + fn): self.assertIn(ty, u.TYPES)


if __name__ == '__main__':
    unittest.main()
