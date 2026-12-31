#!/usr/bin/env python3
"""Moves a program from `symplex::units` (up to 0.64) to `symplex::quantities` (0.65).

    python3 units_to_quantities.py src examples            # dry run: what it would do, and what it leaves
    python3 units_to_quantities.py src examples --diff     # ... with the changes
    python3 units_to_quantities.py src examples --apply    # writes the files

Standard library only.  It reads `units_map.tsv` beside it: every constructor of the old module and the unit that
replaces it.

It works on the text: it knows the tokens of Rust, the blocks, and the types that a program says (`let m =
Mass::symbol(..)`, `fn f(x: &Length)`, the fields of a struct), and is no compiler.  So it reports three things:

  rewritten   how often each rule was used
  LOOK        a person has to look: rewritten with the meaning it had, but it can be said better; or left, because the
              type is not known, and if it is a quantity the line compiles and gives something else (`x.eval_f64()`
              is a quantity now, and prints its unit)
  LEFT        not rewritten: the line does not compile, or no longer means the same, and why

It never writes a line that compiles and means something else, and it lists every line that it leaves and that could.
It reads the types file by file: a type that comes out of another file is one it does not know.
Not reported: a quantity prints the same with `{:?}` as with `{}` now, a pure number prints without `[1]`, a width
as in `{:>12}` counts for a quantity too, and some units and constants are written in another way (`J·s` for `kg·m²/s`,
`kg/s` for `N·s/m`, `h_P`, `G_N`).
Nothing is rewritten outside of a block that imports `symplex::units`, so a second run changes nothing.  Afterwards:
`cargo fmt`, then `cargo check`.
"""
import argparse, collections, difflib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))

TYPES = set('Dimensionless Angle Length Mass Time Current Temperature Area Volume Velocity Acceleration AngularVelocity '
            'AngularAcceleration Frequency Force Energy Torque Power Momentum AngularMomentum MomentOfInertia Pressure '
            'Stiffness Damping Voltage Resistance Inductance Capacitance Charge MagneticFlux'.split())
NEW = lambda t: 'Ratio' if t == 'Dimensionless' else t
# The word that names an unnamed product; 1/s, 1/s² and a temperature want another one than `of`.
WORD = {'AngularVelocity': 'radians', 'AngularAcceleration': 'radians', 'Frequency': 'cycles', 'Temperature': 'above_zero'}
# The coherent SI unit with a name of its own: the old module kept every number in it.
SI = dict(Length='METER', Mass='KILOGRAM', Time='SECOND', Current='AMPERE', Temperature='KELVIN', Area='SQUARE_METER',
          Volume='CUBIC_METER', AngularVelocity='RADIAN_PER_SECOND', Frequency='HERTZ', Force='NEWTON', Energy='JOULE',
          Power='WATT', Pressure='PASCAL', Voltage='VOLT', Resistance='OHM', Inductance='HENRY', Capacitance='FARAD',
          Charge='COULOMB', MagneticFlux='WEBER', Angle='RADIAN')
SI_CONST = dict(SI, Velocity='METER.per(SECOND)', Acceleration='METER.per(SECOND.pow::<2>())', Momentum='NEWTON.times(SECOND)',
                AngularAcceleration='RADIAN.per(SECOND.pow::<2>())', MomentOfInertia='KILOGRAM.times(SQUARE_METER)',
                AngularMomentum='JOULE.times(SECOND)', Torque='NEWTON.times(METER)', Stiffness='NEWTON.per(METER)',
                Damping='NEWTON.times(SECOND).per(METER)', Dimensionless='RADIAN')
# `x.diff_wrt(&t)` and `x.integrate_wrt(&t)`: the tables of the old `calculus.rs`.
DIFF, INTEGRATE = {}, {}
for line in '''Length Time Velocity|Velocity Time Acceleration|Angle Time AngularVelocity|AngularVelocity Time AngularAcceleration
Energy Time Power|Momentum Time Force|AngularMomentum Time Torque|Charge Time Current|MagneticFlux Time Voltage
Energy Length Force|Energy Angle Torque|Momentum Length Damping|Force Length Stiffness|Energy Velocity Momentum
Energy AngularVelocity AngularMomentum|Power Current Voltage|Power Voltage Current|Length Angle Length
Velocity Angle Velocity|Acceleration Angle Acceleration|Force Angle Force|Torque Angle Torque
AngularMomentum Angle AngularMomentum|MomentOfInertia Angle MomentOfInertia'''.replace('\n', '|').split('|'):
    a, b, c = line.split(); DIFF[a, b] = c
for line in '''Velocity Time Length|Acceleration Time Velocity|AngularVelocity Time Angle|AngularAcceleration Time AngularVelocity
Power Time Energy|Force Time Momentum|Torque Time AngularMomentum|Current Time Charge|Voltage Time MagneticFlux
Force Length Energy|Stiffness Length Force|Momentum Velocity Energy|AngularMomentum AngularVelocity Energy
Torque Angle Energy|Length Angle Length|Force Angle Force|AngularMomentum Angle AngularMomentum'''.replace('\n', '|').split('|'):
    a, b, c = line.split(); INTEGRATE[a, b] = c
NATURE = dict(speed_of_light=('SPEED_OF_LIGHT', 'Velocity'), standard_gravity=('STANDARD_GRAVITY', 'Acceleration'),
              elementary_charge=('ELEMENTARY_CHARGE', 'Charge'), planck_constant=('PLANCK', 'AngularMomentum'),
              reduced_planck_constant=('REDUCED_PLANCK', 'AngularMomentum'), boltzmann_constant=('BOLTZMANN', None),
              avogadro_constant=('AVOGADRO', None), gravitational_constant=('GRAVITATIONAL_CONSTANT', None))
# Methods that change the form of a formula: `rewrite(|e| e.expand())`.
FORM = set('eval expand factor expand_log expand_trig log_combine trig_combine simplify_full simplify_trig simplify_powers '
           'simplify_rational collect cancel together partial_fractions rationalize_denom'.split())
# Methods that read the number: `si().eval_f64()`.  `to_latex` had no unit, and has one now.
READ = {m: m for m in 'eval_f64 eval_f64_with eval_decimal free_symbols contains term_count count_ops to_latex'.split()}
READ.update(try_is_zero='is_zero', try_equals='equals')
RAW = FORM | set('clone subs diff integrate simplify sin cos tan exp ln sqrt abs pow powi si'.split())
GONE = {
    'Qty': '`Qty<D>` is `Quantity<Dim<…>>`; in a signature `Times<A, B>` or `Per<A, B>`',
    'Dim': 'the parameters of `Dim` are `P1`, `N1`, `P1_2`, … now; in a signature write `Times<A, B>` or `Per<A, B>`',
    'DimMap': 'the symbols carry their dimensions: `ctx.declare_dimension(..)`, or declare them with `quantities!`',
    'ConstDim': 'a dimension as a value is a `DimValue`: `Force::dimension()`, `checked_mul`, `checked_div`, `checked_pow`',
    'infer_dimension': 'write `dimension_of(&e)`', 'check_dimensions': 'write `check_equation(&a, &b)` or `dimension_of(&e)`',
    'assert_dimension': 'write `T::try_from_ex(&e)?`', 'assume_dimension': 'write `T::from_si(e)`',
    'physical_constants_dimmap': 'a constant of nature carries its dimension: `SPEED_OF_LIGHT.constant(&ctx)`',
    'diff_qty': 'write `x.diff(&t)`', 'integrate_qty': 'write `x.integrate(&t)`',
    'conv_factors': 'a factor is asked of the unit: `INCH.factor(&ctx)`', 'dim_ops': 'there is nothing in its place',
    'SameDim': 'the compiler compares the dimensions in `T::of(..)`', 'FromDimExpr': 'write `T::of(..)`',
    'DimName': 'write `q.kind_name()`', 'const_assert_dim': 'the compiler checks a `const` unit: `KILOGRAM.times(METER).named()`',
}
OLD = {'inner', 'into_inner', 'as_qty', 'diff_wrt', 'integrate_wrt', 'dim_name_str', 'dim_symbol_str'}   # more methods of the old types
# Methods that both modules have and that give something else now.  Behind a type that is not known: a line to look at.
CHANGED = {
    'eval_f64': 'a quantity gives a quantity now, which prints its unit: `.si().eval_f64()` is the number',
    'to_latex': 'a quantity writes its unit now: `.si().to_latex()` is the formula alone',
    'diff': 'a quantity gives a quantity now, which prints its unit: `.si().diff(..)` is the expression',
    'integrate': 'a quantity gives a quantity now, which prints its unit: `.si().integrate(..)` is the expression',
    'equals': 'a quantity answers with a `Truth` now, which prints as `True`: `.equals(..).is_true()` is the `bool`',
}
# `CodegenOptions` took names of the crate `uom`.
CODEGEN = {'with_uom': '.with_units(UnitAnnotation::Uom)', 'param_unit': '.param_unit("V", VOLT)', 'return_unit_type': '.return_unit((NEWTON * METER).named::<kind::Torque>())'}
# Their argument was an `&Ex` for an expression and anything for a quantity: a quantity in it says what stands before the dot.
TELLING = set('diff integrate subs factor collect partial_fractions contains'.split())
PRINT = set('print println eprint eprintln format write writeln panic trace debug info warn error'.split())
QUIET = {'DiffWrt', 'IntWrt', 'IntoEx', 'constants', 'si', 'self'}   # imports that nobody misses

TOKEN = re.compile(r'''(?P<ws>\s+)|(?P<com>//[^\n]*|/\*(?:[^*]|\*(?!/))*\*/)|(?P<str>b?r(?P<h>\#*)".*?"(?P=h)|b?"(?:\\.|[^"\\])*")
|(?P<chr>b?'(?:\\(?:u\{[^}]*\}|x..|.)|[^'\\])')|(?P<life>'\w+)|(?P<num>\d[\w]*(?:\.\d[\w]*)?)|(?P<id>(?:r\#)?[^\W\d]\w*)
|(?P<p>::|=>|->|==|!=|<=|>=|&&|\|\||\.\.=?|[-+*/%^&|]=|.)''', re.X | re.S)
OPEN, CLOSE = {'(': ')', '[': ']', '{': '}'}, set(')]}')


class Token:
    __slots__ = 'kind', 'text', 'line'

    def __init__(self, kind, text, line):
        self.kind, self.text, self.line = kind, text, line


def tokens(source):
    out, line = [], 1
    for m in TOKEN.finditer(source):
        kind = m.lastgroup if m.lastgroup != 'h' else 'str'
        out.append(Token(kind, m.group(0), line)); line += m.group(0).count('\n')
    return out


class Value:
    """What is known of an expression: a quantity (`kind` is its old type or None), a bare `Ex`, or nothing."""
    __slots__ = 'what', 'kind', 'items'

    def __init__(self, what=None, kind=None, items=None):
        self.what, self.kind, self.items = what, kind, items

    @property
    def quantity(self):
        return self.what == 'quantity'


# PLAIN: no quantity, whatever it is (what a method of an expression or of the context gives).
NOTHING, EX, INTEGER, PLAIN = Value(), Value('ex'), Value('integer'), Value('plain')
Q = lambda kind: Value('quantity', kind)
# A `Qty<D>`, which printed no unit; and what is one unless the other factor was an `i64`.
UNNAMED, PERHAPS = Value('quantity', None, 'unnamed'), Value('quantity', None, 'perhaps')
UNIT_NOW = 'a product without a name printed no unit, and prints it now: `.si()` prints what it did'


def dotted(text):
    """`text` as the receiver of a method: `(x * METER)` for `x * METER`."""
    text, depth = text.strip(), 0
    for m in TOKEN.finditer(text):
        if m.lastgroup != 'p': continue
        depth += (m.group(0) in OPEN) - (m.group(0) in CLOSE)
        if depth == 0 and m.group(0) in ('+', '-', '*', '/', '&'): return f'({text})'
    return text


class Scope:
    def __init__(self, up=None, old=False):
        self.up, self.names, self.old, self.use = up, {}, old or bool(up and up.old), up.use if up else None

    def find(self, name):
        s = self
        while s:
            if name in s.names: return s.names[name]
            s = s.up
        return NOTHING


class Rewriter:
    def __init__(self, source, units, elsewhere=frozenset()):
        self.elsewhere, self.symbols, self.alias = elsewhere, {}, {}
        self.t, self.units, self.scope = tokens(source), units, Scope()
        self.count, self.notes = collections.Counter(), []
        self.fields, self.functions, self.pending, self.uses, self.types = {}, {}, None, [], set()
        self.pair = {}; stack = []
        for i, t in enumerate(self.t):
            if t.kind == 'p' and t.text in OPEN: stack.append(i)
            elif t.kind == 'p' and t.text in CLOSE and stack: self.pair[stack.pop()] = i
        # Another `Ratio` in the file hides the one of the glob import.
        self.words = {t.text for t in self.t if t.kind == 'id'}
        for use in re.findall(r'\buse\s[^;]*\bunits\b[^;]*;', source):   # `Acceleration as Acc`: the short name goes, unless the long one is taken
            for long, short in re.findall(r'\b(\w+)\s+as\s+(\w+)', use):
                if long == 'constants' or long in TYPES and sum(t.text == long for t in self.t if t.kind == 'id') == 1: self.alias[short] = long
        self.ratio = 'symplex::quantities::Ratio' if 'Ratio' in self.words else 'Ratio'
        self.mentions = bool(re.search(r'\bsymplex::(\{[^;]*\b)?units\b', re.sub(r'(?m)//.*$', '', source)))
        # A quantity can be where no block imports the old module: it left its block, or (`rewrite`) comes out of another file.
        self.anywhere = self.mentions
        self.declarations()

    # ── the text ──
    def next(self, i, end=None):
        """The next token from `i` on that is no space and no comment."""
        end = len(self.t) if end is None else end
        while i < end and self.t[i].kind in ('ws', 'com'): i += 1
        return i

    def back(self, i):
        while i >= 0 and self.t[i].kind in ('ws', 'com'): i -= 1
        return i

    def is_(self, i, *texts):
        return i < len(self.t) and self.t[i].kind not in ('str', 'chr', 'com') and self.t[i].text in texts

    def text(self, i, j):
        return ''.join(t.text for t in self.t[i:j])

    def note(self, kind, i, why):
        """A mark in the text: the lines are counted at the end, in the new text."""
        self.notes.append((kind, self.t[min(i, len(self.t) - 1)].line, why))
        return f'\x01{len(self.notes) - 1}\x02'

    def unit(self, name):
        if name in self.words: return 'symplex::quantities::unit::' + name   # a `MILE` of the program hides the one of the glob import
        use = self.scope.use
        if use is not None: self.uses[use] = True
        return name

    def name(self, kind):
        """The new name of a type, which the import has to bring."""
        if self.scope.use is not None: self.types.add(self.scope.use)
        return self.ratio if kind == 'Dimensionless' else kind

    def split(self, i, j, sep=','):
        """The parts of `i..j` between separators at the top level."""
        parts, at, k = [], i, i
        while k < j:
            if self.t[k].kind == 'p' and k in self.pair: k = self.pair[k]
            elif self.is_(k, '|') and (self.back(k - 1) < i or self.is_(self.back(k - 1), '(', ',', '=', '{', '=>', 'move', ';', 'return')):
                k = next((c for c in range(k + 1, j) if self.is_(c, '|')), k)   # `|a, b|` is one part
            elif self.is_(k, sep): parts.append((at, k)); at = k + 1
            k += 1
        if self.next(at, j) < j: parts.append((at, j))
        return parts

    # ── types that the program says ──
    def type_at(self, i, j):
        words = [t.text for t in self.t[i:j] if t.kind not in ('ws', 'com', 'life') and t.text not in ('&', 'mut')]
        while len(words) > 2 and words[1] == '::': words = words[2:]
        if len(words) > 3 and words[0] in ('Result', 'Option') and words[1] == '<':   # `?` and `unwrap` take it out
            words = words[2:next((n for n, w in enumerate(words) if w in (',', '>')), None)]
            while len(words) > 2 and words[1] == '::': words = words[2:]
            words[0] = self.alias.get(words[0], words[0])
            return Value('wrapped', words[0]) if len(words) == 1 and words[0] in TYPES else NOTHING
        if words: words[0] = self.alias.get(words[0], words[0])
        if len(words) == 1 and words[0] in TYPES: return Q(words[0])
        return EX if words == ['Ex'] else INTEGER if words in (['i64'], ['i32']) else NOTHING

    def declarations(self):
        t = self.t
        for i, tok in enumerate(t):
            if tok.kind != 'id' or tok.text not in ('struct', 'fn'): continue
            n = self.next(i + 1); k = self.next(n + 1)
            if self.is_(k, '<'):   # the generics
                depth = 0
                while k < len(t):
                    depth += self.is_(k, '<') - self.is_(k, '>'); k += 1
                    if depth == 0: break
                k = self.next(k)
            if tok.text == 'struct':
                if self.is_(k, '{') and k in self.pair:
                    for a, b in self.split(k + 1, self.pair[k]):
                        colon = next((c for c in range(a, b) if self.is_(c, ':')), None)
                        if colon is None: continue
                        name, ty = t[self.back(colon - 1)].text, self.type_at(colon + 1, b)
                        old = self.fields.get(name)
                        self.fields[name] = ty if old is None or (old.what, old.kind) == (ty.what, ty.kind) else NOTHING
            elif self.is_(k, '(') and k in self.pair:
                arrow = self.next(self.pair[k] + 1)
                if self.is_(arrow, '->'):
                    end = next((e for e in range(arrow, len(t)) if self.is_(e, '{', ';', 'where')), arrow)
                    ty = self.type_at(arrow + 1, end); old = self.functions.get(t[n].text)
                    self.functions[t[n].text] = ty if old is None or (old.what, old.kind) == (ty.what, ty.kind) else NOTHING

    # ── blocks and statements ──
    def run(self, i, end):
        out = []
        while i < end:
            t = self.t[i]
            if t.kind == 'id' and t.text == 'use': text, i = self.use(i, end)
            elif t.kind == 'id' and t.text == 'let': text, i = self.let(i, end)
            elif t.kind == 'id' and t.text == 'fn': text, i = self.function(i)
            elif t.kind == 'id' and t.text == 'for': text, i = self.loop(i, end)
            elif t.kind == 'id' and t.text == 'macro_rules' and self.is_(i + 1, '!') and self.next(self.next(i + 2) + 1) in self.pair:
                j = self.pair[self.next(self.next(i + 2) + 1)]; text, seen = '', set()
                for w in range(i, j + 1):   # the types in a macro are not known: every line with a word of the old module
                    word = self.t[w].text
                    if self.mentions and self.t[w].kind == 'id' and self.t[w].line not in seen and (word in TYPES or word in FORM or word in READ or word in GONE or word in OLD):
                        seen.add(self.t[w].line); text += self.note('LEFT', w, f'`{word}` in a macro: this script does not know the types there')
                    text += word
                i = j + 1
            elif self.is_(i, '|') and (self.back(i - 1) < 0 or self.is_(self.back(i - 1), '(', ',', '=', '{', '=>', 'move', ';', 'return')):
                text, i = self.closure(i, end)
            elif t.kind == 'p' and t.text == '{' and i in self.pair:
                text, i = self.block(i)
            elif t.kind == 'p' and t.text == '[' and i in self.pair:
                text, i = '[' + self.list(i + 1, self.pair[i]) + ']', self.pair[i] + 1
            elif t.kind == 'id' or t.text == '(' and i in self.pair: text, _, i = self.primary(i, end)
            elif t.kind == 'p' and t.text == '.':   # behind `list[0]`, `?`, `}`
                text, _, k = self.chain('', NOTHING, i, end); text, i = (text, k) if k > i else ('.', i + 1)
            elif t.kind == 'com':
                text, i = t.text, i + 1
                if 'symplex::units' in text:
                    text += self.note('LOOK', i - 1, 'a comment about the old module; an example in a comment is not rewritten')
            elif t.kind == 'str':
                text, i = t.text, i + 1
                if self.scope.old and re.search(r' \[1\]', text):
                    text += self.note('LEFT', i - 1, 'a pure number is printed without the `[1]`')
            else: text, i = t.text, i + 1
            out.append(text)
        return ''.join(out)

    def block(self, i):
        outer = self.scope; self.scope = Scope(outer)
        if self.pending: self.scope.names.update(self.pending); self.pending = None
        self.arms(i + 1, self.pair[i])
        text = '{' + self.run(i + 1, self.pair[i]) + '}'
        self.scope = outer
        return text, self.pair[i] + 1

    def hide(self, i, j):
        """The names that a pattern binds: their types are not known, whatever the name was before."""
        for k in range(i, j):
            if self.t[k].kind == 'id' and re.match(r'(r#)?[a-z_]', self.t[k].text) and not self.is_(self.next(k + 1), '(', '::'):
                self.scope.names[self.t[k].text] = NOTHING

    def arms(self, i, j):
        """The patterns of a `match`, before its arms are read."""
        at = k = i
        while k < j:
            if self.is_(k, '=>'):
                self.hide(at, next((c for c in range(at, k) if self.is_(c, 'if')), k)); at = k + 1
            elif self.is_(k, ',', ';'): at = k + 1
            elif self.t[k].kind == 'p' and k in self.pair:
                block = self.t[k].text == '{'; k = self.pair[k]
                if block and not self.is_(self.next(k + 1), '=>', '|', 'if', '@'): at = k + 1
            k += 1

    def list(self, i, j):
        """Expressions between commas."""
        parts, out, at = self.split(i, j), [], i
        for a, b in parts:
            text, value = self.expression(a, b); out += [self.text(at, a), text]; at = b
            if value.items == 'unnamed': out.append(self.note('LOOK', a, UNIT_NOW))
        return ''.join(out) + self.text(at, j)

    def function(self, i):
        name = self.next(i + 1); k = self.next(name + 1)
        while k < len(self.t) and not self.is_(k, '(', '{', ';'): k += 1
        if not self.is_(k, '(') or k not in self.pair: return self.t[i].text, i + 1
        self.pending = {}
        for a, b in self.split(k + 1, self.pair[k]):
            colon = next((c for c in range(a, b) if self.is_(c, ':')), None)
            if colon is not None: self.pending[self.t[self.back(colon - 1)].text] = self.type_at(colon + 1, b)
        pending, self.pending = self.pending, None
        text = self.run(k + 1, self.pair[k])
        end = self.pair[k]
        while end < len(self.t) and not self.is_(end, '{', ';'): end = self.pair[end] + 1 if end != self.pair[k] and self.is_(end, '[', '(') and end in self.pair else end + 1
        text = self.text(i, k + 1) + text + self.run(self.pair[k], end)
        self.pending = pending if self.is_(end, '{') else None
        return text, end

    def loop(self, i, end):
        k = i + 1
        while k < end and not self.is_(k, 'in', '{', '<'): k += 1
        if self.is_(k, 'in'):
            for t in self.t[i + 1:k]:
                if t.kind == 'id': self.scope.names[t.text] = NOTHING
        return self.text(i, k), k

    def closure(self, i, end):
        k = i + 1
        while k < end and not self.is_(k, '|'): k += 1
        if k >= end: return self.t[i].text, i + 1
        stop, outer = k + 1, self.scope
        while stop < end and not self.is_(stop, ',', ';', ')'):
            stop = self.pair[stop] + 1 if self.t[stop].kind == 'p' and stop in self.pair else stop + 1
        self.scope = Scope(outer)
        for a, b in self.split(i + 1, k):
            colon = next((c for c in range(a, b) if self.is_(c, ':')), b)
            for t in self.t[a:colon]:
                if t.kind == 'id': self.scope.names[t.text] = self.type_at(colon + 1, b) if colon < b else NOTHING
        text = self.run(i + 1, k) if k > i + 1 else ''
        body, _ = self.expression(k + 1, stop)
        self.scope = outer
        return '|' + text + '|' + body, stop

    def use(self, i, end):
        j = next((k for k in range(i, end) if self.is_(k, ';')), None)
        if j is None: return self.t[i].text, i + 1
        text = self.text(i, j + 1); flat = re.sub(r'\s+', '', re.sub(r'\s+as\s+', '@', text[3:-1]))
        scope = self.scope
        m = re.match(r'(?:::)?symplex::units(?:::(.*))?$', flat)
        if not m:
            if re.search(r'symplex::\{.*\bunits\b', flat):
                scope.old = True; scope.use = len(self.uses); self.uses.append(True); self.count['use'] += 1
                marks = []
                def nested(m):
                    keep, more, _ = self.imported(re.sub(r'\s+', '', re.sub(r'\s+as\s+', '@', m.group(1) or 'self')), i)
                    marks.extend(more); return 'quantities::{' + ', '.join(['unit::*'] + (['*'] if '*' in keep else list(dict.fromkeys(keep)))) + '}'
                text = re.sub(r'\bunits\b(?:\s*::\s*(\{(?:[^{}]|\{[^{}]*\})*\}|[\w:*]+(?:\s+as\s+\w+)?))?', nested, text)
                return text + ''.join(marks), j + 1
            if re.search(r'\bsymplex::(\{.*)?units\b', text): text += self.note('LEFT', i, 'an import of `symplex::units` that this script does not read')
            return text, j + 1
        keep, marks, relevant = self.imported(m.group(1) or 'self', i)
        if not relevant: return text + ''.join(marks), j + 1
        self.count['use'] += 1
        first = not getattr(scope, 'imported', None)
        if first: scope.imported = set(); scope.old = True; scope.use = len(self.uses); self.uses.append(False)
        keep = [k for k in dict.fromkeys(keep) if k not in scope.imported and '*' not in scope.imported]
        scope.imported.update(keep)
        if '*' in keep: keep = ['*']
        if first: new = f'\x03{scope.use}:{", ".join(keep)}\x04'
        elif keep: new = 'use symplex::quantities::' + (keep[0] if len(keep) == 1 else '{' + ', '.join(keep) + '}') + ';'
        else:   # nothing is left of this line
            n = j + 1
            if n < len(self.t) and self.t[n].kind == 'ws' and '\n' in self.t[n].text: return '\x05' + ''.join(marks), j + 1
            return ''.join(marks), j + 1
        return new + ''.join(marks), j + 1

    def imported(self, what, i):
        """What a list of the old module becomes: (the names, the marks, is any of them known?)."""
        names = re.findall(r'(?:\w+::)*[\w*]+(?:@\w+)?', what.replace('{', ',').replace('}', ','))
        keep, marks, relevant = [], [], False
        prefix = (re.match(r'((?:\w+::)*)\{', what) or ['', ''])[1]
        for name in names:
            if name.endswith('::'): continue
            path = (prefix + name).split('::'); last, _, short = path[-1].partition('@'); path[-1] = last
            if last == '*' and path[0] in ('*', 'si'): keep.append('*'); relevant = True
            elif 'constants' in path or last in NATURE: relevant = True
            elif last in TYPES and short and short not in self.alias: relevant = True; keep.append(f'{NEW(last)} as {short}'); marks.append(self.note('LEFT', i, f'`{last} as {short}`: this script knows the type by its own name only'))
            elif last in TYPES: relevant = True; keep += [] if last == 'Dimensionless' and self.ratio != 'Ratio' else [NEW(last)]
            elif last in QUIET: relevant = True
            elif last == '*' or path[0] == 'prelude': relevant = True
            else: marks.append(self.note('LEFT', i, f'`{last}`: ' + self.gone(last)))
        return keep, marks, relevant

    def gone(self, name):
        return GONE.get(name) or ('write `<kind::Force as QuantityKind>::Dim`, or `Times<A, B>` in a signature'
                                  if name.endswith('Dim') else 'it has no other form in `symplex::quantities`')

    def let(self, i, end):
        """`let NAME: TYPE = EXPRESSION;` and `let (A, B) = (…, …);`"""
        previous = self.back(i - 1)
        if self.is_(previous, 'if', 'while', '&&'):
            k = next((c for c in range(i + 1, end) if self.is_(c, '=')), i + 1); self.hide(i + 1, k)
            return self.text(i, k), k
        k = i + 1
        while k < end and not self.is_(k, '=', ';'):
            k = self.pair[k] + 1 if self.t[k].kind == 'p' and k in self.pair else k + 1
        colon = next((c for c in range(i, k) if self.is_(c, ':')), None)
        pattern_end = k if colon is None else colon
        names = [t.text for t in self.t[i + 1:pattern_end] if t.kind == 'id' and t.text not in ('mut', 'ref', '_')]
        said = self.type_at(colon + 1, k) if colon is not None else NOTHING
        head = self.text(i, pattern_end) + (self.run(pattern_end, k) if colon is not None else '')
        if not self.is_(k, '='):
            for n in names: self.scope.names[n] = said
            return head, k
        stop = k + 1
        while stop < end and not self.is_(stop, ';'):
            stop = self.pair[stop] + 1 if self.t[stop].kind == 'p' and stop in self.pair else stop + 1
        body, value = self.expression(k + 1, stop, said.kind if said.quantity else None)
        if said.what: value = said
        if len(names) == 1: self.scope.names[names[0]] = value
        else:
            for n, v in zip(names, value.items if value.items and len(value.items) == len(names) else [NOTHING] * len(names)):
                self.scope.names[n] = v
        return head + '=' + body, stop

    # ── expressions ──
    def expression(self, i, end, want=None):
        """Operands and operators; what is no such thing is rewritten word for word."""
        a = self.next(i, end); b = self.back(end - 1) + 1
        if a >= b: return self.text(i, end), NOTHING
        out, value, op, k = [self.text(i, a)], None, None, a
        while k < b:
            prefix = k
            while k < b and self.is_(k, '&', '-', '*', 'mut', '&&'): k = self.next(k + 1, b)
            signs = self.text(prefix, k)
            if k < b and self.t[k].kind == 'num':
                text, v, k = self.t[k].text, INTEGER if re.fullmatch(r'[\d_]+(i64)?', self.t[k].text) else NOTHING, k + 1
            elif k < b and (self.t[k].kind == 'id' and self.t[k].text not in ('if', 'match', 'for', 'while', 'loop', 'return', 'unsafe', 'move', 'let')
                            or self.t[k].text == '(' and k in self.pair):
                text, v, k = self.primary(k, b, want if prefix == a or not signs.strip('-& \n') else None)
            else:
                rest = self.run(prefix, b)
                return ''.join(out) + rest + self.text(b, end), NOTHING
            out += [signs, text]
            if op is None: value = v
            elif op in '+-' and v.what == value.what and v.kind == value.kind: pass
            elif op in '*/' and value.what in ('quantity', 'ex') and v.what == 'integer': pass
            elif op == '*' and value.what == 'integer' and v.what in ('quantity', 'ex'): value = v
            elif op in '*/' and value.quantity and v.quantity: value = UNNAMED
            elif op in '*/' and (value.quantity or v.quantity) and not {value.what, v.what} - {'quantity', None}: value = PERHAPS
            elif {value.what, v.what} <= {'ex', 'integer'}: value = EX
            elif {value.what, v.what} <= {'ex', 'integer', 'plain'}: value = PLAIN
            else: value = NOTHING
            n = self.next(k, b)
            if n < b and self.is_(n, '+', '-', '*', '/'):
                op = self.t[n].text; k = self.next(n + 1, b); out.append(self.text(self.back(n - 1) + 1, k))
                continue
            if n < b: return ''.join(out) + self.run(k, b) + self.text(b, end), NOTHING
            break
        return ''.join(out) + self.text(b, end), value or NOTHING

    def alone(self, i, k):
        """Does the operand `i..k` stand alone, so that a product in its place needs no parentheses?"""
        p, n = self.back(i - 1), self.next(k)
        return (p >= 0 and self.is_(p, '=', '(', ',', '{', ';', 'return')) and (n < len(self.t) and self.is_(n, ';', ',', ')', '}'))

    def primary(self, i, end, want=None):
        """An operand with the methods behind it: (text, what it is, the token after it)."""
        t = self.t[i]
        if t.text == '(' and t.kind == 'p':
            j = self.pair[i]; parts = self.split(i + 1, j)
            called = self.back(i - 1)
            if called >= 0 and self.t[called].kind == 'id' and self.t[called].text not in ('return', 'in', 'if', 'match', 'let', 'while') and called == i - 1:
                return '(' + self.list(i + 1, j) + ')', NOTHING, j + 1
            if len(parts) == 1 and parts[0][1] == j:
                text, value = self.expression(i + 1, j, want)
                return self.chain('(' + text + ')', value, j + 1, end, want)
            items, text, at = [], '', i + 1
            for a, b in parts:
                s, v = self.expression(a, b); text += self.text(at, a) + s; items.append(v); at = b
            return '(' + text + self.text(at, j) + ')', Value('tuple', None, items), j + 1
        # a path: `symplex::units::si::Length::symbol`
        path, k = [self.alias.get(t.text, t.text) if self.scope.old else t.text], i + 1
        while k + 1 < end and self.is_(k, '::') and self.t[k + 1].kind == 'id': path.append(self.t[k + 1].text); k += 2
        full = path[:]; old = self.scope.old
        if path[0] == 'symplex' and len(path) > 2 and path[1] == 'units': path = path[2:]; old = True
        elif path[0] == 'units' and len(path) > 1 and old: path = path[1:]
        while len(path) > 1 and path[0] in ('si', 'constants', 'calculus', 'inference', 'dim', 'qty', 'conv_factors'): path = path[1:]
        lead = 'symplex::quantities::' if full[:2] == ['symplex', 'units'] or full[0] == 'units' and old and len(full) > 1 else ''
        unit = 'symplex::quantities::unit::' if lead else ''
        name = path[0]; macro = self.is_(k, '!') and self.next(k + 1) in self.pair
        if macro: return self.macro(i, k, path[-1], old, end)
        if not old: return self.plain(i, k, end, want)
        call = k if self.is_(k, '(') and k in self.pair else None
        if name in TYPES and len(path) == 2 and call is not None: return self.static(i, name, path[1], call, end, lead, unit, want)
        if name in TYPES and len(path) == 2 and call is None and self.units.get((name, path[1])):   # `map(Length::meters)`
            u, new = self.units[name, path[1]], self.ratio if name == 'Dimensionless' and not lead else lead + NEW(name)
            self.count['constructor'] += 1; mark = (lambda w: w) if lead else self.unit
            if path == ['Frequency', 'rpm']: return f'|x: &Ex| (x * {unit}{mark("RPM")}).to_frequency()', NOTHING, k
            if re.fullmatch(r'\w+', u): return f'|x: &Ex| x * {unit}{mark(u)}', NOTHING, k
            u = re.sub(r'\b[A-Z][A-Z_]+', lambda m: unit + mark(m.group(0)), u)
            if not lead: self.name(name)
            return f'|x: &Ex| {new}::{WORD.get(name, "of")}(x * ({u}))', NOTHING, k
        if path[-1] in NATURE and call is not None and (len(path) == 1 or full[-2] == 'constants'):
            const, kind = NATURE[path[-1]]; self.count['constant of nature'] += 1
            return self.chain(f'{unit}{const if lead else self.unit(const)}.constant({self.list(call + 1, self.pair[call])})', Q(kind) if kind else UNNAMED, self.pair[call] + 1, end, want)
        if name == 'ConstDim' and len(path) == 2:
            for ty in TYPES:
                if re.sub(r'(?<!^)([A-Z])', r'_\1', ty).upper() == path[1]:
                    self.count['ConstDim'] += 1; text = f'{lead}{self.name(ty)}::dimension()'
                    while self.is_(k, '.') and self.t[k + 1].text in ('mul', 'div', 'pow') and k + 2 in self.pair:
                        if self.t[k + 1].text == 'pow' and not re.fullmatch(r'-?\d', self.text(k + 3, self.pair[k + 2])): break
                        j = self.pair[k + 2]; text += f'.checked_{self.t[k + 1].text}({self.list(k + 3, j)}).unwrap()'; k = j + 1
                    return self.chain(text, Value('dimension'), k, end)
        if name in TYPES and len(path) == 2 and call is None and path[1] in ('eval_f64', 'to_latex'):   # `map(Force::eval_f64)`
            self.count['read'] += 1; return f'|q: &{lead}{self.name(name) if not lead else NEW(name)}| q.si().{path[1]}()', NOTHING, k
        if name in TYPES and len(path) == 2 and call is None and path[1] in CHANGED:
            return self.text(i, k) + self.note('LOOK', i, CHANGED[path[1]]), NOTHING, k
        if name in TYPES:
            self.count['Dimensionless -> Ratio'] += name == 'Dimensionless'; self.count['path'] += bool(lead)
            return ('' if name == 'Dimensionless' and self.ratio != 'Ratio' else lead) + '::'.join([self.name(name)] + path[1:]), NOTHING, k
        if name == 'AsRef' and re.match(r'\s*<\s*Ex\s*>', self.text(k, k + 5)):
            return self.text(i, k) + self.note('LEFT', i, 'a quantity is no `AsRef<Ex>`: hand over `q.si()`'), NOTHING, k
        if name in ('DiffWrt', 'IntWrt'):
            return self.text(i, k) + self.note('LEFT', i, f'`{name}`: every pair of quantities has `diff` and `integrate`, with `DimDiv` and `DimMul` behind them'), NOTHING, k
        if name in GONE and (lead or not self.scope.find(name).what) or name.endswith('Dim') and name[:-3] in TYPES:
            self.types.add(self.scope.use); return self.text(i, k) + self.note('LEFT', i, f'`{name}`: ' + self.gone(name)), NOTHING, k
        return self.plain(i, k, end, want)

    def plain(self, i, k, end, want):
        """A name, a field or a call of a function of the program."""
        name = self.t[i].text; value = self.scope.find(name) if k == i + 1 else NOTHING; text = self.text(i, k)
        if not self.scope.old:
            if not self.anywhere: return text, NOTHING, k
            value = NOTHING if value.quantity else value   # listed there, not rewritten
        if self.is_(k, '(') and k in self.pair:
            text += '(' + self.list(k + 1, self.pair[k]) + ')'; value = self.said(self.functions, self.t[k - 1].text); k = self.pair[k] + 1
        elif self.is_(k, '.') or self.is_(self.next(k), '.'):
            n = self.next(k); f = self.next(n + 1)
            while self.is_(n, '.') and f < end and self.t[f].kind in ('id', 'num') and not self.is_(f + 1, '(', '::'):   # self.motor.mass
                value = self.field(f); text += self.text(k, f + 1); k = f + 1
                n = self.next(k); f = self.next(n + 1)
        if name == 'ctx' or value.what is None and re.fullmatch(r'\w*ctx\w*|c', name):
            n = self.next(k)
            if self.is_(n, '.') and self.t[self.next(n + 1)].text in ('int', 'rational', 'symbol', 'pi', 'e', 'symbol_with', 'zero', 'one'):
                m = self.next(n + 1); p = self.next(m + 1)
                if self.is_(p, '(') and p in self.pair:
                    return self.chain(text + self.text(k, p) + '(' + self.list(p + 1, self.pair[p]) + ')', EX, self.pair[p] + 1, end, want)
            if name != 'c': value = PLAIN   # nothing that a context gives is a quantity
        return self.chain(text, value, k, end, want)

    def field(self, f):
        return self.said(self.fields, self.t[f].text)

    def said(self, names, name):
        """The type that this file gives a function or a field; another file may have one of the same name."""
        value = names.get(name, NOTHING)
        return value if (self.scope.old if value.quantity or value.what == 'wrapped' else name not in self.elsewhere) else NOTHING

    def printed(self, i, j):
        """The arguments of `println!` and the like: a product without a name printed no unit, and has one now."""
        out, at = [], i
        for a, b in self.split(i, j):
            n = self.next(a, b); eq = self.next(n + 1, b)
            start = eq + 1 if n < b and self.t[n].kind == 'id' and self.is_(eq, '=') else a   # `mass = m`
            text, value = self.expression(start, b)
            if value.items == 'unnamed':
                bare = text.strip(); lead = text[:len(text) - len(text.lstrip())]
                text = lead + dotted(re.sub(r'^&\s*(?=[\w.]+$)', '', bare)) + '.si()'; self.count['printed without a unit'] += 1
            elif value.items == 'perhaps': text += self.note('LOOK', a, UNIT_NOW)
            elif value.what == 'dimension': text += self.note('LOOK', a, 'a dimension prints in base units now, `kg·m/s²` for `Force`')
            if n < b and self.t[n].kind == 'str':
                for name in dict.fromkeys(re.findall(r'(?<!\{)\{(\w+)(?::[^}]*)?\}', self.t[n].text)):
                    v = self.scope.find(name)
                    if v.items in ('unnamed', 'perhaps'): text += self.note('LOOK', n, f'`{name}`: {UNIT_NOW}')
                    if v.what == 'dimension': text += self.note('LOOK', n, f'`{name}`: a dimension prints in base units now, `kg·m/s²` for `Force`')
            out += [self.text(at, start), text]; at = b
        return ''.join(out) + self.text(at, j)

    def macro(self, i, k, name, old, end):
        o = self.next(k + 1); j = self.pair[o]; inner = (o + 1, j); head = self.text(i, o + 1)
        if name in ('syms', 'vars') and (self.scope.old or self.anywhere):
            semi = next((s for s in range(o, j) if self.is_(s, ';')), o)
            for t in self.t[semi:j]:
                if t.kind == 'id': self.scope.names[t.text] = EX
            return self.text(i, j + 1), NOTHING, j + 1
        if name in ('expr', 'eq', 'matrix') and (old or self.anywhere): return self.chain(self.text(i, j + 1), EX if name == 'expr' else PLAIN, j + 1, end)
        if not old: return head + self.run(*inner) + self.t[j].text, NOTHING, j + 1
        if name == 'dim': return self.dim(i, o, j, end)
        if name == 'assert_dim':
            parts = self.split(*inner)
            if len(parts) >= 2:
                kind = self.type_at(*parts[1]).kind
                text, value = self.expression(*parts[0], kind)
                self.count['assert_dim'] += 1
                if kind and value.quantity and value.kind == kind: return self.chain(f'{self.name(kind)}::of({text.strip()})', value, j + 1, end)
            return self.text(i, j + 1) + self.note('LEFT', i, '`assert_dim!`: write `let _: &T = &e;`'), NOTHING, j + 1
        if name == 'const_assert_dim' and self.const_unit(*inner): return self.const_unit(*inner), NOTHING, j + 1
        if name == 'const_assert_dim': return self.note('LEFT', i, '`const_assert_dim!`: ' + GONE[name]) + self.text(i, j + 1), NOTHING, j + 1
        if name == 'quantities': return self.text(i, j + 1), NOTHING, j + 1
        if name in PRINT: return head + self.printed(*inner) + self.t[j].text, NOTHING, j + 1
        return head + self.list(*inner) + self.t[j].text, NOTHING, j + 1

    def const_unit(self, i, j):
        """`const_assert_dim!(ConstDim::MASS.mul(ConstDim::ACCELERATION), ConstDim::FORCE, "…")` as a unit in a `const`."""
        parts = self.split(i, j)
        if len(parts) < 2: return None
        kinds = {re.sub(r'(?<!^)([A-Z])', r'_\1', t).upper(): t for t in TYPES}
        right = re.fullmatch(r'\s*ConstDim::([A-Z_]+)\s*', self.text(*parts[1])); left = re.sub(r'\s+', '', self.text(*parts[0]))
        if not right or right.group(1) not in kinds: return None
        names = re.findall(r'ConstDim::([A-Z_]+)', left); units = [SI_CONST.get(kinds.get(n)) for n in names]
        shape = re.sub(r'ConstDim::[A-Z_]+', '\x06', left)
        if None in units or not re.fullmatch('\x06' + r'(\.(mul|div)\(\x06\)|\.pow\(-?\d+\))*', shape): return None
        text = re.sub(r'\.pow\((-?\d+)\)', r'.pow::<{ \1 }>()', shape).replace('.mul(', '.times(').replace('.div(', '.per(')
        for u in units: text = text.replace('\x06', re.sub(r'\b[A-Z][A-Z_]+', lambda m: self.unit(m.group(0)), u), 1)
        self.count['const_assert_dim'] += 1; why = self.text(*parts[2]).strip().strip('"') if len(parts) > 2 else ''
        to = kinds[right.group(1)]
        return f'// {why}\n' * bool(why) + f'const _: Unit<kind::{self.name(to)}> = {text}.{"choose" if to in WORD else "named"}()'

    def dim(self, i, o, j, end):
        """`dim!(ctx, T: formula)` stays as it is; some formulas have another meaning or none."""
        comma = next((c for c in range(o, j) if self.is_(c, ',')), None)
        colon = next((c for c in range(comma or o, j) if self.is_(c, ':')), None)
        if comma is None or colon is None: return self.text(i, j + 1), NOTHING, j + 1
        ty = self.type_at(comma + 1, colon); formula = self.text(colon + 1, j); marks = []
        text = self.text(i, comma + 1) + self.run(comma + 1, colon) + ':' + formula + ')'
        self.count['dim!'] += 1
        words = [t for t in self.t[colon + 1:j] if t.kind not in ('ws', 'com')]
        terms = ''.join('x' if t.kind == 'id' else '1' if t.kind == 'num' else t.text for t in words)
        # A sum of names, with numbers beside them, keeps the name that they have; everything else is a product without one.
        named = re.fullmatch(r'-?(1\*)*x([*/]1)*([-+](1\*)*x([*/]1)*)*', terms)
        kinds = {self.scope.find(t.text).kind for t in words if t.kind == 'id'} - {None}
        if ty.kind in ('AngularVelocity', 'AngularAcceleration', 'Frequency') and not named:
            marks.append(self.note('LEFT', i, f'a 1/s is rad/s or Hz: write it with the operators, `{ty.kind}::{WORD[ty.kind]}(…)`, if that is what it counts'))
        if named and ty.kind and kinds - {ty.kind}:
            marks.append(self.note('LEFT', i, f'the formula is a {min(kinds - {ty.kind})}: another name of the same dimension is `{NEW(ty.kind)}::of(q.unnamed())`'))
        if ty.kind == 'Temperature':
            marks.append(self.note('LEFT', i, 'a temperature that comes out of a product: `Temperature::above_zero(…)`'))
        for t in self.t[colon + 1:j]:
            v = self.scope.find(t.text) if t.kind == 'id' else NOTHING
            if v.quantity and v.kind == 'Temperature' and ty.kind != 'Temperature':
                marks.append(self.note('LEFT', i, f'the temperature `{t.text}` enters no product: bind `{t.text}.absolute()`, or declare a `TemperatureDifference`')); break
        if re.search(r'\^\s*(\(\s*-?\s*\d+\s*/\s*(?![12]\b)\d+|\(?\s*-?\s*(1[3-9]|[2-9]\d|\d{3,})\b)', formula):
            marks.append(self.note('LEFT', i, 'only a pure number has a power that is not whole or half, or beyond 12'))
        return self.chain(text + ''.join(marks), ty if ty.what else Q(None), j + 1, end)

    def raw(self, a, b):
        """An argument that has to be an `&Ex`: `&m` of a quantity is `m.si()`."""
        s = self.next(a, b); amp = self.is_(s, '&'); text, value = self.expression(self.next(s + 1, b) if amp else a, b)
        if value.quantity: return self.text(a, s) + dotted(text) + '.si()', value
        return (self.text(a, s) + '&' if amp else '') + text, value

    def owned(self, a, b):
        """An argument that has to be an `Ex`: `&x` is `x.clone()`."""
        s = self.next(a, b); amp = self.is_(s, '&'); text, value = self.expression(self.next(s + 1, b) if amp else a, b)
        text = text.strip()
        if value.quantity: return dotted(text) + '.si().clone()'
        if re.fullmatch(r'expr!\(\s*\w+\s*,\s*\w+\s*\)', text): return text + '.clone()'   # a single name: `&x`
        if not amp: return text
        simple = re.fullmatch(r'[\w.:]+(\([^()]*\))?', text)
        if simple and value.what == 'ex' and '(' in text: return text   # `&ctx.int(5)`: a temporary
        return (text if simple else f'({text})') + '.clone()'

    def static(self, i, ty, *rest):
        out = self.static_(i, ty, *rest)
        if re.search(rf'(?<!::)\b{NEW(ty)}\b', out[0]): self.name(ty)
        return out

    def static_(self, i, ty, fn, call, end, lead, unit, want):
        """`Length::meters(&e)` and the other functions of the types."""
        mark = (lambda u: u) if lead else self.unit   # with a written path the import brings nothing
        j = self.pair[call]; parts = self.split(call + 1, j); new = self.ratio if ty == 'Dimensionless' and not lead else lead + NEW(ty); k = j + 1
        def product(number, u):
            if ' ' in u or 'pow' in u:
                u = re.sub(r'\b[A-Z][A-Z_]+', lambda m: unit + mark(m.group(0)), u)
                return f'{new}::{WORD.get(ty, "of")}({number} * ({u}))'
            text = f'{number} * {unit}{mark(u)}'
            return text if self.alone(i, k) else f'({text})'
        def si(number):
            return product(number, SI[ty]) if ty in SI else f'{new}::from_si({number})'
        args = lambda: [self.expression(a, b)[0].strip() for a, b in parts]
        if fn == 'symbol':
            self.count['symbol'] += 1; name = self.text(*parts[1]).strip() if len(parts) == 2 else ''
            text = f'{new}::symbol({self.list(call + 1, j)}).unwrap()'
            seen = self.scope.find('"' + name)
            if seen.quantity and seen.kind != ty: text += self.note('LEFT', i, f'the symbol {name} is a {seen.kind} already: `symbol` returns an error if the dimension is another one')
            elif name.startswith('"'):
                self.scope.names['"' + name] = Q(ty)
                other, line = self.symbols.setdefault(name, (ty, self.t[i].line))
                if other != ty: text += self.note('LOOK', i, f'the symbol {name} is a {other} in line {line} of the old file: in one context the second `symbol` is an error, and `unwrap` panics; take two names')
            return self.chain(text, Q(ty), k, end, want)
        if fn in ('constant', 'rational') and len(parts) == (2 if fn == 'constant' else 3):
            a = args(); a[0] = a[0].lstrip('& '); self.count[fn] += 1
            return self.chain(si(f'{a[0]}.int({a[1]})' if fn == 'constant' else f'{a[0]}.rational({a[1]}, {a[2]})'), Q(ty), k, end, want)
        if fn == 'from_ex' and len(parts) == 1:
            self.count['from_ex'] += 1
            return self.chain(f'{new}::from_si({self.owned(*parts[0])})', Q(ty), k, end, want)
        if fn == 'zero': return self.chain(f'{new}::zero({self.list(call + 1, j)})', Q(ty), k, end, want)
        if (ty, fn) in self.units and len(parts) == 1:
            u = self.units[ty, fn]; s = self.next(parts[0][0]); amp = self.is_(s, '&')
            arg, value = self.expression(*parts[0]); arg = arg.strip()
            if ty == 'Angle' and fn == 'from_dimensionless' or ty == 'Torque' and fn == 'from_energy':
                self.count['constructor'] += 1; return self.chain(f'{new}::of({dotted(arg)}.unnamed())', Q(ty), k, end, want)
            if ty == 'Frequency' and fn == 'from_angular_velocity':
                self.count['constructor'] += 1; return self.chain(f'{dotted(arg)}.to_frequency()', Q(ty), k, end, want)
            if u:
                if amp and value.what == 'ex' and arg.endswith(')'): arg = arg.lstrip('& ')   # `&ctx.int(5)`
                if re.search(r'^[^(\[]*[-+/*%]', arg.lstrip('&-* ')) or re.search(r'[)\]]\s*[-+*/]', arg): arg = f'({arg})' if not amp else f'({arg.lstrip("& ")})'
                self.count['constructor'] += 1
                if fn == 'rpm' and ty == 'Frequency': return self.chain(f'({arg} * {unit}{mark("RPM")}).to_frequency()', Q(ty), k, end, want)
                return self.chain(product(arg, u), Q(ty), k, end, want)
        if fn == 'from' and len(parts) == 1:
            arg, value = self.expression(*parts[0]); pair = (value.kind, ty)
            if pair == ('Frequency', 'AngularVelocity'): self.count['from'] += 1; return self.chain(f'{dotted(arg)}.to_angular_velocity()', Q(ty), k, end, want)
            if pair == ('AngularVelocity', 'Frequency'): self.count['from'] += 1; return self.chain(f'{dotted(arg)}.to_frequency()', Q(ty), k, end, want)
            if value.quantity and ty not in WORD:
                self.count['from'] += 1; return self.chain(f'{new}::of({dotted(arg) + ".unnamed()" if value.kind else arg.strip()})', Q(ty), k, end, want)
        if fn == 'dim_name_str' and not parts and ty != 'Dimensionless':
            self.count['name'] += 1; return f'<{lead}kind::{ty} as {lead}QuantityKind>::NAME', NOTHING, k
        why = {'from': 'write `T::of(q)` for a product, `T::of(q.unnamed())` for another name of the same dimension',
               'checked_from_ex': 'write `T::try_from_ex(&e)?`; the symbols carry their dimensions', 'dim_name_str': 'write `q.kind_name()`',
               'dim_symbol_str': 'the unit is part of the text of a quantity'}.get(fn, f'`{ty}::{fn}` has no rule')
        return self.chain(f'{new}::{fn}({", ".join(args())})' + self.note('LEFT', i, why), Q(ty), k, end, want)

    def chain(self, text, value, k, end, want=None):
        """The methods behind an operand whose type is known."""
        open_form = None   # the text before `.rewrite(|e| e`, while further methods can go into it
        def close():
            nonlocal text, open_form
            if open_form is not None:   # `|e| e.subs(&e, ..)` would take the formula for the symbol `e`
                e = next(n for n in ('e', 'form', 'formula', 'the_formula') if not re.search(rf'\b{n}\b', text))
                text = open_form + f'.rewrite(|{e}| {e}' + text + ')'; open_form = None
        while True:
            dot = self.next(k, end)
            if dot < end and self.is_(dot, '?'):
                close(); text += self.text(k, dot + 1); k = dot + 1; value = Q(value.kind) if value.what == 'wrapped' else value; continue
            if dot < end and self.is_(dot, '[') and dot == k and dot in self.pair and text:
                close(); text += '[' + self.list(k + 1, self.pair[k]) + ']'; k = self.pair[k] + 1; value = NOTHING; continue
            if dot >= end or not self.is_(dot, '.'): break
            m = self.next(dot + 1, end)
            if m >= end or self.t[m].kind != 'id': break
            o = self.next(m + 1, end)
            if not (o < end and self.is_(o, '(') and o in self.pair):
                close(); text += self.text(k, m + 1); k = m + 1; value = self.field(m) if value.what is None else NOTHING; continue
            space, name, j = self.text(k, dot), self.t[m].text, self.pair[o]; parts = self.split(o + 1, j); k = j + 1
            args = None
            if name == 'si' and not parts:   # written by this script or by a person: the bare expression
                close(); text += f'{space}.si()'; value = EX; continue
            if value.what == 'wrapped':
                close(); text += f'{space}.{name}({self.list(o + 1, j)})'
                value = Q(value.kind) if name in ('unwrap', 'expect', 'unwrap_or', 'unwrap_or_else') else value if name in ('clone', 'as_ref', 'cloned', 'ok') else NOTHING
                continue
            if value.what is None and self.scope.old and name in TELLING and parts:
                s = self.next(parts[0][0])
                if self.expression(self.next(s + 1) if self.is_(s, '&') else s, parts[0][1])[1].quantity: value = Q(None)
            if value.quantity:
                if name in FORM:
                    self.count['rewrite'] += 1; args = ', '.join(self.raw(a, b)[0].strip() for a, b in parts)
                    if name == 'simplify_full': name = 'simplify'
                    if open_form is None: open_form, text = text + space, ''; space = ''
                    text += f'{space}.{name}({args})'; continue
                if name == 'subs' and len(parts) == 2:
                    s = self.next(parts[0][0]); var = self.expression(self.next(s + 1) if self.is_(s, '&') else s, parts[0][1])[1]
                    s = self.next(parts[1][0]); by = self.expression(self.next(s + 1) if self.is_(s, '&') else s, parts[1][1])[1]
                    if var.what == 'ex' and by.what:
                        self.count['rewrite'] += 1; args = ', '.join(self.raw(a, b)[0].strip() for a, b in parts)
                        if open_form is None: open_form, text = text + space, ''; space = ''
                        text += f'{space}.subs({args})'; continue
                    close()
                    if var.quantity and var.kind and by.what == 'ex':
                        inner = self.expression(self.next(s + 1) if self.is_(s, '&') else s, parts[1][1])[0].strip(); kind = var.kind
                        number = inner if re.fullmatch(r'[\w.]+\([^()]*\)', inner) else f'&{inner}' if re.fullmatch(r'[\w.]+', inner) else f'({inner})'
                        if kind in SI: by_text = f'&({number} * {self.unit(SI[kind])})'
                        else:
                            number = number.lstrip('&') + ('.clone()' if number.startswith('&') else '')
                            by_text = f'&{self.name(kind)}::from_si({number})'
                        self.count['subs with a unit'] += 1
                        text += f'{space}.subs({self.text(*parts[0]).strip()}, {by_text})' + self.note('LOOK', m, 'the number was in SI units; another unit may say it better')
                        continue
                    text += f'{space}.subs({self.list(o + 1, j)})'
                    if not (var.quantity and by.quantity): text += self.note('LEFT', m, '`subs` takes two quantities: give the number a unit, or write `rewrite(|e| e.subs(..))`')
                    continue
                close()
                if name in READ:
                    self.count['read'] += 1; args = ', '.join(self.raw(a, b)[0].strip() for a, b in parts) if name != 'eval_f64_with' else self.list(o + 1, j)
                    if text.endswith('.si()'): text = text[:-5]
                    text += f'{space}.si().{READ[name]}({args})'; value = NOTHING; continue
                if name in ('inner', 'as_ref', 'into_inner', 'into_ex'):
                    self.count['inner'] += 1; text += f'{space}.si()' + ('' if name in ('inner', 'as_ref') else '.clone()'); value = EX; continue
                if name in ('diff', 'integrate'):   # these gave an `Ex`
                    self.count['diff and integrate to an expression'] += 1
                    text += f'{space}.si().{name}({", ".join(self.raw(a, b)[0].strip() for a, b in parts)})'; value = EX; continue
                if name in ('diff_wrt', 'integrate_wrt') and len(parts) == 1:
                    s = self.next(parts[0][0]); var = self.expression(self.next(s + 1) if self.is_(s, '&') else s, parts[0][1])[1]
                    to = (DIFF if name == 'diff_wrt' else INTEGRATE).get((value.kind, var.kind))
                    follows = self.is_(self.next(k, end), '.')
                    if to is None and want and not follows: to = want
                    if to:
                        self.count[name] += 1; text = f'{self.name(to)}::{WORD.get(to, "of")}({text}{space}.{name[:-4]}({self.list(o + 1, j)}))'; value = Q(to)
                        if to == 'Frequency': text += self.note('LOOK', m, 'is that a number of cycles per second?')
                        continue
                    text += f'{space}.{name}({self.list(o + 1, j)})' + self.note('LEFT', m, f'write `T::of(x.{name[:-4]}(&t))` with the type of the result'); value = Q(None); continue
                if name == 'as_qty':
                    self.count['as_qty'] += 1; text += f'{space}{".clone()" if re.fullmatch(r"[\w.]+", text) else ""}.unnamed()'; value = UNNAMED; continue
                if name in ('equals', 'is_zero'):
                    text += f'{space}.{name}({self.list(o + 1, j)})' + self.note('LEFT', m, f'`{name}` answers with a `Truth` now: `.is_true()` if “not known” may count as no' if name == 'equals' else 'write `q.si().is_zero()`, which can answer “not known”')
                    value = NOTHING; continue
                if name == 'into' and want and not parts and not self.is_(self.next(k, end), '.'):
                    self.count['into'] += 1
                    if {value.kind, want} == {'Frequency', 'AngularVelocity'}: text += '.to_angular_velocity()' if want == 'AngularVelocity' else '.to_frequency()'
                    elif value.kind: text = f'{self.name(want)}::{WORD.get(want, "of")}({text}.unnamed())'
                    else: text = f'{self.name(want)}::{WORD.get(want, "of")}({text})'
                    value = Q(want); continue
                if name == 'to_string' and value.items == 'perhaps': text += self.note('LOOK', m, UNIT_NOW)
                if name == 'to_string' and value.items == 'unnamed':
                    self.count['printed without a unit'] += 1; text += f'{space}.si().to_string()'; value = NOTHING; continue
                text += f'{space}.{name}({self.list(o + 1, j)})'
                if name == 'into': text += self.note('LEFT', m, 'write `T::of(q)` for a product, `T::of(q.unnamed())` for another name of the same dimension')
                value = value if name in ('clone', 'simplify') else Q('Dimensionless') if name in ('sin', 'cos', 'tan') else NOTHING
                continue
            close()
            if value.what == 'dimension' and name in ('mul', 'div', 'pow'):   # these stopped at ±127 without a word
                text += f'{space}.{name}({self.list(o + 1, j)})' + self.note('LEFT', m, f'write `checked_{name}`, which answers `None` beyond the range'); continue
            if value.what == 'ex':
                text += f'{space}.{name}(' + (', '.join(self.raw(a, b)[0].strip() for a, b in parts) if name in RAW and parts else self.list(o + 1, j)) + ')'
                value = EX if name in RAW else PLAIN; continue
            text += f'{space}.{name}({self.list(o + 1, j)})'
            if (self.scope.old or self.anywhere) and value.what is None and name in CHANGED:
                text += self.note('LOOK', m, f'the type before `{name}` was not found; {CHANGED[name]}')
            if self.mentions and name in CODEGEN and (name != 'param_unit' or len(parts) == 2 and self.t[self.next(parts[1][0])].kind == 'str'):
                text += self.note('LEFT', m, f'`{name}`: write `{CODEGEN[name]}`; units, not names of uom')
            if self.scope.old and name == 'into' and want: text += self.note('LEFT', m, 'if this was a quantity: `T::of(q)` for a product, `T::of(q.unnamed())` for another name')
            if self.scope.old and name in ('diff_wrt', 'integrate_wrt', 'as_qty', 'into_inner', 'inner', 'eval_f64_with'):
                text += self.note('LEFT', m, f'`{name}`: the type before it was not found; see the table in “From `units` to `quantities`” of the book')
            if value.what is None:
                value = self.functions.get(name, NOTHING) if name not in ('clone', 'unwrap', 'expect') else value
                if value.what not in ('quantity', 'wrapped') or not self.scope.old: value = NOTHING
        close()
        return text, value, k

    def result(self):
        text = self.run(0, len(self.t))
        def imports(m):
            keep = m.group(2)
            if self.uses[int(m.group(1))] and keep == '*' and int(m.group(1)) not in self.types: return 'use symplex::quantities::unit::*;'
            if self.uses[int(m.group(1))]: return 'use symplex::quantities::' + ('{unit::*' + (', ' + keep if keep else '') + '};' if keep else 'unit::*;')
            if not keep: return '\x05'
            return 'use symplex::quantities::' + (keep if ', ' not in keep else '{' + keep + '}') + ';'
        text = re.sub(r'\x03(\d+):([^\x04]*)\x04', imports, text)
        text = re.sub(r'[ \t]*\x05((?:\x01\d+\x02)*)\n', r'\1', text).replace('\x05', '')
        notes, out, line, at = [], [], 1, 0
        for m in re.finditer(r'\x01(\d+)\x02', text):
            out.append(text[at:m.start()]); line += text.count('\n', at, m.start()); at = m.end()
            kind, was, why = self.notes[int(m.group(1))]; notes.append((kind, line, was, why))
        out.append(text[at:])
        return ''.join(out), sorted(set(notes), key=lambda n: (n[1], n[0]))


def rewrite(source, units, elsewhere=frozenset()):
    """(new text, {rule: count}, [(LOOK or LEFT, line, line before, why)]).  `elsewhere`: names of other files behind which
    there are quantities (`quantities_of`)."""
    here = re.search(r'\bunits\b', source)
    if not here and not elsewhere & set(re.findall(r'\w+', source)): return source, {}, []
    r = Rewriter(source, units, elsewhere); r.anywhere = r.anywhere or bool(elsewhere & r.words); text, notes = r.result()
    return text, {k: n for k, n in r.count.items() if n}, notes


def quantities_of(source):
    """The functions and fields of a file whose type is one of the old module, and its types if it hands them on."""
    source = re.sub(r'(?m)//.*$', '', source)
    if not re.search(r'\bsymplex::(\{[^;]*\b)?units\b', source): return set()
    r = Rewriter(source, {}); names = {n for d in (r.functions, r.fields) for n, v in d.items() if v.what in ('quantity', 'wrapped')}
    return names | (TYPES if re.search(r'\bpub(\([^)]*\))?\s+use\s+(::)?symplex::(\{[^;]*\b)?units\b', source) else set())


def table(path=os.path.join(HERE, 'units_map.tsv')):
    rows = (line.rstrip('\n').split('\t') for line in open(path, encoding='utf-8') if line.strip() and not line.startswith('#'))
    return {(r[0], r[1]): (r[3] if len(r) > 3 else '') for r in rows if r[1] not in ('sin', 'cos', 'tan')}


def files(paths):
    for path in paths:
        if os.path.isdir(path):
            for d, dirs, names in os.walk(path):
                dirs[:] = sorted(x for x in dirs if x != 'target' and not x.startswith('.'))
                yield from (os.path.join(d, n) for n in sorted(names) if n.endswith('.rs'))
        else: yield path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('paths', nargs='+', help='files and directories (their *.rs)')
    p.add_argument('--apply', action='store_true', help='write the files')
    p.add_argument('--diff', action='store_true', help='show the changes')
    p.add_argument('--sites', metavar='FILE', help='write every LOOK and LEFT as TSV')
    a = p.parse_args()
    units, total, sites, changed = table(), collections.Counter(), [], 0
    sources = {path: open(path, encoding='utf-8').read() for path in files(a.paths)}
    elsewhere = frozenset().union(*map(quantities_of, sources.values()))
    for path, source in sources.items():
        new, count, notes = rewrite(source, units, elsewhere)
        if new == source and not notes: continue
        changed += new != source; total.update(count); lines = new.split('\n')
        print(f'{path}: ' + (', '.join(f'{n} {rule}' for rule, n in sorted(count.items(), key=lambda x: -x[1])) or 'nothing rewritten'))
        for kind, line, was, why in notes:
            print(f'  {kind} {line}' + (f' (was {was})' if was != line else '') + f': {why}\n      {lines[line - 1].strip()[:150]}')
            sites.append((path, kind, line, was, why, lines[line - 1].strip()))
        if a.diff: sys.stdout.writelines(difflib.unified_diff(source.splitlines(True), new.splitlines(True), path, path))
        if a.apply and new != source: open(path, 'w', encoding='utf-8').write(new)
    left = sum(s[1] == 'LEFT' for s in sites)
    print(f'\n{changed} files, {sum(total.values())} places {"rewritten" if a.apply else "to rewrite"}; to look at: {len(sites) - left}; left to a person: {left}')
    print('`symbol` returns a `Result` now; the script writes `.unwrap()` behind it.' if total['symbol'] else '', end='\n' if total['symbol'] else '')
    if changed and not a.apply: print('Nothing was written: that was a dry run.  Write with --apply, then run `cargo fmt` and `cargo check`.')
    if a.sites:
        with open(a.sites, 'w', encoding='utf-8') as f: f.writelines('\t'.join(map(str, s)) + '\n' for s in sites)


if __name__ == '__main__':
    main()
