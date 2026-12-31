# Rule set `numbers` (packages N2, N3): review D §3 "D-R2" — four rewrites, and the
# sites D lists for a person.
#
#   1  numbers.bigint          BigInt -> Integer; `use num_bigint::BigInt;` -> `use symplex::num::Integer;`
#   2  numbers.rational        Ratio<BigInt>, BigRational, Q -> Rational; X::from_integer(n) -> Rational::from(n)
#   3  numbers.trait-imports   use num_traits::{Zero, One, Signed, ToPrimitive}; -> removed
#   4  numbers.complex-import  use num_complex::Complex64; -> use symplex::num::Complex64;
#      numbers.ratio-new       Ratio::new(a, b) / Q::new / BigRational::new: listed (the constructor returns Result)
#      numbers.by-hand         parse_bytes, to_integer, modpow, extended_gcd, magnitude, to_biguint, Sign::, ..
#      numbers.renames         D-R2x: ctx.from_bigint / from_i128 / from_u64 -> from_integer, from_ratio ->
#                              from_rational, as_bigint -> as_integer
#
# Part 4, C-12: the number types are not in the prelude, so the tool writes the import
# line (`use symplex::num::{Integer, Rational};`) instead of only deleting the old one.
import re

from .lexer import ID
from .chain import call_at, path_before, path_start
from .engine import Rule, RuleSet
from .views import use_items, use_item_edit

NUM_CRATES = ("num_bigint", "num_rational", "num_traits", "num_integer", "num_complex")
INTEGER = "symplex::num::Integer"
RATIONAL = "symplex::num::Rational"
COMPLEX = "symplex::num::Complex64"
EXTGCD = "symplex::num::ExtendedGcd"
# The files that hold the backend: they go on naming its types.
# The files that compare the new types with the old ones: they need both.
ORACLE_FILES = ("tests/proptests/proptest_number_types.rs", "benches/number_types.rs", "tests/v36/v36_s19n_num.rs")
BACKEND_FILES = ("src/base/number/", "src/base/bigfloat.rs")


def _lib(view):
    """The library's own code (not its doctests)?"""
    return view.unit.corpus == "src" and view.kind == "code"


def _backend(view):
    return view.unit.rel.replace("\\", "/").startswith(BACKEND_FILES + ORACLE_FILES)


def _own(view, path):
    """The path of a new type as this view writes it."""
    return path.replace("symplex::", "crate::", 1) if _lib(view) else path
DROP_TRAITS = ("Zero", "One", "Signed", "ToPrimitive")
_OTHER_RATIO = re.compile(r"\bRatio\s*<\s*(?!BigInt\b|Integer\b|num_bigint::BigInt\b)\w")
_Q_LOCAL = re.compile(
    r"\b(?:fn|impl|struct|enum|trait|type)\b[^{;(=]*<[^>{;]*\bQ\b|\b(?:let|const|static|struct|type|enum)\s+(?:mut\s+)?Q\b"
    r"|\|\s*Q\s*[|,:]|\bquantity!\s*\([^;=]*\(\s*Q\s*\)")


_Q_ALIAS = re.compile(r"\btype\s+Q\s*=\s*(?:\w+::)*(?:Ratio\s*<\s*(?:\w+::)*(?:BigInt|Integer)\s*>|BigRational|Rational)\s*;")


def _crate_of(segs):
    """("num_bigint", rest) for a leaf of one of the num crates (directly or through
    symplex's re-export), else (None, segs)."""
    if segs and segs[0] in NUM_CRATES:
        return segs[0], segs[1:]
    if len(segs) >= 2 and segs[0] in ("symplex", "crate") and segs[1] in NUM_CRATES:
        return segs[1], segs[2:]
    return None, segs


_Q_LOCAL_LIB = re.compile(r"\b(?:fn\s+\w+|impl)\s*<[^>(]*\bQ\b|\|Q\||\blet\s+(?:mut\s+)?Q\b")


def _q_alias(view):
    """Is `Q` symplex's rational alias in this view?  "yes" / "no" / "alias" (the file defines
    `type Q = Ratio<BigInt>;` itself) / "local" (the file gives the name to something else)."""
    cached = getattr(view, "_q_alias", None)
    if cached is not None:
        return cached
    if _lib(view):
        # the library has one `Q` outside the two unit modules, and names it through many paths
        code = re.sub(r"(?m)//.*$", "", view.unit.text)
        own = _Q_LOCAL_LIB.search(code) is not None
        view._q_alias = "local" if own else "yes"
        return view._q_alias
    if _Q_ALIAS.search(view.unit.text):
        verdict = "alias"  # `type Q = Ratio<BigInt>;` of the file's own: the name stays, the type moves
    elif _Q_LOCAL.search(view.unit.text):
        verdict = "local"
    else:
        verdict = "no"
        for group in view._use_table().values():
            for (segs, alias, _u, _s) in group:
                if alias:
                    continue
                if segs[-1] == "Q" and segs[0] in ("symplex", "crate", "super"):
                    verdict = "yes"
                if segs[-1] == "*" and segs[0] == "symplex" and segs[-2] in ("prelude", "linprog", "numeric", "data"):
                    verdict = "yes"
    view._q_alias = verdict
    return verdict


DROPPED = {
    "num_bigint": ("BigInt",),
    "num_rational": ("Ratio", "BigRational"),
    "num_traits": DROP_TRAITS,
    "num_integer": ("Integer", "ExtendedGcd"),
    "num_complex": ("Complex64",),
}


def _foreign_ratio(view):
    """Is a bare `Ratio` in this view the one of num-rational?  (`symplex::quantities` has a kind and
    a private struct of that name.)  A doctest imports what it uses; a file may get the name
    from its parent by `use super::*`, but not in the two modules that have their own."""
    cached = getattr(view, "_foreign_ratio", None)
    if cached is None:
        text = view.text if view.kind != "code" else view.unit.text
        # `use num_rational::BigRational;` alone says nothing about `Ratio` (a file may have the kind beside it)
        named = re.search(r"\bnum_rational\s*::\s*(?:\{[^}]*)?(?:\bRatio\b(?!\s+as\b)|\*)"
                          r"|\bRatio\s*(?:::\s*)?<\s*(?:\w+::)*(?:BigInt|Integer)\b", text) is not None
        own = re.search(r"(?:^|/)src/(?:quantities|units)/", view.unit.rel.replace("\\", "/")) is not None
        glob = view.kind == "code" and not own and re.search(r"\buse\s+(?:super::)+\*", text) is not None
        variant = re.search(r"(?m)^\s*Ratio(?:\(|\s*\{|,)", text) is not None and "num_rational" not in text
        cached = view._foreign_ratio = (named or glob) and not variant and not view._local_def("Ratio")
    return cached


def _dropped(segs, alias):
    """Is this `use` leaf one that the import rule removes?  (Then it does not clash with the
    import of the new type that is written in the same pass.)"""
    crate, rest = _crate_of(segs)
    return crate is not None and alias is None and len(rest) == 1 and rest[0] in DROPPED[crate]


class Imports(Rule):
    """One site per `use` item that names a num crate.  The rule id says which of D's four
    items the import belongs to (the first that applies)."""

    library_code = True
    trigger = re.compile(r"\bnum_(?:bigint|rational|traits|integer|complex)\b|\buse\b[^;]*\b(?:Q|BigInt|Ratio)\b")
    ids = ("numbers.bigint", "numbers.rational", "numbers.trait-imports", "numbers.complex-import")

    def __init__(self, rule_id, description):
        self.id = rule_id
        self.description = description

    def find(self, view, cx):
        cached = getattr(view, "_num_import_sites", None)
        if cached is None:
            cached = view._num_import_sites = list(self._all(view))
        return [s for s in cached if s.rule == self.id]

    def _all(self, view):
        lx = view.lx
        q = None
        if _backend(view):
            return
        for use_i, semi, leaves in use_items(lx):
            keep = []
            needs = []
            cats = []
            problems = []
            for (segs, alias, _a, _b) in leaves:
                crate, rest = _crate_of(segs)
                if crate is None and segs[0] == "super" and alias is None and (
                        segs[-1] == "BigInt" or segs[-1] == "Ratio" and _foreign_ratio(view)):
                    crate, rest = ("num_bigint" if segs[-1] == "BigInt" else "num_rational"), segs[-1:]
                if crate is None:
                    if segs[-1] == "Q" and segs[0] in ("symplex", "crate") and alias is None and not _lib(view):
                        if q is None:
                            q = _q_alias(view)
                        if q == "yes":
                            needs.append(RATIONAL)
                            cats.append("numbers.rational")
                            continue
                    keep.append((segs, alias))
                    continue
                name = rest[-1] if rest else ""
                if alias is not None or name in ("*", "") or len(rest) != 1:
                    keep.append((segs, alias))
                    problems.append("`%s`%s" % ("::".join(segs), " as %s" % alias if alias else ""))
                    continue
                if crate == "num_bigint" and name == "BigInt":
                    needs.append(INTEGER)
                    cats.append("numbers.bigint")
                elif crate == "num_rational" and name in ("Ratio", "BigRational"):
                    if name == "Ratio" and _OTHER_RATIO.search(view.unit.text):
                        keep.append((segs, alias))
                        problems.append("`Ratio` is also used with another integer type in this file")
                    else:
                        needs.append(RATIONAL)
                        cats.append("numbers.rational")
                elif crate == "num_traits" and name in DROP_TRAITS:
                    cats.append("numbers.trait-imports")
                elif crate == "num_integer" and name == "Integer":
                    # the trait: its name would collide with the new type, its methods are inherent
                    cats.append("numbers.trait-imports")
                elif crate == "num_integer" and name == "ExtendedGcd":
                    needs.append(EXTGCD)
                    cats.append("numbers.bigint")
                elif crate == "num_complex" and name == "Complex64":
                    needs.append(COMPLEX)
                    cats.append("numbers.complex-import")
                else:
                    keep.append((segs, alias))
                    problems.append("`%s`" % "::".join(segs))
            pos = lx.start[use_i]
            if not cats:
                if problems:
                    rid = "numbers.by-hand"
                    yield _mk(rid, view, pos, None,
                              "imports %s: no 1.0 counterpart is named in D's table (D §3: BigUint, Sign, "
                              "Pow, the free functions of num-integer, ..)" % ", ".join(problems))
                continue
            rid = [r for r in self.ids if r in cats][0]
            edit = use_item_edit(view, use_i, semi, keep)
            if edit is None:
                yield _mk(rid, view, pos, None, "a `pub use` that would become several lines")
                continue
            for p in needs:
                view.use_name(use_i, _own(view, p), ignore=_dropped)
            # the new import must not land on the line that is being removed: register it
            # for the scope; the engine places it after the last remaining `use`
            yield _mk(rid, view, pos, [edit], "", cls="import")
            if problems:
                yield _mk("numbers.by-hand", view, pos, None,
                          "the import keeps %s: no 1.0 counterpart is named in D's table" % ", ".join(problems))


def _mk(rule_id, view, pos, edits, reason, cls="", name=""):
    from .engine import Site, REWRITE, MANUAL
    if edits is None:
        return Site(rule_id, view, pos, MANUAL, reason, (), cls, name)
    return Site(rule_id, view, pos, REWRITE, "", edits, cls, name)


class TypeNames(Rule):
    """The type names in code (outside `use` items)."""

    library_code = True
    trigger = re.compile(r"\b(?:BigInt|BigRational|Ratio|Q|Rational|Complex64)\b")
    ids = ("numbers.bigint", "numbers.rational")

    def __init__(self, rule_id, description):
        self.id = rule_id
        self.description = description

    def find(self, view, cx):
        cached = getattr(view, "_num_type_sites", None)
        if cached is None:
            cached = view._num_type_sites = list(self._all(view))
        return [s for s in cached if s.rule == self.id]

    def _all(self, view):
        lx = view.lx
        unit = view.unit
        if _backend(view):
            return
        in_use = set()
        for use_i, semi, _leaves in use_items(lx):
            in_use.update(range(use_i, semi + 1))
        other_ratio = None
        for i in range(len(lx.kind)):
            if lx.kind[i] != ID or i in in_use:
                continue
            t = lx.text[i]
            if t == "Complex64" and lx.is_p(i - 1, "::"):
                segs = path_before(lx, i) or []
                if _crate_of(segs + [t])[0] == "num_complex":
                    yield _mk("numbers.complex-import", view, lx.start[i], [(
                        lx.start[path_start(lx, i)], lx.end[i], view.use_name(i, _own(view, COMPLEX), ignore=_dropped))],
                        "", cls="path", name=t)
                continue
            if t == "Rational" and _lib(view):
                last, tail = self._from_integer(lx, i)
                if tail:
                    yield _mk("numbers.rational", view, lx.start[i], tail, "", cls="alias", name=t)
                continue
            if t not in ("BigInt", "BigRational", "Ratio", "Q") or lx.is_p(i - 1, ".") or lx.is_p(i - 1, "$"):
                continue
            pos = lx.start[i]
            if lx.is_id(i - 1, "struct") or lx.is_id(i - 1, "enum") or lx.is_id(i - 1, "type") \
                    or lx.is_id(i - 1, "fn") or lx.is_id(i - 1, "mod"):
                continue
            first = i
            if lx.is_p(i - 1, "::"):
                segs = path_before(lx, i) or []
                crate, _rest = _crate_of(segs + [t])
                if crate is None and t == "Q" and _lib(view) and _q_alias(view) != "local":
                    last, tail = self._from_integer(lx, i)
                    if tail:
                        yield _mk("numbers.rational", view, pos, tail, "", cls="alias", name=t)
                    continue
                if crate is None:
                    continue  # `other::BigInt`: someone else's
                first = path_start(lx, i)
            if t == "BigInt":
                if view._local_def("BigInt"):
                    continue
                # inside `Ratio<BigInt>` the rational rule takes the whole type
                if lx.is_p(first - 1, "<") and lx.is_id(first - 2, "Ratio") and lx.is_p(i + 1, ">"):
                    continue
                yield _mk("numbers.bigint", view, pos,
                          [(lx.start[first], lx.end[i], view.use_name(i, _own(view, INTEGER), ignore=_dropped))], "", name=t)
                continue
            if t == "BigRational":
                if view._local_def("BigRational"):
                    continue
                last, tail = self._from_integer(lx, i)
                yield _mk("numbers.rational", view, pos,
                          [(lx.start[first], lx.end[i], view.use_name(i, _own(view, RATIONAL), ignore=_dropped))] + tail, "", name=t)
                continue
            if t == "Ratio":
                if (lx.is_open(i - 1, "{") or lx.is_p(i - 1, ",") or lx.is_close(i - 1, "]")) and lx.up[i] >= 0 and (
                        lx.is_id(lx.up[i] - 2, "enum") or lx.is_id(lx.up[i] - 1) and self._enum_head(lx, lx.up[i])):
                    continue  # the definition of a variant
                if first == i and not _foreign_ratio(view):
                    continue
                end = i
                generic = False
                if lx.is_p(i + 1, "::") and lx.is_p(i + 2, "<"):
                    g = lx.turbofish_end(i + 2)
                    inner = lx.text[i + 3:g] if g > 0 else None
                    generic = True
                    end = g
                elif lx.is_p(i + 1, "<"):
                    g = lx.turbofish_end(i + 1)
                    inner = lx.text[i + 2:g] if g > 0 else None
                    generic = True
                    end = g
                if generic:
                    if inner is None or inner[-1:] not in (["BigInt"], ["Integer"]) or \
                            any(x not in ("BigInt", "Integer", "num_bigint", "symplex", "num", "::") for x in inner):
                        yield _mk("numbers.rational", view, pos, None,
                                  "`Ratio` over another integer type: not `Rational`", name=t)
                        continue
                else:
                    if other_ratio is None:
                        other_ratio = _OTHER_RATIO.search(unit.text) is not None
                    if other_ratio:
                        yield _mk("numbers.rational", view, pos, None,
                                  "this file also uses `Ratio` over another integer type: which one is meant here?",
                                  name=t)
                        continue
                last, tail = self._from_integer(lx, end)
                yield _mk("numbers.rational", view, pos,
                          [(lx.start[first], lx.end[end], view.use_name(i, _own(view, RATIONAL), ignore=_dropped))] + tail, "", name=t)
                continue
            # Q
            if (lx.is_open(i - 1, "{") or lx.is_p(i - 1, ",") or lx.is_close(i - 1, "]")) and lx.up[i] >= 0 \
                    and self._enum_head(lx, lx.up[i]):
                continue  # the definition of a variant
            verdict = _q_alias(view)
            if verdict == "local":
                continue
            if _lib(view):
                # inside the library the alias stays (it is `Rational` once numeric.rs has moved)
                verdict = "alias"
            if verdict == "alias":
                last, tail = self._from_integer(lx, i)
                if tail:
                    yield _mk("numbers.rational", view, pos, tail, "", cls="alias", name=t)
                continue
            if lx.is_p(i + 1, ":") and not lx.is_p(i + 1, "::"):
                continue  # a field or a binding named Q
            if verdict != "yes":
                yield _mk("numbers.rational", view, pos, None,
                          "`Q` is not imported from symplex in this file: is it the rational alias?", name=t)
                continue
            last, tail = self._from_integer(lx, i)
            yield _mk("numbers.rational", view, pos,
                      [(pos, lx.end[i], view.use_name(i, _own(view, RATIONAL), ignore=_dropped))] + tail, "", name=t)

    @staticmethod
    def _enum_head(lx, brace):
        """Does the `{` at token `brace` open the body of an `enum`?"""
        j = brace - 1
        while j >= 0 and brace - j < 40 and not (lx.text[j] in (";", "}", "{")):
            if lx.is_id(j, "enum"):
                return True
            j -= 1
        return False

    @staticmethod
    def _from_integer(lx, i):
        """`X::from_integer(` after the type that ends at token i: the edit that makes it `::from(`."""
        if lx.is_p(i + 1, "::") and lx.is_id(i + 2, "from_float"):
            return i + 2, [(lx.start[i + 2], lx.end[i + 2], "from_f64_exact")]
        if lx.is_p(i + 1, "::") and lx.is_id(i + 2, "from_integer") and not lx.is_open(i + 3, "("):
            return i + 2, [(lx.start[i + 2], lx.end[i + 2], "from")]
        if lx.is_p(i + 1, "::") and lx.is_id(i + 2) and lx.text[i + 2] in ("from_integer", "from") \
                and lx.is_open(i + 3, "("):
            edits = [(lx.start[i + 2], lx.end[i + 2], "from")] if lx.text[i + 2] == "from_integer" else []
            c = lx.mate[i + 3]
            if (lx.is_open(c - 2, "(") and lx.is_close(c - 1, ")") and lx.is_id(c - 3, "into") and lx.is_p(c - 4, ".")
                    and not any(lx.is_p(k, ",") and lx.up[k] == i + 3 for k in range(i + 4, c))):
                edits.append((lx.start[c - 4], lx.end[c - 1], ""))
            return i + 2, edits
        return i, []


class RatioNew(Rule):
    id = "numbers.ratio-new"
    description = ("`Ratio::new(a, b)`, `Q::new`, `BigRational::new`: in the library `Rational::from_parts(a, b)` (the "
                   "old contract, crate-private), outside `Rational::new(a, b).unwrap()`; `new_raw` -> "
                   "`new_raw_reduced` in the library, listed outside")
    library_code = True
    trigger = re.compile(r"\b(?:Ratio|Q|BigRational|Rational)\s*(?:::\s*<[^>]*>\s*)?::\s*new(?:_raw)?\b")
    SCALAR = re.compile(r"-?[0-9][0-9_]*(?:[iu](?:8|16|32|64|128|size))?$")

    def find(self, view, cx):
        lx = view.lx
        if _backend(view):
            return
        lib = _lib(view)
        for i in range(len(lx.kind)):
            if lx.kind[i] != ID or lx.text[i] not in ("new", "new_raw") or not lx.is_p(i - 1, "::"):
                continue
            segs = path_before(lx, i)
            if not segs or segs[-1] not in ("Ratio", "Q", "BigRational", "Rational"):
                continue
            if segs == ["Ratio"] and not _foreign_ratio(view):
                continue
            if segs[-1] == "Ratio" and _OTHER_RATIO.search(view.unit.text):
                yield self.manual(view, lx.start[i], "this file also uses `Ratio` over another integer type", name="new")
                continue
            if lib:
                if segs[-1] == "Q" and _q_alias(view) == "local":
                    continue
                if segs[-1] == "Rational" and lx.text[i] == "new":
                    continue  # the new constructor: migrated already
                new = "from_parts" if lx.text[i] == "new" else "new_raw_reduced"
                yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], new)], name=lx.text[i])
                continue
            c = call_at(lx, i)
            if c is None:
                continue
            if segs[-1] == "Q" and _q_alias(view) not in ("yes", "alias"):
                continue
            n = c.close_i + 1
            read = lx.is_p(n, "?") or (lx.is_p(n, ".") and lx.is_id(n + 1) and lx.text[n + 1] in (
                "unwrap", "expect", "is_err", "is_ok", "unwrap_err", "map", "map_err", "ok"))
            if lx.text[i] == "new_raw":
                yield self.manual(view, lx.start[i], "`new_raw` has no public counterpart on `Rational` (D §2.4)",
                                  name="new_raw")
                continue
            edits = [] if read else [(lx.end[c.close_i], lx.end[c.close_i], ".unwrap()")]
            if segs[-1] == "Rational":
                # second pass: `Rational::new(Integer::from(1), Integer::from(2))` -> `Rational::new(1, 2)`
                j = c.open_i + 1
                while j < c.close_i:
                    if (lx.is_id(j, "Integer") and lx.is_p(j + 1, "::") and lx.is_id(j + 2, "from")
                            and lx.is_open(j + 3, "(") and lx.up[j] == c.open_i):
                        m = lx.mate[j + 3]
                        whole = (lx.is_p(j - 1, ",") or j - 1 == c.open_i) and (lx.is_p(m + 1, ",") or m + 1 == c.close_i)
                        if whole and self.SCALAR.match(view.text[lx.end[j + 3]:lx.start[m]].strip()):
                            edits.append((lx.start[j], lx.end[j + 3], ""))
                            edits.append((lx.start[m], lx.end[m], ""))
                        j = m
                    j += 1
            if segs[-1] == "Rational":
                # the parts are `impl Into<Integer>`: `n.into()` has no type to become any more
                for k in range(c.open_i + 1, c.close_i + 1):
                    if (k == c.close_i or lx.is_p(k, ",") and lx.up[k] == c.open_i) and lx.is_close(k - 1, ")") \
                            and lx.is_open(k - 2, "(") and lx.is_id(k - 3, "into") and lx.is_p(k - 4, "."):
                        edits.append((lx.start[k - 4], lx.end[k - 1], ""))
            if edits:
                yield self.rewrite(view, lx.start[i], edits, name="new")


class Methods(Rule):
    """Methods of the old rational whose name or type differs on `Rational`."""

    id = "numbers.methods"
    description = ("`.to_integer()` (it truncated) -> `.trunc()`; `.floor().to_integer()` (also `ceil`, `round`, "
                   "`trunc`), `.floor().numer()` -> `.floor()`; `.to_str_radix(` -> `.to_string_radix(`; `BigInt::parse_bytes(b\"1\", 10)` "
                   "-> `Integer::from_str_radix(\"1\", 10)`; `.into_raw()` listed")
    library_code = True
    trigger = re.compile(r"\.\s*(?:to_integer|to_str_radix|into_raw|numer)\s*\(|\bparse_bytes\b")
    NUMERIC = re.compile(r"\b(?:BigInt|Ratio|BigRational|Integer|Rational|Q|as_rational|as_num|num)\b")

    def find(self, view, cx):
        lx = view.lx
        if _backend(view) or not self.NUMERIC.search(view.unit.text):
            return
        for i in range(1, len(lx.kind)):
            if lx.kind[i] != ID or lx.text[i] not in ("to_integer", "to_str_radix", "into_raw", "parse_bytes", "numer"):
                continue
            if not lx.is_p(i - 1, "::" if lx.text[i] == "parse_bytes" else "."):
                continue
            c = call_at(lx, i)
            if c is None:
                continue
            t = lx.text[i]
            if t == "to_str_radix":
                yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], "to_string_radix")], name=t)
                continue
            if t == "parse_bytes":
                a = c.open_i + 1
                if lx.text[a][:2] == 'b"' and lx.is_p(a + 1, ","):
                    yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], "from_str_radix"),
                                                           (lx.start[a], lx.start[a] + 1, "")], name=t)
                elif lx.is_p(a + 1, ".") and lx.is_id(a + 2, "as_bytes") and lx.is_p(a + 5, ","):
                    yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], "from_str_radix"),
                                                           (lx.start[a + 1], lx.end[a + 4], "")], name=t)
                else:
                    yield self.manual(view, lx.start[i], "`parse_bytes` -> `from_str_radix(&str, radix)`", name=t)
                continue
            if t == "into_raw":
                yield self.manual(view, lx.start[i], "`into_parts()` returns the record `RationalParts`", name=t)
                continue
            rounded = (lx.is_close(i - 2, ")") and lx.mate[i - 2] == i - 3 and lx.is_id(i - 4)
                       and lx.text[i - 4] in ("floor", "ceil", "round", "trunc") and lx.is_p(i - 5, "."))
            if t == "numer":
                if rounded:  # the numerator of a rounded fraction: the integer itself
                    yield self.rewrite(view, lx.start[i], [(lx.start[i - 1], lx.end[c.close_i], "")], name=t)
                continue
            n = c.close_i + 1
            if lx.is_p(n, "?") or (lx.is_p(n, ".") and lx.is_id(n + 1) and lx.text[n + 1] in (
                    "ok_or", "ok_or_else", "is_some", "is_none", "unwrap", "expect", "and_then", "is_some_and")):
                continue  # reads an `Option`: another type's method, or migrated
            if rounded:
                yield self.rewrite(view, lx.start[i], [(lx.start[i - 1], lx.end[c.close_i], "")], name=t)
            else:
                yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], "trunc")], name=t)


class TraitPaths(Rule):
    """Calls that name a trait of the num crates."""

    id = "numbers.trait-paths"
    description = ("`num_traits::Zero::is_zero(&x)`, `Signed::abs(&x)` -> `x.is_zero()`, `x.abs()`; "
                   "`<Q as Zero>::zero()` -> `Q::zero()`; `.all(Zero::is_zero)` -> `.all(Rational::is_zero)` (the "
                   "compiler says where it is `Integer`); `num_integer::ExtendedGcd` -> the own record")
    library_code = True
    TRAITS = {"Zero": "num_traits", "One": "num_traits", "Signed": "num_traits", "ToPrimitive": "num_traits",
              "Pow": "num_traits", "Integer": "num_integer"}
    METHODS = frozenset("is_zero is_one is_negative is_positive abs signum zero one to_i64 to_f64 to_usize".split())
    trigger = re.compile(r"\b(?:Zero|One|Signed|ToPrimitive|Pow|Integer)\s*(?:::|>\s*::)|\bnum_integer\s*::\s*ExtendedGcd")

    def _imported(self, view):
        got = getattr(view, "_num_traits_seen", None)
        if got is None:
            got = set()
            for group in view._use_table().values():
                for (segs, alias, _u, _s) in group:
                    crate, rest = _crate_of(segs)
                    if crate and alias is None and len(rest) == 1 and self.TRAITS.get(rest[0]) == crate:
                        got.add(rest[0])
            view._num_traits_seen = got
        return got

    def find(self, view, cx):
        lx = view.lx
        if _backend(view):
            return
        in_use = set()
        for use_i, semi, _leaves in use_items(lx):
            in_use.update(range(use_i, semi + 1))
        seen = self._imported(view)
        for i in range(len(lx.kind)):
            if lx.kind[i] != ID or i in in_use:
                continue
            t = lx.text[i]
            if t == "ExtendedGcd" and lx.is_p(i - 1, "::") and lx.is_id(i - 2, "num_integer"):
                yield self.rewrite(view, lx.start[i], [(lx.start[path_start(lx, i)], lx.end[i],
                                                        _own(view, EXTGCD))], name=t)
                continue
            if t not in self.TRAITS:
                continue
            first = i
            full = False
            if lx.is_p(i - 1, "::"):
                segs = path_before(lx, i) or []
                crate, _r = _crate_of(list(segs) + [t])
                if crate != self.TRAITS[t]:
                    continue
                full = True
                first = path_start(lx, i)
            elif t not in seen:
                # imported by the parent module (`use super::*`), or the import is gone already
                if t == "Integer" or not (lx.is_p(i + 1, "::") and lx.tx(i + 2) in self.METHODS) or view._local_def(t):
                    continue
            # `<X as Trait>::name`
            if lx.is_id(first - 1, "as") and lx.is_p(i + 1, ">") and lx.is_p(i + 2, "::") and lx.is_id(i + 3):
                open_i = first - 2
                depth = 0
                while open_i >= 0:
                    if lx.is_p(open_i, ">"):
                        depth += 1
                    elif lx.is_p(open_i, "<"):
                        if depth == 0:
                            break
                        depth -= 1
                    open_i -= 1
                ty = view.text[lx.end[open_i]:lx.start[first - 1]].strip()
                if re.match(r"(?:\w+::)*(?:Q|BigInt|Integer|Rational|BigRational|Ratio\s*<\s*BigInt\s*>)$", ty):
                    ty = {"Q": "Q", "BigInt": "Integer", "Integer": "Integer"}.get(ty.split("::")[-1], "Rational")
                    if ty != "Q":
                        ty = view.use_name(i, _own(view, INTEGER if ty == "Integer" else RATIONAL), ignore=_dropped)
                    yield self.rewrite(view, lx.start[i], [(lx.start[open_i], lx.end[i + 1], ty)], cls="as", name=t)
                else:
                    yield self.manual(view, lx.start[i], "`<%s as %s>`: a generic parameter" % (ty, t), cls="as", name=t)
                continue
            if not (lx.is_p(i + 1, "::") and lx.is_id(i + 2)):
                continue
            m = i + 2
            c = call_at(lx, m)
            if t == "Integer" and not full:
                continue  # resolves to the inherent function of the type
            if c is None or not lx.is_open(m + 1, "("):
                name = view.use_name(i, _own(view, RATIONAL), ignore=_dropped)
                yield self.rewrite(view, lx.start[i], [(lx.start[first], lx.end[i], name)], cls="value", name=t)
                continue
            if c.close_i == m + 2:
                # `let one: BigInt = One::one();`
                ty = ""
                if lx.is_p(first - 1, "=") and lx.is_id(first - 2) and lx.is_p(first - 3, ":"):
                    ty = {"BigInt": INTEGER, "Integer": INTEGER, "Q": RATIONAL, "Rational": RATIONAL,
                          "BigRational": RATIONAL}.get(lx.text[first - 2], "")
                if ty:
                    yield self.rewrite(view, lx.start[i], [(lx.start[first], lx.end[i], view.use_name(
                        i, _own(view, ty), ignore=_dropped))], cls="inferred", name=t)
                else:
                    yield self.manual(view, lx.start[i], "`%s::%s()`: the type is inferred" % (t, lx.text[m]), name=t)
                continue
            # method form: the first argument becomes the receiver
            a0 = m + 2
            j = a0
            while j < c.close_i and not (lx.is_p(j, ",") and lx.up[j] == m + 1):
                j = lx.mate[j] + 1 if lx.text[j] in "([{" and lx.mate[j] > j else j + 1
            end0 = j  # the comma or the closing bracket
            r = a0
            if lx.is_p(r, "&"):
                r += 1
                if lx.is_id(r, "mut"):
                    r += 1
            recv = view.text[lx.start[r]:lx.end[end0 - 1]]
            simple = True
            k = r
            while k < end0:
                if lx.text[k] in "([{" and lx.mate[k] > k:
                    k = lx.mate[k] + 1
                    continue
                if not (lx.kind[k] == ID and lx.text[k] not in ("as", "if", "match") or lx.text[k] in (".", "::", "?")
                        or lx.text[k][:1].isdigit()):
                    simple = False
                k += 1
            if not simple:
                recv = "(" + recv + ")"
            tail = "" if end0 == c.close_i else view.text[lx.end[end0]:lx.start[c.close_i]].strip().rstrip(",")
            yield self.rewrite(view, lx.start[i], [(lx.start[first], lx.end[c.close_i],
                                                    "%s.%s(%s)" % (recv, lx.text[m], tail))], cls="call", name=t)


class Prose(Rule):
    """The old names in the comments of the library (outside code blocks)."""

    id = "numbers.prose"
    description = "comments of the library: `Ratio<BigInt>`, `BigRational` -> `Rational`; `BigInt` -> `Integer`"
    library_code = True
    trigger = re.compile(r"\b(?:BigInt|BigRational)\b")
    WORDS = re.compile(r"\b(?:num_rational::)?Ratio<(?:num_bigint::)?BigInt>|\b(?:num_rational::)?BigRational\b"
                       r"|(?:\bnum_bigint::)?\bBigInt\b")

    def find(self, view, cx):
        if not _lib(view) or _backend(view):
            return
        fence = False
        last_end = -1
        for c in view.lx.comments:
            text = view.text[c.start:c.end]
            if view.text[last_end:c.start].strip() != "" if last_end >= 0 else False:
                fence = False
            last_end = c.end
            pos = c.start
            for line in text.split("\n"):
                if line.lstrip("/!* ").startswith("```"):
                    fence = not fence
                elif not fence:
                    for m in self.WORDS.finditer(line):
                        old = m.group(0)
                        name = "Rational" if "Rat" in old else "Integer"
                        if "num_" in old:
                            name = "crate::num::" + name
                        edits = [(pos + m.start(), pos + m.end(), name)]
                        article = re.search(r"(?:^|\W)[Aa]( `&?)$", line[:m.start()])
                        if name == "Integer" and article:
                            edits.insert(0, (pos + article.start(1), pos + article.start(1), "n"))
                        yield self.rewrite(view, pos + m.start(), edits, name=name)
                pos += len(line) + 1


class ByHand(Rule):
    id = "numbers.by-hand"
    description = ("what D lists for a person: `BigInt::parse_bytes`, `.to_integer()` on a ratio, `.modpow`, "
                   "`.extended_gcd`, `.magnitude`, `.to_biguint`, `Sign::`, `BigUint`, `as_ratio_parts`, and imports "
                   "from the num crates that have no counterpart")
    library_code = False
    METHODS = {
        "modpow": "`symplex::ntheory::mod_pow(base, exp, modulus)`",
        "extended_gcd": "returns the own `ExtendedGcd { gcd, x, y }` (D §2.4, Part 4 C-9)",
        "magnitude": "`abs()`: there is no unsigned type",
        "to_biguint": "`Integer` itself, after `is_negative()`: there is no unsigned type",
        "as_ratio_parts": "gone: `as_rational()`, then `numer()` and `denom()` or `into_parts()`",
    }
    trigger = re.compile(r"\b(?:modpow|extended_gcd|magnitude|to_biguint|as_ratio_parts|"
                         r"BigUint|Sign\s*::)")

    def find(self, view, cx):
        lx = view.lx
        numeric = None
        for i in range(len(lx.kind)):
            if lx.kind[i] != ID:
                continue
            t = lx.text[i]
            if t in self.METHODS and call_at(lx, i) is not None and (lx.is_p(i - 1, ".") or lx.is_p(i - 1, "::")):
                if numeric is None:
                    numeric = re.search(r"\b(?:BigInt|Ratio|BigRational|num_bigint|num_rational|num_integer|Integer|"
                                        r"Rational|Q)\b", view.unit.text) is not None
                if numeric or t == "as_ratio_parts":
                    yield self.manual(view, lx.start[i], self.METHODS[t], name=t)
            elif t == "BigUint" and not lx.is_p(i - 1, ".") and not _in_use(lx, i):
                yield self.manual(view, lx.start[i], "no counterpart: `Integer`, and `is_negative()` where it matters", name=t)
            elif t == "Sign" and lx.is_p(i + 1, "::") and lx.is_id(i + 2) and lx.text[i + 2] in (
                    "Plus", "Minus", "NoSign"):
                yield self.manual(view, lx.start[i], "no counterpart: `is_negative()`, `is_positive()`", name=t)
        # imports from the num crates that D's table does not map
        for s in Imports("numbers.by-hand", "").find(view, cx):
            yield s


def _in_use(lx, i):
    j = i
    n = 0
    while j >= 0 and n < 80:
        n += 1
        if lx.is_p(j, ";"):
            return False
        if lx.is_id(j, "use"):
            return True
        j -= 1
    return False


class Renames(Rule):
    id = "numbers.renames"
    description = ("D-R2x: `ctx.from_bigint(` / `.from_i128(` / `.from_u64(` -> `.from_integer(`, `.from_ratio(` -> "
                   "`.from_rational(`, `.as_bigint(` -> `.as_integer(`; `Matrix::from_ratio(` / `Matrix::from_bigint(` -> "
                   "`from_rational_rows` / `from_integer_rows`, `.to_bigint_rows(` -> `.to_integer_rows(`")
    library_code = True
    MAP = {"from_bigint": "from_integer", "from_i128": "from_integer", "from_u64": "from_integer",
           "from_ratio": "from_rational", "as_bigint": "as_integer", "to_bigint_rows": "to_integer_rows"}
    ROWS = {"from_ratio": "from_rational_rows", "from_bigint": "from_integer_rows", "to_bigint_rows": "to_integer_rows"}
    trigger = re.compile(r"\b(?:from_bigint|from_i128|from_u64|from_ratio|as_bigint|to_bigint_rows)\b")

    def find(self, view, cx):
        lx = view.lx
        for i in range(len(lx.kind)):
            t = lx.text[i]
            if lx.kind[i] != ID or t not in self.MAP:
                continue
            c = call_at(lx, i)
            if c is None:
                continue
            if c.style == "method":
                yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], self.MAP[t])], name=t)
            elif c.style == "path":
                segs = path_before(lx, i) or []
                if segs and segs[-1] == "Context":
                    yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], self.MAP[t])], name=t)
                elif segs and segs[-1] == "Matrix" and t in self.ROWS:
                    yield self.rewrite(view, lx.start[i], [(lx.start[i], lx.end[i], self.ROWS[t])], name=t)


_D1 = ("D item 1: `BigInt` -> `Integer` (`BigInt::from`, `one`, `zero` keep their shape); `use num_bigint::BigInt;` "
       "-> `use symplex::num::Integer;`")
_D2 = ("D item 2: `Ratio<BigInt>`, `BigRational`, `Q` -> `Rational`; `X::from_integer(n)` -> `Rational::from(n)`; the "
       "imports of `Ratio`, `BigRational`, `Q` -> `use symplex::num::Rational;`")
_D3 = "D item 3: `use num_traits::{Zero, One, Signed, ToPrimitive};` and the trait `num_integer::Integer` -> removed"
_D4 = "D item 4: `use num_complex::Complex64;` -> `use symplex::num::Complex64;`"


class _Both(Rule):
    """A rule id that is fed by the import scan and by the type-name scan."""

    library_code = True

    def __init__(self, rule_id, description, parts):
        self.id = rule_id
        self.description = description
        self.parts = parts
        self.trigger = re.compile("|".join("(?:%s)" % p.trigger.pattern for p in parts))

    def find(self, view, cx):
        out = []
        for p in self.parts:
            out.extend(p.find(view, cx))
        return out


RULES = [
    _Both("numbers.bigint", _D1, [Imports("numbers.bigint", ""), TypeNames("numbers.bigint", "")]),
    _Both("numbers.rational", _D2, [Imports("numbers.rational", ""), TypeNames("numbers.rational", "")]),
    Imports("numbers.trait-imports", _D3),
    _Both("numbers.complex-import", _D4, [Imports("numbers.complex-import", ""), TypeNames("numbers.complex-import", "")]),
    RatioNew(),
    Methods(),
    TraitPaths(),
    Prose(),
    ByHand(),
    Renames(),
]

RULESET = RuleSet(
    "numbers",
    "the number types: BigInt -> Integer, Ratio<BigInt> / BigRational / Q -> Rational, imports (review D §3)",
    RULES,
    needs=("nothing from a table: the type names are fixed.  `symplex::num::{Integer, Rational, Complex64}` must "
           "exist (package N1).  With --src-code the same rules run on the library's own code (N2); there the "
           "compiler is the list for the four thought-points of D §3."),
    package="N2 (src, with --src-code), N3 (user side)",
)
