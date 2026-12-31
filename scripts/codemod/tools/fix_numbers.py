#!/usr/bin/env python3
"""The second half of the number sweep: repairs that need the compiler's knowledge of types.

usage: fix_numbers.py [--repo DIR] MESSAGES.json      (cargo check --message-format=json)

Reads the errors of a tree that `codemod.py numbers` has rewritten, applies one rule per error class and
prints how often each fired; what no rule takes is left for the next round or for a person.  Run it in a
loop with `cargo check` until nothing fires.  Every rule keeps the value: it converts an integer where a
rational is expected, names the crate-private method with the old contract, or takes away the reading of an
`Option` that `to_f64` no longer returns.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cm.chain import chain_start  # noqa: E402
from cm.lexer import Lexed  # noqa: E402

UNWRAPS = ("unwrap_or", "unwrap", "unwrap_or_else", "unwrap_or_default", "expect")
READS = ("map", "and_then", "filter", "is_some_and", "is_none_or", "is_some", "is_none", "ok_or", "ok_or_else",
         "map_or", "map_or_else", "zip", "or", "or_else", "into_iter")
TRAIT_OF = {}
for _names, _path in (
        ("gcd lcm div_rem is_even is_odd div_floor mod_floor div_mod_floor extended_gcd div_ceil", "num_integer::Integer"),
        ("sqrt nth_root cbrt", "num_integer::Roots"),
        ("to_i8 to_i16 to_i32 to_i64 to_i128 to_isize to_u8 to_u16 to_u32 to_u64 to_u128 to_usize to_f64 to_f32",
         "num_traits::ToPrimitive"),
        ("is_zero zero set_zero", "num_traits::Zero"), ("one is_one", "num_traits::One"),
        ("is_negative is_positive abs signum", "num_traits::Signed")):
    for _n in _names.split():
        TRAIT_OF[_n] = _path
PRIMITIVE = re.compile(r"`&*(?:mut )?(?:[iu](?:8|16|32|64|128|size)|f32|f64|BigUint|BigInt)`")
RAT, INT = "Rational", "Integer"


def strip(t):
    return re.sub(r"\b(?:\w+::)+", "", t)


class File(object):
    def __init__(self, path):
        self.path = path
        self.raw = open(path, "rb").read()
        self.text = self.raw.decode("utf-8")
        self.lx = Lexed(self.text)
        self.edits = []
        self.uses = set()
        self.imports = collections.defaultdict(set)  # opening brace of a module (or -1) -> types of `num`
        self.library = "/src/" in "/" + path.replace(os.sep, "/") and "/tests/" not in path

    def off(self, b):
        return len(self.raw[:b].decode("utf-8"))

    def tok(self, off):
        """index of the token that starts at or after `off`"""
        import bisect
        return bisect.bisect_left(self.lx.start, off)

    def edit(self, a, b, t):
        for (x, y, _t) in self.edits:
            if a < y and x < b or (a == x and b == y):
                return False
        self.edits.append((a, b, t))
        return True

    def import_type(self, off, name):
        """`use ..::num::name;` in the innermost module around `off`"""
        lx, i = self.lx, self.tok(off)
        u = lx.up[i] if i < len(lx.kind) else -1
        while u is not None and u >= 0 and not (lx.is_open(u, "{") and lx.is_id(u - 1) and lx.is_id(u - 2, "mod")):
            u = lx.up[u]
        self.imports[-1 if u is None else u].add(name)

    def save(self):
        out = self.text
        for u, names in self.imports.items():
            names = sorted(names)
            what = names[0] if len(names) == 1 else "{%s}" % ", ".join(names)
            line = "use %s::num::%s;" % ("crate" if self.library else "symplex", what)
            if u >= 0:
                self.edits.append((self.lx.end[u], self.lx.end[u], "\n    " + line))
            else:
                m = re.search(r"(?m)^use [^;]*;\n", out)
                at = m.start() if m else re.search(r"(?m)^(?!//!|#!\[|\s*$)", out).start()
                self.edits.append((at, at, line + "\n"))
        for a, b, t in sorted(self.edits, key=lambda e: (e[0], e[1]), reverse=True):
            out = out[:a] + t + out[b:]
        if self.uses:
            m = None
            for m in re.finditer(r"(?m)^use [^;]*;\n", out):
                break
            at = m.start() if m else 0
            if m is None:
                mm = re.search(r"(?m)^(?!//!|#!\[|\s*$)", out)
                at = mm.start() if mm else 0
            new = "".join("use %s as _;\n" % u for u in sorted(self.uses) if ("use %s as _;" % u) not in out)
            out = out[:at] + new + out[at:]
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(out)


def main(argv):
    repo = "."
    if argv[:1] == ["--repo"]:
        repo, argv = argv[1], argv[2:]
    files, fired, left = {}, collections.Counter(), collections.Counter()
    seen = set()
    for line in open(argv[0], encoding="utf-8"):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if d.get("reason") != "compiler-message" or d["message"]["level"] != "error":
            continue
        m = d["message"]
        prim = [s for s in m["spans"] if s["is_primary"]]
        if not prim:
            continue
        s = prim[0]
        path = os.path.join(repo, s["file_name"])
        if s["file_name"].startswith("/") or "/number/" in s["file_name"] or not os.path.exists(path):
            continue
        key = (path, s["byte_start"], s["byte_end"], m["message"])
        if key in seen:
            continue
        seen.add(key)
        code = (m["code"] or {}).get("code") or ""
        f = files.get(path) or files.setdefault(path, File(path))
        rule = one(f, m, s, code)
        if rule:
            fired[rule] += 1
        else:
            left[code + " " + re.sub(r"`[^`]*`", "`_`", m["message"])[:90]] += 1
    for f in files.values():
        if f.edits or f.uses or f.imports:
            f.save()
    for k, v in fired.most_common():
        print("%5d  %s" % (v, k))
    print("FIRED %d, left %d" % (sum(fired.values()), sum(left.values())))
    return 0


def rename_call(f, a, b, names, new):
    """rename the last method call of `names` inside [a, b) (or, failing that, up to the end of the line);
    outside the library, where the crate-private names do not exist, `.unwrap()` is added instead"""
    lx = f.lx
    for lo, hi in ((a, b), (f.text.rfind("\n", 0, a) + 1, max(b, f.text.find("\n", b)))):
        hit = None
        for i in range(f.tok(lo), min(f.tok(hi), len(lx.kind))):
            if lx.is_id(i) and lx.text[i] in names and lx.is_p(i - 1, ".") and lx.is_open(i + 1, "("):
                hit = i
        if hit is not None:
            if not f.library:
                c = lx.end[lx.mate[hit + 1]]
                return f.text[c:c + 7] != ".unwrap" and f.edit(c, c, ".unwrap()")
            return f.edit(lx.start[hit], lx.end[hit], new)
    return False


def one(f, m, s, code):
    a, b = f.off(s["byte_start"]), f.off(s["byte_end"])
    src = f.text[a:b]
    msg = m["message"]
    label = strip(s["label"] or "")
    lx = f.lx
    notes = strip(" ".join(c["message"] for c in m["children"]) + " " + label)
    whole = strip(msg) + " " + notes

    if code in ("E0425", "E0433", "E0412", "E0422") and src in ("Integer", "Rational", "Complex64"):
        f.import_type(a, src)
        return "a type of `num` that a module needs and does not import (after `clippy --fix`: a test module)"

    if code == "E0308" or code == "E0277" or code == "E0369" or code == "E0600" or code == "E0599" or code == "E0614":
        if re.search(r"Option<&?Rational>", whole) or "Option<" in whole and re.search(r"\.recip\(\)", src):
            if rename_call(f, a, b, ("recip",), "inverse"):
                return "`.recip()` of a rational -> `.inverse()` (the old contract)"
            if rename_call(f, a, b, ("pow",), "powi"):
                return "`.pow(n)` of a rational -> `.powi(n)` (the old contract)"
            places = [(f.off(t["byte_start"]), f.off(t["byte_end"])) for t in m["spans"] if t["file_name"] == s["file_name"]]
            places.append((f.text.rfind("\n", 0, a) + 1, f.text.find("\n", b)))
            for x, y in places:
                for w in re.findall(r"[a-z_]\w*", f.text[x:y]):
                    hits = [h for h in re.finditer(r"\blet (?:mut )?%s(?:: [^=;]*)? = [^;]*;" % w, f.text[:x])]
                    if hits:
                        h = hits[-1]
                        for names, new in ((("recip",), "inverse"), (("pow",), "powi")):
                            if re.search(r"\.%s\(" % names[0], h.group(0)) and rename_call(f, h.start(), h.end(), names, new):
                                return "`let x = q.recip()` that is read as a rational later -> `.inverse()`"
    if code == "E0277" and "can't compare `f64` with" in msg or code == "E0308" and label.startswith("expected `f64`, found `Option<"):
        mm = re.match(r"\s*(?:==|!=)?\s*Some\(", f.text[a:])
        if mm:
            i = f.tok(a + mm.end() - 5)
            if lx.is_id(i, "Some") and f.edit(lx.start[i], lx.end[i], ""):
                return "`q.to_f64() == Some(x)` -> `q.to_f64() == (x)`"
    if code == "E0308" and label in ("expected `u32`, found `u64`", "expected `u32`, found `usize`",
                                     "expected `i32`, found `u64`", "expected `i32`, found `usize`"):
        i = f.tok(a)
        if lx.is_open(i - 1, "(") and lx.is_id(i - 2, "pow") and not f.library:
            if f.edit(a, b, "%s as u32" % src if re.match(r"[\w.]+$", src) else "(%s) as u32" % src):
                return "`.pow(n)` with `n: u64`, `usize` in a test -> `.pow(n as u32)`"
        if lx.is_open(i - 1, "(") and lx.is_id(i - 2, "pow"):
            f.edit(lx.start[i - 2], lx.end[i - 2], "pow_u64")
            if label.endswith("`usize`"):
                f.edit(a, b, ("%s as u64" if re.match(r"[\w.]+$", src) else "(%s) as u64") % src)
            return "`.pow(n)` with `n: u64`, `usize` -> `.pow_u64(n)`"
    if code == "E0308":
        mm = re.search(r"expected `([^`]*)`, found `([^`]*)`", label)
        if mm:
            want, got = mm.group(1), mm.group(2)
            if want == RAT and got == INT:
                if f.edit(a, b, "Rational::from(%s)" % src):
                    return "an `Integer` where a `Rational` is expected (floor, ceil, ..) -> `Rational::from(..)`"
            if want == "&" + RAT and got == "&" + INT and src.startswith("&"):
                if f.edit(a, b, "&Rational::from(%s)" % src[1:]):
                    return "`&Integer` where `&Rational` is expected -> `&Rational::from(..)`"
            if want.startswith("Option<") and got in ("f64", "Rational", "Integer") and want == "Option<%s>" % got:
                if f.edit(a, b, "Some(%s)" % src):
                    return "`Option<%s>` expected -> `Some(..)`" % got
            if want == "Option<f64>" or want == "Option<_>" and got == "f64":
                if f.edit(a, b, "Some(%s)" % src):
                    return "`Option<f64>` expected -> `Some(..)`"
            if want == "f64" and got.startswith("Option<") and re.match(r"Some\(|None\b", src):
                # `if let Some(v) = q.to_f64()`: the scrutinee is the secondary span
                for t in m["spans"]:
                    if not t["is_primary"] and t["file_name"] == s["file_name"]:
                        x, y = f.off(t["byte_start"]), f.off(t["byte_end"])
                        if "to_f64()" in f.text[x:y] and f.edit(x, y, "Some(%s)" % f.text[x:y]):
                            return "`if let Some(v) = q.to_f64()` -> the scrutinee in `Some(..)`"
    if code == "E0599" and "is not an iterator" in msg:
        i = f.tok(a)
        if lx.is_id(i) and lx.text[i] in READS and "to_f64" in f.text[f.text.rfind("\n", 0, max(a - 60, 0)):a]:
            st = chain_start(lx, i - 2)
            if st >= 0 and f.edit(lx.start[st], lx.end[i - 2], "Some(%s)" % f.text[lx.start[st]:lx.end[i - 2]]):
                return "`q.to_f64().map(..)` -> `Some(q.to_f64()).map(..)`"
    if code == "E0599":
        mm = re.search(r"named `(to_i64|to_u64|to_usize|to_i32|to_u32)` found for struct `(?:\w+::)*Rational`", msg)
        x = f.text.rfind("Rational", 0, b)
        if mm and x >= 0 and f.text[x:b] == "Rational::" + mm.group(1) and f.edit(x, x + 8, "Integer"):
            return "`.map(Rational::to_i64)` -> `Integer::to_i64`"
    if code == "E0599":
        mm = re.search(r"no method named `(\w+)` found for (?:type|struct|reference|enum|opaque type) (`[^`]*`)", msg)
        if not mm:
            mm = re.search(r"no (?:variant, )?(?:associated function|method)[^`]*`(\w+)` found for (?:type|struct) (`[^`]*`)", msg)
        if mm:
            name, ty = mm.group(1), strip(mm.group(2))
            i = f.tok(a)
            if ty == "`f64`" and lx.is_id(i, name) and lx.is_p(i - 1, ".") and lx.is_open(i + 1, "("):
                close = lx.mate[i + 1]
                if name in UNWRAPS:
                    if f.edit(lx.start[i - 1], lx.end[close], ""):
                        return "`q.to_f64().%s(..)` -> `q.to_f64()`" % name
                if name in READS:
                    st = chain_start(lx, i - 2)
                    if st >= 0:
                        x, y = lx.start[st], lx.end[i - 2]
                        if f.edit(x, y, "Some(%s)" % f.text[x:y]):
                            return "`q.to_f64().map(..)` -> `Some(q.to_f64()).map(..)`"
            if ty == "`Integer`" and name == "trunc" and lx.is_id(i, name):
                if f.edit(lx.start[i - 1], lx.end[lx.mate[i + 1]], ""):
                    return "`.trunc()` of what is an `Integer` already: removed"
            if PRIMITIVE.match(ty) and name in TRAIT_OF:
                f.uses.add(TRAIT_OF[name])
                return "a num trait still needed for a primitive or a backend type -> `use .. as _;`"
            if name == "trunc" and re.match(r"`&?(?:T|F|R|K|C)`", ty):
                if f.edit(a, b, "to_integer"):
                    return "`.trunc()` on a generic coefficient -> `.to_integer()`"
    if code == "E0277" and "`?` operator" in msg and "`f64`" in whole:
        x = b - 1
        if f.text[x:b] == "?" and f.edit(x, b, ""):
            return "`q.to_f64()?` -> `q.to_f64()`"
    if code == "E0631":
        other = {"Rational": "Integer", "Integer": "Rational"}
        mm = re.match(r"(Rational|Integer)::(\w+)$", src)
        x, y = a, b
        if not mm:
            for t in m["spans"]:
                x, y = f.off(t["byte_start"]), f.off(t["byte_end"])
                mm = re.match(r"(Rational|Integer)::(\w+)$", f.text[x:y])
                if mm:
                    break
        if mm and f.edit(x, y, "%s::%s" % (other[mm.group(1)], mm.group(2))):
            return "`.all(Rational::is_zero)` on integers -> `Integer::is_zero` (or back)"
    return None


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
