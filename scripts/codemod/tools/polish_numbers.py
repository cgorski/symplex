#!/usr/bin/env python3
"""The third part of the number sweep: takes away what the first two left behind.

usage: polish_numbers.py FILE...      (rewrites in place, prints a count per rule)

  P1  `let Some(v) = Some(q.to_f64()) else { .. };`   -> `let v = q.to_f64();`   (the branch could not be taken)
  P2  `Rational::from(Integer::from(n))`              -> `Rational::from(n)`
Run it once, after `fix_numbers.py` has nothing left to do; then `cargo clippy --fix` (imports that are not
used any more, `((n) as i64)`) and `cargo fmt`.
"""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cm.lexer import Lexed  # noqa: E402


def polish(text, count):
    lx = Lexed(text)
    if not lx.ok:
        return text
    edits = []
    n = len(lx.kind)
    for i in range(n):
        if lx.is_id(i, "let") and lx.is_id(i + 1, "Some") and lx.is_open(i + 2, "("):
            c = lx.mate[i + 2]
            if (lx.is_p(c + 1, "=") and lx.is_id(c + 2, "Some") and lx.is_open(c + 3, "(")
                    and lx.is_id(i + 3) and c == i + 4 and not lx.is_p(i - 1, "&&") and not lx.is_id(i - 1, "if")):
                e = lx.mate[c + 3]
                if lx.is_id(e + 1, "else") and lx.is_open(e + 2, "{") and lx.is_p(lx.mate[e + 2] + 1, ";") \
                        and "to_f64()" in text[lx.start[c + 3]:lx.end[e]]:
                    edits.append((lx.start[i + 1], lx.end[i + 2], ""))
                    edits.append((lx.start[c], lx.end[c], ""))
                    edits.append((lx.start[c + 2], lx.end[c + 3], ""))
                    edits.append((lx.start[e], lx.end[lx.mate[e + 2]], ""))
                    count["P1 let Some(v) = Some(q.to_f64()) else {..}"] += 1
        if lx.is_id(i) and lx.text[i] in ("Rational", "Q") and lx.is_p(i + 1, "::") and lx.is_id(i + 2, "from") \
                and lx.is_open(i + 3, "(") and lx.is_id(i + 4, "Integer") and lx.is_p(i + 5, "::") \
                and lx.is_id(i + 6, "from") and lx.is_open(i + 7, "("):
            c = lx.mate[i + 7]
            if lx.mate[i + 3] == c + 1:
                arg = text[lx.end[i + 7]:lx.start[c]]
                if ".into()" not in arg:
                    edits.append((lx.start[i + 4], lx.end[i + 7], ""))
                    edits.append((lx.start[c], lx.end[c], ""))
                    count["P2 Rational::from(Integer::from(n))"] += 1
    for a, b, t in sorted(edits, reverse=True):
        text = text[:a] + t + text[b:]
    return text


def main(argv):
    count = collections.Counter()
    for p in argv:
        with open(p, encoding="utf-8") as f:
            old = f.read()
        new = polish(old, count)
        if new != old:
            with open(p, "w", encoding="utf-8") as f:
                f.write(new)
    for k, v in count.most_common():
        print("%5d  %s" % (v, k))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
