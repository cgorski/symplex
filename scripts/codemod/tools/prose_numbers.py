#!/usr/bin/env python3
"""The fourth part of the number sweep: the old type names in the prose of Markdown pages.

usage: prose_numbers.py FILE.md...      (rewrites in place, prints a count)

Inside code spans, outside code blocks (those are the business of `codemod.py numbers`): `Ratio<BigInt>`,
`BigRational` -> `Rational`; `BigInt` -> `Integer`.  Leave the pages `whats-new-*` out: they are history.
"""
import re
import sys

SPAN = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)")
RATIONAL = re.compile(r"\b(?:num_rational::)?(?:Ratio<(?:num_bigint::)?BigInt>|BigRational\b)")
INTEGER = re.compile(r"(?<![\w:])(?:num_bigint::)?BigInt\b")


def main(argv):
    total = 0
    for p in argv:
        with open(p, encoding="utf-8") as f:
            lines = f.read().split("\n")
        fence, n = False, 0
        for k, line in enumerate(lines):
            if line.lstrip("> ").startswith("```"):
                fence = not fence
            elif not fence and "Big" in line:
                def span(m):
                    nonlocal n
                    t, a = RATIONAL.subn("Rational", m.group(2))
                    t, b = INTEGER.subn("Integer", t)
                    n += a + b
                    return m.group(1) + t + m.group(1)
                lines[k] = re.sub(r"\b([Aa]) (`&?Integer)", r"\1n \2", SPAN.sub(span, line))
        if n:
            total += n
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
    print("%5d  names in the prose of Markdown pages" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
