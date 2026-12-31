//! Reading a formula as it is printed in a paper: `E = ½·m·v²`, `λ = h/(m*v)`.
//!
//! The parser of the library reads ASCII, and `E`, `e` and `I` as Euler's
//! number and the imaginary unit.  Here a name that has a dimension is that
//! symbol.  Names the parser does not read as symbols stand in the text under
//! another name, and are put back in the expression.

use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::output::parse;

/// Why a formula cannot be read, and where: a place in characters.
pub(super) struct Unread {
    pub(super) at: usize,
    pub(super) reason: String,
}

/// A formula that was read.
pub(super) struct Formula {
    /// The sides of `a = b = c`; one for a formula without a sign between
    /// sides.
    pub(super) sides: Vec<Ex>,
    /// The letters among `E`, `e`, `I`, `i` that were read as a constant.
    pub(super) constants: Vec<String>,
    /// The names with another name behind them: `cos φ`.
    before_a_name: Vec<String>,
}

impl Formula {
    pub(super) fn read(ctx: &Context, formula: &str) -> Result<Self, Unread> {
        let mut out = Formula {
            sides: Vec::new(),
            constants: Vec::new(),
            before_a_name: Vec::new(),
        };
        for (start, side) in split_sides(formula) {
            let typed = Typed::new(ctx, side).and_then(|typed| {
                out.sides.push(typed.read(ctx)?);
                Ok(typed)
            });
            let typed = typed.map_err(|mut unread| {
                unread.at += formula.get(..start).unwrap_or_default().chars().count();
                unread
            })?;
            out.constants.extend(typed.constants);
            out.before_a_name.extend(typed.before_a_name);
        }
        out.constants.sort_unstable();
        out.constants.dedup();
        Ok(out)
    }

    /// What to write for a name without a dimension that looks like something
    /// else: `mgh` for `m*g*h`, `cos φ` for `cos(φ)`.
    pub(super) fn misspelled(&self, ctx: &Context, name: &str) -> Option<String> {
        if self.before_a_name.iter().any(|n| n == name) && ctx.function(name).is_err() {
            return Some(format!(
                "the argument of a function stands in parentheses: `{name}(…)`"
            ));
        }
        let factors = declared_factors(ctx, name)?;
        Some(format!(
            "no dimension is declared for `{name}`, which is one name; a product is written `{}`",
            factors.join("*")
        ))
    }
}

/// The sides, each with the place where it starts.  A sign inside parentheses
/// belongs to a condition.
fn split_sides(formula: &str) -> Vec<(usize, &str)> {
    let mut sides = Vec::new();
    let (mut start, mut depth) = (0usize, 0i32);
    let mut chars = formula.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let unequal = c == '!' && chars.peek().is_some_and(|&(_, next)| next == '=');
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            '=' | '<' | '>' | '≤' | '≥' | '≈' | '≠' | '≡' | '!'
                if depth <= 0 && (c != '!' || unequal) =>
            {
                sides.push((start, formula.get(start..at).unwrap_or_default()));
                start = at + c.len_utf8();
                // `==`, `<=`, `!=`.
                if let Some(&(next, '=')) = chars.peek() {
                    start = next + 1;
                    chars.next();
                }
            }
            _ => {}
        }
    }
    sides.push((start, formula.get(start..).unwrap_or_default()));
    sides
}

/// A side in the characters of a keyboard.
#[derive(Default)]
struct Typed {
    text: String,
    /// Where a piece of `text` starts, in bytes, and the character of the side
    /// it was made from.
    places: Vec<Place>,
    /// Names in the text, and the symbols they stand for.
    names: Vec<(String, String)>,
    /// As in [`Formula`].
    constants: Vec<String>,
    before_a_name: Vec<String>,
}

/// What stands before a piece: `2√x` and `πr` are products.
#[derive(Clone, Copy, PartialEq)]
enum Before {
    /// A sign, or nothing.
    Sign,
    /// The end of a factor.
    Factor,
    /// The number π.
    Pi,
    /// A name without a dimension: a function, perhaps.
    Name,
}

struct Place {
    text: usize,
    side: usize,
}

impl Typed {
    fn read(&self, ctx: &Context) -> Result<Ex, Unread> {
        let read = parse::parse(ctx, &self.text).map_err(|e| {
            // "unknown function 'm'. Supported: sin, cos, …": `m(v - u)` may be
            // meant as a product.
            let reason = match e.message.split_once(". Supported") {
                Some((unknown, _)) => {
                    let name = unknown.split('\'').nth(1).unwrap_or("f");
                    format!(
                        "{unknown}; a product is written `{name}*(…)`, and a function is known \
                         once `ctx.function(\"{name}\")` was applied to something"
                    )
                }
                None => e.message,
            };
            Unread {
                at: self.place(e.position),
                reason,
            }
        })?;
        Ok(self.names.iter().fold(read, |expr, (stand_in, name)| {
            expr.subs(&ctx.symbol(stand_in), &ctx.symbol(name))
        }))
    }

    fn new(ctx: &Context, side: &str) -> Result<Self, Unread> {
        let mut typed = Typed::default();
        let chars: Vec<char> = side.chars().collect();
        let mut at = 0;
        // `√x`: the parenthesis is closed behind the next name or number.
        let mut root = false;
        let mut before = Before::Sign;
        while let Some(&c) = chars.get(at) {
            typed.places.push(Place {
                text: typed.text.len(),
                side: at,
            });
            let rest = chars.get(at..).unwrap_or_default();
            let opens =
                |from: usize| rest.iter().skip(from).find(|c| !c.is_whitespace()) == Some(&'(');
            let factor = starts_name(c) || c.is_ascii_digit() || matches!(c, '(' | '√');
            if (before == Before::Pi && factor)
                || (before != Before::Sign && matches!(c, 'π' | '√'))
            {
                typed.text.push('*');
            }
            let mut length = 1;
            let mut after = Before::Factor;
            if starts_name(c) {
                length = rest.iter().take_while(|&&c| continues_name(c)).count();
                let mut name: String = rest.iter().take(length).collect();
                // `πr²` is π times `r²`.
                if c == 'π' && !is_declared(ctx, &name) {
                    (length, name) = (1, "π".to_owned());
                }
                let called = opens(length);
                let next = rest.iter().skip(length).find(|c| !c.is_whitespace());
                if !called && next.is_some_and(|&c| starts_name(c)) {
                    typed.before_a_name.push(name.clone());
                }
                after = typed.name(ctx, side, &name, called);
            } else if c.is_ascii_digit() {
                length = number_length(rest);
                typed.text.extend(rest.iter().take(length));
            } else if superscript(c).is_some() {
                let power = rest.iter().map_while(|&c| superscript(c));
                let power: String = power.collect();
                length = power.chars().count();
                if before == Before::Name && opens(length) {
                    return Err(Unread {
                        at,
                        reason: "the power of a function stands behind it: `sin(x)^2`".to_owned(),
                    });
                }
                typed.text.push_str(&format!("^({power})"));
            } else if c == '√' {
                let open = opens(1);
                typed.text.push_str(if open { "sqrt" } else { "sqrt(" });
                root = !open;
                before = Before::Sign;
                at += 1;
                continue;
            } else if let Some(sign) = sign(c) {
                typed.text.push_str(sign);
                after = match sign {
                    " " => before,
                    "*" | "/" | "-" => Before::Sign,
                    _ => Before::Factor,
                };
            } else if c.is_ascii() {
                typed.text.push(c);
                after = match c {
                    ')' | ']' | '!' => Before::Factor,
                    c if c.is_whitespace() => before,
                    _ => Before::Sign,
                };
            } else {
                return Err(Unread {
                    at,
                    reason: format!("the character `{c}` has no meaning in a formula"),
                });
            }
            if root && !c.is_whitespace() {
                typed.text.push(')');
                root = false;
            }
            before = after;
            at += length;
        }
        Ok(typed)
    }

    fn name(&mut self, ctx: &Context, side: &str, name: &str, called: bool) -> Before {
        let declared = is_declared(ctx, name);
        if name == "π" && !declared {
            self.text.push_str("pi");
            return Before::Pi;
        }
        // The parser says what it makes of a name; a function keeps its own.
        let as_it_is = called
            || (name.is_ascii()
                && (!declared || parse::parse(ctx, name).ok() == Some(ctx.symbol(name))));
        if as_it_is {
            self.text.push_str(name);
            if !called && !declared && matches!(name, "E" | "e" | "I" | "i") {
                self.constants.push(name.to_owned());
                return Before::Factor;
            }
            return match declared {
                true => Before::Factor,
                false => Before::Name,
            };
        }
        if let Some((stand_in, _)) = self.names.iter().find(|(_, known)| known == name) {
            self.text.push_str(stand_in);
            return Before::Factor;
        }
        // A name that is not in the text: numbered, so that two names that
        // differ in their other letters stay two.
        let ascii: String = name.chars().filter(char::is_ascii).collect();
        let mut stand_in = format!("{ascii}_name{}", self.names.len());
        while side.contains(&stand_in) {
            stand_in.push('_');
        }
        self.text.push_str(&stand_in);
        self.names.push((stand_in, name.to_owned()));
        Before::Factor
    }

    /// The character of the side behind a place in the text.
    fn place(&self, position: usize) -> usize {
        let before = self.places.iter().rev().find(|p| p.text <= position);
        before.map_or(0, |p| p.side + (position - p.text).min(1))
    }
}

/// A name as a product of declared names, if it is one: the longest name first
/// at each place, as far as the rest can be read then.
fn declared_factors(ctx: &Context, name: &str) -> Option<Vec<String>> {
    /// A longer name is no product of letters that somebody forgot to part.
    const LONGEST: usize = 24;
    let chars: Vec<char> = name.chars().collect();
    if chars.len() > LONGEST {
        return None;
    }
    // The factors of the end of the name, from each place on.
    let mut ends: Vec<Option<Vec<String>>> = vec![None; chars.len()];
    ends.push(Some(Vec::new()));
    for start in (0..chars.len()).rev() {
        ends[start] = (start + 1..=chars.len()).rev().find_map(|end| {
            let first: String = chars.get(start..end)?.iter().collect();
            let rest = ends.get(end)?.as_ref()?;
            is_declared(ctx, &first).then(|| {
                let mut all = vec![first];
                all.extend(rest.iter().cloned());
                all
            })
        });
    }
    ends.into_iter().next().flatten()
}

fn is_declared(ctx: &Context, name: &str) -> bool {
    ctx.inner.read().declared_dimension(name).is_some()
}

fn starts_name(c: char) -> bool {
    c == '_' || (c.is_alphabetic() && superscript(c).is_none())
}

fn continues_name(c: char) -> bool {
    starts_name(c) || c.is_ascii_digit() || ('₀'..='₉').contains(&c)
}

/// The characters of the number at the start of `rest`: `2`, `0.5`, `1e-3`.
fn number_length(rest: &[char]) -> usize {
    let digits = |from: usize| {
        let rest = rest.iter().skip(from);
        rest.take_while(|c| c.is_ascii_digit() || **c == '.')
            .count()
    };
    let mantissa = digits(0);
    if !matches!(rest.get(mantissa), Some('e' | 'E')) {
        return mantissa;
    }
    let sign = usize::from(matches!(rest.get(mantissa + 1), Some('+' | '-')));
    match digits(mantissa + 1 + sign) {
        0 => mantissa,
        exponent => mantissa + 1 + sign + exponent,
    }
}

fn superscript(c: char) -> Option<char> {
    Some(match c {
        '⁰' => '0',
        '¹' => '1',
        '²' => '2',
        '³' => '3',
        '⁴' => '4',
        '⁵' => '5',
        '⁶' => '6',
        '⁷' => '7',
        '⁸' => '8',
        '⁹' => '9',
        '⁺' => '+',
        '⁻' => '-',
        'ⁿ' => 'n',
        _ => return None,
    })
}

/// What a sign of print is on a keyboard.
fn sign(c: char) -> Option<&'static str> {
    Some(match c {
        '·' | '⋅' | '∙' | '×' | '∗' => "*",
        '÷' | '∕' | '⁄' => "/",
        '−' | '–' => "-",
        '½' => "(1/2)",
        '⅓' => "(1/3)",
        '⅔' => "(2/3)",
        '¼' => "(1/4)",
        '¾' => "(3/4)",
        '⅛' => "(1/8)",
        '∞' => "oo",
        '\u{a0}' | '\u{2009}' | '\u{202f}' => " ",
        _ => return None,
    })
}
