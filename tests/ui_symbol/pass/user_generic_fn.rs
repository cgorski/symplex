// MUST COMPILE — a user's generic helpers called with a symbol: `Display`,
// `Clone + Eq + Hash`, `Into<Ex>`, `AsRef<Ex>`.
use std::collections::HashSet;
use std::fmt::Display;
use std::hash::Hash;
use symplex::prelude::*;

fn show(v: impl Display) -> String {
    format!("<{v}>")
}

fn distinct<K: Clone + Eq + Hash>(keys: &[K]) -> usize {
    keys.iter().cloned().collect::<HashSet<K>>().len()
}

fn doubled(e: impl Into<Ex>) -> Ex {
    e.into() * 2
}

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let ex = ctx.symbol("x");

    assert_eq!(show(&x), "<x>");
    assert_eq!(distinct(&[x.clone(), y.clone(), x.clone()]), 2);
    assert_eq!(doubled(&x), &ex * 2);
    assert_eq!(doubled(x.clone()), &ex * 2);
    assert_eq!(doubled(&ex + 1), (&ex + 1) * 2);
}
