// MUST COMPILE — a symbol as a `HashMap` / `HashSet` key; `Borrow<Ex>`
// lets a map keyed by symbols be looked up with an expression.  A map keyed
// by `Ex` is looked up with `x.as_ex()` (`map.get(&x)` is
// `fail/hashmap_ex_key_lookup_by_symbol.rs`).
use std::collections::{HashMap, HashSet};
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol_typed("x"), ctx.symbol_typed("y"));
    let ex = ctx.symbol("x");

    let mut values: HashMap<Symbol, Ex> = HashMap::new();
    values.insert(x.clone(), ctx.int(1));
    values.insert(y.clone(), ctx.int(2));
    assert_eq!(values.get(&x), Some(&ctx.int(1)));
    assert_eq!(values[&y], ctx.int(2));
    assert_eq!(values.get(&ex), Some(&ctx.int(1))); // by expression
    assert!(values.contains_key(&x));
    let seen: HashSet<Symbol> = [x.clone(), y.clone(), x.clone()].into_iter().collect();
    assert_eq!(seen.len(), 2);
    assert!(seen.contains(&x));
    // A map keyed by expressions.
    let mut by_ex: HashMap<Ex, i32> = HashMap::new();
    by_ex.insert(x.clone().into(), 1);
    by_ex.insert(&x + 1, 2);
    assert_eq!(by_ex.get(x.as_ex()), Some(&1));
    assert_eq!(by_ex[x.as_ex()], 1);
}
