//! A function over any kind cannot add: `Class = class::Plain` is missing.

use symplex::quantities::*;

fn twice<K: QuantityKind>(q: &Quantity<K>) -> Quantity<K> {
    q + q
}

fn main() {}
