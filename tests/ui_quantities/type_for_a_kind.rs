//! A column and `try_into_kind` are asked for a kind, not for a type.

use symplex::quantities::{AnyQuantity, Length, Table};

fn way(q: &AnyQuantity, table: &Table) {
    let _ = q.try_into_kind::<Length>();
    let _ = table.column::<Length>("way");
}

fn main() {}
