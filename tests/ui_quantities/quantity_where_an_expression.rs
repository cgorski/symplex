//! A force where a function takes an expression: `si()` is the way out.

use symplex::prelude::*;
use symplex::quantities::*;

fn print(e: &Ex) {
    println!("{e}");
}

fn main() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; f: Force);
    print(&f);
    Ok(())
}
