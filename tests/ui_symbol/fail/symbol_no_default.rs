// MUST NOT COMPILE — there is no default symbol (a symbol lives in a
// context and has a name).
use symplex::prelude::*;

fn main() {
    let _ = Symbol::default();
}
