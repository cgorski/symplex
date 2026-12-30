// MUST NOT COMPILE — an operand of a type no impl accepts.  Snapshotted for
// the wording a user sees with the 168 operator impls in place (the review
// asked how the candidate list reads).
use symplex::prelude::*;

fn main() {
    let ctx = Context::new();
    let x = ctx.symbol_typed("x");
    let _ = &x + "1";
}
