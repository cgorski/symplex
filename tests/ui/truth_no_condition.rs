use symplex::Truth;

// A branch reads `t.is_true()` or `t.is_false()`, or matches.
fn main() {
    let t = Truth::Unknown;
    if t {}
    while !t {}
}
