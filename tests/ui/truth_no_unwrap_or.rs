use symplex::Truth;

// `unwrap_or(false)` is `is_true()`, `unwrap_or(true)` is `!is_false()`.
fn main() {
    let t = Truth::Unknown;
    let _ = t.unwrap_or(false);
}
