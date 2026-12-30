use symplex::Truth;

// The habit the type ends: `x == Some(true)`, `x != Some(false)`.
fn main() {
    let t = Truth::Unknown;
    let _ = t == Some(true);
    let _ = t != None::<bool>;
}
