use symplex::Truth;

// `t == true` would read `Unknown` as `false`.
fn main() {
    let t = Truth::Unknown;
    let _ = t == true;
    let _ = t != false;
}
