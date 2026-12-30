use symplex::Truth;

// `t >= Truth::Unknown` would hide the reading "not refuted".
fn main() {
    let t = Truth::Unknown;
    let _ = t < Truth::True;
    let _ = t.max(Truth::False);
}
